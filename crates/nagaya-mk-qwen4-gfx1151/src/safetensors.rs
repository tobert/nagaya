//! Strict header reader for sharded Hugging Face safetensors checkpoints (`model.safetensors.index.json`).
//!
//! Reads headers only without loading weights into memory, validating every tensor's dtype, shape, byte range, and
//! non-overlap (spec 8.5). Used by `spec::plan` and weight loading.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

/// Supported tensor element dtypes in Qwen4 checkpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorDtype {
    F32,
    Bf16,
    F16,
    F8E4M3,
    I64,
    U8,
}

impl TensorDtype {
    pub fn parse(text: &str) -> Option<Self> {
        match text {
            "F32" => Some(Self::F32),
            "BF16" => Some(Self::Bf16),
            "F16" => Some(Self::F16),
            "F8_E4M3" => Some(Self::F8E4M3),
            "I64" => Some(Self::I64),
            "U8" => Some(Self::U8),
            _ => None,
        }
    }

    pub fn element_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Bf16 | Self::F16 => 2,
            Self::F8E4M3 | Self::U8 => 1,
            Self::I64 => 8,
        }
    }
}

/// Checked metadata of one tensor inside a shard.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    pub shard: usize,
    pub dtype: TensorDtype,
    pub shape: Vec<usize>,
    /// Absolute byte offset from the start of the shard file.
    pub start: u64,
    pub end: u64,
}

impl TensorInfo {
    pub fn n_bytes(&self) -> u64 {
        self.end - self.start
    }

    pub fn elements(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Error returned while opening or validating safetensors shards.
#[derive(Debug)]
pub struct SafetensorsError {
    pub path: PathBuf,
    pub what: String,
}

impl fmt::Display for SafetensorsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "safetensors {}: {}", self.path.display(), self.what)
    }
}

impl std::error::Error for SafetensorsError {}

/// Byte breakdown of a Qwen4 checkpoint by subsystem, computed from shard headers alone.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CheckpointBytes {
    pub total: u64,
    pub ple_table: u64,
    pub vision: u64,
    pub mtp: u64,
    pub text_resident: u64,
    pub fp8_tensors: usize,
    pub bf16_tensors: usize,
    pub other_tensors: usize,
}

/// A validated sharded safetensors checkpoint (headers open; weights read on demand).
pub struct ShardedSafetensors {
    shard_paths: Vec<PathBuf>,
    shards: Vec<File>,
    tensors: BTreeMap<String, TensorInfo>,
}

impl ShardedSafetensors {
    /// Open `model.safetensors.index.json` inside `dir` and validate all referenced shard headers.
    pub fn open_dir(dir: &Path) -> Result<Self, SafetensorsError> {
        let index_path = dir.join("model.safetensors.index.json");
        let err = |what: String| SafetensorsError {
            path: index_path.clone(),
            what,
        };
        let bytes = std::fs::read(&index_path).map_err(|e| err(format!("cannot read index: {e}")))?;
        let json: serde_json::Value =
            serde_json::from_slice(&bytes).map_err(|e| err(format!("index is not valid JSON: {e}")))?;
        let weight_map = json
            .get("weight_map")
            .and_then(|v| v.as_object())
            .ok_or_else(|| err("index is missing object field `weight_map`".to_owned()))?;
        if weight_map.is_empty() {
            return Err(err("index `weight_map` is empty".to_owned()));
        }

        let mut shard_names = BTreeSet::new();
        for (tensor_name, shard_val) in weight_map {
            let shard_name = shard_val.as_str().ok_or_else(|| {
                err(format!(
                    "weight_map entry for {tensor_name:?} is not a shard filename string"
                ))
            })?;
            if shard_name.contains('/') || shard_name.contains('\\') || shard_name == ".." {
                return Err(err(format!("unsafe shard filename {shard_name:?}")));
            }
            shard_names.insert(shard_name.to_owned());
        }

        let shard_list: Vec<String> = shard_names.into_iter().collect();
        let shard_idx_map: BTreeMap<&str, usize> =
            shard_list.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();

        let mut shard_paths = Vec::with_capacity(shard_list.len());
        let mut shards = Vec::with_capacity(shard_list.len());
        let mut tensors = BTreeMap::new();

        for (shard_idx, shard_name) in shard_list.iter().enumerate() {
            let shard_path = dir.join(shard_name);
            let (file, shard_tensors) = open_shard_header(&shard_path, shard_idx)?;
            for (name, info) in shard_tensors {
                if tensors.insert(name.clone(), info).is_some() {
                    return Err(SafetensorsError {
                        path: shard_path,
                        what: format!("duplicate tensor {name:?} across shards"),
                    });
                }
            }
            shard_paths.push(shard_path);
            shards.push(file);
        }

        // Verify every tensor listed in weight_map exists in its declared shard.
        for (tensor_name, shard_val) in weight_map {
            let want_shard = shard_idx_map[shard_val.as_str().expect("checked string")];
            match tensors.get(tensor_name) {
                Some(info) if info.shard == want_shard => {}
                Some(info) => {
                    return Err(err(format!(
                        "tensor {tensor_name:?} is listed in shard {} but found in shard {}",
                        shard_list[want_shard], shard_list[info.shard]
                    )));
                }
                None => {
                    return Err(err(format!(
                        "tensor {tensor_name:?} listed in index is missing from shard {}",
                        shard_list[want_shard]
                    )));
                }
            }
        }

        Ok(Self {
            shard_paths,
            shards,
            tensors,
        })
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn shard_paths(&self) -> &[PathBuf] {
        &self.shard_paths
    }

    pub fn tensors(&self) -> &BTreeMap<String, TensorInfo> {
        &self.tensors
    }

    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Read exact bytes of tensor `name` into `out` via positioned read.
    pub fn read_tensor_into(&self, name: &str, out: &mut [u8]) -> Result<(), SafetensorsError> {
        let info = self.tensors.get(name).ok_or_else(|| SafetensorsError {
            path: self.shard_paths.first().cloned().unwrap_or_default(),
            what: format!("missing tensor {name:?}"),
        })?;
        let need = info.n_bytes() as usize;
        if out.len() != need {
            return Err(SafetensorsError {
                path: self.shard_paths[info.shard].clone(),
                what: format!("buffer length {} != tensor {name:?} byte size {need}", out.len()),
            });
        }
        self.shards[info.shard]
            .read_exact_at(out, info.start)
            .map_err(|e| SafetensorsError {
                path: self.shard_paths[info.shard].clone(),
                what: format!("cannot read tensor {name:?}: {e}"),
            })
    }

    /// Summarize tensor byte totals by subsystem (PLE table vs vision vs MTP vs GPU-resident text weights).
    pub fn summarize_bytes(&self) -> CheckpointBytes {
        let mut s = CheckpointBytes::default();
        for (name, info) in &self.tensors {
            let n = info.n_bytes();
            s.total += n;
            match info.dtype {
                TensorDtype::F8E4M3 => s.fp8_tensors += 1,
                TensorDtype::Bf16 => s.bf16_tensors += 1,
                _ => s.other_tensors += 1,
            }
            if name.contains(".ple.ple_embedding.ngram_embedding.shard_") {
                s.ple_table += n;
            } else if name.starts_with("model.visual.") {
                s.vision += n;
            } else if name.starts_with("mtp.") {
                s.mtp += n;
            } else {
                s.text_resident += n;
            }
        }
        s
    }
}

fn open_shard_header(path: &Path, shard_idx: usize) -> Result<(File, BTreeMap<String, TensorInfo>), SafetensorsError> {
    let err = |what: String| SafetensorsError {
        path: path.to_owned(),
        what,
    };
    let file = File::open(path).map_err(|e| err(format!("cannot open shard: {e}")))?;
    let size = file
        .metadata()
        .map_err(|e| err(format!("cannot stat shard: {e}")))?
        .len();
    let mut len_buf = [0u8; 8];
    file.read_exact_at(&mut len_buf, 0)
        .map_err(|e| err(format!("cannot read header length: {e}")))?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len > (100 << 20) || 8 + header_len > size {
        return Err(err(format!("header length {header_len} does not fit file size {size}")));
    }
    let mut header = vec![0u8; header_len as usize];
    file.read_exact_at(&mut header, 8)
        .map_err(|e| err(format!("cannot read header bytes: {e}")))?;
    let json: serde_json::Value =
        serde_json::from_slice(&header).map_err(|e| err(format!("header is not valid JSON: {e}")))?;
    let object = json
        .as_object()
        .ok_or_else(|| err("header root is not a JSON object".to_owned()))?;

    let data_base = 8 + header_len;
    let mut tensors = BTreeMap::new();
    let mut ranges: Vec<(u64, u64, String)> = Vec::new();

    for (name, val) in object {
        if name == "__metadata__" {
            continue;
        }
        let obj = val
            .as_object()
            .ok_or_else(|| err(format!("tensor {name:?} header entry is not an object")))?;
        let dtype_str = obj
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| err(format!("tensor {name:?} missing string `dtype`")))?;
        let dtype = TensorDtype::parse(dtype_str)
            .ok_or_else(|| err(format!("tensor {name:?} has unsupported dtype {dtype_str:?}")))?;
        let shape_arr = obj
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| err(format!("tensor {name:?} missing array `shape`")))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        let mut elements = 1u64;
        for dim in shape_arr {
            let d = dim
                .as_u64()
                .ok_or_else(|| err(format!("tensor {name:?} has non-u64 shape dimension {dim}")))?;
            shape.push(d as usize);
            elements = elements
                .checked_mul(d)
                .ok_or_else(|| err(format!("tensor {name:?} shape overflows u64")))?;
        }
        let offsets = obj
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| err(format!("tensor {name:?} missing array `data_offsets`")))?;
        if offsets.len() != 2 {
            return Err(err(format!("tensor {name:?} data_offsets must have 2 entries")));
        }
        let rel_start = offsets[0]
            .as_u64()
            .ok_or_else(|| err(format!("tensor {name:?} start offset is not u64")))?;
        let rel_end = offsets[1]
            .as_u64()
            .ok_or_else(|| err(format!("tensor {name:?} end offset is not u64")))?;
        if rel_end < rel_start {
            return Err(err(format!(
                "tensor {name:?} has inverted offsets [{rel_start}, {rel_end})"
            )));
        }
        let expected_bytes = elements
            .checked_mul(dtype.element_bytes() as u64)
            .ok_or_else(|| err(format!("tensor {name:?} byte count overflows u64")))?;
        if rel_end - rel_start != expected_bytes {
            return Err(err(format!(
                "tensor {name:?} byte range {} != shape*dtype {}",
                rel_end - rel_start,
                expected_bytes
            )));
        }
        let start = data_base
            .checked_add(rel_start)
            .ok_or_else(|| err(format!("tensor {name:?} start offset overflows u64")))?;
        let end = data_base
            .checked_add(rel_end)
            .ok_or_else(|| err(format!("tensor {name:?} end offset overflows u64")))?;
        if end > size {
            return Err(err(format!(
                "tensor {name:?} range [{start}, {end}) extends past file size {size}"
            )));
        }
        ranges.push((start, end, name.clone()));
        tensors.insert(
            name.clone(),
            TensorInfo {
                shard: shard_idx,
                dtype,
                shape,
                start,
                end,
            },
        );
    }

    // Refuse overlapping tensor byte ranges (spec 8.5).
    ranges.sort_by_key(|(start, end, _)| (*start, *end));
    for pair in ranges.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(err(format!(
                "tensors {:?} and {:?} overlap in shard file",
                pair[0].2, pair[1].2
            )));
        }
    }

    Ok((file, tensors))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_shard(path: &Path, header: serde_json::Value, payload: &[u8]) {
        let hdr = serde_json::to_vec(&header).unwrap();
        let mut f = File::create(path).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hdr).unwrap();
        f.write_all(payload).unwrap();
    }

    #[test]
    fn opens_sharded_fp8_and_bf16_tensors_and_rejects_overlap() {
        let dir = tempfile::tempdir().unwrap();
        let shard1 = dir.path().join("model-00001-of-00002.safetensors");
        let shard2 = dir.path().join("model-00002-of-00002.safetensors");
        write_shard(
            &shard1,
            serde_json::json!({
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": {
                    "dtype": "F8_E4M3",
                    "shape": [2, 4],
                    "data_offsets": [0, 8]
                }
            }),
            &[0x38u8; 8],
        );
        write_shard(
            &shard2,
            serde_json::json!({
                "lm_head.weight": {
                    "dtype": "BF16",
                    "shape": [2, 2],
                    "data_offsets": [0, 8]
                }
            }),
            &[0u8; 8],
        );
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            serde_json::json!({
                "weight_map": {
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": "model-00001-of-00002.safetensors",
                    "lm_head.weight": "model-00002-of-00002.safetensors"
                }
            })
            .to_string(),
        )
        .unwrap();

        let st = ShardedSafetensors::open_dir(dir.path()).unwrap();
        assert_eq!(st.shard_count(), 2);
        let summary = st.summarize_bytes();
        assert_eq!(summary.ple_table, 8);
        assert_eq!(summary.text_resident, 8);

        // Verify overlapping tensor byte ranges are rejected.
        let bad = dir.path().join("overlap.safetensors");
        write_shard(
            &bad,
            serde_json::json!({
                "a": { "dtype": "F8_E4M3", "shape": [4], "data_offsets": [0, 4] },
                "b": { "dtype": "F8_E4M3", "shape": [4], "data_offsets": [2, 6] }
            }),
            &[0u8; 8],
        );
        let err = open_shard_header(&bad, 0).expect_err("overlapping tensors must be rejected");
        assert!(err.to_string().contains("overlap"), "{err}");

        // Verify inverted offsets and unsupported dtypes are rejected.
        let bad_inv = dir.path().join("inv.safetensors");
        write_shard(
            &bad_inv,
            serde_json::json!({
                "a": { "dtype": "F8_E4M3", "shape": [4], "data_offsets": [4, 2] }
            }),
            &[0u8; 8],
        );
        assert!(open_shard_header(&bad_inv, 0).is_err());

        let bad_dt = dir.path().join("dt.safetensors");
        write_shard(
            &bad_dt,
            serde_json::json!({
                "a": { "dtype": "F64", "shape": [1], "data_offsets": [0, 8] }
            }),
            &[0u8; 8],
        );
        assert!(open_shard_header(&bad_dt, 0).is_err());
        assert_eq!(summary.total, 16);
        assert_eq!(summary.ple_table, 8);
        assert_eq!(summary.text_resident, 8);
        assert_eq!(summary.fp8_tensors, 1);
        assert_eq!(summary.bf16_tensors, 1);

        let mut buf = [0u8; 8];
        st.read_tensor_into(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
            &mut buf,
        )
        .unwrap();
        assert_eq!(buf, [0x38u8; 8]);
    }
}
