//! Minimal `safetensors` reader supporting header-only inspection (for `plan_cpu`, never reading weight payloads)
//! and `mmap`-backed access (for `open` and `checkpoint_digest`).

use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    BF16,
    I8,
    U8,
    F8E4M3,
    I64,
}

impl Dtype {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "F32" => Some(Dtype::F32),
            "F16" => Some(Dtype::F16),
            "BF16" => Some(Dtype::BF16),
            "I8" => Some(Dtype::I8),
            "U8" => Some(Dtype::U8),
            "F8_E4M3" => Some(Dtype::F8E4M3),
            "I64" => Some(Dtype::I64),
            _ => None,
        }
    }

    pub fn size_bytes(self) -> usize {
        match self {
            Dtype::F32 => 4,
            Dtype::F16 | Dtype::BF16 => 2,
            Dtype::I8 | Dtype::U8 | Dtype::F8E4M3 => 1,
            Dtype::I64 => 8,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorMeta {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub data_start: usize,
    pub data_end: usize,
}

#[derive(serde::Deserialize)]
struct RawTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// Parsed safetensors header metadata without referencing payload bytes.
pub struct SafeTensorsHeader {
    pub data_offset: usize,
    pub data_len: usize,
    pub tensors: HashMap<String, TensorMeta>,
}

impl SafeTensorsHeader {
    /// Parses only the 8-byte header length and JSON header from `path`; never reads tensor payload bytes.
    pub fn read(path: &Path) -> Result<Self, String> {
        let mut file = std::fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("cannot stat {}: {e}", path.display()))?
            .len();
        let file_len = usize::try_from(file_len)
            .map_err(|_| format!("safetensors file {} is too large ({file_len} bytes)", path.display()))?;
        if file_len < 8 {
            return Err(format!(
                "safetensors file {} is too small ({file_len} bytes)",
                path.display()
            ));
        }
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)
            .map_err(|e| format!("cannot read header length of {}: {e}", path.display()))?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        let data_offset = 8usize
            .checked_add(header_len)
            .filter(|&o| o <= file_len)
            .ok_or_else(|| format!("truncated safetensors header in {}", path.display()))?;
        let mut header_bytes = vec![0u8; header_len];
        file.read_exact(&mut header_bytes)
            .map_err(|e| format!("cannot read header of {}: {e}", path.display()))?;
        Self::parse(&header_bytes, data_offset, file_len - data_offset)
    }

    /// Parses JSON header bytes validated against `data_len` payload bytes.
    pub fn parse(header_bytes: &[u8], data_offset: usize, data_len: usize) -> Result<Self, String> {
        let raw: HashMap<String, serde_json::Value> =
            serde_json::from_slice(header_bytes).map_err(|e| format!("invalid safetensors JSON header: {e}"))?;
        let mut tensors = HashMap::with_capacity(raw.len());
        for (name, value) in raw {
            if name == "__metadata__" {
                continue;
            }
            let entry: RawTensorEntry =
                serde_json::from_value(value).map_err(|e| format!("tensor {name}: bad header entry: {e}"))?;
            let dtype = Dtype::parse(&entry.dtype)
                .ok_or_else(|| format!("tensor {name}: unsupported dtype {}", entry.dtype))?;
            let [start, end] = entry.data_offsets;
            if start > end || end > data_len {
                return Err(format!(
                    "tensor {name}: offsets {start}..{end} outside {data_len} data bytes"
                ));
            }
            let elems = entry
                .shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| format!("tensor {name}: shape {:?} overflows usize", entry.shape))?;
            let want = elems
                .checked_mul(dtype.size_bytes())
                .ok_or_else(|| format!("tensor {name}: byte size overflows usize"))?;
            if end - start != want {
                return Err(format!(
                    "tensor {name}: {} bytes but shape {:?} x {:?} needs {want}",
                    end - start,
                    entry.shape,
                    dtype
                ));
            }
            tensors.insert(
                name,
                TensorMeta {
                    dtype,
                    shape: entry.shape,
                    data_start: start,
                    data_end: end,
                },
            );
        }
        Ok(Self {
            data_offset,
            data_len,
            tensors,
        })
    }
}

/// Exact zero-cost BF16 (`u16`) to `f32` widening.
#[inline(always)]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

unsafe extern "C" {
    fn mmap(
        addr: *mut std::ffi::c_void,
        length: usize,
        prot: std::ffi::c_int,
        flags: std::ffi::c_int,
        fd: std::ffi::c_int,
        offset: i64,
    ) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, length: usize) -> std::ffi::c_int;
}

const PROT_READ: std::ffi::c_int = 0x1;
const MAP_PRIVATE: std::ffi::c_int = 0x02;
const MAP_FAILED: *mut std::ffi::c_void = !0usize as *mut std::ffi::c_void;

/// Read-only `mmap`-backed `.safetensors` file used during `open`.
pub struct MappedSafeTensors {
    ptr: *mut std::ffi::c_void,
    len: usize,
    _file: std::fs::File,
}

// SAFETY: the mapping is read-only and stays alive until `Drop` unmaps it.
unsafe impl Send for MappedSafeTensors {}
unsafe impl Sync for MappedSafeTensors {}

impl MappedSafeTensors {
    pub fn open(path: &Path) -> Result<Self, String> {
        use std::os::unix::io::AsRawFd;
        let file = std::fs::File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        let len = file
            .metadata()
            .map_err(|e| format!("cannot stat {}: {e}", path.display()))?
            .len();
        let len = usize::try_from(len)
            .map_err(|_| format!("safetensors file {} is too large ({len} bytes)", path.display()))?;
        if len < 8 {
            return Err(format!(
                "safetensors file {} is too small ({len} bytes)",
                path.display()
            ));
        }
        // SAFETY: `file` is open for reading and `len` matches its size (> 0).
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        if ptr == MAP_FAILED {
            return Err(format!("mmap failed on {} ({len} bytes)", path.display()));
        }
        Ok(Self { ptr, len, _file: file })
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `ptr` is valid for `len` read-only bytes for the lifetime of `&self`.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }

    pub fn header(&self) -> Result<SafeTensorsHeader, String> {
        let raw = self.as_bytes();
        let header_len = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
        let data_offset = 8usize
            .checked_add(header_len)
            .filter(|&o| o <= raw.len())
            .ok_or_else(|| "truncated safetensors header".to_owned())?;
        SafeTensorsHeader::parse(&raw[8..data_offset], data_offset, raw.len() - data_offset)
    }

    pub fn tensor_bytes<'a>(&'a self, header: &SafeTensorsHeader, name: &str) -> Option<&'a [u8]> {
        let meta = header.tensors.get(name)?;
        self.as_bytes()
            .get(header.data_offset + meta.data_start..header.data_offset + meta.data_end)
    }
}

impl Drop for MappedSafeTensors {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.ptr != MAP_FAILED && self.len > 0 {
            // SAFETY: `ptr` and `len` came from a successful `mmap` in `open`.
            unsafe {
                let _ = munmap(self.ptr, self.len);
            }
        }
    }
}
