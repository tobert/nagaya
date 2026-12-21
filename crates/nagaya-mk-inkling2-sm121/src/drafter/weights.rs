//! The DFlash2 drafter's weights on the device (`cuda` feature; DFlash2 design 4.2, 5.4).
//!
//! The open reads `model.safetensors` once, checks its SHA-256 against the pinned rev (`config::DRAFTER_WEIGHTS_SHA256`)
//! and uploads from those bytes. Every matrix that a matmul reads is repacked for `OP_MATMUL_BF16` (`repack_bf16`; a
//! repack moves values and changes none): `fc` as 4 blocks of `[2304, 2304]`, and per layer the joined `[q; k; v]`, the
//! joined `[gate; up]`, `o_proj`, `down` and the two conv projections; the selector projection. The norms, the conv base
//! kernels and the two codebooks stay raw `bf16` (the codebooks are read by gathers of rows).

use std::path::Path;

use nagaya_mk_cuda::driver::CudaDevice;
use nagaya_mk_cuda::repack::{MatmulShape, repack_bf16};
use nagaya_mk_cuda::safetensors::SafeTensorsHeader;

use super::config::{
    DRAFTER_WEIGHTS_FILE, HEAD_DIM, HEADS, INTERMEDIATE, KV_HEADS, LAYERS, QKV_K_ROW, QKV_ROWS, SELECTOR_RANK, TAPS,
    check_config, check_weights_digest, column_block, inv_freq, qkv_kv_offset,
};
use crate::pass::dev::Dev;
use crate::spec::{HIDDEN, VOCAB};

/// The rows of a conv projection: 2 halves x 2 taps x 144 groups.
const CONV_PROJ_ROWS: usize = 2 * 2 * (HIDDEN / super::config::CONV_GROUP);

/// The weights of one drafter layer.
pub struct DrafterLayer<'d> {
    /// `[q; k; v]` of `[6144, 2304]`, repacked. The commit reads its rows from `QKV_K_ROW` (k, then v).
    pub qkv: Dev<'d>,
    /// `o_proj` `[2304, 4096]`, repacked.
    pub o: Dev<'d>,
    /// `[gate; up]` of `[13824, 2304]`, repacked.
    pub gate_up: Dev<'d>,
    /// `down` `[2304, 6912]`, repacked.
    pub down: Dev<'d>,
    /// The kernel projections of the attention conv and of the mlp conv, `[576, 2304]` each, repacked.
    pub attn_conv_proj: Dev<'d>,
    pub mlp_conv_proj: Dev<'d>,
    /// The base kernels `[2, 2, 2304]` (`bf16`).
    pub attn_conv_base: Dev<'d>,
    pub mlp_conv_base: Dev<'d>,
    /// `input_layernorm`, `post_attention_layernorm` (`bf16`, 2304), `q_norm` and `k_norm` (`bf16`, 128).
    pub input_norm: Dev<'d>,
    pub post_norm: Dev<'d>,
    pub q_norm: Dev<'d>,
    pub k_norm: Dev<'d>,
}

/// The drafter's weights.
pub struct DrafterWeights<'d> {
    /// The 4 column blocks of `fc` (`[2304, 2304]` each, repacked), in the order of the taps.
    pub fc: Vec<Dev<'d>>,
    /// `hidden_norm` and the final `norm` (`bf16`, 2304).
    pub hidden_norm: Dev<'d>,
    pub norm: Dev<'d>,
    /// The selector's hidden projection `[256, 2304]`, repacked.
    pub selector: Dev<'d>,
    /// The predecessor and successor codebooks `[201024, 256]` (`bf16`).
    pub pred: Dev<'d>,
    pub succ: Dev<'d>,
    /// The inverse frequencies of RoPE (`f64`, 64; `config::inv_freq`).
    pub inv_freq: Dev<'d>,
    pub layers: Vec<DrafterLayer<'d>>,
}

/// The bytes of `model.safetensors` with their header, for the reads of the tensors.
struct File<'b> {
    header: SafeTensorsHeader,
    bytes: &'b [u8],
    path: &'b Path,
}

impl<'b> File<'b> {
    /// The `bf16` tensor `name` of `shape`, or an error that names it.
    fn bf16(&self, name: &str, shape: &[usize]) -> Result<&'b [u8], String> {
        let meta = self.header.tensors.get(name).ok_or_else(|| {
            format!(
                "`{}` holds no tensor {name}. The folder is not the DFlash2 drafter of rev 4f9088ea",
                self.path.display()
            )
        })?;
        if meta.dtype != "BF16" || meta.shape != shape {
            return Err(format!(
                "the tensor {name} of `{}` is {} {:?}, and the engine needs BF16 {shape:?}",
                self.path.display(),
                meta.dtype,
                meta.shape
            ));
        }
        self.header.tensor_in(self.bytes, name)
    }
}

fn repacked<'d>(dev: &'d CudaDevice, bf16: &[u8], n: usize, k: usize) -> Result<Dev<'d>, String> {
    Dev::upload(dev, &repack_bf16(bf16, &MatmulShape::new(n, k)?)?)
}

fn layer<'d>(dev: &'d CudaDevice, f: &File<'_>, l: usize) -> Result<DrafterLayer<'d>, String> {
    let p = |name: &str| format!("layers.{l}.{name}");
    let q = f.bf16(&p("self_attn.q_proj.weight"), &[HEADS * HEAD_DIM, HIDDEN])?;
    let k = f.bf16(&p("self_attn.k_proj.weight"), &[KV_HEADS * HEAD_DIM, HIDDEN])?;
    let v = f.bf16(&p("self_attn.v_proj.weight"), &[KV_HEADS * HEAD_DIM, HIDDEN])?;
    let qkv = [q, k, v].concat();
    debug_assert_eq!(qkv.len(), QKV_ROWS * HIDDEN * 2);
    debug_assert_eq!(q.len(), QKV_K_ROW * HIDDEN * 2);
    let gate = f.bf16(&p("mlp.gate_proj.weight"), &[INTERMEDIATE, HIDDEN])?;
    let up = f.bf16(&p("mlp.up_proj.weight"), &[INTERMEDIATE, HIDDEN])?;
    let gate_up = [gate, up].concat();
    let raw = |name: &str, shape: &[usize]| -> Result<Dev<'d>, String> { Dev::upload(dev, f.bf16(&p(name), shape)?) };
    Ok(DrafterLayer {
        qkv: repacked(dev, &qkv, QKV_ROWS, HIDDEN)?,
        o: repacked(
            dev,
            f.bf16(&p("self_attn.o_proj.weight"), &[HIDDEN, HEADS * HEAD_DIM])?,
            HIDDEN,
            HEADS * HEAD_DIM,
        )?,
        gate_up: repacked(dev, &gate_up, 2 * INTERMEDIATE, HIDDEN)?,
        down: repacked(
            dev,
            f.bf16(&p("mlp.down_proj.weight"), &[HIDDEN, INTERMEDIATE])?,
            HIDDEN,
            INTERMEDIATE,
        )?,
        attn_conv_proj: repacked(
            dev,
            f.bf16(&p("attention_conv.kernel_projection.weight"), &[CONV_PROJ_ROWS, HIDDEN])?,
            CONV_PROJ_ROWS,
            HIDDEN,
        )?,
        mlp_conv_proj: repacked(
            dev,
            f.bf16(&p("mlp_conv.kernel_projection.weight"), &[CONV_PROJ_ROWS, HIDDEN])?,
            CONV_PROJ_ROWS,
            HIDDEN,
        )?,
        attn_conv_base: raw("attention_conv.base_kernel", &[2, 2, HIDDEN])?,
        mlp_conv_base: raw("mlp_conv.base_kernel", &[2, 2, HIDDEN])?,
        input_norm: raw("input_layernorm.weight", &[HIDDEN])?,
        post_norm: raw("post_attention_layernorm.weight", &[HIDDEN])?,
        q_norm: raw("self_attn.q_norm.weight", &[HEAD_DIM])?,
        k_norm: raw("self_attn.k_norm.weight", &[HEAD_DIM])?,
    })
}

impl<'d> DrafterWeights<'d> {
    /// Check the drafter's folder `dir` (its `config.json` and the SHA-256 of its weights) and upload the weights.
    pub fn load(dev: &'d CudaDevice, dir: &Path) -> Result<Self, String> {
        let config_path = dir.join("config.json");
        let text = std::fs::read_to_string(&config_path)
            .map_err(|e| format!("cannot read the drafter's `{}`: {e}", config_path.display()))?;
        check_config(&text)?;
        let path = dir.join(DRAFTER_WEIGHTS_FILE);
        let bytes =
            std::fs::read(&path).map_err(|e| format!("cannot read the drafter's weights `{}`: {e}", path.display()))?;
        check_weights_digest(&bytes, &path)?;
        let f = File {
            header: SafeTensorsHeader::parse(&bytes, &path)?,
            bytes: &bytes,
            path: &path,
        };
        let fc = f.bf16("fc.weight", &[HIDDEN, TAPS * HIDDEN])?;
        let fc = (0..TAPS)
            .map(|j| {
                repacked(
                    dev,
                    &column_block(fc, HIDDEN, TAPS * HIDDEN, j * HIDDEN, HIDDEN),
                    HIDDEN,
                    HIDDEN,
                )
            })
            .collect::<Result<Vec<_>, String>>()?;
        let inv: Vec<u8> = inv_freq().iter().flat_map(|v| v.to_le_bytes()).collect();
        let layers = (0..LAYERS)
            .map(|l| layer(dev, &f, l))
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Self {
            fc,
            hidden_norm: Dev::upload(dev, f.bf16("hidden_norm.weight", &[HIDDEN])?)?,
            norm: Dev::upload(dev, f.bf16("norm.weight", &[HIDDEN])?)?,
            selector: repacked(
                dev,
                f.bf16("candidate_selector.hidden_projection.weight", &[SELECTOR_RANK, HIDDEN])?,
                SELECTOR_RANK,
                HIDDEN,
            )?,
            pred: Dev::upload(
                dev,
                f.bf16("candidate_selector.predecessor_codebook", &[VOCAB, SELECTOR_RANK])?,
            )?,
            succ: Dev::upload(
                dev,
                f.bf16("candidate_selector.successor_codebook", &[VOCAB, SELECTOR_RANK])?,
            )?,
            inv_freq: Dev::upload(dev, &inv)?,
            layers,
        })
    }

    /// The device bytes that the weights hold.
    pub fn bytes(&self) -> usize {
        let layers: usize = self
            .layers
            .iter()
            .map(|l| {
                [
                    &l.qkv,
                    &l.o,
                    &l.gate_up,
                    &l.down,
                    &l.attn_conv_proj,
                    &l.mlp_conv_proj,
                    &l.attn_conv_base,
                    &l.mlp_conv_base,
                    &l.input_norm,
                    &l.post_norm,
                    &l.q_norm,
                    &l.k_norm,
                ]
                .iter()
                .map(|d| d.bytes())
                .sum::<usize>()
            })
            .sum();
        self.fc.iter().map(Dev::bytes).sum::<usize>()
            + [
                &self.hidden_norm,
                &self.norm,
                &self.selector,
                &self.pred,
                &self.succ,
                &self.inv_freq,
            ]
            .iter()
            .map(|d| d.bytes())
            .sum::<usize>()
            + layers
    }

    /// The device address of the k rows of the joined `[q; k; v]` of layer `l` (`config::qkv_kv_offset`).
    pub fn kv_rows(&self, l: usize) -> u64 {
        self.layers[l].qkv.ptr() + qkv_kv_offset() as u64
    }
}
