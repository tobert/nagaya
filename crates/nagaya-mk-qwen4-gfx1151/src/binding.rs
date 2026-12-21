//! Static C ABI binding to `libqwen4engine.a` under feature `hip`.

#![allow(dead_code)]

use std::ffi::{c_char, c_int, c_void};

use crate::spec::KvFormat;
use crate::stage::{Stage, StageBytes};

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Qwen4Segment {
    pub context: *mut c_void,
    pub tokens: *const i32,
    pub t: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Qwen4Launch {
    pub status: u32,
    pub site: u32,
    pub wg: u32,
    pub watchdog_stopped: u32,
}

pub(crate) type EngineOpen = unsafe extern "C" fn(f64) -> *mut c_void;
pub(crate) type RtHostRegister = unsafe extern "C" fn(*mut c_void, u64);
pub(crate) type RtHostUnregister = unsafe extern "C" fn(*mut c_void);
pub(crate) type RtHostMalloc = unsafe extern "C" fn(u64) -> *mut c_void;
pub(crate) type RtHostFree = unsafe extern "C" fn(*mut c_void);
pub(crate) type RtMalloc = unsafe extern "C" fn(u64) -> *mut c_void;
pub(crate) type RtFree = unsafe extern "C" fn(*mut c_void);
pub(crate) type RtMemset = unsafe extern "C" fn(*mut c_void, i32, u64);
pub(crate) type RtMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, u64, u32);
/// The last argument is null, or one `StageBytes` for each stage, for the `QWEN4_PROFILE=1` profile.
pub(crate) type LaunchFused =
    unsafe extern "C" fn(*mut c_void, *const Stage, u32, i32, u32, *mut Qwen4Launch, *const StageBytes);
pub(crate) type LaunchEach = unsafe extern "C" fn(*mut c_void, *const Stage, u32, *mut Qwen4Launch);
pub(crate) type ControlApply = unsafe extern "C" fn(*mut f32, u32, *const f32, f32, u32, f32);
pub(crate) type MaxCoopGrid = unsafe extern "C" fn() -> i32;
pub(crate) type StatusName = unsafe extern "C" fn(u32) -> *const c_char;
/// Engine, capacity in tokens, and the storage of the K and V cells.
pub(crate) type CtxNew = unsafe fn(*mut c_void, u32, KvFormat) -> *mut c_void;
pub(crate) type CtxFree = unsafe extern "C" fn(*mut c_void, *mut c_void);
pub(crate) type CtxN = unsafe extern "C" fn(*mut c_void) -> u32;
pub(crate) type CtxMax = unsafe extern "C" fn(*mut c_void) -> u32;
pub(crate) type CtxOwnsKv = unsafe extern "C" fn(*mut c_void) -> bool;
pub(crate) type CtxPoisoned = unsafe extern "C" fn(*mut c_void) -> bool;
pub(crate) type StateBytes = unsafe extern "C" fn(u32) -> u64;
/// Part, token count, and the storage of the K and V cells (part 3).
pub(crate) type PartBytes = unsafe fn(u32, u32, KvFormat) -> u64;
pub(crate) type StateRead = unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *mut c_void);
pub(crate) type StateWrite = unsafe extern "C" fn(*mut c_void, *mut c_void, u32, *const c_void);
pub(crate) type CellsWrite = unsafe extern "C" fn(*mut c_void, *mut c_void, u32, u32, *const c_void);
pub(crate) type SetN = unsafe extern "C" fn(*mut c_void, *mut c_void, u32);
pub(crate) type RoundGdn = unsafe extern "C" fn(*mut c_void, *mut c_void);
pub(crate) type MemGetInfo = unsafe extern "C" fn(*mut usize, *mut usize) -> c_int;
pub(crate) type VisGemmBf16 =
    unsafe extern "C" fn(*const u16, *const u16, *const f32, *mut f32, u32, u32, u32, u32, u32);
pub(crate) type VisPosEmbedAdd = unsafe extern "C" fn(*mut f32, *const u16, u32, u32);
pub(crate) type VisLayerNorm = unsafe extern "C" fn(*const f32, *mut f32, *const u16, *const u16, u32, u32);
pub(crate) type VisRopeQkv = unsafe extern "C" fn(*mut f32, u32, u32);
pub(crate) type VisAttn = unsafe extern "C" fn(*const f32, *mut f32, u32);
pub(crate) type VisSync = unsafe extern "C" fn();
pub(crate) type ArgmaxConf = unsafe extern "C" fn(*const f32, u32, *mut c_void, *mut u32, *mut f32) -> c_int;

pub(crate) struct Binding {
    pub engine_open: EngineOpen,
    pub rt_host_register: RtHostRegister,
    pub rt_host_unregister: RtHostUnregister,
    pub rt_host_malloc: RtHostMalloc,
    pub rt_host_free: RtHostFree,
    pub rt_malloc: RtMalloc,
    pub rt_free: RtFree,
    pub rt_memset: RtMemset,
    pub rt_memcpy: RtMemcpy,
    pub ctx_new: CtxNew,
    pub ctx_free: CtxFree,
    pub ctx_n: CtxN,
    pub ctx_max: CtxMax,
    pub ctx_owns_kv: CtxOwnsKv,
    pub ctx_poisoned: CtxPoisoned,
    pub state_bytes: StateBytes,
    pub part_bytes: PartBytes,
    pub state_read: StateRead,
    pub state_write: StateWrite,
    pub cells_write: CellsWrite,
    pub set_n: SetN,
    pub round_gdn: RoundGdn,
    pub launch_fused: LaunchFused,
    pub launch_each: LaunchEach,
    pub control_apply: ControlApply,
    pub max_coop_grid: MaxCoopGrid,
    pub status_name: StatusName,
    pub mem_get_info: MemGetInfo,
    pub vis_gemm_bf16: VisGemmBf16,
    pub vis_pos_embed_add: VisPosEmbedAdd,
    pub vis_layernorm: VisLayerNorm,
    pub vis_rope_qkv: VisRopeQkv,
    pub vis_attn: VisAttn,
    pub vis_sync: VisSync,
    pub argmax_conf: ArgmaxConf,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PassStop {
    Refused(String),
    Stopped(String),
}

pub(crate) fn segments(contexts: &[*mut c_void], lens: &[u32], tokens: &[i32]) -> Vec<Qwen4Segment> {
    assert_eq!(contexts.len(), lens.len(), "a pass needs one length for each context");
    let total: usize = lens.iter().map(|len| *len as usize).sum();
    assert_eq!(total, tokens.len(), "the lengths of a pass must add to its token count");
    let mut start = 0;
    contexts
        .iter()
        .zip(lens)
        .map(|(context, len)| {
            let segment = Qwen4Segment {
                context: *context,
                tokens: tokens[start..].as_ptr(),
                t: *len,
            };
            start += *len as usize;
            segment
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Build {
    pub library_sha256: &'static str,
    pub compiler: &'static str,
    pub hip: &'static str,
}

#[cfg(feature = "hip")]
pub(crate) mod rt {
    pub(crate) use super::linked::{
        qwen4_rt_free, qwen4_rt_malloc, qwen4_rt_memcpy, qwen4_rt_memcpy_2d, qwen4_rt_memset,
    };
}

#[cfg(feature = "hip")]
mod linked {
    use std::ffi::{c_char, c_int, c_void};

    use super::Qwen4Launch;
    use crate::stage::{Stage, StageBytes};

    unsafe extern "C" {
        pub(super) fn qwen4_engine_open(watchdog_deadline_s: f64) -> *mut c_void;
        pub(super) fn qwen4_ctx_round_gdn_bf16(e: *mut c_void, c: *mut c_void);
        pub(super) fn qwen4_launch_fused(
            e: *mut c_void,
            ds: *const Stage,
            n: u32,
            grid: i32,
            skip: u32,
            out: *mut Qwen4Launch,
            bytes: *const StageBytes,
        );
        pub(super) fn qwen4_launch_each(e: *mut c_void, ds: *const Stage, n: u32, out: *mut Qwen4Launch);
        pub(super) fn qwen4_control_apply(
            h: *mut f32,
            rows: u32,
            v: *const f32,
            sum_squares: f32,
            op: u32,
            strength: f32,
        );
        pub(super) fn qwen4_max_coop_grid() -> i32;
        pub(super) fn qwen4_fp8_expand_check(out: *mut u16) -> c_int;
        pub(super) fn qwen4_kv_f16_convert_check(x: *const f32, n: u32, bits: *mut u16, wide: *mut u32) -> c_int;
        pub(super) fn qwen4_kv_f16_prep_check(
            t: u32,
            p0: u32,
            k_raw: *const f32,
            v_raw: *const f32,
            k_gamma: *const f32,
            inv_freq: *const f32,
            cells32: *mut f32,
            cells16: *mut u16,
            grid: u32,
        ) -> c_int;
        pub(super) fn qwen4_kv_f16_attend_check(
            t: u32,
            cells: u32,
            cells32: *const f32,
            cells16: *const u16,
            q: *const f32,
            gate: *const f32,
            sel: *const i32,
            sel_count: *const u32,
            max_sel: u32,
            out32: *mut f32,
            out16: *mut f32,
            grid: u32,
        ) -> c_int;
        pub(super) fn qwen4_mm_int8_check(
            codes: *const u8,
            scales: *const u16,
            n: u32,
            x: *const f32,
            t: u32,
            y: *mut f32,
            grid: u32,
        ) -> c_int;
        pub(super) fn qwen4_status_name(status: u32) -> *const c_char;
        pub(super) fn qwen4_rt_host_register(p: *mut c_void, n: u64);
        pub(super) fn qwen4_rt_host_unregister(p: *mut c_void);
        pub(super) fn qwen4_rt_host_malloc(n: u64) -> *mut c_void;
        pub(super) fn qwen4_rt_host_free(p: *mut c_void);
        pub(crate) fn qwen4_rt_malloc(n: u64) -> *mut c_void;
        pub(crate) fn qwen4_rt_free(p: *mut c_void);
        pub(crate) fn qwen4_rt_memset(p: *mut c_void, value: i32, n: u64);
        pub(crate) fn qwen4_rt_memcpy(dst: *mut c_void, src: *const c_void, n: u64, kind: u32);
        pub(crate) fn qwen4_rt_memcpy_2d(
            dst: *mut c_void,
            dpitch: u64,
            src: *const c_void,
            spitch: u64,
            width: u64,
            height: u64,
            kind: u32,
        );
        pub(super) fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> c_int;
        pub(super) fn qwen4_vis_gemm_bf16(
            w: *const u16,
            bias: *const u16,
            x: *const f32,
            y: *mut f32,
            m: u32,
            n: u32,
            k: u32,
            act_mode: u32,
            fast: u32,
        );
        pub(super) fn qwen4_vis_pos_embed_add(h: *mut f32, pos_embed: *const u16, grid_h: u32, grid_w: u32);
        pub(super) fn qwen4_vis_layernorm(
            x: *const f32,
            y: *mut f32,
            w: *const u16,
            b: *const u16,
            rows: u32,
            dim: u32,
        );
        pub(super) fn qwen4_vis_rope_qkv(qkv: *mut f32, grid_h: u32, grid_w: u32);
        pub(super) fn qwen4_vis_attn(qkv: *const f32, out: *mut f32, p: u32);
        pub(super) fn qwen4_vis_sync();
        pub(super) fn qwen4_argmax_conf(
            logits: *const f32,
            n: u32,
            part_buf: *mut c_void,
            out_tok: *mut u32,
            out_conf: *mut f32,
        ) -> c_int;
    }

    pub(super) const BUILD: super::Build = super::Build {
        library_sha256: env!("QWEN4_BUILD_SHA256"),
        compiler: env!("QWEN4_BUILD_COMPILER"),
        hip: env!("QWEN4_BUILD_HIP"),
    };
}

#[cfg(feature = "hip")]
pub(crate) fn linked() -> Result<(Binding, Build), String> {
    use crate::context;
    use linked::*;
    Ok((
        Binding {
            engine_open: qwen4_engine_open,
            rt_host_register: qwen4_rt_host_register,
            rt_host_unregister: qwen4_rt_host_unregister,
            rt_host_malloc: qwen4_rt_host_malloc,
            rt_host_free: qwen4_rt_host_free,
            rt_malloc: qwen4_rt_malloc,
            rt_free: qwen4_rt_free,
            rt_memset: qwen4_rt_memset,
            rt_memcpy: qwen4_rt_memcpy,
            ctx_new: context::ctx_new,
            ctx_free: context::ctx_free,
            ctx_n: context::ctx_n,
            ctx_max: context::ctx_max,
            ctx_owns_kv: context::ctx_owns_kv,
            ctx_poisoned: context::ctx_poisoned,
            state_bytes: context::state_bytes,
            part_bytes: context::part_bytes,
            state_read: context::state_read,
            state_write: context::state_write,
            cells_write: context::cells_write,
            set_n: context::set_n,
            round_gdn: qwen4_ctx_round_gdn_bf16,
            launch_fused: qwen4_launch_fused,
            launch_each: qwen4_launch_each,
            control_apply: qwen4_control_apply,
            max_coop_grid: qwen4_max_coop_grid,
            status_name: qwen4_status_name,
            mem_get_info: hipMemGetInfo,
            vis_gemm_bf16: qwen4_vis_gemm_bf16,
            vis_pos_embed_add: qwen4_vis_pos_embed_add,
            vis_layernorm: qwen4_vis_layernorm,
            vis_rope_qkv: qwen4_vis_rope_qkv,
            vis_attn: qwen4_vis_attn,
            vis_sync: qwen4_vis_sync,
            argmax_conf: qwen4_argmax_conf,
        },
        BUILD,
    ))
}

#[cfg(not(feature = "hip"))]
pub(crate) fn linked() -> Result<(Binding, Build), String> {
    Err(NOT_LINKED.to_owned())
}

/// Runs the FP8 expansion check kernel on the GPU. Returns, for each of the 256 E4M3FN codes, the f16 bits of the
/// per-byte reference conversion and of the packed conversion that the routed-expert matmul uses.
#[cfg(feature = "hip")]
pub(crate) fn fp8_expand_check() -> Result<Vec<[u16; 2]>, String> {
    let mut out = vec![0u16; 512];
    let rc = unsafe { linked::qwen4_fp8_expand_check(out.as_mut_ptr()) };
    if rc != 0 {
        return Err(format!(
            "qwen4_fp8_expand_check failed with HIP error {rc}; check that a gfx1151 GPU is free"
        ));
    }
    Ok((0..256).map(|code| [out[code], out[256 + code]]).collect())
}

/// Runs the `INT8_G128` matmul check kernel on the GPU: `y[t, n]` for codes `[n, 2048]`, f16 scales `[n, 16]` and
/// activations `[t, 2048]` on `grid` workgroups.
#[cfg(feature = "hip")]
pub(crate) fn mm_int8_check(codes: &[u8], scales: &[u16], x: &[f32], grid: u32) -> Result<Vec<f32>, String> {
    let n = scales.len() / 16;
    let t = x.len() / 2048;
    if codes.len() != n * 2048 || scales.len() != n * 16 || x.len() != t * 2048 || n == 0 || t == 0 || grid == 0 {
        return Err(format!(
            "mm_int8_check: want codes [n, 2048], scales [n, 16], x [t, 2048] with n, t, grid > 0; got {}, {}, {}, \
             grid {grid}",
            codes.len(),
            scales.len(),
            x.len()
        ));
    }
    let mut y = vec![0.0f32; n * t];
    let rc = unsafe {
        linked::qwen4_mm_int8_check(
            codes.as_ptr(),
            scales.as_ptr(),
            n as u32,
            x.as_ptr(),
            t as u32,
            y.as_mut_ptr(),
            grid,
        )
    };
    if rc != 0 {
        return Err(format!(
            "qwen4_mm_int8_check failed with HIP error {rc}; check that a gfx1151 GPU is free"
        ));
    }
    Ok(y)
}

/// Values in one K and V cell of one attention layer: `[2 (K, V)][2 heads][256]`.
const KV_CELL: usize = 1024;

fn hip_check(rc: c_int, what: &str) -> Result<(), String> {
    if rc != 0 {
        return Err(format!(
            "{what} failed with HIP error {rc}; check that a gfx1151 GPU is free"
        ));
    }
    Ok(())
}

/// Runs the conversions of the f16 K and V cells on the GPU: the f16 bits that the prep stage stores for each value
/// of `x` (at most 65,536), and the f32 bits that the attend stage reads for each of the 65,536 f16 codes.
#[cfg(feature = "hip")]
pub(crate) fn kv_f16_convert_check(x: &[f32]) -> Result<(Vec<u16>, Vec<u32>), String> {
    if x.len() > 65_536 {
        return Err(format!("kv_f16_convert_check: at most 65536 values; got {}", x.len()));
    }
    let mut bits = vec![0u16; x.len()];
    let mut wide = vec![0u32; 65_536];
    let rc =
        unsafe { linked::qwen4_kv_f16_convert_check(x.as_ptr(), x.len() as u32, bits.as_mut_ptr(), wide.as_mut_ptr()) };
    hip_check(rc, "qwen4_kv_f16_convert_check")?;
    Ok((bits, wide))
}

/// Runs `op_attn_prep` of one layer on the GPU for `t` tokens from position `p0`, into f32 cells and into f16 cells.
/// `k_raw` and `v_raw` are `[t, 512]`, `k_gamma` `[256]`, `inv_freq` `[32]`. Returns the cells `[p0 + t, 1024]` of
/// both runs (f32 values, f16 bits).
#[cfg(feature = "hip")]
pub(crate) fn kv_f16_prep_check(
    p0: u32,
    k_raw: &[f32],
    v_raw: &[f32],
    k_gamma: &[f32],
    inv_freq: &[f32],
    grid: u32,
) -> Result<(Vec<f32>, Vec<u16>), String> {
    let t = k_raw.len() / 512;
    if t == 0 || k_raw.len() != t * 512 || v_raw.len() != t * 512 || k_gamma.len() != 256 || inv_freq.len() != 32 {
        return Err(format!(
            "kv_f16_prep_check: want k_raw and v_raw [t, 512] with t > 0, k_gamma [256], inv_freq [32]; got {}, {},              {}, {}",
            k_raw.len(),
            v_raw.len(),
            k_gamma.len(),
            inv_freq.len()
        ));
    }
    let cells = (p0 as usize + t) * KV_CELL;
    let mut cells32 = vec![0.0f32; cells];
    let mut cells16 = vec![0u16; cells];
    let rc = unsafe {
        linked::qwen4_kv_f16_prep_check(
            t as u32,
            p0,
            k_raw.as_ptr(),
            v_raw.as_ptr(),
            k_gamma.as_ptr(),
            inv_freq.as_ptr(),
            cells32.as_mut_ptr(),
            cells16.as_mut_ptr(),
            grid,
        )
    };
    hip_check(rc, "qwen4_kv_f16_prep_check")?;
    Ok((cells32, cells16))
}

/// Runs `op_attn_attend` of one layer on the GPU on f32 cells and on f16 cells (`[cells, 1024]` each): token `i` of
/// `q` and `gate` (`[t, 4096]`) attends to `sel[i * max_sel ..]` (first `sel_count[i]` entries). Returns the outputs
/// `[t, 4096]` of both runs.
#[cfg(feature = "hip")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn kv_f16_attend_check(
    cells32: &[f32],
    cells16: &[u16],
    q: &[f32],
    gate: &[f32],
    sel: &[i32],
    sel_count: &[u32],
    max_sel: u32,
    grid: u32,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let cells = cells32.len() / KV_CELL;
    let t = sel_count.len();
    let rows = t * 4096;
    if cells == 0
        || cells32.len() != cells * KV_CELL
        || cells16.len() != cells32.len()
        || t == 0
        || q.len() != rows
        || gate.len() != rows
        || sel.len() != t * max_sel as usize
        || sel_count.iter().any(|&n| n == 0 || n > max_sel)
        || sel.iter().any(|&c| c < -1 || c >= cells as i32)
    {
        return Err(
            "kv_f16_attend_check: want cells [c, 1024] of both formats, q and gate [t, 4096], sel [t, max_sel] of              cells, and 1..=max_sel selected cells for each token"
                .to_owned(),
        );
    }
    let mut out32 = vec![0.0f32; rows];
    let mut out16 = vec![0.0f32; rows];
    let rc = unsafe {
        linked::qwen4_kv_f16_attend_check(
            t as u32,
            cells as u32,
            cells32.as_ptr(),
            cells16.as_ptr(),
            q.as_ptr(),
            gate.as_ptr(),
            sel.as_ptr(),
            sel_count.as_ptr(),
            max_sel,
            out32.as_mut_ptr(),
            out16.as_mut_ptr(),
            grid,
        )
    };
    hip_check(rc, "qwen4_kv_f16_attend_check")?;
    Ok((out32, out16))
}

#[cfg(not(feature = "hip"))]
pub(crate) const NOT_LINKED: &str =
    "this build links no Qwen4 engine; build nagaya-mk-qwen4-gfx1151 with the feature hip";
