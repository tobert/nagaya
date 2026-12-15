//! Device context buffers and host/device part transfer for Qwen4-35B-A3B.

#![cfg_attr(not(feature = "hip"), allow(dead_code))]

use std::ffi::c_void;

use crate::spec::{self, KvFormat};

const ATTENTION_LAYERS: u64 = spec::QSA_LAYERS as u64;
const IDX_RATIO: u32 = spec::IDX_COMPRESS_RATIO;

/// Mirrors `qwen4::Context` in `hip/src/engine/engine.h`.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct Qwen4Context {
    pub n: u32,
    pub max: u32,
    pub gdn_state: *mut f32,
    pub gdn_conv: *mut f32,
    pub ple_conv: *mut f32,
    pub kv: *mut f32,
    pub idx_keys: *mut f32,
    pub idx_pooled: *mut f32,
    pub pooled_n: u32,
    pub ple_hist: [i32; 2],
    pub poisoned: bool,
    pub mrope_pos: *mut u32,
    pub mrope_cursor: u32,
    /// 1 when `kv` holds `f16` values (`QWEN4_KV_F16=1`), 0 when it holds `f32` values. Fixed at `ctx_new`.
    pub kv_f16: u32,
}

impl Qwen4Context {
    /// The storage of this context's K and V cells.
    pub(crate) fn kv_format(&self) -> KvFormat {
        match self.kv_f16 {
            0 => KvFormat::F32,
            1 => KvFormat::F16,
            other => panic!("a context has kv_f16 = {other}; want 0 or 1"),
        }
    }
}

const _: () = {
    assert!(core::mem::size_of::<Qwen4Context>() == 88);
    assert!(core::mem::offset_of!(Qwen4Context, n) == 0);
    assert!(core::mem::offset_of!(Qwen4Context, max) == 4);
    assert!(core::mem::offset_of!(Qwen4Context, gdn_state) == 8);
    assert!(core::mem::offset_of!(Qwen4Context, gdn_conv) == 16);
    assert!(core::mem::offset_of!(Qwen4Context, ple_conv) == 24);
    assert!(core::mem::offset_of!(Qwen4Context, kv) == 32);
    assert!(core::mem::offset_of!(Qwen4Context, idx_keys) == 40);
    assert!(core::mem::offset_of!(Qwen4Context, idx_pooled) == 48);
    assert!(core::mem::offset_of!(Qwen4Context, pooled_n) == 56);
    assert!(core::mem::offset_of!(Qwen4Context, ple_hist) == 60);
    assert!(core::mem::offset_of!(Qwen4Context, poisoned) == 68);
    assert!(core::mem::offset_of!(Qwen4Context, mrope_pos) == 72);
    assert!(core::mem::offset_of!(Qwen4Context, mrope_cursor) == 80);
    assert!(core::mem::offset_of!(Qwen4Context, kv_f16) == 84);
};

#[derive(Clone, Copy)]
#[repr(u32)]
pub(crate) enum Copy {
    HostToDevice = 1,
    DeviceToHost = 2,
    DeviceToDevice = 3,
}

/// Bytes of one cell of one attention layer: part 3 (`kv`) stored as `kv`, or part 4 (`idx_keys`).
fn cell_bytes(part: u32, kv: KvFormat) -> u64 {
    match part {
        3 => kv.row_bytes() / ATTENTION_LAYERS,
        4 => spec::IDX_ROW_BYTES / ATTENTION_LAYERS,
        other => panic!("context cell part {other}: want 3 (kv) or 4 (idx_keys)"),
    }
}

/// Bytes of `n` tokens of `part`, with part 3 stored as `kv`.
pub(crate) unsafe fn part_bytes(part: u32, n: u32, kv: KvFormat) -> u64 {
    bytes_of(part, n, kv)
}

pub(crate) unsafe extern "C" fn state_bytes(part: u32) -> u64 {
    fixed_bytes_of(part)
}

fn bytes_of(part: u32, n: u32, kv: KvFormat) -> u64 {
    match part {
        0 => spec::GDN_STATE_BYTES,
        1 => spec::GDN_CONV_BYTES,
        2 => spec::PLE_CONV_BYTES,
        3 | 4 => ATTENTION_LAYERS * u64::from(n) * cell_bytes(part, kv),
        5 => spec::PLE_HIST_BYTES,
        6 => u64::from(n) * spec::MROPE_POS_ROW_BYTES,
        7 => spec::MROPE_CURSOR_BYTES,
        other => panic!(
            "context state part {other}: want 0 (gdn_state), 1 (gdn_conv), 2 (ple_conv), 3 (kv), 4 (idx_keys), \
             5 (ple_hist), 6 (mrope_pos) or 7 (mrope_cursor)"
        ),
    }
}

fn fixed_bytes_of(part: u32) -> u64 {
    assert!(
        part != 3 && part != 4 && part != 6,
        "context state part {part}: its size depends on the token count"
    );
    bytes_of(part, 0, KvFormat::F32)
}

unsafe fn context<'a>(c: *mut c_void) -> &'a mut Qwen4Context {
    assert!(!c.is_null(), "a context call got no context");
    unsafe { &mut *(c as *mut Qwen4Context) }
}

pub(crate) unsafe extern "C" fn ctx_n(c: *mut c_void) -> u32 {
    unsafe { context(c) }.n
}

pub(crate) unsafe extern "C" fn ctx_max(c: *mut c_void) -> u32 {
    unsafe { context(c) }.max
}

pub(crate) unsafe extern "C" fn ctx_owns_kv(_c: *mut c_void) -> bool {
    true
}

pub(crate) unsafe extern "C" fn ctx_poisoned(c: *mut c_void) -> bool {
    unsafe { context(c) }.poisoned
}

#[cfg(feature = "hip")]
pub(crate) use linked::*;

#[cfg(feature = "hip")]
mod linked {
    use std::ffi::c_void;

    use super::{ATTENTION_LAYERS, Copy, IDX_RATIO, Qwen4Context, cell_bytes, context, fixed_bytes_of};
    use crate::binding::rt;
    use crate::ple::PLE_EOS;
    use crate::spec::{self, KvFormat};

    unsafe fn device(bytes: u64) -> *mut f32 {
        let p = unsafe { rt::qwen4_rt_malloc(bytes) };
        assert!(!p.is_null(), "qwen4_rt_malloc({bytes}) gave no buffer");
        p as *mut f32
    }

    /// A context of `max_tokens` tokens whose K and V cells are stored as `kv`.
    pub(crate) unsafe fn ctx_new(_engine: *mut c_void, max_tokens: u32, kv: KvFormat) -> *mut c_void {
        assert!(
            max_tokens > 0 && max_tokens <= spec::MAX_CONTEXT && max_tokens.is_multiple_of(spec::MAX_PASS_TOKENS),
            "context capacity {max_tokens}: want a multiple of {} in 1..={}",
            spec::MAX_PASS_TOKENS,
            spec::MAX_CONTEXT
        );
        let max = u64::from(max_tokens);
        let pooled_bytes = u64::from(max_tokens / IDX_RATIO) * spec::IDX_ROW_BYTES;
        let mrope_bytes = max * spec::MROPE_POS_ROW_BYTES;
        let c = unsafe {
            Qwen4Context {
                n: 0,
                max: max_tokens,
                gdn_state: device(spec::GDN_STATE_BYTES),
                gdn_conv: device(spec::GDN_CONV_BYTES),
                ple_conv: device(spec::PLE_CONV_BYTES),
                kv: device(max * kv.row_bytes()),
                idx_keys: device(max * spec::IDX_ROW_BYTES),
                idx_pooled: device(pooled_bytes),
                pooled_n: 0,
                ple_hist: [PLE_EOS as i32; 2],
                poisoned: false,
                mrope_pos: device(mrope_bytes) as *mut u32,
                mrope_cursor: 0,
                kv_f16: u32::from(kv == KvFormat::F16),
            }
        };
        unsafe {
            rt::qwen4_rt_memset(c.idx_pooled.cast(), 0xff, pooled_bytes);
            rt::qwen4_rt_memset(c.gdn_state.cast(), 0, spec::GDN_STATE_BYTES);
            rt::qwen4_rt_memset(c.gdn_conv.cast(), 0, spec::GDN_CONV_BYTES);
            rt::qwen4_rt_memset(c.ple_conv.cast(), 0, spec::PLE_CONV_BYTES);
            rt::qwen4_rt_memset(c.mrope_pos.cast(), 0, mrope_bytes);
        }
        Box::into_raw(Box::new(c)) as *mut c_void
    }

    pub(crate) unsafe extern "C" fn ctx_free(_engine: *mut c_void, c: *mut c_void) {
        if c.is_null() {
            return;
        }
        let c = unsafe { Box::from_raw(c as *mut Qwen4Context) };
        for p in [c.gdn_state, c.gdn_conv, c.ple_conv, c.kv, c.idx_keys, c.idx_pooled] {
            unsafe { rt::qwen4_rt_free(p.cast()) };
        }
        unsafe { rt::qwen4_rt_free(c.mrope_pos.cast()) };
    }

    fn fixed(c: &Qwen4Context, part: u32) -> *mut f32 {
        match part {
            0 => c.gdn_state,
            1 => c.gdn_conv,
            2 => c.ple_conv,
            other => panic!("context state part {other}: want 0 (gdn_state), 1 (gdn_conv) or 2 (ple_conv)"),
        }
    }

    pub(crate) unsafe extern "C" fn state_read(_engine: *mut c_void, c: *mut c_void, part: u32, dst: *mut c_void) {
        let c = unsafe { context(c) };
        assert!(!c.poisoned, "state read of a poisoned context ({} tokens)", c.n);
        match part {
            3 | 4 => {
                if c.n == 0 {
                    return;
                }
                let cell = cell_bytes(part, c.kv_format());
                let src = if part == 3 { c.kv } else { c.idx_keys };
                let (n, max) = (u64::from(c.n), u64::from(c.max));
                unsafe {
                    rt::qwen4_rt_memcpy_2d(
                        dst,
                        cell * n,
                        src.cast(),
                        cell * max,
                        cell * n,
                        ATTENTION_LAYERS,
                        Copy::DeviceToHost as u32,
                    )
                };
            }
            5 => unsafe { std::ptr::copy_nonoverlapping(c.ple_hist.as_ptr(), dst as *mut i32, 2) },
            6 => {
                if c.n == 0 {
                    return;
                }
                unsafe {
                    rt::qwen4_rt_memcpy(
                        dst,
                        c.mrope_pos.cast(),
                        u64::from(c.n) * spec::MROPE_POS_ROW_BYTES,
                        Copy::DeviceToHost as u32,
                    )
                };
            }
            7 => unsafe { std::ptr::copy_nonoverlapping(&c.mrope_cursor as *const u32, dst as *mut u32, 1) },
            _ => unsafe {
                rt::qwen4_rt_memcpy(
                    dst,
                    fixed(c, part).cast(),
                    fixed_bytes_of(part),
                    Copy::DeviceToHost as u32,
                )
            },
        }
    }

    pub(crate) unsafe extern "C" fn state_write(_engine: *mut c_void, c: *mut c_void, part: u32, src: *const c_void) {
        let c = unsafe { context(c) };
        assert!(!c.poisoned, "state write into a poisoned context ({} tokens)", c.n);
        match part {
            3 | 4 | 6 => panic!("state write of part {part} (cells): use cells_write"),
            5 => {
                assert_eq!(c.n, 0, "a ple_hist write into a context of {} tokens", c.n);
                unsafe { std::ptr::copy_nonoverlapping(src as *const i32, c.ple_hist.as_mut_ptr(), 2) };
            }
            7 => {
                assert_eq!(c.n, 0, "a mrope_cursor write into a context of {} tokens", c.n);
                unsafe { std::ptr::copy_nonoverlapping(src as *const u32, &mut c.mrope_cursor as *mut u32, 1) };
            }
            _ => unsafe {
                rt::qwen4_rt_memcpy(
                    fixed(c, part).cast(),
                    src,
                    fixed_bytes_of(part),
                    Copy::HostToDevice as u32,
                )
            },
        }
    }

    pub(crate) unsafe extern "C" fn cells_write(
        _engine: *mut c_void,
        c: *mut c_void,
        part: u32,
        n: u32,
        src: *const c_void,
    ) {
        let c = unsafe { context(c) };
        assert!(!c.poisoned, "a cells write into a poisoned context ({} tokens)", c.n);
        assert_eq!(c.n, 0, "a cells write into a context of {} tokens", c.n);
        assert!(
            n > 0 && n <= c.max,
            "a cells write of {n} cells into a context of capacity {}",
            c.max
        );
        if part == 6 {
            unsafe {
                rt::qwen4_rt_memcpy(
                    c.mrope_pos.cast(),
                    src,
                    u64::from(n) * spec::MROPE_POS_ROW_BYTES,
                    Copy::HostToDevice as u32,
                )
            };
            return;
        }
        let cell = cell_bytes(part, c.kv_format());
        let dst = if part == 3 { c.kv } else { c.idx_keys };
        let (n, max) = (u64::from(n), u64::from(c.max));
        unsafe {
            rt::qwen4_rt_memcpy_2d(
                dst.cast(),
                cell * max,
                src,
                cell * n,
                cell * n,
                ATTENTION_LAYERS,
                Copy::HostToDevice as u32,
            )
        };
    }

    pub(crate) unsafe extern "C" fn set_n(_engine: *mut c_void, c: *mut c_void, n: u32) {
        let context = unsafe { context(c) };
        assert!(!context.poisoned, "set_n({n}) on a poisoned context");
        assert_eq!(context.n, 0, "set_n({n}) on a context of {} tokens", context.n);
        assert!(
            n > 0 && n <= context.max,
            "set_n({n}) past the capacity {}",
            context.max
        );
        context.n = n;
        context.pooled_n = n / IDX_RATIO;
    }
}
