//! Device scratch pool, stage upload, launch execution (fused/cut), and context advance for Qwen4.

#![allow(dead_code)]

use std::collections::HashMap;
use std::ffi::{CStr, c_void};
use std::ops::Range;
use std::time::Instant;

use crate::binding::{Binding, PassStop, Qwen4Launch, Qwen4Segment};
use crate::context::{Copy, Qwen4Context};
use crate::cuts::{ControlTable, CutDevice, Cuts};
use crate::media::{DeviceRowSlice, LatentOverride};
use crate::pass::{self, Builder, Knobs, MtpWeights, PassBuffers, RewindTargets, Scratch, Seg, Weights};
use crate::ple::{PLE_HEAD_DIM, PLE_HEADS};
use crate::stage::{ST_EMBED, Stage, StageBytes};

const SPIN_TIMEOUT: u32 = 2;
const MAX_FUSED_GRID: i32 = 80;

#[derive(Default)]
pub(crate) struct Pool {
    bufs: HashMap<String, (*mut f32, usize)>,
}

struct PoolScratch<'a> {
    binding: &'a Binding,
    pool: &'a mut Pool,
}

impl Scratch for PoolScratch<'_> {
    fn get(&mut self, name: &str, floats: usize) -> *mut f32 {
        if let Some(&(p, n)) = self.pool.bufs.get(name) {
            assert!(
                floats <= n,
                "scratch {name}: asked for {floats} floats, buffer holds {n}"
            );
            return p;
        }
        let bytes = 4 * floats as u64;
        let p = unsafe { (self.binding.rt_malloc)(bytes) } as *mut f32;
        assert!(
            !p.is_null(),
            "qwen4_rt_malloc({bytes}) gave no buffer for scratch {name}"
        );
        unsafe { (self.binding.rt_memset)(p.cast(), 0, bytes) };
        self.pool.bufs.insert(name.to_owned(), (p, floats));
        p
    }
}

pub(crate) struct Host {
    pool: Pool,
    tokens: *mut i32,
    head_rows: *mut u32,
    inv_freq: *mut f32,
    stages: *mut Stage,
    stage_cap: usize,
    pub(crate) max_slot_tokens: u32,
    pub(crate) control: Option<ControlTable>,
}

impl Host {
    pub(crate) unsafe fn new(binding: &Binding, max_slot_tokens: u32) -> Host {
        let tokens = unsafe { (binding.rt_host_malloc)(4 * u64::from(pass::MAX_PASS_TOKENS)) } as *mut i32;
        let head_rows = unsafe { (binding.rt_host_malloc)(4 * u64::from(pass::MAX_SEGMENTS)) } as *mut u32;
        assert!(
            !tokens.is_null() && !head_rows.is_null(),
            "qwen4_rt_host_malloc gave no pass buffer"
        );
        Host {
            pool: Pool::default(),
            tokens,
            head_rows,
            inv_freq: std::ptr::null_mut(),
            stages: std::ptr::null_mut(),
            stage_cap: 0,
            max_slot_tokens,
            control: None,
        }
    }

    pub(crate) fn scratch_bytes(&self) -> u64 {
        let pool_bytes: u64 = self.pool.bufs.values().map(|&(_, n)| 4 * n as u64).sum();
        let fixed = 4 * u64::from(pass::MAX_PASS_TOKENS)
            + 4 * u64::from(pass::MAX_SEGMENTS)
            + if self.inv_freq.is_null() { 0 } else { 128 };
        let control = if self.control.is_some() {
            crate::control::LIMIT.table_bytes()
        } else {
            0
        };
        pool_bytes + fixed + control
    }

    fn inv_freq(&mut self, binding: &Binding) -> *const f32 {
        if self.inv_freq.is_null() {
            let table = pass::inv_freq();
            let bytes = std::mem::size_of_val(&table) as u64;
            let p = unsafe { (binding.rt_malloc)(bytes) } as *mut f32;
            assert!(!p.is_null(), "qwen4_rt_malloc gave no rope table");
            unsafe { (binding.rt_memcpy)(p.cast(), table.as_ptr().cast(), bytes, Copy::HostToDevice as u32) };
            self.inv_freq = p;
        }
        self.inv_freq
    }

    fn upload(&mut self, binding: &Binding, stages: &[Stage]) -> *const Stage {
        if stages.len() > self.stage_cap {
            if !self.stages.is_null() {
                unsafe { (binding.rt_host_free)(self.stages.cast()) };
            }
            self.stage_cap = stages.len();
            let bytes = (std::mem::size_of::<Stage>() * self.stage_cap) as u64;
            self.stages = unsafe { (binding.rt_host_malloc)(bytes) } as *mut Stage;
            assert!(!self.stages.is_null(), "qwen4_rt_host_malloc gave no stage list");
        }
        unsafe { std::ptr::copy_nonoverlapping(stages.as_ptr(), self.stages, stages.len()) };
        self.stages
    }

    pub(crate) fn scratch(&mut self, binding: &Binding, name: &str, floats: usize) -> *mut f32 {
        PoolScratch {
            binding,
            pool: &mut self.pool,
        }
        .get(name, floats)
    }
}

pub(crate) fn segments_problem(segments: &[Qwen4Segment]) -> Option<String> {
    let n = segments.len();
    if n == 0 || n > pass::MAX_SEGMENTS as usize {
        return Some(format!(
            "{n} segments: a pass takes 1..={} segments",
            pass::MAX_SEGMENTS
        ));
    }
    let mut total = 0u64;
    for (i, s) in segments.iter().enumerate() {
        if s.context.is_null() || s.tokens.is_null() {
            return Some(format!("segment {i}: no context or no tokens pointer"));
        }
        if s.t == 0 {
            return Some(format!("segment {i} has no tokens"));
        }
        total += u64::from(s.t);
    }
    if total > u64::from(pass::MAX_PASS_TOKENS) {
        return Some(format!(
            "segments of {total} tokens in all: a pass takes 1..={}",
            pass::MAX_PASS_TOKENS
        ));
    }
    for (i, s) in segments.iter().enumerate() {
        let c = unsafe { &*(s.context as *const Qwen4Context) };
        if u64::from(c.n) + u64::from(s.t) > u64::from(c.max) {
            return Some(format!(
                "segment {i}: context full: {} + {} tokens past its capacity {}",
                c.n, s.t, c.max
            ));
        }
    }
    for i in 0..n {
        for j in i + 1..n {
            let (a, b) = unsafe {
                (
                    &*(segments[i].context as *const Qwen4Context),
                    &*(segments[j].context as *const Qwen4Context),
                )
            };
            if a.kv == b.kv || a.idx_keys == b.idx_keys {
                return Some(format!("segments {i} and {j} share a K/V buffer (one context twice)"));
            }
        }
    }
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct LaunchKnobs {
    pub skip: Option<u32>,
    pub stall: Option<u32>,
    pub grid: Option<i32>,
    pub unfused: bool,
}

impl LaunchKnobs {
    pub(crate) fn from(var: impl Fn(&str) -> Option<String>) -> Result<LaunchKnobs, String> {
        let number = |name: &str| -> Result<Option<u32>, String> {
            var(name)
                .map(|value| {
                    value
                        .parse::<u32>()
                        .map_err(|_| format!("{name}={value}: want a stage number"))
                })
                .transpose()
        };
        let knobs = LaunchKnobs {
            skip: number("QWEN4_MUTATE_SKIP_BARRIER")?,
            stall: number("QWEN4_MUTATE_STALL_BARRIER")?,
            grid: match var("QWEN4_MEGA_GRID") {
                None => None,
                Some(value) => match value.parse::<i32>() {
                    Ok(grid) if grid > 0 => Some(grid),
                    _ => return Err(format!("QWEN4_MEGA_GRID={value}: want a workgroup count above 0")),
                },
            },
            unfused: matches!(var("QWEN4_UNFUSED").as_deref(), Some("1")),
        };
        if knobs.skip.is_some() && knobs.stall.is_some() {
            return Err("QWEN4_MUTATE_STALL_BARRIER: not with QWEN4_MUTATE_SKIP_BARRIER".to_owned());
        }
        Ok(knobs)
    }

    pub(crate) fn skip_word(&self, n: u32) -> Result<u32, String> {
        match (self.skip, self.stall) {
            (Some(stage), _) => Ok(stage),
            (None, Some(stage)) if stage < n => Ok(0x8000_0000 | stage),
            (None, Some(stage)) => Err(format!(
                "QWEN4_MUTATE_STALL_BARRIER={stage}: want a stage in 0..{}",
                n.saturating_sub(1)
            )),
            (None, None) => Ok(u32::MAX),
        }
    }
}

pub(crate) struct PassIn<'a> {
    pub segments: &'a [Qwen4Segment],
    pub ple: &'a [f32],
    pub knobs: Knobs,
    pub launch: LaunchKnobs,
    pub cuts: Option<&'a mut Cuts>,
    pub latent_rows: &'a [LatentOverride],
    pub device_rows: &'a [DeviceRowSlice],
    /// Optional per-segment `(mrope_coords, next_cursor)` uploaded to `c.mrope_pos + c.n * 3`.
    /// When empty, defaults to 1D text positions starting at `c.mrope_cursor`.
    pub mrope: &'a [(Vec<[u32; 3]>, u32)],
    pub all_logit_rows: bool,
    pub rewind: Option<RewindTargets>,
}

pub(crate) fn launch_ranges(n: usize, cuts: &[usize]) -> Result<Vec<Range<usize>>, String> {
    let mut ranges = Vec::with_capacity(cuts.len() + 1);
    let mut start = 0;
    for &cut in cuts {
        if cut <= start || cut >= n {
            return Err(format!("cut at stage {cut} does not fit 0..{n} after {start}"));
        }
        ranges.push(start..cut);
        start = cut;
    }
    ranges.push(start..n);
    Ok(ranges)
}

fn status_name(binding: &Binding, status: u32) -> String {
    let name = unsafe { (binding.status_name)(status) };
    if name.is_null() {
        return format!("status {status}");
    }
    unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned()
}

/// The bytes of each stage for the `QWEN4_PROFILE=1` profile, or `None` when the profile is off (no cost).
fn profile_bytes(profile: bool, stages: &[Stage]) -> Option<Vec<StageBytes>> {
    profile.then(|| crate::profile::stage_bytes(stages))
}

fn die(why: &str) -> ! {
    eprintln!("qwen4 engine: {why}");
    std::process::abort();
}

pub(crate) unsafe fn run_pass(
    binding: &Binding,
    engine: *mut c_void,
    host: &mut Host,
    weights: &Weights,
    mut input: PassIn<'_>,
    logits: Option<&mut [f32]>,
) -> Result<f64, PassStop> {
    let segments = input.segments;
    let ns = segments.len();
    let mut tokens: Vec<i32> = Vec::new();
    let mut head_rows = Vec::with_capacity(ns);
    for s in segments {
        tokens.extend_from_slice(unsafe { std::slice::from_raw_parts(s.tokens, s.t as usize) });
        head_rows.push(tokens.len() as u32 - 1);
    }
    let t = tokens.len() as u32;
    assert_eq!(input.ple.len(), t as usize * PLE_HEADS * PLE_HEAD_DIM);

    let mut knobs = input.knobs;
    if let Some(cuts) = input.cuts.as_deref()
        && cuts.fuse_hc_off()
    {
        knobs.fuse_hc = false;
    }

    let start = Instant::now();
    unsafe {
        std::ptr::copy_nonoverlapping(tokens.as_ptr(), host.tokens, tokens.len());
        if ns > 1 {
            std::ptr::copy_nonoverlapping(head_rows.as_ptr(), host.head_rows, ns);
        }
    }
    let ple_emb = host.scratch(binding, "ple_emb", pass::MAX_PASS_TOKENS as usize * pass::EMBD as usize);
    unsafe {
        (binding.rt_memcpy)(
            ple_emb.cast(),
            input.ple.as_ptr().cast(),
            std::mem::size_of_val(input.ple) as u64,
            Copy::HostToDevice as u32,
        );
    }

    // Upload 3D M-RoPE coordinates `[s.t, 3]` into each segment's `c.mrope_pos + c.n * 3` before launch.
    let mut next_cursors = Vec::with_capacity(ns);
    for (idx, s) in segments.iter().enumerate() {
        let c = unsafe { &*(s.context as *const Qwen4Context) };
        let (coords_buf, next_cursor) = if let Some((coords, next_cur)) = input.mrope.get(idx) {
            assert_eq!(coords.len(), s.t as usize);
            (None, (coords.as_slice(), *next_cur))
        } else {
            let mut coords = Vec::with_capacity(s.t as usize);
            let mut cur = c.mrope_cursor;
            for _ in 0..s.t {
                coords.push([cur, cur, cur]);
                cur += 1;
            }
            (Some(coords), (&[][..], cur))
        };
        let slice: &[[u32; 3]] = match &coords_buf {
            Some(v) => v.as_slice(),
            None => next_cursor.0,
        };
        if !c.mrope_pos.is_null() {
            unsafe {
                let dst = c.mrope_pos.add(c.n as usize * 3);
                (binding.rt_memcpy)(
                    dst.cast(),
                    slice.as_ptr().cast(),
                    std::mem::size_of_val(slice) as u64,
                    Copy::HostToDevice as u32,
                );
            }
        }
        next_cursors.push(next_cursor.1);
    }

    let inv_freq = host.inv_freq(binding);
    let max_slot_tokens = host.max_slot_tokens;
    let segs: Vec<Seg> = segments
        .iter()
        .map(|s| Seg {
            c: s.context as *mut Qwen4Context,
            t: s.t,
        })
        .collect();
    let want_logits = logits.is_some();
    let built = {
        let mut scratch = PoolScratch {
            binding,
            pool: &mut host.pool,
        };
        let mut builder = Builder {
            w: weights,
            scratch: &mut scratch,
            buffers: PassBuffers {
                tokens: host.tokens,
                head_rows: host.head_rows,
                inv_freq,
                max_slot_tokens,
            },
            knobs,
        };
        builder.build_with(&segs, t, want_logits, input.all_logit_rows, input.rewind)
    }
    .map_err(PassStop::Refused)?;

    let cut_layers = input.cuts.as_deref().map(Cuts::layers).unwrap_or_default();
    let mut cut_stages: Vec<usize> = cut_layers
        .iter()
        .map(|&layer| built.layer_ends[layer] as usize)
        .collect();

    let e_buf = host.scratch(binding, "e", pass::MAX_PASS_TOKENS as usize * pass::EMBD as usize);
    let vis_rows_buf = if !input.device_rows.is_empty() {
        host.scratch(
            binding,
            "vis_rows",
            pass::MAX_PASS_TOKENS as usize * pass::EMBD as usize,
        )
    } else {
        std::ptr::null_mut()
    };
    let device_row_count: usize = input.device_rows.iter().map(|s| s.count as usize).sum();
    let overridden_rows = input.latent_rows.len() + device_row_count;
    let has_overrides = overridden_rows > 0;
    let all_overridden = has_overrides && overridden_rows == t as usize;
    let embed_cut = has_overrides && !all_overridden;
    if has_overrides {
        assert_eq!(
            built.stages.first().map(|st| st.op),
            Some(ST_EMBED),
            "row injection expects stage 0 to be ST_EMBED"
        );
    }
    let apply_overrides = |e_buf: *mut f32| {
        let embd = pass::EMBD as usize;
        for ov in input.latent_rows {
            unsafe {
                let dst = e_buf.add(ov.pass_row as usize * embd);
                (binding.rt_memcpy)(
                    dst.cast(),
                    ov.values.as_ptr().cast(),
                    (embd * 4) as u64,
                    Copy::HostToDevice as u32,
                );
            }
        }
        for sl in input.device_rows {
            unsafe {
                let off = sl.pass_row_start as usize * embd;
                let dst = e_buf.add(off);
                let src = vis_rows_buf.add(off);
                (binding.rt_memcpy)(
                    dst.cast(),
                    src.cast(),
                    (sl.count as u64) * (embd as u64) * 4,
                    Copy::DeviceToDevice as u32,
                );
            }
        }
    };
    if all_overridden {
        apply_overrides(e_buf);
    } else if embed_cut {
        cut_stages.insert(0, 1);
    }

    let mut ranges = launch_ranges(built.stages.len(), &cut_stages).map_err(PassStop::Refused)?;
    if all_overridden {
        // Stage 0 (ST_EMBED) was replaced by direct row copies into `e_buf`; start fused execution at ST_REPEAT4.
        ranges[0].start = 1;
    }

    if ranges.len() > 1 && (input.launch.skip.is_some() || input.launch.stall.is_some()) {
        return Err(PassStop::Refused(format!(
            "mutation knobs cannot be used on a cut pass ({} launches); unset the knob",
            ranges.len()
        )));
    }
    let skip_word = input
        .launch
        .skip_word(built.stages.len() as u32)
        .map_err(PassStop::Refused)?;

    let ds = host.upload(binding, &built.stages);
    let bytes = profile_bytes(knobs.profile, &built.stages);
    let max_grid = unsafe { (binding.max_coop_grid)() };
    let grid = match input.launch.grid {
        Some(g) => g.min(max_grid),
        None => max_grid.min(MAX_FUSED_GRID),
    };
    assert!(grid > 0, "max_coop_grid returned {max_grid}");

    let h_buf = host.scratch(binding, "h", pass::MAX_PASS_TOKENS as usize * pass::HC_DIM as usize);
    let mixed_buf = host.scratch(binding, "mixed", pass::MAX_PASS_TOKENS as usize * pass::EMBD as usize);

    for (idx, range) in ranges.iter().enumerate() {
        let mut res = Qwen4Launch::default();
        let slice_ptr = unsafe { ds.add(range.start) };
        let count = range.len() as u32;
        if input.launch.unfused {
            unsafe { (binding.launch_each)(engine, slice_ptr, count, &mut res) };
        } else {
            let sw = if ranges.len() == 1 { skip_word } else { u32::MAX };
            let bp = bytes.as_ref().map_or(std::ptr::null(), |b| b[range.start..].as_ptr());
            unsafe { (binding.launch_fused)(engine, slice_ptr, count, grid, sw, &mut res, bp) };
        }
        if res.status != 0 {
            if res.status == SPIN_TIMEOUT && res.watchdog_stopped == 0 {
                let global_stage = range.start + res.site as usize;
                for s in segments {
                    unsafe { (*(s.context as *mut Qwen4Context)).poisoned = true };
                }
                return Err(PassStop::Stopped(format!(
                    "qwen4 pass stopped on spin-timeout at stage {global_stage} (wg {}); {} context(s) are poisoned",
                    res.wg,
                    segments.len()
                )));
            }
            let name = status_name(binding, res.status);
            // Device traps pack `(file_id << 16) | line` into `res.site`; spin-timeout / watchdog stops carry a stage index.
            if res.status == SPIN_TIMEOUT {
                let global_stage = range.start + res.site as usize;
                die(&format!(
                    "pass failed with {name} (status {}) at stage {global_stage} (wg {}, watchdog {})",
                    res.status, res.wg, res.watchdog_stopped
                ));
            } else {
                let file_id = res.site >> 16;
                let line = res.site & 0xffff;
                die(&format!(
                    "pass failed with {name} (status {}) at trap file {file_id} line {line} (launch {}, wg {}, watchdog {})",
                    res.status, idx, res.wg, res.watchdog_stopped
                ));
            }
        }
        if embed_cut && idx == 0 {
            apply_overrides(e_buf);
            continue;
        }
        let layer_cut_idx = if embed_cut { idx - 1 } else { idx };
        if layer_cut_idx < cut_layers.len()
            && let Some(cuts) = input.cuts.as_deref_mut()
        {
            let dev = CutDevice {
                binding,
                h: h_buf,
                mixed: mixed_buf,
            };
            if let Err(e) = unsafe { cuts.at_cut(&dev, host.control.as_ref(), cut_layers[layer_cut_idx]) } {
                for s in segments {
                    unsafe { (*(s.context as *mut Qwen4Context)).poisoned = true };
                }
                return Err(PassStop::Stopped(format!("cut step failed: {e}")));
            }
        }
    }

    if let Some(cuts) = input.cuts.as_deref_mut() {
        let dev = CutDevice {
            binding,
            h: h_buf,
            mixed: mixed_buf,
        };
        if let Err(e) = unsafe { cuts.finish(&dev) } {
            for s in segments {
                unsafe { (*(s.context as *mut Qwen4Context)).poisoned = true };
            }
            return Err(PassStop::Stopped(format!("cut finish failed: {e}")));
        }
    }

    // Advance context state ONLY after all launches succeeded.
    for (idx, s) in segments.iter().enumerate() {
        let c = unsafe { &mut *(s.context as *mut Qwen4Context) };
        let seg_toks = unsafe { std::slice::from_raw_parts(s.tokens, s.t as usize) };
        match seg_toks.len() {
            0 => {}
            1 => {
                c.ple_hist[0] = c.ple_hist[1];
                c.ple_hist[1] = seg_toks[0];
            }
            n => {
                c.ple_hist[0] = seg_toks[n - 2];
                c.ple_hist[1] = seg_toks[n - 1];
            }
        }
        c.n += s.t;
        c.pooled_n = c.n / crate::spec::IDX_COMPRESS_RATIO;
        c.mrope_cursor = next_cursors[idx];
    }

    if let Some(dst) = logits {
        let row = pass::VOCAB as usize;
        let expected_rows = if input.all_logit_rows { t as usize } else { ns };
        assert_eq!(dst.len(), expected_rows * row);
        let src = host.scratch(binding, "logits", pass::MAX_SEGMENTS as usize * row);
        unsafe {
            (binding.rt_memcpy)(
                dst.as_mut_ptr().cast(),
                src.cast(),
                std::mem::size_of_val(dst) as u64,
                Copy::DeviceToHost as u32,
            );
        }
    }

    Ok(start.elapsed().as_secs_f64() * 1000.0)
}

/// Requested readout for `run_mtp`.
pub(crate) enum MtpReadout<'a> {
    None,
    Logits(&'a mut [f32]),
    Argmax(&'a mut (u32, f32)),
}

/// Run a 1-layer MTP forward pass (`1 <= tokens.len() <= 64`) on `mtp_ctx` using `[t, 8192]` input hidden states
/// already stored at `h_in`. Leaves `[t, 8192]` output hidden states in scratch `"h"`, advances `mtp_ctx.n`, and
/// optionally reads `[VOCAB]` logits or computes device-side `(argmax_token, softmax_confidence)`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn run_mtp(
    binding: &Binding,
    engine: *mut c_void,
    host: &mut Host,
    weights: &Weights,
    mtp_weights: &MtpWeights,
    mtp_ctx: &mut Qwen4Context,
    h_in: *const f32,
    tokens: &[i32],
    knobs: Knobs,
    launch: LaunchKnobs,
    readout: MtpReadout<'_>,
) -> Result<f64, PassStop> {
    let t = tokens.len() as u32;
    assert!(
        (1..=crate::spec::MTP_MAX_CHUNK).contains(&t),
        "run_mtp takes 1..={} tokens, got {t}",
        crate::spec::MTP_MAX_CHUNK
    );
    if u64::from(mtp_ctx.n) + u64::from(t) > u64::from(mtp_ctx.max) {
        return Err(PassStop::Refused(format!(
            "MTP context full: {} + {t} past capacity {}",
            mtp_ctx.n, mtp_ctx.max
        )));
    }
    let start = Instant::now();
    unsafe {
        std::ptr::copy_nonoverlapping(tokens.as_ptr(), host.tokens, tokens.len());
    }
    let inv_freq = host.inv_freq(binding);
    let max_slot_tokens = host.max_slot_tokens;
    let want_logits = !matches!(readout, MtpReadout::None);
    let built = {
        let mut scratch = PoolScratch {
            binding,
            pool: &mut host.pool,
        };
        let mut builder = Builder {
            w: weights,
            scratch: &mut scratch,
            buffers: PassBuffers {
                tokens: host.tokens,
                head_rows: host.head_rows,
                inv_freq,
                max_slot_tokens,
            },
            knobs,
        };
        builder.build_mtp(mtp_weights, mtp_ctx as *mut Qwen4Context, h_in, t, want_logits)
    }
    .map_err(PassStop::Refused)?;

    let ds = host.upload(binding, &built.stages);
    let bytes = profile_bytes(knobs.profile, &built.stages);
    let max_grid = unsafe { (binding.max_coop_grid)() };
    let grid = match launch.grid {
        Some(g) => g.min(max_grid),
        None => max_grid.min(MAX_FUSED_GRID),
    };
    assert!(grid > 0, "max_coop_grid returned {max_grid}");
    let mut res = Qwen4Launch::default();
    if launch.unfused {
        unsafe { (binding.launch_each)(engine, ds, built.stages.len() as u32, &mut res) };
    } else {
        let bp = bytes.as_ref().map_or(std::ptr::null(), |b| b.as_ptr());
        unsafe { (binding.launch_fused)(engine, ds, built.stages.len() as u32, grid, u32::MAX, &mut res, bp) };
    }
    if res.status != 0 {
        if res.status == SPIN_TIMEOUT && res.watchdog_stopped == 0 {
            mtp_ctx.poisoned = true;
            return Err(PassStop::Stopped(format!(
                "qwen4 MTP pass stopped on spin-timeout at stage {} (wg {})",
                res.site, res.wg
            )));
        }
        let name = status_name(binding, res.status);
        die(&format!(
            "MTP pass failed with {name} (status {}) at site {} (wg {}, watchdog {})",
            res.status, res.site, res.wg, res.watchdog_stopped
        ));
    }

    mtp_ctx.n += t;
    mtp_ctx.pooled_n = mtp_ctx.n / crate::spec::IDX_COMPRESS_RATIO;

    match readout {
        MtpReadout::None => {}
        MtpReadout::Logits(dst) => {
            let row = pass::VOCAB as usize;
            assert_eq!(dst.len(), row);
            let src = host.scratch(binding, "logits", pass::MAX_SEGMENTS as usize * row);
            unsafe {
                (binding.rt_memcpy)(
                    dst.as_mut_ptr().cast(),
                    src.cast(),
                    std::mem::size_of_val(dst) as u64,
                    Copy::DeviceToHost as u32,
                );
            }
        }
        MtpReadout::Argmax(out) => {
            let row = pass::VOCAB as usize;
            let src = host.scratch(binding, "logits", pass::MAX_SEGMENTS as usize * row);
            // 80 * 24 B = 1,920 B = 480 f32s for ArgmaxPart partials.
            let part = host.scratch(binding, "mtp_argmax", 80 * 6);
            let mut tok = 0u32;
            let mut conf = 0.0f32;
            let rc = unsafe { (binding.argmax_conf)(src, pass::VOCAB, part.cast(), &mut tok, &mut conf) };
            if rc != 0 {
                return Err(PassStop::Stopped("MTP logit row contained non-finite value".to_owned()));
            }
            *out = (tok, conf);
        }
    }

    Ok(start.elapsed().as_secs_f64() * 1000.0)
}

/// Populate `idx_pooled` for blocks `0..c.n/4` on a restored context.
pub(crate) unsafe fn pool_context(
    binding: &Binding,
    engine: *mut c_void,
    host: &mut Host,
    weights: &Weights,
    c: &Qwen4Context,
) {
    let inv_freq = host.inv_freq(binding);
    let stages = pass::pool_stages(weights, c, inv_freq);
    if stages.is_empty() {
        return;
    }
    let ds = host.upload(binding, &stages);
    let max_grid = unsafe { (binding.max_coop_grid)() };
    let grid = max_grid.min(MAX_FUSED_GRID);
    let mut res = Qwen4Launch::default();
    // A restore runs no knobs; its pool stages print in the profile without bytes.
    unsafe {
        (binding.launch_fused)(
            engine,
            ds,
            stages.len() as u32,
            grid,
            u32::MAX,
            &mut res,
            std::ptr::null(),
        )
    };
    if res.status != 0 {
        let name = status_name(binding, res.status);
        die(&format!("pool_context failed with {name} at stage {}", res.site));
    }
}
