//! Rust `#[repr(C)]` mirrors of `hip/src/engine/stage.h` and its op argument structs.
//! Every size, offset, and constant is checked at compile time against `hip/src/engine/stage_layout.def`.

#![allow(dead_code)]

mod layout {
    use super::*;
    include!(concat!(env!("OUT_DIR"), "/stage_layout.rs"));
}
pub(crate) use layout::*;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct MmArgs {
    pub r#type: u32,
    pub w: *const u8,
    pub scales: *const f32,
    pub ldw: u64,
    pub n: u32,
    pub k: u32,
    pub t: u32,
    pub x: *const f32,
    pub ldx: u32,
    pub x_row: *const u32,
    pub y: *mut f32,
    pub ldy: u32,
    pub y_row: *const u32,
    pub ksplit: u32,
    pub part: *mut f32,
    pub xin: u32,
    pub xks: u32,
    pub xp: *const f32,
    pub xp2: *const f32,
    pub xscale: f32,
    pub yout: u32,
    pub mix_xn: *const f32,
    pub mix_z: *const f32,
    pub mix_out: *mut f32,
    pub mix_inject: *mut f32,
    pub mix_e: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct RmsArgs {
    pub x: *const f32,
    pub ldx: u32,
    pub y: *mut f32,
    pub ldy: u32,
    pub gamma: *const f32,
    pub t: u32,
    pub n_groups: u32,
    pub d: u32,
    pub gamma_per_group: u32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct SiluScaleArgs {
    pub x: *const f32,
    pub y: *mut f32,
    pub n: u32,
    pub scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct HcMixArgs {
    pub xn: *const f32,
    pub up: *const f32,
    pub mixed: *mut f32,
    pub z: *const f32,
    pub inject: *mut f32,
    pub t: u32,
    pub e: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct HcCombineArgs {
    pub h: *mut f32,
    pub out: *const f32,
    pub inject: *const f32,
    pub t: u32,
    pub e: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct HcCombineRmsArgs {
    pub c: HcCombineArgs,
    pub r: RmsArgs,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct EmbedArgs {
    pub w: *const u8,
    pub ldw: u64,
    pub k: u32,
    pub ids: *const i32,
    pub t: u32,
    pub out: *mut f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Repeat4Args {
    pub e: *const f32,
    pub h: *mut f32,
    pub t: u32,
    pub d: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct PleGateArgs {
    pub kn: *const f32,
    pub qn: *const f32,
    pub pv: *const f32,
    pub gv: *mut f32,
    pub t: u32,
    pub e: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct PleConvArgs {
    pub x: *const f32,
    pub state: *mut f32,
    pub w: *const f32,
    pub y: *mut f32,
    pub t: u32,
    pub c: u32,
    pub snap_out: *mut f32,
    pub snap_stride: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct AddArgs {
    pub h: *mut f32,
    pub a: *const f32,
    pub b: *const f32,
    pub n: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct BcastAddArgs {
    pub out: *mut f32,
    pub a: *const f32,
    pub b: *const f32,
    pub t: u32,
    pub e: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct GdnConvArgs {
    pub x: *const f32,
    pub state_in: *const f32,
    pub w: *const f32,
    pub y: *mut f32,
    pub state_out: *mut f32,
    pub t: u32,
    pub snap_out: *mut f32,
    pub snap_stride: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct GdnCoreArgs {
    pub qkv: *const f32,
    pub z: *const f32,
    pub a: *const f32,
    pub b: *const f32,
    pub ssm_a: *const f32,
    pub dt_bias: *const f32,
    pub gamma: *const f32,
    pub state_in: *const f32,
    pub y: *mut f32,
    pub state_out: *mut f32,
    pub t: u32,
    pub snap_out: *mut f32,
    pub snap_stride: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct MoeRouterArgs {
    pub logits: *const f32,
    pub topk_idx: *mut i32,
    pub topk_w: *mut f32,
    pub t: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct MoeGroupArgs {
    pub topk_idx: *const i32,
    pub t: u32,
    pub count: *mut u32,
    pub offset: *mut u32,
    pub assign: *mut u32,
    pub token: *mut u32,
    pub item_gu: *mut u32,
    pub item_dn: *mut u32,
    pub fast: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct MoeFfnArgs {
    pub gate: *const u8,
    pub up: *const u8,
    pub down: *const u8,
    pub gate_s: *const f32,
    pub up_s: *const f32,
    pub down_s: *const f32,
    pub x: *const f32,
    pub gu: *mut f32,
    pub h: *mut f32,
    pub y: *mut f32,
    pub count: *const u32,
    pub offset: *const u32,
    pub assign: *const u32,
    pub token: *const u32,
    pub item_gu: *const u32,
    pub item_dn: *const u32,
    pub fast: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct SwigluArgs {
    pub g: *const f32,
    pub u: *const f32,
    pub ldg: u32,
    pub ldu: u32,
    pub out: *mut f32,
    pub ldo: u32,
    pub rows: u32,
    pub cols: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct MoeCombineArgs {
    pub y: *const f32,
    pub topk_idx: *const i32,
    pub topk_w: *const f32,
    pub shared: *const f32,
    pub shared_gate: *const f32,
    pub out: *mut f32,
    pub t: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct AttnPrepArgs {
    pub q_raw: *const f32,
    pub k_raw: *const f32,
    pub v_raw: *const f32,
    pub iq_raw: *const f32,
    pub ik_raw: *const f32,
    pub q_gamma: *const f32,
    pub k_gamma: *const f32,
    pub idxq_gamma: *const f32,
    pub inv_freq: *const f32,
    pub t: u32,
    pub p0: u32,
    pub q_out: *mut f32,
    pub gate_out: *mut f32,
    pub iq_out: *mut f32,
    /// Base of the K and V cells of this layer: `f32` values, or `f16` values when `kv_f16` is 1.
    pub kv_cache: *mut f32,
    pub ik_cache: *mut f32,
    pub mrope_pos: *const u32,
    /// 1 when `kv_cache` holds `f16` values (`QWEN4_KV_F16=1`): the stage rounds K and V to nearest even and traps
    /// on a value past the f16 range. 0 for `f32` values.
    pub kv_f16: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct AttnSelectArgs {
    pub iq_out: *const f32,
    pub ik_cache: *const f32,
    pub idxk_gamma: *const f32,
    pub inv_freq: *const f32,
    pub t: u32,
    pub p0: u32,
    pub budget: u32,
    pub ratio: u32,
    pub block_scores: *mut f32,
    pub block_scores_out: *mut f32,
    pub sel: *mut i32,
    pub sel_count: *mut u32,
    pub max_nb: u32,
    pub max_sel: u32,
    pub block_topk_max: u32,
    pub pooled: *mut f32,
    pub pool_b0: u32,
    pub mrope_pos: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct AttnAttendArgs {
    pub q_out: *const f32,
    pub gate_out: *const f32,
    pub kv_cache: *const f32,
    pub sel: *const i32,
    pub sel_count: *const u32,
    pub t: u32,
    pub max_sel: u32,
    pub attn_out: *mut f32,
    /// 1 when `kv_cache` holds `f16` values (`QWEN4_KV_F16=1`), 0 for `f32` values.
    pub kv_f16: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) union StageArgs {
    pub mm: MmArgs,
    pub rms: RmsArgs,
    pub silu: SiluScaleArgs,
    pub mix: HcMixArgs,
    pub comb: HcCombineArgs,
    pub combrms: HcCombineRmsArgs,
    pub embed: EmbedArgs,
    pub rep: Repeat4Args,
    pub pgate: PleGateArgs,
    pub pconv: PleConvArgs,
    pub add: AddArgs,
    pub badd: BcastAddArgs,
    pub gconv: GdnConvArgs,
    pub gcore: GdnCoreArgs,
    pub router: MoeRouterArgs,
    pub group: MoeGroupArgs,
    pub ffn: MoeFfnArgs,
    pub swiglu: SwigluArgs,
    pub mcomb: MoeCombineArgs,
    pub aprep: AttnPrepArgs,
    pub asel: AttnSelectArgs,
    pub aatt: AttnAttendArgs,
    pub raw: [u8; 512],
}

/// Bytes that one stage moves, for the `QWEN4_PROFILE=1` stage profile (`src/profile.rs`). The host fills one for
/// each stage only when the profile is on; `qwen4_launch_fused` takes a null list when it is off.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct StageBytes {
    /// Weight bytes that the stage reads, each byte once. Exact.
    pub weight: u64,
    /// Activation, state, cache, and table bytes that the stage reads and writes, each buffer at its extent.
    pub other: u64,
    /// Weight bytes of one routed expert (`moe_gu`, `moe_down`). The profile multiplies it by the count of experts
    /// that the pass routed to, which it reads from the stage's `count` buffer after the pass.
    pub per_expert: u64,
    /// 1 when `other` is a bound and not an exact count.
    pub estimate: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Stage {
    pub op: u32,
    pub layer: u32,
    pub sub: u32,
    pub sched: u32,
    pub args: StageArgs,
}

impl Stage {
    pub(crate) fn mm(&self) -> &MmArgs {
        assert!(matches!(self.op, ST_MM | ST_MM_WMMA | ST_MM_KSUM));
        unsafe { &self.args.mm }
    }
    pub(crate) fn mm_mut(&mut self) -> &mut MmArgs {
        assert!(matches!(self.op, ST_MM | ST_MM_WMMA | ST_MM_KSUM));
        unsafe { &mut self.args.mm }
    }
    pub(crate) fn rms(&self) -> &RmsArgs {
        assert_eq!(self.op, ST_RMS);
        unsafe { &self.args.rms }
    }
    pub(crate) fn silu(&self) -> &SiluScaleArgs {
        assert_eq!(self.op, ST_SILU_SCALE);
        unsafe { &self.args.silu }
    }
    pub(crate) fn mix(&self) -> &HcMixArgs {
        assert_eq!(self.op, ST_HC_MIX);
        unsafe { &self.args.mix }
    }
    pub(crate) fn comb(&self) -> &HcCombineArgs {
        assert_eq!(self.op, ST_HC_COMBINE);
        unsafe { &self.args.comb }
    }
    pub(crate) fn combrms(&self) -> &HcCombineRmsArgs {
        assert_eq!(self.op, ST_HC_COMBINE_RMS);
        unsafe { &self.args.combrms }
    }
    pub(crate) fn embed(&self) -> &EmbedArgs {
        assert_eq!(self.op, ST_EMBED);
        unsafe { &self.args.embed }
    }
    pub(crate) fn rep(&self) -> &Repeat4Args {
        assert_eq!(self.op, ST_REPEAT4);
        unsafe { &self.args.rep }
    }
    pub(crate) fn pgate(&self) -> &PleGateArgs {
        assert_eq!(self.op, ST_PLE_GATE);
        unsafe { &self.args.pgate }
    }
    pub(crate) fn pconv(&self) -> &PleConvArgs {
        assert_eq!(self.op, ST_PLE_CONV);
        unsafe { &self.args.pconv }
    }
    pub(crate) fn add(&self) -> &AddArgs {
        assert_eq!(self.op, ST_ADD);
        unsafe { &self.args.add }
    }
    pub(crate) fn badd(&self) -> &BcastAddArgs {
        assert_eq!(self.op, ST_BCAST_ADD);
        unsafe { &self.args.badd }
    }
    pub(crate) fn gconv(&self) -> &GdnConvArgs {
        assert_eq!(self.op, ST_GDN_CONV);
        unsafe { &self.args.gconv }
    }
    pub(crate) fn gcore(&self) -> &GdnCoreArgs {
        assert_eq!(self.op, ST_GDN_CORE);
        unsafe { &self.args.gcore }
    }
    pub(crate) fn router(&self) -> &MoeRouterArgs {
        assert_eq!(self.op, ST_MOE_ROUTER);
        unsafe { &self.args.router }
    }
    pub(crate) fn group(&self) -> &MoeGroupArgs {
        assert_eq!(self.op, ST_MOE_GROUP);
        unsafe { &self.args.group }
    }
    pub(crate) fn ffn(&self) -> &MoeFfnArgs {
        assert!(matches!(self.op, ST_MOE_GU | ST_MOE_DOWN));
        unsafe { &self.args.ffn }
    }
    pub(crate) fn swiglu(&self) -> &SwigluArgs {
        assert_eq!(self.op, ST_SWIGLU);
        unsafe { &self.args.swiglu }
    }
    pub(crate) fn mcomb(&self) -> &MoeCombineArgs {
        assert_eq!(self.op, ST_MOE_COMBINE);
        unsafe { &self.args.mcomb }
    }
    pub(crate) fn aprep(&self) -> &AttnPrepArgs {
        assert_eq!(self.op, ST_ATTN_PREP);
        unsafe { &self.args.aprep }
    }
    pub(crate) fn asel(&self) -> &AttnSelectArgs {
        assert!(matches!(
            self.op,
            ST_ATTN_SELECT | ST_ATTN_SCORE | ST_ATTN_EMIT | ST_ATTN_POOL
        ));
        unsafe { &self.args.asel }
    }
    pub(crate) fn aatt(&self) -> &AttnAttendArgs {
        assert_eq!(self.op, ST_ATTN_CORE);
        unsafe { &self.args.aatt }
    }
}
