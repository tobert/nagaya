// SPDX-License-Identifier: MIT
// Stage list and device dispatcher for Qwen4-35B-A3B-FP8.
#pragma once
#include "attn.h"
#include "common.h"
#include "engine_ops.h"
#include "gdn.h"
#include "mm.h"
#include "moe.h"
#include "small.h"

namespace qwen4 {

constexpr uint32_t kSchedNoBarrier = 1u << 31;
constexpr uint32_t kSchedTail = 1u << 30;
constexpr uint32_t kSchedRotMask = kSchedTail - 1;

enum StageOp : uint32_t {
  kStMm = 1,
  kStRms,
  kStSiluScale,
  kStHcMix,
  kStHcCombine,
  kStEmbed,
  kStRepeat4,
  kStPleGate,
  kStPleConv,
  kStAdd,
  kStGdnConv,
  kStGdnCore,
  kStMoeRouter,
  kStMoeGroup,
  kStMoeGu,
  kStMoeDown,
  kStSwiglu,
  kStMoeCombine,
  kStAttnPrep,
  kStAttnSelect,
  kStAttnCore,
  kStMmWmma,
  kStMmKsum,
  kStHcCombineRms,
  kStAttnScore,
  kStAttnEmit,
  kStAttnPool,
  kStBcastAdd,
};

struct Stage {
  uint32_t op;
  uint32_t layer;
  uint32_t sub;
  uint32_t sched;
  union {
    MmArgs mm;
    RmsArgs rms;
    SiluScaleArgs silu;
    HcMixArgs mix;
    HcCombineArgs comb;
    HcCombineRmsArgs combrms;
    EmbedArgs embed;
    Repeat4Args rep;
    PleGateArgs pgate;
    PleConvArgs pconv;
    AddArgs add;
    BcastAddArgs badd;
    GdnConvArgs gconv;
    GdnCoreArgs gcore;
    MoeRouterArgs router;
    MoeGroupArgs group;
    MoeFfnArgs ffn;
    SwigluArgs swiglu;
    MoeCombineArgs mcomb;
    AttnPrepArgs aprep;
    AttnSelectArgs asel;
    AttnAttendArgs aatt;
    uint8_t raw[512];
  };
};

// Bytes that one stage moves, for the QWEN4_PROFILE=1 stage profile. The host derives them from the stage list
// (src/profile.rs). The profile adds per_expert times the count of experts with a nonzero count[] entry.
struct StageBytes {
  uint64_t weight;      // weight bytes read, each once (exact)
  uint64_t other;       // activation, state, cache and table bytes read and written
  uint64_t per_expert;  // weight bytes of one routed expert (moe_gu, moe_down), else 0
  uint32_t estimate;    // 1 when `other` is a bound, not an exact count
  uint32_t reserved;
};

// Always inlined so gfx1151 LDS lowering never places large LDS behind a non-inlined callee.
__device__ __attribute__((always_inline)) inline void run_stage(const Stage &s, uint32_t wg, uint32_t nwg) {
  switch (s.op) {
    case kStMm: op_mm(s.mm, wg, nwg); break;
    case kStRms: op_rms(s.rms, wg, nwg); break;
    case kStSiluScale: op_silu_scale(s.silu, wg, nwg); break;
    case kStHcMix: op_hc_mix(s.mix, wg, nwg); break;
    case kStHcCombine: op_hc_combine(s.comb, wg, nwg); break;
    case kStHcCombineRms: op_hc_combine_rms(s.combrms, wg, nwg); break;
    case kStEmbed: op_embed(s.embed, wg, nwg); break;
    case kStRepeat4: op_repeat4(s.rep, wg, nwg); break;
    case kStPleGate: op_ple_gate(s.pgate, wg, nwg); break;
    case kStPleConv: op_ple_conv(s.pconv, wg, nwg); break;
    case kStAdd: op_add(s.add, wg, nwg); break;
    case kStBcastAdd: op_bcast_add(s.badd, wg, nwg); break;
    case kStGdnConv: op_gdn_conv(s.gconv, wg, nwg); break;
    case kStGdnCore: op_gdn_core(s.gcore, wg, nwg); break;
    case kStMoeRouter: op_moe_router(s.router, wg, nwg); break;
    case kStMoeGroup: op_moe_group(s.group, wg, nwg); break;
    case kStMoeGu: op_moe_gu(s.ffn, wg, nwg); break;
    case kStMoeDown: op_moe_down(s.ffn, wg, nwg); break;
    case kStSwiglu: op_swiglu(s.swiglu, wg, nwg); break;
    case kStMoeCombine: op_moe_combine(s.mcomb, wg, nwg); break;
    case kStAttnPrep: op_attn_prep(s.aprep, wg, nwg); break;
    case kStAttnSelect: op_attn_select(s.asel, wg, nwg); break;
    case kStAttnScore: op_attn_score(s.asel, wg, nwg); break;
    case kStAttnEmit: op_attn_emit(s.asel, wg, nwg); break;
    case kStAttnPool: op_attn_pool(s.asel, wg, nwg); break;
    case kStAttnCore: op_attn_attend(s.aatt, wg, nwg); break;
    case kStMmWmma: op_mm_wmma(s.mm, wg, nwg); break;
    case kStMmKsum: op_mm_ksum(s.mm, wg, nwg); break;
    default: QWEN4_HIP_TRAP(kTrapBadOp, kTrapFileStage);
  }
}

}  // namespace qwen4
