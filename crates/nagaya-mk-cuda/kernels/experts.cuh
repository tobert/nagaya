// The expert ops: OP_EXPERT_NVFP4 and OP_EXPERT_MXFP8. For a list of pairs of an expert and its rows, they compute
// `y = W_e * x` with the block-scaled MMA of the tensor cores. The weight is operand A, and the quantized rows are
// operand B (the columns n8 of the MMA). The sum is in f32.
//
// The descriptor:
//   a      the buffer of quantized rows (the layout is in quant.cuh). `rows` is its capacity.
//   b      the bank of repacked weights: the item `(expert, tile)` is at `b + (expert * (n / 64) + tile) * item_bytes`,
//          and an item holds the 64 weight rows of a column tile (`src/experts.rs` writes the layout).
//   c      the output, f32: `y_row` of a pair is a row of `n` floats.
//   d      the task table. NVFP4 needs it: the slot MK_EXPERT_TABLE_AMAX holds the pointer to the amax of each expert
//          (`f32`, 128 of them).
//   e      the list of pairs: a header with the live count of pairs, then the pairs (`ExpertPairHeader` and
//          `ExpertPair`, in protocol.rs). Item `i` takes the pair `i / (n / 64)`. `f` is free: it is for the scratch of a
//          merge.
//   n      the rows of the weight: a multiple of 64.
//   k      the values of a row: a multiple of 128.
//   items  a static bound: the most pairs that the list can hold, times `n / 64`. The live count is in the header. An
//          item of a pair at or after the live count does nothing, and an empty pair (count 0) does nothing. Both
//          count as done for the signal.
//   p0     the expert scale (1.0 on sm_120 and sm_121).
//   p1     NVFP4 only: the outer scale denominator of the weight.
//   item_bytes is 0: the items are not in the order of the item index, so the producer warp prefetches nothing. The op
//   prefetches the next item of its block itself (`experts_prefetch_next`).
//
// The cut. An item is a tile of 64 weight rows, which are 4 tiles of 16 rows of the MMA, and all of K. The 8 consumer
// warps take a tile of 16 rows each and a half of the groups of K. The first half is the groups 0 to `(K / 128 + 1) /
// 2 - 1`. A warp walks its groups in order with one chain of MMAs. The two halves join in shared memory: the first
// half plus the second half, in this order. The cut comes from the shapes only, so the bits do not depend on the grid,
// on the block that runs an item, or on the count of rows. Each column of the MMA is independent of the others, so a
// row has the same bits alone and in a pair of 16.
//
// The epilogue of NVFP4 (engine-abi "The expert epilogue of NVFP4"): `(total * expert_scale) * row_scale`, with
// `row_scale = (x_amax * w_amax) * (1 / (1536 * w_denominator))`. The epilogue of MXFP8 is `total * expert_scale`.
//
//
// The modes of the task (wave B). The flags `FLAG_UP` and `FLAG_DOWN` pick the mode. A task with neither flag is the plain
// matmul above. The other fields are as above, and the additions are these.
//
// The cut of the items (all modes). `pos0` is the count of tiles of a pair that one item covers: 0 means 1. An item runs
// its tiles one after the other. A decode step of 8 pairs with 36 tiles has 288 tiles, and with `pos0` 6 it has 48 items,
// one for each block, so a block counts one arrival at a merge counter and not six. `n / 64` must be a multiple of
// `pos0`, and `items` is the bound of pairs times `n / 64 / pos0`. The sums of a tile do not depend on `pos0`.
//
// FLAG_UP, the up matmul of a layer. `n` is 2,304: row `g` of an MMA tile is the gate `i` and row `g + 8` is the up
// `i` of the activation column `i` (`repack_expert_up` in src/experts.rs makes this order from the interleaved rows
// of the checkpoint). So a thread holds the gate and the up of one value. The epilogue gives
// `swiglu(gate, up) * route_weight` (`ops::swiglu`; the route weight comes before the quantizer, as the binding says).
//   kt           the count of tokens: the buffers hold `8 * kt` slots.
//   group_items  the items of a pair, `n / 64 / pos0`: the last item of a pair quantizes its rows.
//   c            the activation in `f32`: slot `y_row` is a row of `n / 2` floats.
//   d            the table: the slot EXPERT_TABLE_QACT holds the buffer of quantized rows, `8 * kt` rows of `n / 2`
//                values (the layout of quant.cuh), and the slot MK_EXPERT_TABLE_AMAX the amax of the weights.
//   f            one `u32` counter for each pair of the bound. They start at 0 and the op leaves them at 0.
// The finisher quantizes each row of the pair with the rules of `quant.rs`: NVFP4 for OP_EXPERT_NVFP4, MXFP8 for
// OP_EXPERT_MXFP8. The row `y_row` of the pair goes to the row `y_row` of the buffer.
//
// FLAG_DOWN, the down matmul. It reads the quantized activation row of the slot `y_row` (not `x_row`), so one list of
// pairs serves both matmuls. `rows` is `8 * kt`, the rows of the buffer `a`.
//   kt           the count of tokens.
//   c            the slot rows in `f32`: `8 * kt` rows of `n` floats. Slot `8 t + j` is the output of the expert `j` of
//                the token `t`, with the experts in ascending order.
//   d            the table: MK_EXPERT_TABLE_AMAX; EXPERT_TABLE_RESIDUAL (`kt` rows of `n` floats, the residual `r`);
//                EXPERT_TABLE_CONV_WEIGHT (`n` rows of 4 floats, tap 3 weights the current row);
//                EXPERT_TABLE_CONV_STATE (the conv ring: MK_CONV_RING rows of `n` floats, the sum of position `p`
//                in the row `p % MK_CONV_RING`); EXPERT_TABLE_OUT
//                (`kt` rows of `n` floats, the output `x`; it may be the residual).
//                EXPERT_TABLE_OUT_RF (`kt` floats: the row factor of each row of `x`).
//   f            the scratch, `ex_down_scratch_words(n, kt)` words, at 0 and left at 0: one `u32` counter for each column
//                tile (`n / 64` of them), the counter of the row finisher, rounded up to a multiple of 4 words, and then
//                2 floats for each token of each tile (the sums of squares of the two halves of the tile).
// The last item of a column tile does the finisher of the tile. It waits for every live pair, so a pair with no rows
// still counts. For each token in order it sums the 8 slots in slot order from 0, runs `ops::short_conv` with the 3 sums
// before it (of the block, or of the ring at the positions `layer - 3 .. layer`), and writes `x = r + conv`. Then it
// writes the sums of the last `min(kt, MK_CONV_RING)` tokens into the ring. A token has exactly 8 slots.
//   layer        the position of the first token, for the conv ring (the DOWN mode only).
// The row factor of `x`. The finisher of a tile also writes the sum of squares of its 64 values of each token, in two
// halves of 32 columns, each half in the butterfly of the shuffles (offsets 16, 8, 4, 2, 1). Then it arrives at the
// counter of the row finisher. The last tile to arrive is the row finisher: for each token it adds the 36 tiles in
// tile order, each tile as `half 0 + half 1`, starting from the tile 0, and it writes `rf = 1 / sqrt(sum / n + 1e-6)`
// to EXPERT_TABLE_OUT_RF. The sum order is fixed, and no float is added with an atomic. The merger resets the counter.
//
// The up mode needs a dynamic shared memory of MK_EXPERT_SMEM_BYTES + 16 bytes (4,112), and the down mode needs
// MK_EXPERT_SMEM_BYTES + 16 + EX_DOWN_SMEM_BYTES bytes (21,264). The block cubin has its own form of the two modes, "The
// block form" below, which needs up to MK_EXPERT_BLOCK_SMEM_BYTES: the host checks that size before a launch of the
// block kernel.
//
// This header needs `mk_protocol.h`, `MkTaskDescriptor`, quant.cuh and the worker functions of megakernel.cu.

#pragma once

struct ExpertPair {
    uint32_t expert;
    uint32_t count;
    uint16_t x_row[MK_EXPERT_MAX_ROWS];
    uint16_t y_row[MK_EXPERT_MAX_ROWS];
    float weight[MK_EXPERT_MAX_ROWS];
};

struct ExpertPairHeader {
    uint32_t pairs;
    uint32_t reserved[3];
};

static_assert(sizeof(ExpertPair) == MK_EXPERT_PAIR_BYTES, "ExpertPair differs in size from src/protocol.rs");
MK_CHECK_OFFSET(ExpertPair, expert, MK_EXPERT_PAIR_OFF_expert);
MK_CHECK_OFFSET(ExpertPair, count, MK_EXPERT_PAIR_OFF_count);
MK_CHECK_OFFSET(ExpertPair, x_row, MK_EXPERT_PAIR_OFF_x_row);
MK_CHECK_OFFSET(ExpertPair, y_row, MK_EXPERT_PAIR_OFF_y_row);
MK_CHECK_OFFSET(ExpertPair, weight, MK_EXPERT_PAIR_OFF_weight);
static_assert(sizeof(ExpertPairHeader) == MK_EXPERT_PAIR_HEADER_BYTES, "ExpertPairHeader differs in size from src/protocol.rs");
MK_CHECK_OFFSET(ExpertPairHeader, pairs, MK_EXPERT_PAIR_HEADER_OFF_pairs);

// The live count of pairs in the list at `e`. An earlier task writes the list, so the read skips L1.
__device__ __forceinline__ uint32_t live_pairs(const MkTaskDescriptor& task) {
    return __ldcg(&reinterpret_cast<const ExpertPairHeader*>(task.e)->pairs);
}

// Pair `index` of the list at `e`. The caller checked `index` against the live count.
__device__ __forceinline__ const ExpertPair* pair_at(const MkTaskDescriptor& task, uint32_t index) {
    return reinterpret_cast<const ExpertPair*>(task.e + MK_EXPERT_PAIR_HEADER_BYTES) + index;
}

// A pair in global memory. An earlier task writes the list, so every field is read with `__ldcg`, which skips L1.
struct PairRef {
    const ExpertPair* p;
    __device__ __forceinline__ uint32_t expert() const { return __ldcg(&p->expert); }
    __device__ __forceinline__ uint32_t count() const { return __ldcg(&p->count); }
    __device__ __forceinline__ uint32_t x_row(uint32_t i) const { return __ldcg(&p->x_row[i]); }
    __device__ __forceinline__ uint32_t y_row(uint32_t i) const { return __ldcg(&p->y_row[i]); }
    __device__ __forceinline__ float weight(uint32_t i) const { return __ldcg(&p->weight[i]); }
};

// Loads of the weights and of the rows. The weights never change while the kernel runs, so they use the loads of
// read-only data, and they do not allocate a line in L1. An earlier task of the ring writes the quantized rows, the
// pairs and the amaxes, and the next layer writes them again. These loads skip L1 (`.cg`): a read-only load of data
// that the kernel writes is not defined, and a line of L1 could hold the bytes of the layer before.
__device__ __forceinline__ uint32_t ld_cg_u32(const uint8_t* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 ld_cg_v2(const uint8_t* p) {
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 ld_nc_v2_weight(const uint8_t* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t ld_nc_u32_weight(const uint8_t* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

// The MMA of NVFP4: 16 weight rows, 8 rows of x, 64 values of K. The scale registers hold 4 `ue4m3` bytes.
__device__ __forceinline__ void mma_nvfp4(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1, uint32_t scale_a, uint32_t scale_b) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12,%12}, %11, {%12,%12};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(scale_a), "r"(scale_b), "n"(0));
}

// The MMA of MXFP8: 16 weight rows, 8 rows of x, 32 values of K. The scale register holds one `ue8m0` byte.
__device__ __forceinline__ void mma_mxfp8(float (&d)[4], const uint4& a, uint32_t b0, uint32_t b1, uint32_t scale_a, uint32_t scale_b) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12,%12}, %11, {%12,%12};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(scale_a), "r"(scale_b), "n"(0));
}

// Everything that differs between the formats.
struct ExpertNvfp4 {
    static constexpr uint32_t STEPS = 2;                         // MMAs in a group
    static constexpr uint32_t RECORD_BYTES = MK_EXPERT_NVFP4_RECORD_BYTES;
    static __device__ __forceinline__ uint64_t code_bytes(uint32_t k) { return k / 2; }
    static __device__ __forceinline__ uint64_t scale_bytes(uint32_t k) { return k / 16; }
};

struct ExpertMxfp8 {
    static constexpr uint32_t STEPS = 4;
    static constexpr uint32_t RECORD_BYTES = MK_EXPERT_MXFP8_RECORD_BYTES;
    static __device__ __forceinline__ uint64_t code_bytes(uint32_t k) { return k; }
    static __device__ __forceinline__ uint64_t scale_bytes(uint32_t k) { return k / 32; }
};

// What one lane holds for one group of K: the fragments of A and their scales. The weights are the bytes that come from
// DRAM. The rows of x are small, and every block reads them again, so they come from L2 just before the MMAs.
template <typename F>
struct WeightRegs {
    uint4 a[F::STEPS];
    uint32_t scale_a[2];  // NVFP4: the words of the 2 steps. MXFP8: scale_a[0] holds the 4 bytes of the 4 steps.
};

// The columns of B of one lane. `NB` is the count of n8 tiles: 1 for up to 8 rows, and 2 for up to 16.
template <typename F, uint32_t NB>
struct ExpertLane {
    const uint8_t* x_codes[NB];  // the codes of the row of this lane's column of B
    const uint8_t* x_scales[NB];
    bool valid[NB];
    uint32_t lane;
};

// Load the fragments of A of one group. `rec` is the record of the group.
template <typename F>
__device__ __forceinline__ void load_weights(WeightRegs<F>& r, uint32_t lane, const uint8_t* rec) {
    const uint32_t t = lane & 3;
    const uint32_t row = lane >> 2;
#pragma unroll
    for (uint32_t j = 0; j < F::STEPS; ++j) {
        const uint8_t* p = rec + j * 512 + lane * 16;
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r.a[j].x), "=r"(r.a[j].y), "=r"(r.a[j].z), "=r"(r.a[j].w)
                     : "l"(p));
    }
    r.scale_a[0] = 0;
    r.scale_a[1] = 0;
    if (t < 2) {
        // The lane holds the scales of the row `row + 8 * t`.
        const uint8_t* p = rec + F::STEPS * 512 + (row * 2 + t) * (F::STEPS == 2 ? 8 : 4);
        if constexpr (F::STEPS == 2) {
            const uint2 s = ld_nc_v2_weight(p);
            r.scale_a[0] = s.x;
            r.scale_a[1] = s.y;
        } else {
            r.scale_a[0] = ld_nc_u32_weight(p);
        }
    }
}

// The MMAs of one group, with the columns of B of the group `g`.
template <typename F, uint32_t NB>
__device__ __forceinline__ void mma_group(float (&acc)[NB][4], const WeightRegs<F>& w, const ExpertLane<F, NB>& l, uint32_t g) {
    const uint32_t t = l.lane & 3;
    uint32_t scale_b[NB][2] = {};
#pragma unroll
    for (uint32_t nb = 0; nb < NB; ++nb) {
        if (t == 0 && l.valid[nb]) {
            if constexpr (F::STEPS == 2) {
                // 2 steps of 4 scale bytes each.
                const uint2 s = ld_cg_v2(l.x_scales[nb] + static_cast<uint64_t>(g) * 8);
                scale_b[nb][0] = s.x;
                scale_b[nb][1] = s.y;
            } else {
                scale_b[nb][0] = ld_cg_u32(l.x_scales[nb] + static_cast<uint64_t>(g) * 4);
            }
        }
    }
#pragma unroll
    for (uint32_t j = 0; j < F::STEPS; ++j) {
#pragma unroll
        for (uint32_t nb = 0; nb < NB; ++nb) {
            uint32_t b0 = 0, b1 = 0;
            if (l.valid[nb]) {
                // The step of K of this MMA. A step has 32 bytes of codes for each row of x, in both formats.
                const uint8_t* p = l.x_codes[nb] + (static_cast<uint64_t>(g) * F::STEPS + j) * 32 + 4 * t;
                b0 = ld_cg_u32(p);
                b1 = ld_cg_u32(p + 16);
            }
            if constexpr (F::STEPS == 2) {
                mma_nvfp4(acc[nb], w.a[j], b0, b1, w.scale_a[j], scale_b[nb][j]);
            } else {
                // The byte j of the words that hold the scales of the 4 steps.
                mma_mxfp8(acc[nb], w.a[j], b0, b1, (w.scale_a[0] >> (8 * j)) & 0xFFu, (scale_b[nb][0] >> (8 * j)) & 0xFFu);
            }
        }
    }
}

// The sum of the groups `first` to `last - 1` of one warp, in order. The warp loads the weights of a group and then runs
// its MMAs. The 8 warps of the block and the prefetch of the next item keep the memory busy. A register double buffer
// would take 160 registers, and the probes of 512 threads need 128.
template <typename F, uint32_t NB>
__device__ __forceinline__ void sum_groups(
    float (&acc)[NB][4], const ExpertLane<F, NB>& l, const uint8_t* tile_stream, uint32_t first, uint32_t last) {
    WeightRegs<F> now;
#pragma unroll 1
    for (uint32_t g = first; g < last; ++g) {
        load_weights<F>(now, l.lane, tile_stream + static_cast<uint64_t>(g) * F::RECORD_BYTES);
        mma_group<F, NB>(acc, now, l, g);
    }
}

// The three modes of an expert op. EX_PLAIN is the matmul of wave A: `y = W x` for the rows of a pair. EX_UP is the up
// matmul of the layer: the epilogue gives the activation of the experts, and a row finisher quantizes it. EX_DOWN is the
// down matmul: the epilogue writes a slot row, and a column finisher sums the slots, runs the convolution and adds the
// residual. The mode is a template argument, so a mode has only its own code.
constexpr uint32_t EX_PLAIN = 0;
constexpr uint32_t EX_UP = 1;
constexpr uint32_t EX_DOWN = 2;

// The slots of the task table of the modes UP and DOWN. The slot 0 is MK_EXPERT_TABLE_AMAX. The same numbers are in
// src/experts.rs.
constexpr uint32_t EXPERT_TABLE_QACT = 1;       // UP: the buffer of quantized activation rows, for `8 * kt` rows.
constexpr uint32_t EXPERT_TABLE_RESIDUAL = 2;   // DOWN: the residual `r`, `kt` rows of `n` floats.
constexpr uint32_t EXPERT_TABLE_CONV_WEIGHT = 3;  // DOWN: the weights of `mlp_conv`, `n` rows of 4 floats.
constexpr uint32_t EXPERT_TABLE_CONV_STATE = 4;   // DOWN: the conv ring, MK_CONV_RING rows of `n` floats.
constexpr uint32_t EXPERT_TABLE_OUT = 5;          // DOWN: the output `x`, `kt` rows of `n` floats.
constexpr uint32_t EXPERT_TABLE_OUT_RF = 6;       // DOWN: the row factor of each row of `x`, `kt` floats.

// The epsilon of the row factor (`ops::EPS` of the host form; it is RW_EPS of ops_rows.cuh, which comes after this file).
constexpr float EX_RF_EPS = 1e-6f;

// The word of the scratch `f` of the down op where the partial sums start: after one counter for each column tile and
// the counter of the row finisher, rounded up to 4 words. `src/experts.rs` has the same rule (`down_scratch_words`).
__device__ __forceinline__ uint32_t ex_down_partials_offset(uint32_t tiles) { return (tiles + 1 + 3) & ~3u; }

// The columns of the activation of one expert, and the values of K of the down matmul: the half of `n` of the up matmul.
constexpr uint32_t EXPERT_UP_TILE_COLUMNS = MK_EXPERT_TILE_ROWS / 2;

// The shared memory after the partial sums (MK_EXPERT_SMEM_BYTES) holds the flag of an arrival (16 bytes), and then the
// sums of the down finisher.
constexpr uint32_t EX_FINISH_OFFSET = MK_EXPERT_SMEM_BYTES + 16;

// The division of this file and of ops_moe.cuh. A `/` or `__frcp_rn` can call the slow path of the division, and a call
// makes the compiler save every live register, which the build reports as a spill (the kernel has 168 registers and no
// room). So the sigmoid, the softcaps and the route weight use the fast division, which has no call and an error of 2
// ulps. The device `expf` and `tanhf` already differ from the host by an ulp, so no gate of these values is a bit gate.
__device__ __forceinline__ float ex_sigmoid(float x) { return __fdividef(1.0f, 1.0f + expf(-x)); }

// `softcap(x, 4)` and `softcap(x, 25)` of `ops::softcap`. The factor 0.25 is exact, and 0.04 is the `f32` of 1 / 25.
__device__ __forceinline__ float ex_softcap4(float x) { return tanhf(x * 0.25f) * 4.0f; }
__device__ __forceinline__ float ex_softcap25(float x) { return tanhf(x * 0.04f) * 25.0f; }

// The correctly rounded `1 / y` for a normal `y`, with no call to the slow path (see above). The approximation of the
// hardware is within 1 ulp, and one fused step makes it correct (Markstein). `tests/cuda_experts.rs` checks the bits
// of the NVFP4 epilogue with several denominators.
__device__ __forceinline__ float ex_reciprocal(float y) {
    float approx;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(approx) : "f"(y));
    return __fmaf_rn(__fmaf_rn(-approx, y, 1.0f), approx, approx);
}

// The quotient of `x` by the constant `d`, correctly rounded, with `r` the correctly rounded `1 / d` as a constant:
// one fused step corrects `x * r` (Markstein). It has no call to the slow path. The fused multiply-add is explicit,
// because the build turns the contraction of `a * b + c` off.
__device__ __forceinline__ float ex_div_const(float x, float d, float r) {
    const float q = x * r;
    return __fmaf_rn(__fmaf_rn(-q, d, x), r, q);
}

// The softcapped SwiGLU of an expert (`ops::swiglu`): the sigmoid sees the raw gate.
__device__ __forceinline__ float ex_swiglu(float gate, float up) {
    return ex_softcap4(gate) * ex_sigmoid(gate) * ex_softcap25(up);
}

// The row of x of the column `token` of the pair. The down matmul reads the activation row of the slot that the up
// matmul wrote, and that slot is `y_row`.
template <uint32_t MODE>
__device__ __forceinline__ uint32_t pair_x_row(const PairRef& pair, uint32_t token) {
    return MODE == EX_DOWN ? pair.y_row(token) : pair.x_row(token);
}

// The finisher of the pair `pair_index` in the up op, in the last of its 36 tile items: every consumer quantizes the
// rows of the pair, one after the other. The slot `y_row` of a row is its row in the activation and in the buffer.
template <typename F>
__device__ __forceinline__ void up_finish_rows(const MkTaskDescriptor& task, const MkTaskTable* table, const PairRef& pair) {
    const uint32_t k = task.n / 2;
    const uint32_t capacity = 8 * task.kt;
    const float* act = reinterpret_cast<const float*>(task.c);
    uint8_t* base = reinterpret_cast<uint8_t*>(table->ptr[EXPERT_TABLE_QACT]);
    for (uint32_t i = 0; i < pair.count(); ++i) {
        const uint64_t slot = pair.y_row(i);
        const float* x = act + slot * k;
        if constexpr (F::STEPS == 2) {
            quant_nvfp4_row_short(x, k, base + slot * (k / 2), base + static_cast<uint64_t>(capacity) * (k / 2) + slot * (k / 16),
                            reinterpret_cast<float*>(base + static_cast<uint64_t>(capacity) * (k / 2 + k / 16)) + slot);
        } else {
            quant_mxfp8_row(x, k, base + slot * k, base + static_cast<uint64_t>(capacity) * k + slot * (k / 32));
        }
    }
}

// Count the arrival of an item of a merge group, and tell the whole block if it is the last one. The caller has run a
// barrier of the consumers after its last write.
__device__ __forceinline__ bool expert_arrive(uint32_t* counter, uint32_t group_items) {
    uint32_t* flag = reinterpret_cast<uint32_t*>(mk_smem + MK_EXPERT_SMEM_BYTES);
    if (worker_id() == 0) {
        *flag = merge_arrive(counter, group_items) ? 1u : 0u;
    }
    worker_sync();
    // No barrier after the read: the next write of the flag is in a later item, after more barriers.
    return *flag != 0;
}

// The rows of the chunk of the finisher of the down op: tokens at a time. A chunk holds 3 rows of the tokens before it,
// and the sums of its own tokens.
constexpr uint32_t EX_DOWN_CHUNK = 64;
constexpr uint32_t EX_DOWN_SMEM_BYTES = (EX_DOWN_CHUNK + 3) * MK_EXPERT_TILE_ROWS * 4;

// The sum of the 8 slots of a token, in the order of the slots, for the column `column` (`ops::experts` sums the
// experts in ascending order from 0).
__device__ __forceinline__ float down_slot_sum(const float* slots, uint32_t token, uint32_t n, uint32_t column) {
    float sum = 0.0f;
#pragma unroll
    for (uint32_t s = 0; s < 8; ++s) {
        sum += __ldcg(slots + (static_cast<uint64_t>(token) * 8 + s) * n + column);
    }
    return sum;
}

// The rows form of the down mode (FLAG_ROWS, the first cubins only): each of the 1 to 8 tokens of the task is one token of
// its own context. The slot EXPERT_TABLE_CONV_STATE holds the address of a table of rows (`RowTable`) instead of the conv
// ring, and token t reads and writes the conv ring 3 of its own entry at its own position, as a block of one token does. The block cubins trap
// on the flag, so there the form is a constant false and its code is gone.
#ifdef MK_BLOCK
__device__ __forceinline__ bool ex_rows_form(const MkTaskDescriptor&) { return false; }
__device__ __forceinline__ uint32_t ex_rows_flag() { return 0u; }
#else
__device__ __forceinline__ bool ex_rows_form(const MkTaskDescriptor& task) { return (task.flags & FLAG_ROWS) != 0; }
__device__ __forceinline__ uint32_t ex_rows_flag() { return FLAG_ROWS; }
#endif

// The conv ring 3 of token `t` in the rows form.
__device__ __forceinline__ float* ex_row_state(const MkTaskTable* table, uint32_t t) {
    const MkRowTable* rt = reinterpret_cast<const MkRowTable*>(table->ptr[EXPERT_TABLE_CONV_STATE]);
    return reinterpret_cast<float*>(rt->entries[t].conv + MK_ROW_CONV_OFFSET_MLP);
}

// The position of token `t` in the rows form: the word `t` of the positions of the table of rows.
__device__ __forceinline__ uint32_t ex_row_position(const MkTaskTable* table, uint32_t t) {
    const MkRowTable* rt = reinterpret_cast<const MkRowTable*>(table->ptr[EXPERT_TABLE_CONV_STATE]);
    return __ldcg(reinterpret_cast<const uint32_t*>(rt->positions) + t);
}

// The rows form has at most 8 tokens, below EX_DOWN_CHUNK, so it takes the single-chunk path of `down_finish_tile` only.
// The checks of the table of rows: the live count equals the tokens of the task, the positions are a 4-byte aligned
// address, and each token has a conv buffer.
__device__ __forceinline__ void ex_check_rows(const MkTaskDescriptor& task, const MkTaskTable* table) {
    const MkRowTable* rt = reinterpret_cast<const MkRowTable*>(table->ptr[EXPERT_TABLE_CONV_STATE]);
    if (table->ptr[EXPERT_TABLE_CONV_STATE] == 0 || (table->ptr[EXPERT_TABLE_CONV_STATE] & 15) != 0 || task.kt > MK_ROW_TABLE_MAX_ROWS || rt->rows != task.kt) {
        __trap();
    }
    // Each token reads its position there, for the rows of the conv ring that it reads and writes.
    if (rt->positions == 0 || (rt->positions & 3) != 0) {
        __trap();
    }
#pragma unroll 1
    for (uint32_t r = 0; r < task.kt; ++r) {
        if (rt->entries[r].conv == 0 || (rt->entries[r].conv & 15) != 0) {
            __trap();
        }
        // Two tokens on one conv buffer would race on its state.
#pragma unroll 1
        for (uint32_t q = 0; q < r; ++q) {
            if (rt->entries[q].conv == rt->entries[r].conv) {
                __trap();
            }
        }
    }
}

// The finisher of the column tile `tile` of the down op, in the last of the live pairs that arrive at the tile. For the
// tokens of the task in order it sums the slots, runs the short convolution `(w0 f[t-3] + w1 f[t-2] + w2 f[t-1] +
// w3 f[t] + f[t]) / sqrt(5)` (`ops::short_conv`), and writes `x = r + conv`. Then it writes the sums of the last
// `min(tokens, MK_CONV_RING)` tokens into the conv ring: the sum of position `p` is the ring row `p % MK_CONV_RING`, and
// the position of the first token is the field `layer` of the task (the rows before it are those of `layer - 3 ..`). The output of a token does not need the output of the token before it, only the sums, so a chunk of tokens
// runs in parallel. A chunk reads the sums of the 3 tokens before it again, and the first chunk reads the state.
__device__ __forceinline__ void down_finish_tile(const MkTaskDescriptor& task, const MkTaskTable* table, uint32_t tile) {
    const uint32_t n = task.n;
    const uint32_t tokens = task.kt;
    const uint32_t tid = worker_id();
    const uint32_t column = tid % MK_EXPERT_TILE_ROWS;
    const uint32_t lane_row = tid / MK_EXPERT_TILE_ROWS;  // 0 to 3
    const uint32_t col = tile * MK_EXPERT_TILE_ROWS + column;
    const float* slots = reinterpret_cast<const float*>(task.c);
    const float* residual = reinterpret_cast<const float*>(table->ptr[EXPERT_TABLE_RESIDUAL]);
    const float* conv_weight = reinterpret_cast<const float*>(table->ptr[EXPERT_TABLE_CONV_WEIGHT]);
    float* state = reinterpret_cast<float*>(table->ptr[EXPERT_TABLE_CONV_STATE]);
    float* out = reinterpret_cast<float*>(table->ptr[EXPERT_TABLE_OUT]);
    const bool rows_form = ex_rows_form(task);
    float* sums = reinterpret_cast<float*>(mk_smem + EX_FINISH_OFFSET);  // (3 + chunk) rows of 64 columns
    const float w0 = conv_weight[static_cast<uint64_t>(col) * 4 + 0];
    const float w1 = conv_weight[static_cast<uint64_t>(col) * 4 + 1];
    const float w2 = conv_weight[static_cast<uint64_t>(col) * 4 + 2];
    const float w3 = conv_weight[static_cast<uint64_t>(col) * 4 + 3];
    const float divisor = 2.23606801f;  // (5 as f64).sqrt() as f32
    const float inverse = __uint_as_float(0x3ee4f92eu);  // 1 / divisor, rounded to f32
    for (uint32_t first = 0; first < tokens; first += EX_DOWN_CHUNK) {
        const uint32_t count = tokens - first < EX_DOWN_CHUNK ? tokens - first : EX_DOWN_CHUNK;
        // The row `j` of the buffer holds the token `first + j - 3`: a token before the first one is in the state.
        // The rows form has no buffer: each token takes the 3 sums before it from its own ring, and its own sum from the slots.
        for (uint32_t j = lane_row; !rows_form && j < count + 3; j += MK_CONSUMER_THREADS / MK_EXPERT_TILE_ROWS) {
            const int64_t token = static_cast<int64_t>(first) + j - 3;
            sums[j * MK_EXPERT_TILE_ROWS + column] =
                token < 0 ? __ldcg(state + ((task.layer + static_cast<uint32_t>(token)) & (MK_CONV_RING - 1)) * n + col)
                          : down_slot_sum(slots, static_cast<uint32_t>(token), n, col);
        }
        worker_sync();
        for (uint32_t j = lane_row; j < count; j += MK_CONSUMER_THREADS / MK_EXPERT_TILE_ROWS) {
            float sum;
            float last;  // f[t], the sum of the token
            if (rows_form) {
                // The 3 sums before the token: the ring rows of the positions `position - 3 .. position` of its own ring.
                const float* own = ex_row_state(table, first + j);
                const uint32_t position = ex_row_position(table, first + j);
                last = down_slot_sum(slots, first + j, n, col);
                sum = w0 * __ldcg(own + static_cast<uint64_t>((position - 3) & (MK_CONV_RING - 1)) * n + col) +
                      w1 * __ldcg(own + static_cast<uint64_t>((position - 2) & (MK_CONV_RING - 1)) * n + col) +
                      w2 * __ldcg(own + static_cast<uint64_t>((position - 1) & (MK_CONV_RING - 1)) * n + col) + w3 * last;
            } else {
                const float* f = sums + j * MK_EXPERT_TILE_ROWS + column;  // f[t-3] is f[0], and f[t] is f[3]
                last = f[3 * MK_EXPERT_TILE_ROWS];
                sum = w0 * f[0] + w1 * f[MK_EXPERT_TILE_ROWS] + w2 * f[2 * MK_EXPERT_TILE_ROWS] + w3 * last;
            }
            const float conv = ex_div_const(sum + last, divisor, inverse);
            const uint64_t at = static_cast<uint64_t>(first + j) * n + col;
            const float x = __ldcg(residual + at) + conv;
            out[at] = x;
            // The sum of the squares of the 32 columns of this warp. All the lanes of a warp have the same `j`.
            float square = x * x;
#pragma unroll
            for (uint32_t offset = 16; offset >= 1; offset >>= 1) {
                square += __shfl_xor_sync(0xFFFFFFFFu, square, offset);
            }
            if ((tid & 31) == 0) {
                __stcg(reinterpret_cast<float*>(task.f) + ex_down_partials_offset(n / MK_EXPERT_TILE_ROWS) +
                           (static_cast<uint64_t>(tile) * tokens + first + j) * 2 + ((tid >> 5) & 1),
                       square);
            }
        }
        worker_sync();
    }
    // The conv ring after the block: the sums of the last `min(tokens, MK_CONV_RING)` tokens, each in the ring row of
    // its position. The ring rows were read in the first chunk, before its barrier. The rows form writes the sum of each
    // token into the ring row of its own position in its own ring, which is none of the 3 rows it read
    // (MK_CONV_RING > 3); the barrier of the chunk ends those reads too.
    for (uint32_t j = (!rows_form && tokens > MK_CONV_RING ? tokens - MK_CONV_RING : 0) + lane_row; j < tokens;
         j += MK_CONSUMER_THREADS / MK_EXPERT_TILE_ROWS) {
        float* ring = rows_form ? ex_row_state(table, j) : state;
        const uint32_t position = rows_form ? ex_row_position(table, j) : task.layer + j;
        __stcg(ring + static_cast<uint64_t>(position & (MK_CONV_RING - 1)) * n + col, down_slot_sum(slots, j, n, col));
    }
    // The row finisher: the last tile to arrive adds the sums of squares of all the tiles. The sums of this tile are
    // written, so the barrier comes first and the release of the add publishes them.
    const uint32_t tiles = n / MK_EXPERT_TILE_ROWS;
    worker_sync();
    if (!expert_arrive(reinterpret_cast<uint32_t*>(task.f) + tiles, tiles)) {
        return;
    }
    const float* partials = reinterpret_cast<const float*>(task.f) + ex_down_partials_offset(tiles);
    float* factors = reinterpret_cast<float*>(table->ptr[EXPERT_TABLE_OUT_RF]);
    for (uint32_t token = tid; token < tokens; token += MK_CONSUMER_THREADS) {
        float total = 0.0f;
        for (uint32_t t = 0; t < tiles; ++t) {
            const float2 half = __ldcg(reinterpret_cast<const float2*>(partials) + static_cast<uint64_t>(t) * tokens + token);
            const float sum = half.x + half.y;
            total = t == 0 ? sum : total + sum;
        }
        __stcg(factors + token, 1.0f / sqrtf(total / static_cast<float>(n) + EX_RF_EPS));
    }
}

// One pass of an item: the 8 columns `token_base` to `token_base + 7` of the pair, which are one n8 tile of the MMA. A pair
// of 9 to 16 rows takes two passes that read the weights twice (the second time from L2). The two-tile form of wave A
// held 4 more registers for the second tile, and the kernel has no room for them (168 registers, and the build fails on a
// spill). A column of the MMA is independent of the others, so the bits do not change.
template <typename F, uint32_t MODE>
__device__ __forceinline__ void expert_pass(
    const MkTaskDescriptor& task, const MkTaskTable* table, uint32_t tile, const PairRef pair, uint32_t token_base) {
    constexpr uint32_t NB = 1;
    const uint32_t n = task.n;
    const uint32_t k = task.k;
    const uint32_t tiles = n / MK_EXPERT_TILE_ROWS;
    const uint32_t groups = k / MK_EXPERT_K_GROUP;
    const uint64_t item_bytes = static_cast<uint64_t>(4) * groups * F::RECORD_BYTES;
    const uint8_t* weights =
        reinterpret_cast<const uint8_t*>(task.b) + (static_cast<uint64_t>(pair.expert()) * tiles + tile) * item_bytes;

    const uint32_t warp = worker_id() >> 5;
    const uint32_t lane = worker_id() & 31;
    const uint32_t mt = warp & 3;  // the tile of 16 weight rows
    const uint32_t half = warp >> 2;
    const uint32_t split = (groups + 1) / 2;

    // The rows of x of the columns of B: the column of this lane is `g` of the n8 tile.
    const uint8_t* x_base = reinterpret_cast<const uint8_t*>(task.a);
    const uint8_t* x_scale_base = x_base + static_cast<uint64_t>(task.rows) * F::code_bytes(k);
    ExpertLane<F, NB> l;
    l.lane = lane;
#pragma unroll
    for (uint32_t nb = 0; nb < NB; ++nb) {
        const uint32_t token = token_base + nb * 8 + (lane >> 2);
        l.valid[nb] = token < pair.count();
        const uint32_t x_row = l.valid[nb] ? pair_x_row<MODE>(pair, token) : 0;
        if (x_row >= task.rows) {
            __trap();  // The pair names a row that the buffer of quantized rows does not hold.
        }
        l.x_codes[nb] = x_base + static_cast<uint64_t>(x_row) * F::code_bytes(k);
        l.x_scales[nb] = x_scale_base + static_cast<uint64_t>(x_row) * F::scale_bytes(k);
    }

    float acc[NB][4];
#pragma unroll
    for (uint32_t nb = 0; nb < NB; ++nb) {
        acc[nb][0] = acc[nb][1] = acc[nb][2] = acc[nb][3] = 0.0f;
    }
    const uint8_t* stream = weights + static_cast<uint64_t>(mt) * groups * F::RECORD_BYTES;
    if (half == 0) {
        sum_groups<F, NB>(acc, l, stream, 0, split);
    } else {
        sum_groups<F, NB>(acc, l, stream, split, groups);
    }

    // The second half goes to shared memory. The first half adds it to its own sum, and it writes the result.
    float* part = reinterpret_cast<float*>(mk_smem);
    if (half == 1) {
#pragma unroll
        for (uint32_t nb = 0; nb < NB; ++nb) {
            *reinterpret_cast<float4*>(part + ((mt * 2 + nb) * 32 + lane) * 4) =
                make_float4(acc[nb][0], acc[nb][1], acc[nb][2], acc[nb][3]);
        }
    }
    worker_sync();
    if (half == 0) {
        const uint32_t t = lane & 3;
        const uint32_t col = tile * MK_EXPERT_TILE_ROWS + mt * 16 + (lane >> 2);
        const float expert_scale = task.p0;
        float* y = reinterpret_cast<float*>(task.c);
        float w_amax = 0.0f;
        float inverse_row_scale = 0.0f;
        if constexpr (F::STEPS == 2) {
            w_amax = reinterpret_cast<const float*>(table->ptr[MK_EXPERT_TABLE_AMAX])[pair.expert()];
            inverse_row_scale = ex_reciprocal(1536.0f * task.p1);
        }
        // The value of a result for the column `token`: the total, the expert scale, and for NVFP4 the row scale.
        auto scaled = [&](float total, uint32_t token) {
            float value = total * expert_scale;
            if constexpr (F::STEPS == 2) {
                const float x_amax = __ldcg(
                    reinterpret_cast<const float*>(x_base + static_cast<uint64_t>(task.rows) * (F::code_bytes(k) + F::scale_bytes(k))) +
                    pair_x_row<MODE>(pair, token));
                value = value * ((x_amax * w_amax) * inverse_row_scale);
            }
            return value;
        };
#pragma unroll
        for (uint32_t nb = 0; nb < NB; ++nb) {
            const float4 second = *reinterpret_cast<const float4*>(part + ((mt * 2 + nb) * 32 + lane) * 4);
            const float total[4] = {acc[nb][0] + second.x, acc[nb][1] + second.y, acc[nb][2] + second.z, acc[nb][3] + second.w};
            if constexpr (MODE == EX_UP) {
                // The row g holds the gate `i` and the row g + 8 holds the up `i` of the activation column `i`. The
                // activation is the SwiGLU times the route weight (the weight comes before the quantizer, as the binding
                // says).
#pragma unroll
                for (uint32_t e = 0; e < 2; ++e) {
                    const uint32_t token = token_base + nb * 8 + 2 * t + e;
                    if (token < pair.count()) {
                        const uint32_t slot = pair.y_row(token);
                        if (slot >= 8 * task.kt) {
                            __trap();
                        }
                        const float gate = scaled(total[e], token);
                        const float up = scaled(total[2 + e], token);
                        __stcg(y + static_cast<uint64_t>(slot) * (n / 2) + tile * EXPERT_UP_TILE_COLUMNS + mt * 8 + (lane >> 2),
                               ex_swiglu(gate, up) * pair.weight(token));
                    }
                }
            } else {
#pragma unroll
                for (uint32_t i = 0; i < 4; ++i) {
                    // d0, d1: the row g, the columns 2t and 2t + 1. d2, d3: the row g + 8.
                    const uint32_t token = token_base + nb * 8 + 2 * t + (i & 1);
                    if (token < pair.count()) {
                        const uint32_t slot = pair.y_row(token);
                        if (MODE == EX_DOWN && slot >= 8 * task.kt) {
                            __trap();
                        }
                        y[static_cast<uint64_t>(slot) * n + col + (i >> 1) * 8] = scaled(total[i], token);
                    }
                }
            }
        }
    }
}

// The warps ask L2 for the bytes that they read in the next tile of this block, so the first loads of that tile do not
// wait for DRAM. The next tile is the tile after this one in the same item, or the first tile of the next item that this
// block has claimed (`mk_next_item`). One bulk prefetch for each stream of a warp. A bulk prefetch needs a multiple of 16
// bytes.
template <typename F>
__device__ __forceinline__ void experts_prefetch_next(
    const MkTaskDescriptor& task, uint32_t item, uint32_t item_tiles, uint32_t tpi, uint32_t in_item) {
    const uint32_t tiles = task.n / MK_EXPERT_TILE_ROWS;
    uint32_t next_pair = item / item_tiles;
    uint32_t next_tile = (item % item_tiles) * tpi + in_item + 1;
    if (in_item + 1 == tpi) {
        const uint32_t next = mk_next_item();
        if (next >= task.items) {
            return;
        }
        next_pair = next / item_tiles;
        next_tile = (next % item_tiles) * tpi;
    }
    if ((worker_id() & 31) != 0) {
        return;
    }
    // The next item may be past the live pairs, or it may hold an empty pair. Then there is nothing to prefetch.
    if (next_pair >= live_pairs(task)) {
        return;
    }
    const PairRef pair{pair_at(task, next_pair)};
    if (pair.count() == 0 || pair.count() > MK_EXPERT_MAX_ROWS) {
        return;
    }
    const uint32_t groups = task.k / MK_EXPERT_K_GROUP;
    const uint64_t item_bytes = static_cast<uint64_t>(4) * groups * F::RECORD_BYTES;
    const uint32_t warp = worker_id() >> 5;
    const uint32_t mt = warp & 3;
    const uint32_t half = warp >> 2;
    const uint32_t split = (groups + 1) / 2;
    const uint32_t first = half == 0 ? 0 : split;
    const uint32_t last = half == 0 ? split : groups;
    const uint8_t* at = reinterpret_cast<const uint8_t*>(task.b) +
                        (static_cast<uint64_t>(pair.expert()) * tiles + next_tile) * item_bytes +
                        (static_cast<uint64_t>(mt) * groups + first) * F::RECORD_BYTES;
    bulk_prefetch_l2(at, (last - first) * F::RECORD_BYTES);
}

#ifdef MK_BLOCK
// ---------------------------------------------------------------------------------------------------------------
// The block form: the expert ops of the block cubin (MK_BLOCK), which runs the passes of many rows. It gives each value
// with the operations and the order of the form above, so the bits are the same. It differs in what a block loads:
//
// - A run of pairs. The router writes the pairs by expert, so the pairs of one expert are next to each other. Up to
//   `PAIRS` such pairs make a run (`op_expert_block` has the rule). An item of the first pair of a run (the leader)
//   runs the tiles of all of them: up to `PAIRS * 16` columns in one pass, 8 columns for each n8 tile. Thus the weights
//   of a tile come from memory once for those pairs. The items of the other pairs of the run do nothing. The form
//   above reads the weights of a tile once for 8 columns.
// - The stage. The leader copies the rows of x of its pairs to shared memory once, and it writes their facts there:
//   the expert, the count of pairs, the amax of the weights, and for each column the row of x, the slot, the route
//   weight and the amax of the row. A pass loads only weights from L2. Each other load of a pass takes about a
//   microsecond, and the form above pays them for each tile.
// - The two halves share the epilogue: the first half finishes the n8 tiles 0, 2, 4, 6 and the second half the n8
//   tiles 1, 3, 5, 7, each with the sums of the other half from shared memory.
//
// The counters do not change. The leader arrives once for each of its pairs: at the counter of each pair in the up
// mode, and at the counter of each tile in the down mode. So a finisher runs when it ran before.
//
// The shared memory of a mode starts after what the finisher of the mode uses: after the flag of an arrival in the up
// mode and the plain mode, and after the sums of the down finisher in the down mode. In order: the sums that the
// halves give each other (4,096 bytes for each pair of a run), the facts (16 bytes, then 16 for each column), and the
// rows of x (the codes of each column, then the scales of each column).
template <typename F, uint32_t MODE>
struct ExbShape {
    // The pairs of a run. The up op takes the most that the shared memory of a block holds for its format: 3 pairs of
    // NVFP4 and 2 of MXFP8. The down op takes 1: its weights are half of those of the up op, and at 512 rows a run of 2
    // or of 4 pairs was slower than no run (81 and 84 ms of a block against 79).
    static constexpr uint32_t PAIRS = MODE == EX_DOWN ? 1 : (F::STEPS == 2 ? 3 : 2);
    static constexpr uint32_t NB = 2 * PAIRS;                        // n8 tiles of a pass
    static constexpr uint32_t TOKENS = MK_EXPERT_MAX_ROWS * PAIRS;   // columns of a pass
    static constexpr uint32_t PART_AT = MODE == EX_DOWN ? EX_FINISH_OFFSET + EX_DOWN_SMEM_BYTES : EX_FINISH_OFFSET;
    static constexpr uint32_t FACTS_AT = PART_AT + PAIRS * MK_EXPERT_SMEM_BYTES;
    static constexpr uint32_t ROWS_AT = FACTS_AT + 16 + TOKENS * 16;
    static __device__ __forceinline__ uint32_t smem_bytes(uint32_t k) {
        return ROWS_AT + TOKENS * static_cast<uint32_t>(F::code_bytes(k) + F::scale_bytes(k));
    }
};
// The largest need: the up op of MXFP8 (2,304 bytes of codes and 72 of scales for a column). The host checks this
// size before a launch (`EXPERT_BLOCK_SMEM_BYTES` of src/protocol.rs).
static_assert(MK_EXPERT_BLOCK_SMEM_BYTES == ExbShape<ExpertMxfp8, EX_UP>::ROWS_AT + ExbShape<ExpertMxfp8, EX_UP>::TOKENS * (2304 + 72) &&
                  MK_EXPERT_BLOCK_SMEM_BYTES >= ExbShape<ExpertMxfp8, EX_DOWN>::ROWS_AT + ExbShape<ExpertMxfp8, EX_DOWN>::TOKENS * (1152 + 36) &&
                  MK_EXPERT_BLOCK_SMEM_BYTES >= ExbShape<ExpertNvfp4, EX_UP>::ROWS_AT + ExbShape<ExpertNvfp4, EX_UP>::TOKENS * (1152 + 144) &&
                  MK_EXPERT_BLOCK_SMEM_BYTES >= ExbShape<ExpertNvfp4, EX_DOWN>::ROWS_AT + ExbShape<ExpertNvfp4, EX_DOWN>::TOKENS * (576 + 72),
              "EXPERT_BLOCK_SMEM_BYTES of src/protocol.rs differs from the layout of the block form");

// A word of shared memory, at an address of the shared window.
__device__ __forceinline__ uint32_t exb_ld(uint32_t addr) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
    return v;
}

__device__ __forceinline__ void exb_st(uint32_t addr, uint32_t v) {
    asm volatile("st.shared.u32 [%0], %1;" ::"r"(addr), "r"(v) : "memory");
}

// Write the facts of the run of `run` pairs from the pair `first_pair`, and copy their rows of x to the stage. Every
// consumer calls this function before the first pass of an item, and it ends with a barrier of the consumers. The column
// `16 q + i` of the pass is the column `i` of the pair `q` of the run. A column that the run does not have is not
// copied, and no pass reads it: its first word of facts is 0. For a column that the run has, that word is the number of
// its row of x plus 1.
template <typename F, uint32_t MODE>
__device__ __forceinline__ void exb_stage(const MkTaskDescriptor& task, const MkTaskTable* table, uint32_t first_pair, uint32_t run) {
    using Shape = ExbShape<F, MODE>;
    const uint32_t k = task.k;
    const uint32_t code_bytes = static_cast<uint32_t>(F::code_bytes(k));
    const uint32_t scale_bytes = static_cast<uint32_t>(F::scale_bytes(k));
    if (dynamic_smem_bytes() < Shape::smem_bytes(k) || (task.a & 15) != 0 || (code_bytes & 15) != 0 || (scale_bytes & 3) != 0 ||
        run == 0 || run > Shape::PAIRS) {
        __trap();  // The stage needs its shared memory, and rows of x of whole 16-byte pieces at 16-byte addresses.
    }
    const uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(mk_smem));
    const uint32_t facts = smem + Shape::FACTS_AT;
    const uint32_t stage = smem + Shape::ROWS_AT;
    const uint8_t* x_base = reinterpret_cast<const uint8_t*>(task.a);
    const uint8_t* x_scale_base = x_base + static_cast<uint64_t>(task.rows) * code_bytes;
    if (worker_id() == 0) {
        const uint32_t expert = PairRef{pair_at(task, first_pair)}.expert();
        exb_st(facts, expert);
        exb_st(facts + 4, run);
        float w_amax = 0.0f;
        if constexpr (F::STEPS == 2) {
            w_amax = reinterpret_cast<const float*>(table->ptr[MK_EXPERT_TABLE_AMAX])[expert];
        }
        exb_st(facts + 8, __float_as_uint(w_amax));
    }
    if (worker_id() < Shape::TOKENS) {
        const uint32_t q = worker_id() / MK_EXPERT_MAX_ROWS;
        const uint32_t i = worker_id() % MK_EXPERT_MAX_ROWS;
        const uint32_t at = facts + 16 + worker_id() * 16;
        uint32_t row_word = 0;
        uint32_t slot = 0;
        float weight = 0.0f;
        float x_amax = 0.0f;
        // A pair past the run is not read: the list may end before it.
        if (q < run) {
            const PairRef pair{pair_at(task, first_pair + q)};
            // A column that the pair does not have names no row: its place in the pair holds what an earlier layer left.
            if (i < pair.count()) {
                const uint32_t x_row = pair_x_row<MODE>(pair, i);
                if (x_row >= task.rows) {
                    __trap();  // The pair names a row that the buffer of quantized rows does not hold.
                }
                row_word = x_row + 1;
                slot = pair.y_row(i);
                if constexpr (MODE == EX_UP) {
                    weight = pair.weight(i);
                }
                if constexpr (F::STEPS == 2) {
                    x_amax = __ldcg(reinterpret_cast<const float*>(x_scale_base + static_cast<uint64_t>(task.rows) * scale_bytes) + x_row);
                }
            }
        }
        exb_st(at, row_word);
        exb_st(at + 4, slot);
        exb_st(at + 8, __float_as_uint(weight));
        exb_st(at + 12, __float_as_uint(x_amax));
    }
    // The copies read the rows of the columns from the facts.
    worker_sync();
    const uint32_t pieces = code_bytes / 16;
#pragma unroll 1
    for (uint32_t p = worker_id(); p < Shape::TOKENS * pieces; p += MK_CONSUMER_THREADS) {
        const uint32_t token = p / pieces;
        const uint32_t row_word = exb_ld(facts + 16 + token * 16);
        if (row_word != 0) {
            mb_copy16(stage + p * 16, x_base + static_cast<uint64_t>(row_word - 1) * code_bytes + (p % pieces) * 16);
        }
    }
    // The scales of a row are not whole 16-byte pieces at 16-byte addresses, so they go word by word.
    const uint32_t words = scale_bytes / 4;
    const uint32_t scales = stage + Shape::TOKENS * code_bytes;
#pragma unroll 1
    for (uint32_t w = worker_id(); w < Shape::TOKENS * words; w += MK_CONSUMER_THREADS) {
        const uint32_t token = w / words;
        const uint32_t row_word = exb_ld(facts + 16 + token * 16);
        if (row_word != 0) {
            exb_st(scales + w * 4, ld_cg_u32(x_scale_base + static_cast<uint64_t>(row_word - 1) * scale_bytes + (w % words) * 4));
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    worker_sync();
}

// One pass of an item of the block form: the tile `tile` of the weights of the expert of the run, against each column of
// the run. The MMAs of a column and their order are those of `sum_groups` and `mma_group`: for each group in order, and
// for each step of the group in order, one MMA into the sums of the n8 tile of the column. The epilogue of a column is
// that of `expert_pass`.
template <typename F, uint32_t MODE>
__device__ __forceinline__ void exb_pass(const MkTaskDescriptor& task, uint32_t tile) {
    using Shape = ExbShape<F, MODE>;
    constexpr uint32_t NB = Shape::NB;
    const uint32_t n = task.n;
    const uint32_t k = task.k;
    const uint32_t tiles = n / MK_EXPERT_TILE_ROWS;
    const uint32_t groups = k / MK_EXPERT_K_GROUP;
    const uint64_t item_bytes = static_cast<uint64_t>(4) * groups * F::RECORD_BYTES;
    const uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(mk_smem));
    const uint32_t facts = smem + Shape::FACTS_AT;
    const uint8_t* weights =
        reinterpret_cast<const uint8_t*>(task.b) + (static_cast<uint64_t>(exb_ld(facts)) * tiles + tile) * item_bytes;

    const uint32_t warp = worker_id() >> 5;
    const uint32_t lane = worker_id() & 31;
    const uint32_t mt = warp & 3;  // the tile of 16 weight rows
    const uint32_t half = warp >> 2;
    const uint32_t split = (groups + 1) / 2;
    const uint32_t r = lane >> 2;
    const uint32_t t = lane & 3;

    // The column of this lane in the n8 tile `nb` is the column `8 nb + r` of the pass. Its codes and its scales are in
    // the stage, a fixed step apart from one n8 tile to the next. `valid` has the bit `nb` for a column that the run has.
    const uint32_t code_bytes = static_cast<uint32_t>(F::code_bytes(k));
    const uint32_t scale_bytes = static_cast<uint32_t>(F::scale_bytes(k));
    const uint32_t codes = smem + Shape::ROWS_AT + r * code_bytes;
    const uint32_t scales = smem + Shape::ROWS_AT + Shape::TOKENS * code_bytes + r * scale_bytes;
    uint32_t valid = 0;
#pragma unroll
    for (uint32_t nb = 0; nb < NB; ++nb) {
        valid |= (exb_ld(facts + 16 + (nb * 8 + r) * 16) != 0 ? 1u : 0u) << nb;
    }

    float acc[NB][4];
#pragma unroll
    for (uint32_t nb = 0; nb < NB; ++nb) {
        acc[nb][0] = acc[nb][1] = acc[nb][2] = acc[nb][3] = 0.0f;
    }
    const uint8_t* stream = weights + static_cast<uint64_t>(mt) * groups * F::RECORD_BYTES;
    const uint32_t first = half == 0 ? 0 : split;
    const uint32_t last = half == 0 ? split : groups;
#pragma unroll 1
    for (uint32_t g = first; g < last; ++g) {
        WeightRegs<F> w;
        load_weights<F>(w, lane, stream + static_cast<uint64_t>(g) * F::RECORD_BYTES);
#pragma unroll
        for (uint32_t j = 0; j < F::STEPS; ++j) {
#pragma unroll
            for (uint32_t nb = 0; nb < NB; ++nb) {
                uint32_t b0 = 0, b1 = 0, scale_b = 0;
                if ((valid >> nb) & 1u) {
                    // The step of K of this MMA. A step has 32 bytes of codes for each row of x, in both formats.
                    const uint32_t p = codes + nb * 8 * code_bytes + (g * F::STEPS + j) * 32 + 4 * t;
                    b0 = exb_ld(p);
                    b1 = exb_ld(p + 16);
                    if (t == 0) {
                        if constexpr (F::STEPS == 2) {
                            // 2 steps of 4 scale bytes each.
                            scale_b = exb_ld(scales + nb * 8 * scale_bytes + g * 8 + j * 4);
                        } else {
                            // The byte j of the word that holds the scales of the 4 steps.
                            scale_b = (exb_ld(scales + nb * 8 * scale_bytes + g * 4) >> (8 * j)) & 0xFFu;
                        }
                    }
                }
                if constexpr (F::STEPS == 2) {
                    mma_nvfp4(acc[nb], w.a[j], b0, b1, w.scale_a[j], scale_b);
                } else {
                    mma_mxfp8(acc[nb], w.a[j], b0, b1, (w.scale_a[0] >> (8 * j)) & 0xFFu, scale_b);
                }
            }
        }
    }

    // The halves give each other the sums of the n8 tiles that the other finishes: the first half finishes the even
    // tiles, and the second half the odd ones. The total of a tile is the sum of the first half plus the sum of the
    // second half, and an IEEE sum does not depend on the order of its two terms. The sums go by a select, and not by an
    // index that the lane computes: an indexed array would live on the stack.
    float* part = reinterpret_cast<float*>(mk_smem + Shape::PART_AT);
#pragma unroll
    for (uint32_t jt = 0; jt < Shape::PAIRS; ++jt) {
        const uint32_t other = 2 * jt + (1 - half);
        *reinterpret_cast<float4*>(part + ((mt * NB + other) * 32 + lane) * 4) =
            half == 0 ? make_float4(acc[2 * jt + 1][0], acc[2 * jt + 1][1], acc[2 * jt + 1][2], acc[2 * jt + 1][3])
                      : make_float4(acc[2 * jt][0], acc[2 * jt][1], acc[2 * jt][2], acc[2 * jt][3]);
    }
    worker_sync();
    const uint32_t col = tile * MK_EXPERT_TILE_ROWS + mt * 16 + r;
    const float expert_scale = task.p0;
    float* y = reinterpret_cast<float*>(task.c);
    float w_amax = 0.0f;
    float inverse_row_scale = 0.0f;
    if constexpr (F::STEPS == 2) {
        w_amax = __uint_as_float(exb_ld(facts + 8));
        inverse_row_scale = ex_reciprocal(1536.0f * task.p1);
    }
#pragma unroll
    for (uint32_t jt = 0; jt < Shape::PAIRS; ++jt) {
        const uint32_t nb = 2 * jt + half;
        const float4 theirs = *reinterpret_cast<const float4*>(part + ((mt * NB + nb) * 32 + lane) * 4);
        float total[4];
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            total[i] = half == 0 ? acc[2 * jt][i] : acc[2 * jt + 1][i];
        }
        total[0] += theirs.x;
        total[1] += theirs.y;
        total[2] += theirs.z;
        total[3] += theirs.w;
        // The facts of the two columns `2t` and `2t + 1` of the n8 tile.
        const uint32_t mine = facts + 16 + (nb * 8 + 2 * t) * 16;
        // The value of a result of the column `2t + e`: the total, the expert scale, and for NVFP4 the row scale.
        auto scaled = [&](float sum, uint32_t e) {
            float value = sum * expert_scale;
            if constexpr (F::STEPS == 2) {
                value = value * ((__uint_as_float(exb_ld(mine + e * 16 + 12)) * w_amax) * inverse_row_scale);
            }
            return value;
        };
        if constexpr (MODE == EX_UP) {
            // The row g holds the gate `i` and the row g + 8 holds the up `i` of the activation column `i`. The
            // activation is the SwiGLU times the route weight (the weight comes before the quantizer, as the binding
            // says).
#pragma unroll
            for (uint32_t e = 0; e < 2; ++e) {
                if (exb_ld(mine + e * 16) != 0) {
                    const uint32_t slot = exb_ld(mine + e * 16 + 4);
                    if (slot >= 8 * task.kt) {
                        __trap();
                    }
                    const float gate = scaled(total[e], e);
                    const float up = scaled(total[2 + e], e);
                    __stcg(y + static_cast<uint64_t>(slot) * (n / 2) + tile * EXPERT_UP_TILE_COLUMNS + mt * 8 + r,
                           ex_swiglu(gate, up) * __uint_as_float(exb_ld(mine + e * 16 + 8)));
                }
            }
        } else {
#pragma unroll
            for (uint32_t i = 0; i < 4; ++i) {
                // d0, d1: the row g, the columns 2t and 2t + 1. d2, d3: the row g + 8.
                if (exb_ld(mine + (i & 1) * 16) != 0) {
                    const uint32_t slot = exb_ld(mine + (i & 1) * 16 + 4);
                    if (MODE == EX_DOWN && slot >= 8 * task.kt) {
                        __trap();
                    }
                    y[static_cast<uint64_t>(slot) * n + col + (i >> 1) * 8] = scaled(total[i], i & 1);
                }
            }
        }
    }
}

// The warps ask L2 for the bytes that they read in the next tile of this block, as `experts_prefetch_next` does. The
// next tile of the same item is of the expert of the run, which the facts hold: no load. A load here holds its whole
// warp for about a microsecond. Only the last tile of an item loads the pair of the next item.
template <typename F, uint32_t MODE>
__device__ __forceinline__ void exb_prefetch_next(
    const MkTaskDescriptor& task, uint32_t item, uint32_t item_tiles, uint32_t tpi, uint32_t in_item, uint32_t pair_items) {
    const uint32_t tiles = task.n / MK_EXPERT_TILE_ROWS;
    if ((worker_id() & 31) != 0) {
        return;
    }
    uint32_t next_tile = (item % item_tiles) * tpi + in_item + 1;
    uint32_t next_expert = exb_ld(static_cast<uint32_t>(__cvta_generic_to_shared(mk_smem)) + ExbShape<F, MODE>::FACTS_AT);
    if (in_item + 1 == tpi) {
        const uint32_t next = mk_next_item();
        // An item after the items of the pairs is a finisher item: it reads no weights.
        if (next >= pair_items || next / item_tiles >= live_pairs(task)) {
            return;
        }
        const PairRef pair{pair_at(task, next / item_tiles)};
        if (pair.count() == 0 || pair.count() > MK_EXPERT_MAX_ROWS) {
            return;
        }
        next_tile = (next % item_tiles) * tpi;
        next_expert = pair.expert();
    }
    const uint32_t groups = task.k / MK_EXPERT_K_GROUP;
    const uint64_t item_bytes = static_cast<uint64_t>(4) * groups * F::RECORD_BYTES;
    const uint32_t warp = worker_id() >> 5;
    const uint32_t mt = warp & 3;
    const uint32_t half = warp >> 2;
    const uint32_t split = (groups + 1) / 2;
    const uint32_t first = half == 0 ? 0 : split;
    const uint32_t last = half == 0 ? split : groups;
    const uint8_t* at = reinterpret_cast<const uint8_t*>(task.b) +
                        (static_cast<uint64_t>(next_expert) * tiles + next_tile) * item_bytes +
                        (static_cast<uint64_t>(mt) * groups + first) * F::RECORD_BYTES;
    bulk_prefetch_l2(at, (last - first) * F::RECORD_BYTES);
}

// The finisher items of the down op. In the first form, the item that arrives last at a tile runs the finisher of the
// tile in its block: at 512 rows the blocks that hold the last items of a task each run the finishers of their 3 tiles,
// one after the other, while the other blocks wait (about 0.4 ms of a run). With finisher items, a task has one item
// for each tile after the items of the pairs. An item of a pair only counts its pairs at the counter of its tiles. The
// finisher item of a tile waits until the counter holds each live pair, sets it back to 0, and runs the finisher, so
// the blocks share the 36 finishers. It cannot deadlock: the interpreter gives out the items in order, so a block
// holds each item of a pair, which never waits, before any block holds a finisher item (the rule of the finisher items
// of OP_OUT_MIX). The finisher of a tile and the row finisher after it are those of the first form.

// Count `pairs` pairs at the counter of a tile. The caller has run a barrier of the consumers after its last store, so
// the release of the add publishes the stores of the block.
__device__ __forceinline__ void exb_down_arrive(uint32_t* counter, uint32_t pairs) {
    if (worker_id() == 0) {
        atom_acq_rel_gpu_add_u32(counter, pairs);
    }
}

__device__ __forceinline__ void exb_down_finisher_item(const MkTaskDescriptor& task, const MkTaskTable* table, uint32_t tile, uint32_t live) {
    if (live == 0) {
        __trap();  // A task with finisher items has a pair: with none, no finisher runs, and the item would not know it.
    }
    uint32_t* counter = reinterpret_cast<uint32_t*>(task.f) + tile;
    if (worker_id() == 0) {
        // The wait may depend only on items that never wait: the items of the pairs.
        uint64_t polls = 0;
        while (ld_acquire_gpu_u32(counter) < live) {
            if (++polls >= MK_SPIN_LIMIT) {
                __trap();
            }
        }
        // Each pair has arrived, and only this item reads the counter: it leaves the counter at 0 for the next task.
        // The store is a plain relaxed store, and not a `merge_arrive`: one item reads each counter, so no second
        // counter is needed (OP_OUT_MIX has one, because all its finisher items read one word). This thread signals
        // the task after the store (`run_items`), and the next task that uses these words waits for that signal: each
        // down task declares the scratch of the down op as written.
        asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(counter), "r"(0u) : "memory");
    }
    worker_sync();
    down_finish_tile(task, table, tile);
}

// An item of the block form. The checks and the cut of the items are those of `op_expert_mode`.
template <typename F, uint32_t MODE>
__device__ __forceinline__ void op_expert_block(const MkTaskDescriptor& task, const MkTaskTable* table, uint32_t item) {
    using Shape = ExbShape<F, MODE>;
    const uint32_t tiles = task.n / MK_EXPERT_TILE_ROWS;
    const uint32_t tpi = task.pos0 == 0 ? 1 : task.pos0;
    const uint32_t item_tiles = tiles / tpi;
    const uint32_t live = live_pairs(task);
    // The finisher items of the down op: `group_items` is their count, 0 or one for each tile. They come after the items
    // of the pairs (`exb_down_finisher_item`).
    const uint32_t finisher_items = MODE == EX_DOWN ? task.group_items : 0;
    if ((finisher_items != 0 && finisher_items != tiles) || task.items < finisher_items) {
        __trap();
    }
    const uint32_t pair_items = task.items - finisher_items;
    if ((task.e & 15) != 0 || tiles % tpi != 0 || pair_items % item_tiles != 0 || live > pair_items / item_tiles) {
        __trap();
    }
    if constexpr (MODE == EX_DOWN) {
        if (item >= pair_items) {
            exb_down_finisher_item(task, table, item - pair_items, live);
            return;
        }
    }
    const uint32_t pair_index = item / item_tiles;
    const uint32_t first_tile = (item % item_tiles) * tpi;
    // The runs. The pairs go by expert, so the pairs of one expert are next to each other, and an expert has at most 32
    // pairs (512 rows). The place of a pair among the pairs of its expert is the count of the pairs just before it with
    // its expert. A pair at a place that is a multiple of `PAIRS` leads a run: itself and the pairs of its expert after
    // it, up to `PAIRS` in all.
    //
    // Each warp finds the place and the run by itself: the lane `i` looks at the pair `i + 1` places before this one,
    // and the lanes 1 to `PAIRS - 1` at the pair `i` places after it. Each load is issued before any is used, so they
    // are in flight together: an item of a pair that does not lead costs one wait for L2, and no barrier. A pair of the
    // list is in the room of the list also when it is not live, so a load of it reads memory of the list.
    // A mode with runs of one pair looks at no other pair.
    const PairRef pair{pair_at(task, pair_index)};
    const uint32_t count = pair.count();
    const uint32_t expert = pair.expert();
    const uint32_t lane_i = worker_id() & 31;
    bool before = false;
    if (Shape::PAIRS > 1 && pair_index > lane_i) {
        const PairRef other{pair_at(task, pair_index - 1 - lane_i)};
        const uint32_t other_expert = other.expert();
        const uint32_t other_count = other.count();
        before = other_expert == expert && other_count != 0;
    }
    bool after = lane_i == 0;
    if (lane_i >= 1 && lane_i < Shape::PAIRS && pair_index + lane_i < pair_items / item_tiles) {
        const PairRef other{pair_at(task, pair_index + lane_i)};
        const uint32_t other_expert = other.expert();
        const uint32_t other_count = other.count();
        after = pair_index + lane_i < live && other_expert == expert && other_count != 0;
    }
    const uint32_t before_mask = __ballot_sync(0xFFFFFFFFu, before);
    const uint32_t after_mask = __ballot_sync(0xFFFFFFFFu, after);
    if (pair_index >= live) {
        return;
    }
    if (~before_mask == 0) {
        // 32 pairs before this one have its expert, so the expert has more than 32 pairs: more than 512 rows. The host
        // gives an expert op at most 512 rows. With more, a warp cannot see the place of a pair, and a pair would run
        // twice or not at all.
        __trap();
    }
    // The count of the low bits that are 1 with no 0 between them.
    const uint32_t place = static_cast<uint32_t>(__ffs(~before_mask)) - 1;
    const uint32_t run = static_cast<uint32_t>(__ffs(~after_mask)) - 1;
    if (count > MK_EXPERT_MAX_ROWS) {
        __trap();
    }
    if (count == 0) {
        // An empty pair does nothing, and it is in no run. In the down op it still counts at each of its tiles.
        if constexpr (MODE == EX_DOWN) {
            for (uint32_t j = 0; j < tpi; ++j) {
                worker_sync();  // Every consumer has read the flag of the arrival before: the next one writes it.
                if (finisher_items != 0) {
                    exb_down_arrive(reinterpret_cast<uint32_t*>(task.f) + first_tile + j, 1);
                } else if (expert_arrive(reinterpret_cast<uint32_t*>(task.f) + first_tile + j, live)) {
                    down_finish_tile(task, table, first_tile + j);
                }
            }
        }
        return;
    }
    if (place % Shape::PAIRS != 0) {
        return;  // The leader of the run runs the tiles of this pair, and it arrives for it.
    }
    exb_stage<F, MODE>(task, table, pair_index, run);
#pragma unroll 1
    for (uint32_t j = 0; j < tpi; ++j) {
        if (j > 0) {
            worker_sync();  // The tile before has read the sums of shared memory.
        }
        exb_prefetch_next<F, MODE>(task, item, item_tiles, tpi, j, pair_items);
        exb_pass<F, MODE>(task, first_tile + j);
        if constexpr (MODE == EX_DOWN) {
            // One arrival at the tile for each pair of the run: the finisher of a tile waits for each live pair.
            if (finisher_items != 0) {
                worker_sync();  // The stores of the pass come before the release of the arrival.
                exb_down_arrive(reinterpret_cast<uint32_t*>(task.f) + first_tile + j, run);
            } else {
#pragma unroll 1
                for (uint32_t q = 0; q < run; ++q) {
                    worker_sync();
                    if (expert_arrive(reinterpret_cast<uint32_t*>(task.f) + first_tile + j, live_pairs(task))) {
                        down_finish_tile(task, table, first_tile + j);
                    }
                }
            }
        }
    }
    if constexpr (MODE == EX_UP) {
        // One arrival for each pair of the run, at the counter of the pair: the last item of a pair quantizes its rows.
#pragma unroll 1
        for (uint32_t q = 0; q < run; ++q) {
            worker_sync();
            const uint32_t index = item / item_tiles + q;
            if (expert_arrive(reinterpret_cast<uint32_t*>(task.f) + index, item_tiles)) {
                up_finish_rows<F>(task, table, PairRef{pair_at(task, index)});
            }
        }
    }
}
#endif

template <typename F, uint32_t MODE>
__device__ __forceinline__ void op_expert_mode(const MkTaskDescriptor& task, const MkTaskTable* table, uint32_t item) {
#ifdef MK_BLOCK
    op_expert_block<F, MODE>(task, table, item);
#else
    const uint32_t tiles = task.n / MK_EXPERT_TILE_ROWS;
    // An item covers `tpi` tiles of a pair, one after the other (`pos0`, 0 means 1). Fewer items mean fewer arrivals at a
    // merge counter, and each arrival costs about a microsecond. A tile has the same sums in any item.
    const uint32_t tpi = task.pos0 == 0 ? 1 : task.pos0;
    const uint32_t item_tiles = tiles / tpi;
    const uint32_t live = live_pairs(task);
    // The count of items is the static bound of pairs times the items of a pair. The list has room for the bound.
    if ((task.e & 15) != 0 || tiles % tpi != 0 || task.items % item_tiles != 0 || live > task.items / item_tiles) {
        __trap();
    }
    // An item of a pair that is not live does nothing, and the item counts as done. All the consumers take the same way.
    if (item / item_tiles >= live) {
        return;
    }
    const PairRef pair{pair_at(task, item / item_tiles)};
    if (pair.count() > MK_EXPERT_MAX_ROWS) {
        __trap();
    }
    const uint32_t first_tile = (item % item_tiles) * tpi;
    if (pair.count() == 0) {
        // An empty pair does nothing. In the down op it still counts at each of its tiles, because the finisher of a tile
        // waits for each live pair.
        if constexpr (MODE == EX_DOWN) {
            for (uint32_t j = 0; j < tpi; ++j) {
                if (expert_arrive(reinterpret_cast<uint32_t*>(task.f) + first_tile + j, live)) {
                    down_finish_tile(task, table, first_tile + j);
                }
            }
        }
        return;
    }
#pragma unroll 1
    for (uint32_t j = 0; j < tpi; ++j) {
        if (j > 0) {
            worker_sync();  // The tile before has read the partial sums of shared memory.
        }
        experts_prefetch_next<F>(task, item, item_tiles, tpi, j);
        expert_pass<F, MODE>(task, table, first_tile + j, pair, 0);
        if (pair.count() > 8) {
            worker_sync();  // The first pass has read the partial sums of shared memory.
            expert_pass<F, MODE>(task, table, first_tile + j, pair, 8);
        }
        if constexpr (MODE == EX_DOWN) {
            // The finisher reads the task again, and it does not keep `pair` or `live` across the MMAs: the registers of
            // the main loop are all in use (168), and a build with a spill fails.
            worker_sync();
            if (expert_arrive(reinterpret_cast<uint32_t*>(task.f) + first_tile + j, live_pairs(task))) {
                down_finish_tile(task, table, first_tile + j);
            }
        }
    }
    if constexpr (MODE == EX_UP) {
        worker_sync();
        const uint32_t pair_index = item / item_tiles;
        if (expert_arrive(reinterpret_cast<uint32_t*>(task.f) + pair_index, item_tiles)) {
            up_finish_rows<F>(task, table, PairRef{pair_at(task, pair_index)});
        }
    }
#endif
}

template <typename F>
__device__ __forceinline__ void op_expert(const MkTaskDescriptor& task, const MkTaskTable* table, uint32_t item) {
    const uint32_t mode_flags = task.flags & (FLAG_UP | FLAG_DOWN);
    if (worker_count() != MK_CONSUMER_THREADS || (task.n % MK_EXPERT_TILE_ROWS) != 0 || (task.k % MK_EXPERT_K_GROUP) != 0 ||
        dynamic_smem_bytes() < MK_EXPERT_SMEM_BYTES || task.item_bytes != 0 || (F::STEPS == 2 && table == nullptr) ||
        (task.flags & ~(FLAG_PAIRS | FLAG_UP | FLAG_DOWN | ex_rows_flag())) != 0 || mode_flags == (FLAG_UP | FLAG_DOWN) ||
        (ex_rows_form(task) && mode_flags != FLAG_DOWN)) {
        __trap();  // The cut needs 8 warps, whole tiles and groups, and the shared memory of the partial sums.
    }
    if (mode_flags == FLAG_UP) {
        // The up matmul: `n` rows are the gate and up of `n / 2` activation columns. The quantized rows have `k = n / 2`.
        if (table == nullptr || table->ptr[EXPERT_TABLE_QACT] == 0 || ((task.n / 2) % MK_EXPERT_K_GROUP) != 0 || task.kt == 0 ||
            task.group_items != (task.n / MK_EXPERT_TILE_ROWS) / (task.pos0 == 0 ? 1 : task.pos0) || (task.f & 3) != 0 || (table->ptr[EXPERT_TABLE_QACT] & 15) != 0 ||
            (task.c & 15) != 0 || dynamic_smem_bytes() < EX_FINISH_OFFSET) {
            __trap();
        }
        op_expert_mode<F, EX_UP>(task, table, item);
    } else if (mode_flags == FLAG_DOWN) {
        if (table == nullptr || table->ptr[EXPERT_TABLE_RESIDUAL] == 0 || table->ptr[EXPERT_TABLE_CONV_WEIGHT] == 0 ||
            table->ptr[EXPERT_TABLE_CONV_STATE] == 0 || table->ptr[EXPERT_TABLE_OUT] == 0 ||
            table->ptr[EXPERT_TABLE_OUT_RF] == 0 || (table->ptr[EXPERT_TABLE_OUT_RF] & 3) != 0 || task.kt == 0 ||
            task.rows != 8 * task.kt || (task.f & 7) != 0 ||
            dynamic_smem_bytes() < EX_FINISH_OFFSET + EX_DOWN_SMEM_BYTES) {
            __trap();
        }
        if (ex_rows_form(task)) {
            ex_check_rows(task, table);
        }
        op_expert_mode<F, EX_DOWN>(task, table, item);
    } else {
        op_expert_mode<F, EX_PLAIN>(task, table, item);
    }
}

__device__ __forceinline__ void op_expert_nvfp4(const MkTaskDescriptor& task, const MkTaskTable* table, uint32_t item) {
    op_expert<ExpertNvfp4>(task, table, item);
}

__device__ __forceinline__ void op_expert_mxfp8(const MkTaskDescriptor& task, const MkTaskTable* table, uint32_t item) {
    op_expert<ExpertMxfp8>(task, table, item);
}
