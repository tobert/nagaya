// The ops of the DFlash2 drafter, lane F (DFlash2 design 4.2): OP_DF_CTX and OP_DF_KV, the commit of context rows.
//
// Only the drafter cubin (`MK_DRAFTER`) includes this file, so no trunk cubin changes when it changes (the trunk cubins'
// hashes are in the identity). This header needs `megakernel.cu`, `matmul_bf16.cuh` (`mm_pack_bf16`) and
// `ops_rows.cuh` (`rw_block_sum`, `rw_factor`).
//
// The commit of `rows` rows of one trunk pass (positions `pos0 .. pos0 + rows`) runs, in one list of the drafter ring:
// 1. `fc` as 4 OP_MATMUL_BF16 of K 2304, one for each tap plane; the 4th with FLAG_NORM (the final norm of the trunk and
//    the tap's row factor), so the 4th feature is `w[k] * (F[k] * rf)`, as the trunk's head reads it.
// 2. OP_DF_CTX: `ctx = ((p0 + p1) + p2) + p3` and its row factor.
// 3. For each of the 5 layers, OP_MATMUL_BF16 with FLAG_NORM (`hidden_norm`) over the k and v rows of the layer's
//    joined `[q; k; v]` (N 2048).
// 4. OP_DF_KV: per layer and row, `k_norm`, RoPE at the position, and the `bf16` round of k and v into the ring.
//
// Every sum has a fixed order (the shape decides it, never the grid), and no op adds with an atomic, so a ring row is a
// function of its taps and its position only (DFlash2 design 4.4).

#pragma once

#ifndef MK_DRAFTER
#error "ops_drafter.cuh is the drafter cubin's only (MK_DRAFTER)"
#endif

struct alignas(64) MkDraftParams {
    uint32_t tokens[8];
    uint32_t draft_pos;
    uint32_t draft_lo;
    uint32_t commit_pos0;
    uint32_t commit_rows;
    uint64_t commit_ring;
    uint64_t draft_ring;
};

static_assert(sizeof(MkDraftParams) == MK_DRAFT_PARAMS_BYTES, "MkDraftParams differs in size from src/protocol.rs");
static_assert(alignof(MkDraftParams) == MK_DRAFT_PARAMS_ALIGN, "MkDraftParams differs in alignment from src/protocol.rs");
MK_CHECK_OFFSET(MkDraftParams, tokens, MK_DRAFT_PARAMS_OFF_tokens);
MK_CHECK_OFFSET(MkDraftParams, draft_pos, MK_DRAFT_PARAMS_OFF_draft_pos);
MK_CHECK_OFFSET(MkDraftParams, draft_lo, MK_DRAFT_PARAMS_OFF_draft_lo);
MK_CHECK_OFFSET(MkDraftParams, commit_pos0, MK_DRAFT_PARAMS_OFF_commit_pos0);
MK_CHECK_OFFSET(MkDraftParams, commit_rows, MK_DRAFT_PARAMS_OFF_commit_rows);
MK_CHECK_OFFSET(MkDraftParams, commit_ring, MK_DRAFT_PARAMS_OFF_commit_ring);
MK_CHECK_OFFSET(MkDraftParams, draft_ring, MK_DRAFT_PARAMS_OFF_draft_ring);

// The values of a key or value row of one layer: 8 heads of 128.
constexpr uint32_t DF_KV_WIDTH = MK_DRAFT_KV_HEADS * MK_DRAFT_HEAD_DIM;
static_assert(DF_KV_WIDTH == 4 * MK_WORKERS, "a worker takes 4 values of the keys and 4 of the values");
static_assert(MK_DRAFT_HEAD_DIM == 4 * 32, "a warp takes one head");
// 1 / pi in f64. The cosine and sine of an angle `a` are `cospi(a / pi)` and `sinpi(a / pi)` in f64: their reduction is
// exact at any size, so they need no local frame, where the slow path of `cosf`/`sinf` (for |a| above about 1e5) keeps
// a local array, which the interpreter must not have (`build.rs`, `ptxas::spill_problem`). Rounded to f32 they are
// within 1 ulp of the exact cosine and sine of the f32 angle (the error of `a / pi` is about 1e-16 relative).
constexpr double DF_INV_PI = 0.31830988618379067154;
// The epsilon of `k_norm` (`rms_norm_eps` of the drafter's config.json; the host refuses another).
constexpr float DF_EPS = 1e-6f;

// OP_DF_CTX: item `r` is the row `r`. a = the output of the first `fc` part (f32, `rows` rows of 2304), n = the floats
// from one part to the next (the 4 parts lie at a, a + n, a + 2n, a + 3n), c = ctx (f32, `rows` rows of 2304), e = the
// row factors of ctx (`rows` floats), k = 2304, items = rows.
//
// The order of the sums: each value is ((p0 + p1) + p2) + p3. A worker sums the squares of its 9 values in order, then
// `rw_block_sum` joins the workers in its fixed tree, and the factor is `1 / sqrt(sum / 2304 + 1e-6)` (`rw_factor`).
__device__ __forceinline__ void op_df_ctx(const MkTaskDescriptor& task, uint32_t item) {
    float* scratch = reinterpret_cast<float*>(mk_smem);
    if (worker_count() != MK_WORKERS || task.k != RW_HIDDEN || task.rows == 0 || task.items != task.rows ||
        item >= task.rows || static_cast<uint64_t>(task.n) < static_cast<uint64_t>(task.rows) * RW_HIDDEN ||
        dynamic_smem_bytes() < RW_SMEM_BYTES || task.a == 0 || task.c == 0 || task.e == 0 || (task.a & 3) != 0 ||
        (task.c & 3) != 0 || (task.e & 3) != 0) {
        __trap();
    }
    const uint64_t stride = task.n;
    const float* p = reinterpret_cast<const float*>(task.a) + static_cast<uint64_t>(item) * RW_HIDDEN;
    float* ctx = reinterpret_cast<float*>(task.c) + static_cast<uint64_t>(item) * RW_HIDDEN;
    float squares[1] = {0.0f};
#pragma unroll
    for (uint32_t j = 0; j < RW_PER_THREAD; ++j) {
        const uint32_t e = worker_id() + j * MK_WORKERS;
        const float v = ((__ldcg(p + e) + __ldcg(p + stride + e)) + __ldcg(p + 2 * stride + e)) + __ldcg(p + 3 * stride + e);
        ctx[e] = v;
        squares[0] += v * v;
    }
    rw_block_sum(squares, scratch);
    if (worker_id() == 0) {
        reinterpret_cast<float*>(task.e)[item] = rw_factor(squares[0], RW_HIDDEN);
    }
}

// OP_DF_KV: item `i` is the layer `i / rows` and the row `i % rows`. a = the outputs of the 5 K/V matmuls (f32: layer `l`,
// row `r` at `a + l * n + r * 2048` floats; the 1024 keys, then the 1024 values), n = the floats from one layer to the
// next, d = the table (DF_KV_TABLE_*), e = the params block (`commit_pos0`, `commit_rows`, `commit_ring`), k = 2048,
// rows, items = 5 * rows.
//
// Warp `h` takes the kv head `h`, and lane `t` its values `4t .. 4t + 3`. The key: the sum of the squares of the 4
// values in order, a butterfly of shuffles over the warp, `rf = 1 / sqrt(sum / 128 + 1e-6)`, the norm `w * (k * rf)`,
// then RoPE in neox halves at the position, with the angle `f32(f64(p) * inv_freq[i])` and its f64 cosine and sine
// (the oracle's order, `tools/inkling2_dflash2.py`: the norm before the rotation). The value is stored as it is. Both
// round to `bf16` (nearest even) at the ring row `p % DRAFT_RING_ROWS` of `commit_ring`.
__device__ __forceinline__ void op_df_kv(const MkTaskDescriptor& task, const MkTaskTable* table, uint32_t item) {
    // `n` is a multiple of 4 floats, so the `float4` loads of every layer stay aligned, and the rows of one commit
    // are at most a ring of rows, so no two items store the same ring row.
    if (worker_count() != MK_WORKERS || task.k != 2 * DF_KV_WIDTH || task.rows == 0 ||
        task.rows > MK_DRAFT_RING_ROWS || (task.n & 3) != 0 ||
        task.items != MK_DRAFT_LAYERS * task.rows || item >= task.items || table == nullptr || task.a == 0 ||
        (task.a & 15) != 0 || task.e == 0 || (task.e & (MK_DRAFT_PARAMS_ALIGN - 1)) != 0 ||
        static_cast<uint64_t>(task.n) < static_cast<uint64_t>(task.rows) * 2 * DF_KV_WIDTH ||
        table->ptr[MK_DF_KV_TABLE_INV_FREQ] == 0 || (table->ptr[MK_DF_KV_TABLE_INV_FREQ] & 7) != 0) {
        __trap();
    }
    const MkDraftParams* params = reinterpret_cast<const MkDraftParams*>(task.e);
    const uint32_t rows = __ldcg(&params->commit_rows);
    const uint64_t ring = __ldcg(reinterpret_cast<const unsigned long long*>(&params->commit_ring));
    if (rows != task.rows || ring == 0 || (ring & 15) != 0) {
        __trap();  // The host writes the params of the list it launches; a mismatch is a defect of the host.
    }
    const uint32_t layer = item / task.rows;
    const uint32_t r = item % task.rows;
    const uint64_t k_norm = table->ptr[MK_DF_KV_TABLE_K_NORM + layer];
    if (k_norm == 0 || (k_norm & 1) != 0) {
        __trap();
    }
    const uint32_t pos = __ldcg(&params->commit_pos0) + r;
    const uint32_t head = worker_id() >> 5;
    const uint32_t lane = worker_id() & 31;
    const uint32_t d0 = lane * 4;
    const float* src = reinterpret_cast<const float*>(task.a) + static_cast<uint64_t>(layer) * task.n +
                       static_cast<uint64_t>(r) * (2 * DF_KV_WIDTH) + head * MK_DRAFT_HEAD_DIM + d0;
    const float4 k = __ldcg(reinterpret_cast<const float4*>(src));
    const float4 v = __ldcg(reinterpret_cast<const float4*>(src + DF_KV_WIDTH));

    float sum = ((k.x * k.x + k.y * k.y) + k.z * k.z) + k.w * k.w;
#pragma unroll
    for (uint32_t offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, offset);
    }
    const float rf = 1.0f / sqrtf(sum / static_cast<float>(MK_DRAFT_HEAD_DIM) + DF_EPS);
    const uint16_t* w = reinterpret_cast<const uint16_t*>(k_norm) + d0;
    float x[4] = {mm_bf16_at(w, 0) * (k.x * rf), mm_bf16_at(w, 1) * (k.y * rf), mm_bf16_at(w, 2) * (k.z * rf),
                  mm_bf16_at(w, 3) * (k.w * rf)};
    // Lane t < 16 holds the first half (x1), and lane t + 16 the second half (x2) of the same frequencies.
    const bool first = lane < 16;
    const double* inv = reinterpret_cast<const double*>(table->ptr[MK_DF_KV_TABLE_INV_FREQ]);
    float out[4];
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, x[j], 16);
        const uint32_t i = (d0 + j) & (MK_DRAFT_HEAD_DIM / 2 - 1);
        const float angle = static_cast<float>(static_cast<double>(pos) * __ldg(inv + i));
        double sd, cd;
        sincospi(static_cast<double>(angle) * DF_INV_PI, &sd, &cd);
        const float c = static_cast<float>(cd);
        const float s = static_cast<float>(sd);
        out[j] = first ? x[j] * c - other * s : x[j] * c + other * s;
    }
    const uint64_t ring_row = pos % MK_DRAFT_RING_ROWS;
    const uint64_t head_rows = static_cast<uint64_t>(MK_DRAFT_RING_ROWS) * MK_DRAFT_HEAD_DIM;
    // [layer][K | V][kv head][row][128], bf16.
    uint16_t* key_at = reinterpret_cast<uint16_t*>(ring) +
                       ((static_cast<uint64_t>(layer) * 2) * MK_DRAFT_KV_HEADS + head) * head_rows +
                       ring_row * MK_DRAFT_HEAD_DIM + d0;
    uint16_t* value_at = key_at + MK_DRAFT_KV_HEADS * head_rows;
    *reinterpret_cast<uint2*>(key_at) = make_uint2(mm_pack_bf16(out[0], out[1]), mm_pack_bf16(out[2], out[3]));
    *reinterpret_cast<uint2*>(value_at) = make_uint2(mm_pack_bf16(v.x, v.y), mm_pack_bf16(v.z, v.w));
}
