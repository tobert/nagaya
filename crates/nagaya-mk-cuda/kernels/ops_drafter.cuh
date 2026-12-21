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

// ---------------------------------------------------------------------------------------------------------------
// The block of a draft (stage c2) and its candidates (stage c3). DFlash2 design 4.1, 4.2.
//
// One draft runs 8 rows: the anchor and 7 mask tokens at positions P .. P + 7. OP_EMBED writes the normed embedding
// rows, the residual `x`, and their row factor. Each of the 5 layers then runs 13 tasks:
//   conv projection (matmul, FLAG_NORM input_layernorm) -> OP_DF_CONV first half -> [q; k; v] matmul -> OP_DF_QK ->
//   OP_DF_ATTN -> o_proj -> OP_DF_CONV second half (+ the residual) -> conv projection (FLAG_NORM post norm) ->
//   OP_DF_CONV first half -> [gate; up] matmul -> OP_DF_SWIGLU -> down -> OP_DF_CONV second half (+ the residual).
// Then the head (the trunk's unembedding with FLAG_NORM and the drafter's `norm`, no softcap) and the selector
// projection read mask rows 1 .. 7; OP_DF_TOPK and OP_DF_SELECT give the drafts and their confidences.
//
// Activations are f32. The ops of this file read the outputs of earlier tasks with `__ldcg` (L2); the matmul reads its
// `x` with plain loads, as in the trunk, and the task boundary (the scoreboard's release and acquire) orders both.
// Every sum has a fixed order; no op adds with an atomic (design 4.4). The cubins build with `--fmad=false`, so a plain
// `a * b + c` rounds twice; the attention's dot products and the selector's edge score call `fmaf` on purpose (one
// rounding each, still a fixed order).
// ---------------------------------------------------------------------------------------------------------------

constexpr uint32_t DF_BLOCK = MK_DRAFT_BLOCK;
constexpr uint32_t DF_STEPS = MK_DRAFT_STEPS;
constexpr uint32_t DF_HEADS = MK_DRAFT_HEADS;
constexpr uint32_t DF_GROUP = DF_HEADS / MK_DRAFT_KV_HEADS;
constexpr uint32_t DF_QKV = (DF_HEADS + 2 * MK_DRAFT_KV_HEADS) * MK_DRAFT_HEAD_DIM;
constexpr uint32_t DF_Q_WIDTH = DF_HEADS * MK_DRAFT_HEAD_DIM;
constexpr uint32_t DF_CONV_GROUP = 16;
constexpr uint32_t DF_CONV_GROUPS = RW_HIDDEN / DF_CONV_GROUP;
// The conv projection of a row: [2 halves][2 taps][144 groups].
constexpr uint32_t DF_CONV_PROJ = 4 * DF_CONV_GROUPS;
constexpr uint32_t DF_INTERMEDIATE = 6912;
constexpr uint32_t DF_WINDOW = 2048;
constexpr uint32_t DF_RING_CHUNKS = MK_DRAFT_RING_ROWS / MK_ATTN_CHUNK_KEYS;
constexpr uint32_t DF_ATTN_ROWS = DF_GROUP * DF_BLOCK;  // the query rows of an item: 4 heads x 8 rows
// 1 / sqrt(128): the scale of the scores (`head_dim ** -0.5` of the oracle, rounded to f32).
constexpr float DF_ATTN_SCALE = 0.08838834764831845f;
constexpr float DF_SOFTCAP = 30.0f;
static_assert(DF_CONV_GROUPS * DF_CONV_GROUP == RW_HIDDEN, "the groups of the conv cover the row");
static_assert(DF_RING_CHUNKS + 1 == MK_DF_ATTN_CHUNKS, "the attention reads 9 ring chunks and the block");
static_assert(MK_DRAFT_HEAD_DIM == 128 && MK_WORKERS == 2 * MK_DRAFT_HEAD_DIM, "two workers for each value of a head");
static_assert(MK_DRAFT_RANK == 32 * 8, "a lane takes 8 values of a codebook row");
static_assert(MK_DRAFT_TOP_K == 2 * (MK_WORKERS / 32), "a warp takes 2 candidates of the selector");
static_assert(MK_DF_TOPK_CHUNK == 8 * MK_WORKERS, "a worker takes 8 columns of a top-k chunk");

// The 4 values `d0 .. d0 + 3` of one head of 128 in a warp (lane t holds `4t .. 4t + 3`): the norm `w * (x * rf)` with
// the sum of squares in the order of OP_DF_KV, then RoPE in neox halves at `pos` with the angle `f32(f64(p) *
// inv_freq[i])` and its f64 cosine and sine. The same steps as the key path of OP_DF_KV; kept apart from it so that the
// commit's code (gated in stage c1) does not move.
__device__ __forceinline__ void df_head_norm_rope(float (&x)[4], const uint16_t* w, uint32_t lane, uint32_t pos,
                                                  const double* inv) {
    float sum = ((x[0] * x[0] + x[1] * x[1]) + x[2] * x[2]) + x[3] * x[3];
#pragma unroll
    for (uint32_t offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, offset);
    }
    const float rf = 1.0f / sqrtf(sum / static_cast<float>(MK_DRAFT_HEAD_DIM) + DF_EPS);
    const uint32_t d0 = lane * 4;
    float y[4];
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
        y[j] = mm_bf16_at(w, d0 + j) * (x[j] * rf);
    }
    const bool first = lane < 16;
#pragma unroll
    for (uint32_t j = 0; j < 4; ++j) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, y[j], 16);
        const uint32_t i = (d0 + j) & (MK_DRAFT_HEAD_DIM / 2 - 1);
        const float angle = static_cast<float>(static_cast<double>(pos) * __ldg(inv + i));
        double sd, cd;
        sincospi(static_cast<double>(angle) * DF_INV_PI, &sd, &cd);
        const float c = static_cast<float>(cd);
        const float s = static_cast<float>(sd);
        x[j] = first ? y[j] * c - other * s : y[j] * c + other * s;
    }
}

// The params of a draft, read once per item: the anchor's position `P` and `lo`, the first context position.
__device__ __forceinline__ const MkDraftParams* df_params(const MkTaskDescriptor& task) {
    if (task.e == 0 || (task.e & (MK_DRAFT_PARAMS_ALIGN - 1)) != 0) {
        __trap();
    }
    return reinterpret_cast<const MkDraftParams*>(task.e);
}

// OP_DF_CONV: item `r` is the row `r` of the block (8 rows). a = the input rows (f32, 8 of 2304), b = the conv
// projection of the rows (f32, 8 of 576: `[half][tap][group]`), c = the output rows (f32, 8 of 2304), d = the table
// (DF_CONV_TABLE_*), e = row factors, rows = items = 8.
//
// The first half (no flag): the input is the residual `x`, e its row factors, and the op normalizes it first,
// `h = w * (x * rf)` (w = DF_CONV_TABLE_NORM). out[r] = (base[0][0] + delta[r][0][0][g]) * h[r]
// + (base[0][1] + delta[r][0][1][g]) * h[r - 1], the second term only when r % 8 >= 1 (the rows of one block).
// The second half (FLAG_DF_SECOND): the input `y` is the output of `o_proj` or `down`, and the op adds the residual
// (DF_CONV_TABLE_RESIDUAL): out[r] = x[r] + ((base[1][0] + delta[r][1][0][g]) * y[r] + (base[1][1] + delta[r][1][1][g])
// * y[r - 1]). It writes the row factor of out to e, through the fixed tree of `rw_block_sum`. The orders are the
// oracle's (`grouped_conv`, `tools/inkling2_dflash2.py`).
__device__ __forceinline__ void op_df_conv(const MkTaskDescriptor& task, const MkTaskTable* table, uint32_t item) {
    float* scratch = reinterpret_cast<float*>(mk_smem);
    const bool second = (task.flags & FLAG_DF_SECOND) != 0;
    if (worker_count() != MK_WORKERS || task.rows != DF_BLOCK || task.items != DF_BLOCK || item >= DF_BLOCK ||
        (task.flags & ~FLAG_DF_SECOND) != 0 || table == nullptr || dynamic_smem_bytes() < RW_SMEM_BYTES ||
        task.a == 0 || task.b == 0 || task.c == 0 || task.e == 0 || (task.a & 3) != 0 || (task.b & 3) != 0 ||
        (task.c & 3) != 0 || (task.e & 3) != 0 || table->ptr[MK_DF_CONV_TABLE_BASE] == 0 ||
        (second ? table->ptr[MK_DF_CONV_TABLE_RESIDUAL] == 0 : table->ptr[MK_DF_CONV_TABLE_NORM] == 0)) {
        __trap();
    }
    const uint32_t r = item;
    const bool has_prev = (r % DF_BLOCK) >= 1;
    const float* in = reinterpret_cast<const float*>(task.a);
    const float* delta = reinterpret_cast<const float*>(task.b) + static_cast<uint64_t>(r) * DF_CONV_PROJ;
    const uint16_t* base = reinterpret_cast<const uint16_t*>(table->ptr[MK_DF_CONV_TABLE_BASE]);
    const uint32_t half = second ? 1u : 0u;
    float* out = reinterpret_cast<float*>(task.c) + static_cast<uint64_t>(r) * RW_HIDDEN;
    float rf = 1.0f, rf_prev = 1.0f;
    const uint16_t* norm = nullptr;
    if (!second) {
        norm = reinterpret_cast<const uint16_t*>(table->ptr[MK_DF_CONV_TABLE_NORM]);
        rf = __ldcg(reinterpret_cast<const float*>(task.e) + r);
        rf_prev = has_prev ? __ldcg(reinterpret_cast<const float*>(task.e) + r - 1) : 0.0f;
    }
    const float* residual = second ? reinterpret_cast<const float*>(table->ptr[MK_DF_CONV_TABLE_RESIDUAL]) : nullptr;
    float squares[1] = {0.0f};
#pragma unroll
    for (uint32_t j = 0; j < RW_PER_THREAD; ++j) {
        const uint32_t e = worker_id() + j * MK_WORKERS;
        const uint32_t g = e / DF_CONV_GROUP;
        float cur = __ldcg(in + static_cast<uint64_t>(r) * RW_HIDDEN + e);
        float prev = has_prev ? __ldcg(in + static_cast<uint64_t>(r - 1) * RW_HIDDEN + e) : 0.0f;
        if (!second) {
            const float w = mm_bf16_at(norm, e);
            cur = w * (cur * rf);
            prev = w * (prev * rf_prev);
        }
        const float c0 = mm_bf16_at(base, (half * 2 + 0) * RW_HIDDEN + e) + __ldcg(delta + (half * 2 + 0) * DF_CONV_GROUPS + g);
        const float c1 = mm_bf16_at(base, (half * 2 + 1) * RW_HIDDEN + e) + __ldcg(delta + (half * 2 + 1) * DF_CONV_GROUPS + g);
        float v = c0 * cur;
        if (has_prev) {
            v = v + c1 * prev;
        }
        if (second) {
            v = __ldcg(residual + static_cast<uint64_t>(r) * RW_HIDDEN + e) + v;
            squares[0] += v * v;
        }
        out[e] = v;
    }
    if (second) {
        rw_block_sum(squares, scratch);
        if (worker_id() == 0) {
            reinterpret_cast<float*>(task.e)[r] = rw_factor(squares[0], RW_HIDDEN);
        }
    }
}

// OP_DF_QK: item `r` is the row `r` of the block. a = the joined [q; k; v] of the rows (f32, 8 rows of 6144), in place:
// the 32 query heads and the 8 key heads get their norm (`q_norm`, `k_norm`, DF_QK_TABLE_*) and RoPE at position
// P + r (e = the params block); the values stay. Warp `w` takes the heads w, w + 8, ..., w + 32 (40 heads: 32 of q,
// then 8 of k; head h starts at h * 128 in both).
__device__ __forceinline__ void op_df_qk(const MkTaskDescriptor& task, const MkTaskTable* table, uint32_t item) {
    if (worker_count() != MK_WORKERS || task.rows != DF_BLOCK || task.items != DF_BLOCK || item >= DF_BLOCK ||
        table == nullptr || task.a == 0 || (task.a & 15) != 0 || table->ptr[MK_DF_QK_TABLE_Q_NORM] == 0 ||
        table->ptr[MK_DF_QK_TABLE_K_NORM] == 0 || table->ptr[MK_DF_QK_TABLE_INV_FREQ] == 0 ||
        (table->ptr[MK_DF_QK_TABLE_INV_FREQ] & 7) != 0) {
        __trap();
    }
    const MkDraftParams* params = df_params(task);
    const uint32_t pos = __ldcg(&params->draft_pos) + item;
    const uint32_t warp = worker_id() >> 5;
    const uint32_t lane = worker_id() & 31;
    const double* inv = reinterpret_cast<const double*>(table->ptr[MK_DF_QK_TABLE_INV_FREQ]);
    float* row = reinterpret_cast<float*>(task.a) + static_cast<uint64_t>(item) * DF_QKV;
    for (uint32_t head = warp; head < DF_HEADS + MK_DRAFT_KV_HEADS; head += MK_WORKERS / 32) {
        const uint16_t* w = reinterpret_cast<const uint16_t*>(
            table->ptr[head < DF_HEADS ? MK_DF_QK_TABLE_Q_NORM : MK_DF_QK_TABLE_K_NORM]);
        float4* at = reinterpret_cast<float4*>(row + head * MK_DRAFT_HEAD_DIM + lane * 4);
        const float4 v = __ldcg(at);
        float x[4] = {v.x, v.y, v.z, v.w};
        df_head_norm_rope(x, w, lane, pos, inv);
        *at = make_float4(x[0], x[1], x[2], x[3]);
    }
}

// The bounds of the keys of one chunk of OP_DF_ATTN that row 0 reads, as indices into the chunk: [*lo_key, *hi_key).
// A row r reads a context position p iff lo <= p < P and p >= P + r - 2047 (the symmetric window of 2048, `|p - (P +
// r)| <= 2047`); row 0 reads the widest range, so these bounds hold every key of the chunk that any row reads. The ring
// chunk `c` (0 to 8) holds the positions [(base + c) * 256, + 256) with base = max(P - 2047, 0) / 256: the 9 chunks
// that the window of row 0 can touch. Chunk 9 is the block's 8 keys, which every row reads.
__device__ __forceinline__ void df_attn_keys(uint32_t chunk, uint32_t P, uint32_t lo, uint32_t* first, uint32_t* lo_key,
                                             uint32_t* hi_key) {
    if (chunk == DF_RING_CHUNKS) {
        *first = P;
        *lo_key = 0;
        *hi_key = DF_BLOCK;
        return;
    }
    const uint32_t start = P >= DF_WINDOW - 1 ? P - (DF_WINDOW - 1) : 0;
    const uint64_t f = (static_cast<uint64_t>(start / MK_ATTN_CHUNK_KEYS) + chunk) * MK_ATTN_CHUNK_KEYS;
    const uint64_t a = lo > f ? lo - f : 0;
    const uint64_t b = P > f ? P - f : 0;
    *first = static_cast<uint32_t>(f);
    *lo_key = static_cast<uint32_t>(a < MK_ATTN_CHUNK_KEYS ? a : MK_ATTN_CHUNK_KEYS);
    *hi_key = static_cast<uint32_t>(b < MK_ATTN_CHUNK_KEYS ? b : MK_ATTN_CHUNK_KEYS);
}

// OP_DF_ATTN: the attention of the 8 rows of the block, for one layer. Item `i` is the kv head `i / 10` and the chunk
// `i % 10` (df_attn_keys). a = the joined [q; k; v] after OP_DF_QK (f32, 8 rows of 6144), c = the output (f32, 8 rows
// of 4096, head-major as `o_proj` reads it), e = the params block (`draft_pos`, `draft_lo`, `draft_ring`), f = the
// scratch: 8 counters (one for each kv head; 32 words), then the partials [kv head][chunk][32 query rows][132 floats],
// layer = the layer (its planes of the ring), items = 80, rows = 8.
//
// The query row `q = h * 8 + r` of an item is the head `4 * kvh + h` at row r. In an item:
// 1. Worker t takes the key t of the chunk (the keys of the ring are bf16, the block's own keys f32) and computes its
//    32 scores, each a sum over d in order, times the scale. A key that a row does not read scores -inf.
// 2. Warp w takes the query rows 4w .. 4w + 3: the maximum m, p = exp(s - m), and l = the sum of p in a fixed order
//    (each lane its 8 keys in order, then a butterfly). A row with no key has m = -inf, l = 0.
// 3. Worker t takes the value d = t % 128 of 16 query rows: acc = sum over the keys in order of p * v.
// 4. The last item of the kv head (merge_arrive) joins the 10 chunks in order: M = max m, L = sum l * exp(m - M),
//    out = (sum acc * exp(m - M)) / L.
// The bits depend on the positions and the ring rows, never on the grid. The window is the oracle's (`window_mask`).
__device__ __forceinline__ void op_df_attn(const MkTaskDescriptor& task, uint32_t item) {
    float* q_s = reinterpret_cast<float*>(mk_smem);                       // [32][128]
    float* p_s = q_s + DF_ATTN_ROWS * MK_DRAFT_HEAD_DIM;                  // [32][256]
    uint32_t* flag = reinterpret_cast<uint32_t*>(p_s + DF_ATTN_ROWS * MK_ATTN_CHUNK_KEYS);
    if (worker_count() != MK_WORKERS || task.rows != DF_BLOCK ||
        task.items != MK_DRAFT_KV_HEADS * MK_DF_ATTN_CHUNKS || item >= task.items ||
        task.layer >= MK_DRAFT_LAYERS || dynamic_smem_bytes() < MK_DF_ATTN_SMEM_BYTES || task.a == 0 ||
        (task.a & 15) != 0 || task.c == 0 || (task.c & 3) != 0 || task.f == 0 || (task.f & 15) != 0) {
        __trap();
    }
    const MkDraftParams* params = df_params(task);
    const uint32_t P = __ldcg(&params->draft_pos);
    const uint32_t lo = __ldcg(&params->draft_lo);
    const uint64_t ring = __ldcg(reinterpret_cast<const unsigned long long*>(&params->draft_ring));
    if (lo > P || P - lo > DF_WINDOW - 1 || ring == 0 || (ring & 15) != 0) {
        __trap();  // The host writes `lo = max(draft_from, P - 2047)` and at most P; another value is a defect.
    }
    const uint32_t kvh = item / MK_DF_ATTN_CHUNKS;
    const uint32_t chunk = item % MK_DF_ATTN_CHUNKS;
    const bool own = chunk == DF_RING_CHUNKS;
    uint32_t first, lo_key, hi_key;
    df_attn_keys(chunk, P, lo, &first, &lo_key, &hi_key);
    const float* qkv = reinterpret_cast<const float*>(task.a);
    uint32_t* counters = reinterpret_cast<uint32_t*>(task.f);
    float* partials = reinterpret_cast<float*>(task.f) + 32 +
                      static_cast<uint64_t>(item) * DF_ATTN_ROWS * MK_DF_ATTN_PARTIAL_FLOATS;
    // The planes of this layer and kv head: [layer][K | V][kv head][row][128], bf16.
    const uint64_t head_rows = static_cast<uint64_t>(MK_DRAFT_RING_ROWS) * MK_DRAFT_HEAD_DIM;
    const uint16_t* ring_k = reinterpret_cast<const uint16_t*>(ring) +
                             ((static_cast<uint64_t>(task.layer) * 2) * MK_DRAFT_KV_HEADS + kvh) * head_rows;
    const uint16_t* ring_v = ring_k + MK_DRAFT_KV_HEADS * head_rows;
    // The ring row of key 0 of a ring chunk: chunks lie at multiples of 256 positions, and the ring is 9 chunks.
    const uint64_t ring_row0 = own ? 0 : (static_cast<uint64_t>(first) % MK_DRAFT_RING_ROWS);

    // The 32 query rows of the item.
    for (uint32_t i = worker_id(); i < DF_ATTN_ROWS * MK_DRAFT_HEAD_DIM; i += MK_WORKERS) {
        const uint32_t q = i / MK_DRAFT_HEAD_DIM;
        const uint32_t d = i % MK_DRAFT_HEAD_DIM;
        const uint32_t h = kvh * DF_GROUP + q / DF_BLOCK;
        const uint32_t r = q % DF_BLOCK;
        q_s[i] = __ldcg(qkv + static_cast<uint64_t>(r) * DF_QKV + h * MK_DRAFT_HEAD_DIM + d);
    }
    worker_sync();

    // 1. The scores, in 8 parts of 4 query rows (more sums at once would spill; a key is read 8 times, from L1).
    const uint32_t t = worker_id();
    if (t >= lo_key && t < hi_key) {
        const uint32_t p = first + t;
#pragma unroll 1
        for (uint32_t half = 0; half < 8; ++half) {
            constexpr uint32_t HALF = DF_ATTN_ROWS / 8;
            float s[HALF];
#pragma unroll
            for (uint32_t q = 0; q < HALF; ++q) {
                s[q] = 0.0f;
            }
#pragma unroll 1
            for (uint32_t d = 0; d < MK_DRAFT_HEAD_DIM; d += 8) {
                float k[8];
                if (own) {
                    const float* key = qkv + static_cast<uint64_t>(t) * DF_QKV + DF_Q_WIDTH + kvh * MK_DRAFT_HEAD_DIM + d;
                    const float4 k0 = __ldcg(reinterpret_cast<const float4*>(key));
                    const float4 k1 = __ldcg(reinterpret_cast<const float4*>(key + 4));
                    k[0] = k0.x;
                    k[1] = k0.y;
                    k[2] = k0.z;
                    k[3] = k0.w;
                    k[4] = k1.x;
                    k[5] = k1.y;
                    k[6] = k1.z;
                    k[7] = k1.w;
                } else {
                    const uint4 raw =
                        __ldcg(reinterpret_cast<const uint4*>(ring_k + (ring_row0 + t) * MK_DRAFT_HEAD_DIM + d));
                    k[0] = mm_lo_half(raw.x);
                    k[1] = mm_hi_half(raw.x);
                    k[2] = mm_lo_half(raw.y);
                    k[3] = mm_hi_half(raw.y);
                    k[4] = mm_lo_half(raw.z);
                    k[5] = mm_hi_half(raw.z);
                    k[6] = mm_lo_half(raw.w);
                    k[7] = mm_hi_half(raw.w);
                }
#pragma unroll
                for (uint32_t q = 0; q < HALF; ++q) {
                    const float* qr = q_s + (half * HALF + q) * MK_DRAFT_HEAD_DIM + d;
                    const float4 a0 = *reinterpret_cast<const float4*>(qr);
                    const float4 a1 = *reinterpret_cast<const float4*>(qr + 4);
                    float v = s[q];
                    v = fmaf(a0.x, k[0], v);
                    v = fmaf(a0.y, k[1], v);
                    v = fmaf(a0.z, k[2], v);
                    v = fmaf(a0.w, k[3], v);
                    v = fmaf(a1.x, k[4], v);
                    v = fmaf(a1.y, k[5], v);
                    v = fmaf(a1.z, k[6], v);
                    v = fmaf(a1.w, k[7], v);
                    s[q] = v;
                }
            }
#pragma unroll
            for (uint32_t q = 0; q < HALF; ++q) {
                const uint32_t r = (half * HALF + q) % DF_BLOCK;
                // Row r reads p when p + 2047 >= P + r. The block's own keys are within 7 of every row.
                const bool reads = own || static_cast<uint64_t>(p) + (DF_WINDOW - 1) >= static_cast<uint64_t>(P) + r;
                p_s[(half * HALF + q) * MK_ATTN_CHUNK_KEYS + t] = reads ? s[q] * DF_ATTN_SCALE : -INFINITY;
            }
        }
    }
    worker_sync();

    // 2. The softmax of each query row over the keys of the chunk.
    const uint32_t warp = worker_id() >> 5;
    const uint32_t lane = worker_id() & 31;
    for (uint32_t q = warp * 4; q < warp * 4 + 4; ++q) {
        float* row = p_s + q * MK_ATTN_CHUNK_KEYS;
        float m = -INFINITY;
        for (uint32_t j = lo_key + lane; j < hi_key; j += 32) {
            m = fmaxf(m, row[j]);
        }
#pragma unroll
        for (uint32_t offset = 16; offset > 0; offset >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, offset));
        }
        float l = 0.0f;
        for (uint32_t j = lo_key + lane; j < hi_key; j += 32) {
            const float e = m == -INFINITY ? 0.0f : expf(row[j] - m);
            row[j] = e;
            l += e;
        }
#pragma unroll
        for (uint32_t offset = 16; offset > 0; offset >>= 1) {
            l += __shfl_xor_sync(0xFFFFFFFFu, l, offset);
        }
        if (lane == 0) {
            __stcg(partials + q * MK_DF_ATTN_PARTIAL_FLOATS, m);
            __stcg(partials + q * MK_DF_ATTN_PARTIAL_FLOATS + 1, l);
        }
    }
    worker_sync();

    // 3. The values: worker t takes the value d of the query rows 16 * (t / 128) .. + 16.
    const uint32_t d = t % MK_DRAFT_HEAD_DIM;
    const uint32_t q0 = (t / MK_DRAFT_HEAD_DIM) * (DF_ATTN_ROWS / 2);
    {
        float acc[DF_ATTN_ROWS / 2];
#pragma unroll
        for (uint32_t i = 0; i < DF_ATTN_ROWS / 2; ++i) {
            acc[i] = 0.0f;
        }
#pragma unroll 1
        for (uint32_t j = lo_key; j < hi_key; ++j) {
            float v;
            if (own) {
                v = __ldcg(qkv + static_cast<uint64_t>(j) * DF_QKV + DF_Q_WIDTH + MK_DRAFT_KV_HEADS * MK_DRAFT_HEAD_DIM +
                           kvh * MK_DRAFT_HEAD_DIM + d);
            } else {
                const unsigned short raw = __ldcg(reinterpret_cast<const unsigned short*>(ring_v) +
                                                  (ring_row0 + j) * MK_DRAFT_HEAD_DIM + d);
                v = __uint_as_float(static_cast<uint32_t>(raw) << 16);
            }
#pragma unroll
            for (uint32_t i = 0; i < DF_ATTN_ROWS / 2; ++i) {
                acc[i] = fmaf(p_s[(q0 + i) * MK_ATTN_CHUNK_KEYS + j], v, acc[i]);
            }
        }
#pragma unroll
        for (uint32_t i = 0; i < DF_ATTN_ROWS / 2; ++i) {
            __stcg(partials + (q0 + i) * MK_DF_ATTN_PARTIAL_FLOATS + 4 + d, acc[i]);
        }
    }

    // 4. The last chunk of the kv head merges the 10 chunks in order.
    if (!rw_finisher_arrive(counters + kvh, MK_DF_ATTN_CHUNKS, flag)) {
        return;
    }
    const float* head_partials = reinterpret_cast<const float*>(task.f) + 32 +
                                 static_cast<uint64_t>(kvh) * MK_DF_ATTN_CHUNKS * DF_ATTN_ROWS * MK_DF_ATTN_PARTIAL_FLOATS;
    float* out = reinterpret_cast<float*>(task.c);
    for (uint32_t i = 0; i < DF_ATTN_ROWS / 2; ++i) {
        const uint32_t q = q0 + i;
        float M = -INFINITY;
        for (uint32_t c = 0; c < MK_DF_ATTN_CHUNKS; ++c) {
            M = fmaxf(M, __ldcg(head_partials + (c * DF_ATTN_ROWS + q) * MK_DF_ATTN_PARTIAL_FLOATS));
        }
        float L = 0.0f, O = 0.0f;
        for (uint32_t c = 0; c < MK_DF_ATTN_CHUNKS; ++c) {
            const float* part = head_partials + (c * DF_ATTN_ROWS + q) * MK_DF_ATTN_PARTIAL_FLOATS;
            const float m = __ldcg(part);
            if (m == -INFINITY) {
                continue;  // A chunk with no key for this row adds nothing.
            }
            const float scale = expf(m - M);
            L = L + __ldcg(part + 1) * scale;
            O = O + __ldcg(part + 4 + d) * scale;
        }
        const uint32_t h = kvh * DF_GROUP + q / DF_BLOCK;
        const uint32_t r = q % DF_BLOCK;
        out[static_cast<uint64_t>(r) * DF_Q_WIDTH + h * MK_DRAFT_HEAD_DIM + d] = O / L;
    }
}

// OP_DF_SWIGLU: item `r` is the row `r`. a = the joined [gate; up] of the rows (f32, 8 rows of 13,824), c = the output
// (f32, 8 rows of 6912): silu(g) * u with silu(g) = g / (1 + exp(-g)).
__device__ __forceinline__ void op_df_swiglu(const MkTaskDescriptor& task, uint32_t item) {
    if (worker_count() != MK_WORKERS || task.rows != DF_BLOCK || task.items != DF_BLOCK || item >= DF_BLOCK ||
        task.a == 0 || task.c == 0 || (task.a & 3) != 0 || (task.c & 3) != 0) {
        __trap();
    }
    const float* gu = reinterpret_cast<const float*>(task.a) + static_cast<uint64_t>(item) * 2 * DF_INTERMEDIATE;
    float* out = reinterpret_cast<float*>(task.c) + static_cast<uint64_t>(item) * DF_INTERMEDIATE;
    for (uint32_t j = worker_id(); j < DF_INTERMEDIATE; j += MK_WORKERS) {
        const float g = __ldcg(gu + j);
        const float u = __ldcg(gu + DF_INTERMEDIATE + j);
        out[j] = (g / (1.0f + expf(-g))) * u;
    }
}

// A candidate of the top-k: a value and its column. `a` is better than `b` when its value is larger, or equal with a
// smaller column: a total order, so the top 16 do not depend on the order in which they are compared.
struct DfCand {
    float v;
    uint32_t id;
};

__device__ __forceinline__ bool df_better(const DfCand& a, const DfCand& b) {
    return a.v > b.v || (a.v == b.v && a.id < b.id);
}

// The best candidate of the block: a butterfly in each warp, then the 8 warps in order through shared memory
// (`scratch` holds 16 words). Every worker gets the result.
__device__ __forceinline__ DfCand df_block_best(DfCand c, uint32_t* scratch) {
#pragma unroll
    for (uint32_t offset = 16; offset > 0; offset >>= 1) {
        DfCand o;
        o.v = __shfl_xor_sync(0xFFFFFFFFu, c.v, offset);
        o.id = __shfl_xor_sync(0xFFFFFFFFu, c.id, offset);
        if (df_better(o, c)) {
            c = o;
        }
    }
    const uint32_t warp = worker_id() >> 5;
    if ((worker_id() & 31) == 0) {
        scratch[2 * warp] = __float_as_uint(c.v);
        scratch[2 * warp + 1] = c.id;
    }
    worker_sync();
    DfCand best{__uint_as_float(scratch[0]), scratch[1]};
    for (uint32_t w = 1; w < MK_WORKERS / 32; ++w) {
        const DfCand o{__uint_as_float(scratch[2 * w]), scratch[2 * w + 1]};
        if (df_better(o, best)) {
            best = o;
        }
    }
    worker_sync();
    return best;
}

// The top 16 of `N` candidates for each worker (`c`, the ones not wanted have id 0xFFFFFFFF and value -inf), in 16
// rounds: each round takes the best that is left and removes it. Worker 0 writes the 16 to `out_v` and `out_id`.
template <uint32_t N>
__device__ __forceinline__ void df_top16(DfCand (&c)[N], uint32_t* scratch, float* out_v, uint32_t* out_id) {
    constexpr DfCand none{-INFINITY, 0xFFFFFFFFu};
    for (uint32_t round = 0; round < MK_DRAFT_TOP_K; ++round) {
        DfCand mine = none;
#pragma unroll
        for (uint32_t j = 0; j < N; ++j) {
            if (df_better(c[j], mine)) {
                mine = c[j];
            }
        }
        const DfCand best = df_block_best(mine, scratch);
#pragma unroll
        for (uint32_t j = 0; j < N; ++j) {
            if (c[j].id == best.id) {
                c[j] = none;
            }
        }
        if (worker_id() == 0) {
            __stcg(out_v + round, best.v);
            __stcg(out_id + round, best.id);
        }
    }
}

// OP_DF_TOPK: item `i` is the row `i / chunks` and the chunk `i % chunks` of 2048 columns. a = the logits (f32, `rows`
// rows of `n` floats), k = the columns that are candidates (the unpadded vocabulary), group_items = the chunks of a row,
// c = the output: the values (f32, `rows` x 16), then the ids (u32, `rows` x 16), f = the scratch: one counter for each
// row (16 words), then the top 16 of each item (16 values, 16 ids). Each item writes the top 16 of its columns; the
// last item of the row merges the lists of its chunks. A NaN logit counts as +inf, so it is chosen and OP_DF_SELECT
// reports it.
__device__ __forceinline__ void op_df_topk(const MkTaskDescriptor& task, uint32_t item) {
    uint32_t* scratch = reinterpret_cast<uint32_t*>(mk_smem);
    uint32_t* flag = scratch + 16;
    const uint32_t chunks = task.group_items;
    if (worker_count() != MK_WORKERS || task.rows == 0 || task.rows > DF_STEPS || chunks != MK_DF_TOPK_CHUNKS ||
        task.items != task.rows * chunks || item >= task.items || task.k == 0 || task.k > task.n ||
        static_cast<uint64_t>(chunks) * MK_DF_TOPK_CHUNK < task.k ||
        static_cast<uint64_t>(chunks - 1) * MK_DF_TOPK_CHUNK >= task.k || dynamic_smem_bytes() < 128 ||
        task.a == 0 || task.c == 0 || task.f == 0 || (task.a & 3) != 0 || (task.c & 3) != 0 || (task.f & 3) != 0) {
        __trap();
    }
    const uint32_t row = item / chunks;
    const uint32_t chunk = item % chunks;
    uint32_t* counters = reinterpret_cast<uint32_t*>(task.f);
    float* lists = reinterpret_cast<float*>(task.f) + 16;
    float* my_v = lists + static_cast<uint64_t>(item) * 2 * MK_DRAFT_TOP_K;
    uint32_t* my_id = reinterpret_cast<uint32_t*>(my_v + MK_DRAFT_TOP_K);
    {
        const float* logits = reinterpret_cast<const float*>(task.a) + static_cast<uint64_t>(row) * task.n;
        DfCand c[MK_DF_TOPK_CHUNK / MK_WORKERS];
#pragma unroll
        for (uint32_t j = 0; j < MK_DF_TOPK_CHUNK / MK_WORKERS; ++j) {
            const uint32_t col = chunk * MK_DF_TOPK_CHUNK + j * MK_WORKERS + worker_id();
            if (col < task.k) {
                const float v = __ldcg(logits + col);
                c[j] = DfCand{isnan(v) ? INFINITY : v, col};
            } else {
                c[j] = DfCand{-INFINITY, 0xFFFFFFFFu};
            }
        }
        df_top16(c, scratch, my_v, my_id);
    }
    if (!rw_finisher_arrive(counters + row, chunks, flag)) {
        return;
    }
    constexpr uint32_t PER = (MK_DF_TOPK_CHUNKS * MK_DRAFT_TOP_K + MK_WORKERS - 1) / MK_WORKERS;
    DfCand c[PER];
    const float* row_lists = lists + static_cast<uint64_t>(row) * chunks * 2 * MK_DRAFT_TOP_K;
#pragma unroll
    for (uint32_t j = 0; j < PER; ++j) {
        const uint32_t i = j * MK_WORKERS + worker_id();
        if (i < chunks * MK_DRAFT_TOP_K) {
            const float* list = row_lists + (i / MK_DRAFT_TOP_K) * 2 * MK_DRAFT_TOP_K;
            c[j] = DfCand{__ldcg(list + i % MK_DRAFT_TOP_K),
                          __ldcg(reinterpret_cast<const uint32_t*>(list + MK_DRAFT_TOP_K) + i % MK_DRAFT_TOP_K)};
        } else {
            c[j] = DfCand{-INFINITY, 0xFFFFFFFFu};
        }
    }
    float* out_v = reinterpret_cast<float*>(task.c) + row * MK_DRAFT_TOP_K;
    uint32_t* out_id = reinterpret_cast<uint32_t*>(task.c) + task.rows * MK_DRAFT_TOP_K + row * MK_DRAFT_TOP_K;
    df_top16(c, scratch, out_v, out_id);
}

// OP_DF_SELECT: one item. a = the top 16 of the 7 steps (OP_DF_TOPK's output: values, then ids), b = the selector's
// projection of the 7 mask rows (f32, 7 rows of 256), c = the result (`DraftResult` of src/protocol.rs), d = the table (the codebooks,
// DF_SELECT_TABLE_*), e = the params block (the anchor is `tokens[0]`), n = the rows of the codebooks.
//
// Step s: prev is the anchor (s = 0) or the token chosen at step s - 1. The score of candidate c is
// `30 tanh((val[s][c] + <pred[prev] * hsel[s], succ[id[s][c]]>) / 30)` (the softcap after the correction); warp w takes
// the candidates 2w and 2w + 1, lane t the 8 values 8t .. 8t + 7 of the rank in order, then a butterfly. Worker 0 takes
// the first candidate of the largest score, and its confidence `exp(s_c - max) / sum_j exp(s_j - max)` (j in order).
// The status word has DRAFT_STATUS_NOT_FINITE when a value, a score or a confidence is not finite.
__device__ __forceinline__ void op_df_select(const MkTaskDescriptor& task, const MkTaskTable* table, uint32_t item) {
    float* scores = reinterpret_cast<float*>(mk_smem);
    uint32_t* chosen = reinterpret_cast<uint32_t*>(mk_smem) + MK_DRAFT_TOP_K;  // the token of the last step
    if (worker_count() != MK_WORKERS || task.items != 1 || item != 0 || task.rows != DF_STEPS || table == nullptr ||
        task.a == 0 || task.b == 0 || task.c == 0 || (task.a & 3) != 0 || (task.b & 15) != 0 ||
        (task.c & (MK_DRAFT_RESULT_ALIGN - 1)) != 0 || task.n == 0 || dynamic_smem_bytes() < 128 ||
        table->ptr[MK_DF_SELECT_TABLE_PRED] == 0 || table->ptr[MK_DF_SELECT_TABLE_SUCC] == 0 ||
        (table->ptr[MK_DF_SELECT_TABLE_PRED] & 15) != 0 || (table->ptr[MK_DF_SELECT_TABLE_SUCC] & 15) != 0) {
        __trap();
    }
    const MkDraftParams* params = df_params(task);
    const float* vals = reinterpret_cast<const float*>(task.a);
    const uint32_t* ids = reinterpret_cast<const uint32_t*>(task.a) + DF_STEPS * MK_DRAFT_TOP_K;
    const float* hsel = reinterpret_cast<const float*>(task.b);
    const uint16_t* pred = reinterpret_cast<const uint16_t*>(table->ptr[MK_DF_SELECT_TABLE_PRED]);
    const uint16_t* succ = reinterpret_cast<const uint16_t*>(table->ptr[MK_DF_SELECT_TABLE_SUCC]);
    uint32_t* result = reinterpret_cast<uint32_t*>(task.c);
    const uint32_t warp = worker_id() >> 5;
    const uint32_t lane = worker_id() & 31;
    if (worker_id() == 0) {
        *chosen = __ldcg(&params->tokens[0]);
    }
    worker_sync();
    uint32_t status = 0;
    for (uint32_t s = 0; s < DF_STEPS; ++s) {
        const uint32_t prev = *chosen;
        if (prev >= task.n) {
            __trap();  // The host checks the anchor, and a candidate is below the logit columns.
        }
        const uint4 pr = __ldg(reinterpret_cast<const uint4*>(pred + static_cast<uint64_t>(prev) * MK_DRAFT_RANK) + lane);
        const float4 h0 = __ldcg(reinterpret_cast<const float4*>(hsel + s * MK_DRAFT_RANK + lane * 8));
        const float4 h1 = __ldcg(reinterpret_cast<const float4*>(hsel + s * MK_DRAFT_RANK + lane * 8 + 4));
        const float p[8] = {mm_lo_half(pr.x) * h0.x, mm_hi_half(pr.x) * h0.y, mm_lo_half(pr.y) * h0.z,
                            mm_hi_half(pr.y) * h0.w, mm_lo_half(pr.z) * h1.x, mm_hi_half(pr.z) * h1.y,
                            mm_lo_half(pr.w) * h1.z, mm_hi_half(pr.w) * h1.w};
#pragma unroll
        for (uint32_t k = 0; k < 2; ++k) {
            const uint32_t c = warp * 2 + k;
            const uint32_t id = __ldcg(ids + s * MK_DRAFT_TOP_K + c);
            if (id >= task.n) {
                __trap();
            }
            const uint4 su = __ldg(reinterpret_cast<const uint4*>(succ + static_cast<uint64_t>(id) * MK_DRAFT_RANK) + lane);
            float dot = p[0] * mm_lo_half(su.x);
            dot = fmaf(p[1], mm_hi_half(su.x), dot);
            dot = fmaf(p[2], mm_lo_half(su.y), dot);
            dot = fmaf(p[3], mm_hi_half(su.y), dot);
            dot = fmaf(p[4], mm_lo_half(su.z), dot);
            dot = fmaf(p[5], mm_hi_half(su.z), dot);
            dot = fmaf(p[6], mm_lo_half(su.w), dot);
            dot = fmaf(p[7], mm_hi_half(su.w), dot);
#pragma unroll
            for (uint32_t offset = 16; offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, offset);
            }
            if (lane == 0) {
                const float v = __ldcg(vals + s * MK_DRAFT_TOP_K + c);
                scores[c] = DF_SOFTCAP * tanhf((v + dot) / DF_SOFTCAP);
            }
        }
        worker_sync();
        if (worker_id() == 0) {
            uint32_t best = 0;
            for (uint32_t c = 1; c < MK_DRAFT_TOP_K; ++c) {
                if (scores[c] > scores[best]) {
                    best = c;
                }
            }
            const float m = scores[best];
            float sum = 0.0f;
            for (uint32_t c = 0; c < MK_DRAFT_TOP_K; ++c) {
                sum += expf(scores[c] - m);
            }
            const float conf = expf(scores[best] - m) / sum;
            // The softcap maps an infinite value to a finite score, so the values are checked too.
            bool finite = isfinite(conf);
            for (uint32_t c = 0; c < MK_DRAFT_TOP_K; ++c) {
                finite = finite && isfinite(scores[c]) && isfinite(__ldcg(vals + s * MK_DRAFT_TOP_K + c));
            }
            if (!finite) {
                status |= MK_DRAFT_STATUS_NOT_FINITE;
            }
            const uint32_t token = __ldcg(ids + s * MK_DRAFT_TOP_K + best);
            result[s] = token;
            reinterpret_cast<float*>(result)[MK_DRAFT_RESULT_OFF_confidence / 4 + s] = conf;
            *chosen = token;
        }
        worker_sync();
    }
    if (worker_id() == 0) {
        result[MK_DRAFT_RESULT_OFF_status / 4] = status;
    }
}
