// The row ops of one Inkling 2 run: embedding, mixes and message gates (OP_EMBED, OP_MIX, OP_GATE_DOWN, OP_GATE_UP,
// OP_MIX_OUT), and the probe of the row finisher (OP_ROWS_PROBE).
//
// This file belongs to wave B lane R (rows). `run_op` in megakernel.cu calls each op.
//
// This header needs `mk_protocol.h`, `MkTaskDescriptor`, `MkTaskTable` and the worker functions of megakernel.cu.
//
// The row factor. A row of the residual stream has a factor `rf = 1 / sqrt(mean(v^2) + 1e-6)`. The task that writes
// a row also writes its `rf`, in an array of one float for each row. A task that reads the row as a normed row
// computes `v * rf` and does not read the whole row again (design rule 1).

#pragma once

constexpr uint32_t RW_WARPS = 8;
constexpr uint32_t RW_HIDDEN = 2304;
// The epsilon of the norms (`ops::EPS` of the host form).
constexpr float RW_EPS = 1e-6f;
// The most sums that `rw_block_sum` joins in one call.
constexpr uint32_t RW_MAX_SUMS = 16;
// Shared memory of the row ops: the scratch of `rw_block_sum`, then 16 bytes of flags and values.
constexpr uint32_t RW_SUM_FLOATS = RW_MAX_SUMS * RW_WARPS;
constexpr uint32_t RW_SMEM_BYTES = RW_SUM_FLOATS * 4 + 64;

// The sums of the 256 workers, each one joined in a fixed order: a butterfly of shuffles in each warp, then the 8
// warps as ((w0 + w1) + (w2 + w3)) + ((w4 + w5) + (w6 + w7)). Every worker gets the same bits, and they do not depend
// on the grid. `scratch` has `N * 8` floats. The function ends with a barrier, so a caller can call it again.
template <uint32_t N>
__device__ __forceinline__ void rw_block_sum(float (&v)[N], float* scratch) {
    const uint32_t warp = worker_id() >> 5;
    const uint32_t lane = worker_id() & 31;
#pragma unroll
    for (uint32_t i = 0; i < N; ++i) {
#pragma unroll
        for (uint32_t offset = 16; offset > 0; offset >>= 1) {
            v[i] += __shfl_xor_sync(0xFFFFFFFFu, v[i], offset);
        }
        if (lane == 0) {
            scratch[i * RW_WARPS + warp] = v[i];
        }
    }
    worker_sync();
#pragma unroll
    for (uint32_t i = 0; i < N; ++i) {
        const float* s = scratch + i * RW_WARPS;
        v[i] = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    }
    worker_sync();
}

// The row finisher: a merge group of a second level. Each item of a row tile writes its partial for each column tile
// that it covers, and then every worker of the item calls this function with the counter of the row tile. The item
// that arrives last returns true in all its workers, and it does the work of the whole row: it reads the partials
// with `__ldcg`, adds them in the order of the tiles with `rw_ordered_sum`, and writes the results. The counter is
// reset by `merge_arrive`, so a counter needs a zero only at the open of the ring. `flag` is 4 bytes of shared memory.
__device__ __forceinline__ bool rw_finisher_arrive(uint32_t* counter, uint32_t group_items, uint32_t* flag) {
    worker_sync();  // The partials of all workers are written, so the release of the add publishes them.
    if (worker_id() == 0) {
        *flag = merge_arrive(counter, group_items) ? 1u : 0u;
    }
    worker_sync();
    const bool last = *flag != 0;
    worker_sync();  // Every worker has read the flag, so the next call can write it.
    return last;
}

// The sum of `count` partials `p[0]`, `p[stride]`, ... in the order of the index.
__device__ __forceinline__ float rw_ordered_sum(const float* p, uint32_t count, uint32_t stride) {
    float sum = __ldcg(p);
    for (uint32_t i = 1; i < count; ++i) {
        sum += __ldcg(p + static_cast<uint64_t>(i) * stride);
    }
    return sum;
}

// The row factor of a sum of squares over `width` values.
__device__ __forceinline__ float rw_factor(float sum_squares, uint32_t width) {
    return 1.0f / sqrtf(sum_squares / static_cast<float>(width) + RW_EPS);
}

#ifdef MK_PROBES
// OP_ROWS_PROBE: the probe of the row finisher. `rows` rows (1 to 16) of `group_items * n` floats are at `a`. Item `i`
// is the column tile `i`: the `n` floats of each row from `i * n`. It writes the sum of squares of the tile of each
// row to a partial, and the last item of the group sums the partials in the order of the tiles. Then it writes
// the sums to `c[0 .. rows)`, the row factors to `c[rows .. 2 rows)`, and the normed rows `x * rf` to `e`
// (`rows` rows of `group_items * n` floats). `f` holds the counter, the count of finishers that ran (it must be 1 for
// each run), two words that the op does not use, then `group_items * rows` partials.
__device__ __forceinline__ void op_rows_probe(const MkTaskDescriptor& task, const MkTaskTable* table, uint32_t item) {
    (void)table;
    const uint32_t rows = task.rows;
    const uint32_t tiles = task.group_items;
    const uint32_t width = task.n;
    float* scratch = reinterpret_cast<float*>(mk_smem);
    uint32_t* flag = reinterpret_cast<uint32_t*>(mk_smem + RW_SUM_FLOATS * 4);
    if (worker_count() != MK_WORKERS || rows == 0 || rows > RW_MAX_SUMS || tiles == 0 || width == 0 ||
        task.items != tiles || dynamic_smem_bytes() < RW_SMEM_BYTES || (task.a & 15) != 0 || (task.f & 15) != 0 ||
        (task.e & 15) != 0 || (task.c & 3) != 0) {
        __trap();
    }
    const float* x = reinterpret_cast<const float*>(task.a);
    const uint64_t stride = static_cast<uint64_t>(tiles) * width;
    uint32_t* counter = reinterpret_cast<uint32_t*>(task.f);
    float* partials = reinterpret_cast<float*>(task.f) + 4;

    float sums[RW_MAX_SUMS];
#pragma unroll
    for (uint32_t r = 0; r < RW_MAX_SUMS; ++r) {
        sums[r] = 0.0f;
        if (r < rows) {
            const float* row = x + r * stride + static_cast<uint64_t>(item) * width;
            for (uint32_t j = worker_id(); j < width; j += MK_WORKERS) {
                const float v = __ldcg(row + j);
                sums[r] += v * v;
            }
        }
    }
    rw_block_sum(sums, scratch);
    if (worker_id() < rows) {
        float mine = 0.0f;
#pragma unroll
        for (uint32_t r = 0; r < RW_MAX_SUMS; ++r) {
            mine = (r == worker_id()) ? sums[r] : mine;
        }
        __stcg(partials + static_cast<uint64_t>(item) * rows + worker_id(), mine);
    }
    if (!rw_finisher_arrive(counter, tiles, flag)) {
        return;
    }
    if (worker_id() == 0) {
        atomicAdd(counter + 1, 1u);
    }
    float* factors = scratch;  // `rows` floats: the scratch of the sums is free now.
    if (worker_id() < rows) {
        const float total = rw_ordered_sum(partials + worker_id(), tiles, rows);
        const float rf = rw_factor(total, tiles * width);
        reinterpret_cast<float*>(task.c)[worker_id()] = total;
        reinterpret_cast<float*>(task.c)[rows + worker_id()] = rf;
        factors[worker_id()] = rf;
    }
    worker_sync();
    float* out = reinterpret_cast<float*>(task.e);
    for (uint64_t i = worker_id(); i < rows * stride; i += MK_WORKERS) {
        out[i] = __ldcg(x + i) * factors[i / stride];
    }
}
#endif  // MK_PROBES

// ---------------------------------------------------------------------------------------------------------------
// OP_EMBED, OP_MIX and OP_MIX_OUT.
// ---------------------------------------------------------------------------------------------------------------

constexpr uint32_t RW_PER_THREAD = RW_HIDDEN / MK_WORKERS;  // 9 values of a row for each worker
static_assert(RW_HIDDEN % MK_WORKERS == 0, "a row must divide over the workers");

// The slots of the task table of OP_EMBED.
constexpr uint32_t RW_EMBED_NORM = 0;     // the weight of the embedding norm (f32, 2304)
constexpr uint32_t RW_EMBED_PLANE0 = 1;   // the first plane of the attention residual, B[0] (f32 rows)
constexpr uint32_t RW_EMBED_PLANE0_RF = 2;  // the row factors of B[0]

// OP_EMBED: item `r` is the row `r`. a = ids (u32, `rows`), b = the embedding (bf16, `n` rows of 2304), c = x (f32,
// `rows` rows), e = the row factors of x, n = the count of rows of the embedding. It writes the normed row
// `w * (v * f)` to x and to B[0], with `f` the factor of the raw row. Then it writes the row factor of x to `e` and
// to the factors of B[0].
__device__ __forceinline__ void op_embed(const MkTaskDescriptor& task, const MkTaskTable* table, uint32_t item) {
    float* scratch = reinterpret_cast<float*>(mk_smem);
    if (worker_count() != MK_WORKERS || table == nullptr || task.items != task.rows || item >= task.rows ||
        dynamic_smem_bytes() < RW_SMEM_BYTES || task.n == 0 || (task.a & 3) != 0 || (task.b & 1) != 0 ||
        (task.c & 15) != 0 || (task.e & 3) != 0 || table->ptr[RW_EMBED_NORM] == 0 ||
        table->ptr[RW_EMBED_PLANE0] == 0 || table->ptr[RW_EMBED_PLANE0_RF] == 0) {
        __trap();
    }
    const uint32_t id = __ldg(reinterpret_cast<const uint32_t*>(task.a) + item);
    if (id >= task.n) {
        __trap();  // The token is not in the vocabulary. The host checks it, so this is a defect.
    }
    const uint16_t* row = reinterpret_cast<const uint16_t*>(task.b) + static_cast<uint64_t>(id) * RW_HIDDEN;
    const float* w = reinterpret_cast<const float*>(table->ptr[RW_EMBED_NORM]);
    float v[RW_PER_THREAD];
    float sum[1] = {0.0f};
#pragma unroll
    for (uint32_t j = 0; j < RW_PER_THREAD; ++j) {
        v[j] = __uint_as_float(static_cast<uint32_t>(__ldg(row + worker_id() + j * MK_WORKERS)) << 16);
        sum[0] += v[j] * v[j];
    }
    rw_block_sum(sum, scratch);
    const float rf_raw = rw_factor(sum[0], RW_HIDDEN);
    float* x = reinterpret_cast<float*>(task.c) + static_cast<uint64_t>(item) * RW_HIDDEN;
    float* plane0 = reinterpret_cast<float*>(table->ptr[RW_EMBED_PLANE0]) + static_cast<uint64_t>(item) * RW_HIDDEN;
    float squares[1] = {0.0f};
#pragma unroll
    for (uint32_t j = 0; j < RW_PER_THREAD; ++j) {
        const uint32_t e = worker_id() + j * MK_WORKERS;
        const float out = __ldg(w + e) * (v[j] * rf_raw);
        x[e] = out;
        plane0[e] = out;
        squares[0] += out * out;
    }
    // The row factor that the next task reads is the factor of the row that it wrote: the normed row.
    rw_block_sum(squares, scratch);
    if (worker_id() == 0) {
        const float rf = rw_factor(squares[0], RW_HIDDEN);
        reinterpret_cast<float*>(task.e)[item] = rf;
        reinterpret_cast<float*>(table->ptr[RW_EMBED_PLANE0_RF])[item] = rf;
    }
}

// The slots of the task table of OP_MIX and OP_MIX_OUT.
constexpr uint32_t RW_MIX_STACK = 0;     // slots 0 to 4: the rows of the stack (f32, `rows` rows each)
constexpr uint32_t RW_MIX_STACK_RF = 5;  // slots 5 to 9: their row factors
constexpr uint32_t RW_MIX_MSG = 10;      // slots 10, 11: the stack of the message mix
constexpr uint32_t RW_MIX_MSG_RF = 12;   // slots 12, 13: its row factors
constexpr uint32_t RW_MIX_QUERIES = 14;  // the queries of the attention mix (f32, `n` rows of 2304)
constexpr uint32_t RW_MIX_MSG_QUERIES = 15;  // the queries of the message mix (f32, `kt` rows of 2304)
constexpr uint32_t RW_MAX_STACK = 5;

// One mix item: `out = sum_s softmax_s(q . normed(stack_s) * scaling) * normed(stack_s)`, then the row factor of `out`.
// The stack is `depth` rows, each `ptr[s] + row * 2304` with the factor `rf[s][row]`.
__device__ __forceinline__ void rw_mix_item(const MkTaskTable* table, uint32_t stack0, uint32_t rf0, uint32_t depth,
                                            const float* query, uint32_t row, float scaling, float* out,
                                            float* out_rf) {
    float* scratch = reinterpret_cast<float*>(mk_smem);
    const float* planes[RW_MAX_STACK];
    float factor[RW_MAX_STACK];
#pragma unroll
    for (uint32_t s = 0; s < RW_MAX_STACK; ++s) {
        planes[s] = nullptr;
        factor[s] = 0.0f;
        if (s < depth) {
            planes[s] = reinterpret_cast<const float*>(table->ptr[stack0 + s]) + static_cast<uint64_t>(row) * RW_HIDDEN;
            factor[s] = __ldcg(reinterpret_cast<const float*>(table->ptr[rf0 + s]) + row);
        }
    }
    // Pass 1: the score of each row of the stack. The rows are read again in pass 2, from L1 or L2, so that the
    // block holds few registers (the kernel has a bound).
    float score[RW_MAX_STACK];
#pragma unroll
    for (uint32_t s = 0; s < RW_MAX_STACK; ++s) {
        score[s] = 0.0f;
    }
#pragma unroll
    for (uint32_t j = 0; j < RW_PER_THREAD; ++j) {
        const float q = __ldg(query + worker_id() + j * MK_WORKERS);
#pragma unroll
        for (uint32_t s = 0; s < RW_MAX_STACK; ++s) {
            if (s < depth) {
                score[s] += q * (__ldcg(planes[s] + worker_id() + j * MK_WORKERS) * factor[s]);
            }
        }
    }
    rw_block_sum(score, scratch);
    // The softmax of the rows of the stack, in the order of the host form.
    float top = -INFINITY;
#pragma unroll
    for (uint32_t s = 0; s < RW_MAX_STACK; ++s) {
        if (s < depth) {
            score[s] *= scaling;
            top = fmaxf(top, score[s]);
        }
    }
    float weight[RW_MAX_STACK];
    float total = 0.0f;
#pragma unroll
    for (uint32_t s = 0; s < RW_MAX_STACK; ++s) {
        weight[s] = 0.0f;
        if (s < depth) {
            weight[s] = expf(score[s] - top);
            total += weight[s];
        }
    }
#pragma unroll
    for (uint32_t s = 0; s < RW_MAX_STACK; ++s) {
        weight[s] = weight[s] / total;
    }
    // Pass 2: the mixed row and the sum of its squares.
    float squares[1] = {0.0f};
#pragma unroll
    for (uint32_t j = 0; j < RW_PER_THREAD; ++j) {
        float acc = 0.0f;
#pragma unroll
        for (uint32_t s = 0; s < RW_MAX_STACK; ++s) {
            if (s < depth) {
                acc += weight[s] * (__ldcg(planes[s] + worker_id() + j * MK_WORKERS) * factor[s]);
            }
        }
        out[worker_id() + j * MK_WORKERS] = acc;
        squares[0] += acc * acc;
    }
    rw_block_sum(squares, scratch);
    if (worker_id() == 0) {
        *out_rf = rw_factor(squares[0], RW_HIDDEN);
    }
}

// OP_MIX: the attention residual of `n` queries over a stack of `k` rows, and the message mix of `kt` queries over a
// stack of `group_items` rows. Item `i` is one (query, row): the first `n * rows` items are the attention mix, in
// order of query then row, and the rest are the message mix. `a` = the outputs of the attention mix (f32, `n` x `rows`
// rows), `b` = their row factors, `c` = the outputs of the message mix (`kt` x `rows` rows), `e` = their row factors,
// `p0` = the scaling `2304^-0.5`. The table names the rows (RW_MIX_*).
__device__ __forceinline__ void rw_mix_dispatch(const MkTaskDescriptor& task, const MkTaskTable* table, uint32_t item,
                                                uint32_t queries, uint32_t depth, uint32_t message_queries,
                                                uint32_t message_depth) {
    const uint32_t rows = task.rows;
    if (worker_count() != MK_WORKERS || table == nullptr || dynamic_smem_bytes() < RW_SMEM_BYTES || rows == 0 ||
        queries + message_queries == 0 || task.items != rows * (queries + message_queries) ||
        (queries != 0 && (depth < 1 || depth > RW_MAX_STACK || table->ptr[RW_MIX_QUERIES] == 0 || (task.a & 15) != 0)) ||
        (message_queries != 0 &&
         (message_depth < 1 || message_depth > 2 || table->ptr[RW_MIX_MSG_QUERIES] == 0 || (task.c & 15) != 0)) ||
        !(task.p0 > 0.0f)) {
        __trap();
    }
    if (item < rows * queries) {
        const uint32_t q = item / rows;
        const uint32_t row = item % rows;
        rw_mix_item(table, RW_MIX_STACK, RW_MIX_STACK_RF, depth,
                    reinterpret_cast<const float*>(table->ptr[RW_MIX_QUERIES]) + static_cast<uint64_t>(q) * RW_HIDDEN, row,
                    task.p0, reinterpret_cast<float*>(task.a) + (static_cast<uint64_t>(q) * rows + row) * RW_HIDDEN,
                    reinterpret_cast<float*>(task.b) + q * rows + row);
    } else {
        const uint32_t j = item - rows * queries;
        const uint32_t q = j / rows;
        const uint32_t row = j % rows;
        rw_mix_item(table, RW_MIX_MSG, RW_MIX_MSG_RF, message_depth,
                    reinterpret_cast<const float*>(table->ptr[RW_MIX_MSG_QUERIES]) + static_cast<uint64_t>(q) * RW_HIDDEN,
                    row, task.p0, reinterpret_cast<float*>(task.c) + (static_cast<uint64_t>(q) * rows + row) * RW_HIDDEN,
                    reinterpret_cast<float*>(task.e) + q * rows + row);
    }
}

__device__ __forceinline__ void op_mix(const MkTaskDescriptor& task, const MkTaskTable* table, uint32_t item) {
    rw_mix_dispatch(task, table, item, task.n, task.k, task.kt, task.group_items);
}

// ---------------------------------------------------------------------------------------------------------------
// OP_GATE_DOWN and OP_GATE_UP: the message gates. They use the MMA helpers of matmul_bf16.cuh (read only).
// ---------------------------------------------------------------------------------------------------------------

// Two consecutive values of a row that an earlier task wrote, times the row factor of the row: a normed pair. A row
// that the pass does not have is zero. The load skips L1 (`__ldcg`): another block wrote the row.
__device__ __forceinline__ float2 rw_load_normed(const float* row, bool valid, float rf) {
    if (!valid) {
        return make_float2(0.0f, 0.0f);
    }
    const float2 v = __ldcg(reinterpret_cast<const float2*>(row));
    return make_float2(v.x * rf, v.y * rf);
}

__device__ __forceinline__ float2 rw_load_x(const float* row, bool valid) {
    return valid ? __ldcg(reinterpret_cast<const float2*>(row)) : make_float2(0.0f, 0.0f);
}

// The rows of one gate op: the row tiles of 16 rows run one after the other in an item. More rows trap.
constexpr uint32_t RW_GATE_MAX_ROWS = MM_MAX_ROWS;
constexpr uint32_t RW_GD_TILES = 4;    // tiles of 16 columns of the down matrix (64 columns)
constexpr uint32_t RW_GD_SLICES = 6;   // K slices of 768: 3 of the row `a_i`, then 3 of the message `m_i`
constexpr uint32_t RW_GD_KT = 768;
constexpr uint32_t RW_GD_ITEMS = RW_GD_TILES * RW_GD_SLICES;  // the items of one gate
constexpr uint32_t RW_GD_RANK = 64;
constexpr uint32_t RW_GD_COUNTERS = 16;  // words of `f` before the partials
constexpr uint32_t RW_GD_TREE_FLOATS = MM_WARPS * 2 * 32 * 4;
constexpr uint32_t RW_GD_SMEM_BYTES = RW_GD_TREE_FLOATS * 4 + 16;

// The slots of the task table of OP_GATE_DOWN, for the gates 0 to 2.
constexpr uint32_t RW_GD_A = 0;      // the rows `a_i` (f32, `rows` rows of 2304)
constexpr uint32_t RW_GD_M = 3;      // the messages `m_i`
constexpr uint32_t RW_GD_A_RF = 6;   // the row factors of `a_i`
constexpr uint32_t RW_GD_M_RF = 9;   // the row factors of `m_i`

// OP_GATE_DOWN: `g_i = down_i [norm(a_i), norm(m_i)]` for `n` gates (1 to 3), the norms with no weight. The input of
// the matmul is `a_i * rf` for the K values below 2304 and `m_i * rf` above, so the slice 0 to 2 read `a_i` and the
// slices 3 to 5 read `m_i`. The matrix is `[64, 4608]`, laid out by `gate_down_weights`: item `i` is the gate
// `i / 24`, the tile `(i % 24) / 6` and the slice `i % 6`, and `b` has the gates one after the other. `c` receives
// `g` (f32, `n` gates of `rows` rows of 64), `f` has 16 words of counters (one for each tile of a gate), then one
// partial of `rows * 16` floats for each item. The sum of a result is the order of OP_MATMUL_BF16: 3 terms of
// each x, a warp in order of k, the tree of the 8 warps, then the slices in order. `rows` is 1 to 512: an item
// loads its weights once and runs the passes of 8 rows one after the other.
__device__ __forceinline__ void op_gate_down(const MkTaskDescriptor& task, const MkTaskTable* table, uint32_t item) {
    const uint32_t rows = task.rows;
    const uint32_t gates = task.n;
    if (worker_count() != MK_WORKERS || table == nullptr || rows == 0 || rows > RW_GATE_MAX_ROWS || gates == 0 || gates > 3 ||
        task.items != gates * RW_GD_ITEMS || task.k != 2 * RW_HIDDEN || task.kt != RW_GD_KT ||
        task.group_items != RW_GD_SLICES || task.item_bytes != MM_TILE * RW_GD_KT * 2 ||
        dynamic_smem_bytes() < RW_GD_SMEM_BYTES || (task.b & 15) != 0 || (task.c & 3) != 0 || (task.f & 3) != 0) {
        __trap();
    }
    for (uint32_t i = 0; i < gates; ++i) {
        if (table->ptr[RW_GD_A + i] == 0 || table->ptr[RW_GD_M + i] == 0 || table->ptr[RW_GD_A_RF + i] == 0 ||
            table->ptr[RW_GD_M_RF + i] == 0 || (table->ptr[RW_GD_A + i] & 7) != 0 || (table->ptr[RW_GD_M + i] & 7) != 0) {
            __trap();
        }
    }
    float* tree = reinterpret_cast<float*>(mk_smem);
    uint32_t* merge_flag = reinterpret_cast<uint32_t*>(mk_smem + RW_GD_TREE_FLOATS * 4);

    const uint32_t gate = item / RW_GD_ITEMS;
    const uint32_t tile = (item % RW_GD_ITEMS) / RW_GD_SLICES;
    const uint32_t slice = item % RW_GD_SLICES;
    const uint32_t warp = worker_id() >> 5;
    const uint32_t lane = worker_id() & 31;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3;
    const uint8_t* weights = reinterpret_cast<const uint8_t*>(task.b);
    const uint64_t next = mk_next_item();
    if (worker_id() == 0 && next < task.items) {
        bulk_prefetch_l2(weights + next * task.item_bytes, task.item_bytes);
    }

    // The slices 0 to 2 are the row `a_i`, and 3 to 5 are the message `m_i`.
    const bool from_message = slice >= RW_GD_SLICES / 2;
    // The row `g` of the tile 0 at this thread's first K value, and the row factor of that row.
    const float* const column0 =
        reinterpret_cast<const float*>(table->ptr[(from_message ? RW_GD_M : RW_GD_A) + gate]) +
        static_cast<uint64_t>(g) * RW_HIDDEN + (slice % (RW_GD_SLICES / 2)) * RW_GD_KT + warp * (RW_GD_KT / MM_WARPS) + 2 * t;
    const float* const factor0 =
        reinterpret_cast<const float*>(table->ptr[(from_message ? RW_GD_M_RF : RW_GD_A_RF) + gate]) + g;

    constexpr uint32_t steps_per_warp = RW_GD_KT / (MM_WARPS * MM_K_STEP);
    static_assert(steps_per_warp <= MM_BATCH, "the A fragments of an item stay in registers for all the row tiles");
    const uint8_t* mine = weights + static_cast<uint64_t>(item) * task.item_bytes + (warp * steps_per_warp * 32 + lane) * 16;

    // The weights are read once, and each pass of 8 rows (one n8 tile of the MMA) reuses them. A pass of 8 rows holds
    // half the registers of a pass of 16, and the kernel has no room for more. The bits do not change: a column of the
    // MMA does not depend on the other columns.
    uint4 a[steps_per_warp];
#pragma unroll
    for (uint32_t j = 0; j < steps_per_warp; ++j) {
        a[j] = ld_global_nc_v4(mine + static_cast<uint64_t>(j) * 512);
    }
    for (uint32_t base = 0; base < rows; base += 8) {
        const uint32_t in_pass = rows - base < 8 ? rows - base : 8;
        const bool valid = g < in_pass;
        const float rf = valid ? __ldcg(factor0 + base) : 0.0f;
        const float* row = column0 + static_cast<uint64_t>(base) * RW_HIDDEN;

        float acc[4] = {};
#pragma unroll
        for (uint32_t j = 0; j < steps_per_warp; ++j) {
            const uint32_t k0 = j * MM_K_STEP;
            mm_step(acc, a[j], rw_load_normed(row + k0, valid, rf), rw_load_normed(row + k0 + 8, valid, rf));
        }

        reinterpret_cast<float4*>(tree)[(warp * 2) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        worker_sync();
        // The results 0 to 127 of the tree are the tile of 8 rows: result i is the token `2 ((i >> 2) & 3) + (i & 1)`
        // and the column `((i >> 2) & 31) / 4 + 8 ((i >> 1) & 1)`.
        const uint32_t i = worker_id();
        const uint32_t token = 2 * ((i >> 2) & 3) + (i & 1);
        if (i < 128 && token < in_pass) {
            const float p01 = tree[i] + tree[256 + i];
            const float p23 = tree[512 + i] + tree[768 + i];
            const float p45 = tree[1024 + i] + tree[1280 + i];
            const float p67 = tree[1536 + i] + tree[1792 + i];
            const uint32_t column = ((i >> 2) & 31) / 4 + 8 * ((i >> 1) & 1);
            __stcg(reinterpret_cast<float*>(task.f) + RW_GD_COUNTERS + item * (static_cast<uint64_t>(rows) * MM_TILE) +
                       (base + token) * MM_TILE + column,
                   (p01 + p23) + (p45 + p67));
        }
        // The next pass writes the tree again.
        worker_sync();
    }
    worker_sync();
    if (worker_id() == 0) {
        *merge_flag = merge_arrive(reinterpret_cast<uint32_t*>(task.f) + gate * RW_GD_TILES + tile, RW_GD_SLICES) ? 1u : 0u;
    }
    worker_sync();
    if (*merge_flag != 0) {
        const uint64_t partial_floats = static_cast<uint64_t>(rows) * MM_TILE;
        const float* partials = reinterpret_cast<const float*>(task.f) + RW_GD_COUNTERS;
        for (uint64_t r = worker_id(); r < partial_floats; r += MK_WORKERS) {
            const float* mine_partials =
                partials + static_cast<uint64_t>(gate * RW_GD_ITEMS + tile * RW_GD_SLICES) * partial_floats + r;
            float sum = __ldcg(mine_partials);
            for (uint32_t s = 1; s < RW_GD_SLICES; ++s) {
                sum += __ldcg(mine_partials + s * partial_floats);
            }
            reinterpret_cast<float*>(task.c)[(static_cast<uint64_t>(gate) * rows + r / MM_TILE) * RW_GD_RANK +
                                             tile * MM_TILE + (r % MM_TILE)] = sum;
        }
    }
}


constexpr uint32_t RW_GU_TILES = RW_HIDDEN / 64;   // 36 items for each gate: 64 channels each
constexpr uint32_t RW_GU_ITEM_BYTES = MM_WARPS * 4 * 512;
constexpr uint32_t RW_GU_COUNTERS = 4;  // words of `f` before the partials

// The slots of the task table of OP_GATE_UP, for the gates 0 to 2.
constexpr uint32_t RW_GU_A = 0;       // the rows `a_i` (f32)
constexpr uint32_t RW_GU_M = 3;       // the messages `m_i`
constexpr uint32_t RW_GU_U = 6;       // the outputs `u_i` (f32, `rows` rows of 2304)
constexpr uint32_t RW_GU_U_RF = 9;    // the row factors of `u_i`
constexpr uint32_t RW_GU_NORM = 12;   // the weight of the norm of `h_e` (f32, 2304), with FLAG_NORM

// The sum of 8 values of a shared array in the fixed tree of `rw_block_sum`.
__device__ __forceinline__ float rw_tree8(const float* s) {
    return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}

// OP_GATE_UP: `u_i = (1 - tanh(F g_i)) * a_i + tanh(G g_i) * m_i` for `n` gates (1 to 3), then the row factor of `u_i`.
// `a` = `g` (f32, `n` gates of `rows` rows of 64: the output of OP_GATE_DOWN), `b` = the weights of `repack_gate_up`,
// one gate after the other. K is 64, so an item has no K split: item `i` is the gate `i / 36` and the 64 channels
// `64 (i % 36)` and up, 8 for each warp. The MMA tile of a warp has the forget row of a channel at the row `g` and the
// gain row of the same channel at the row `g + 8`, so a lane holds both in one result. `f` has 4 words of counters
// (one for each gate), then one partial of `rows` floats for each item. `rows` is 1 to 512: an item loads its weights
// once and runs the row tiles of 16 rows one after the other. The last item of a gate is the row finisher:
// it adds the 36 partials in order and writes the row factors. With FLAG_NORM (one gate only) it also writes
// `h_e = w * (u * rf)` to `c`, with `w` from the slot RW_GU_NORM, and `h_e` is the input of the router.
//
// The norm items. A task with FLAG_NORM can have `ceil(rows / MK_GATE_UP_NORM_ROWS)` items after the 36 of its gate.
// Then the row finisher writes the row factors only, and it counts 1 in the word 1 of `f`. The norm item `36 + j` waits
// for that word, and it writes `h_e` for the rows `j * N` to `min((j + 1) * N, rows) - 1` (`N` =
// MK_GATE_UP_NORM_ROWS), so all the blocks share the rows. It cannot deadlock: the interpreter gives out the items in
// order, so a block holds each of the 36 items of the gate, which never wait, before any block holds a norm item. The
// norm items count themselves in the word 2, and the one that arrives last sets the word 1 back to 0: every other norm
// item has read it by then. A task with FLAG_NORM has one gate, so the words 1 and 2 are free. Each value of `h_e`
// has the operations of the one-block form, so the bits are the same. Such a task has `item_bytes` 0: the interpreter
// would prefetch the first item of each block from it, and a block whose first item is a norm item has no weights.
__device__ __forceinline__ void gu_norm_item(const MkTaskDescriptor& task, const MkTaskTable* table, uint32_t j, uint32_t norm_items) {
    uint32_t* counters = reinterpret_cast<uint32_t*>(task.f);
    if (worker_id() == 0) {
        // The wait may depend only on items that never wait: the 36 items of the gate.
        uint64_t polls = 0;
        while (ld_acquire_gpu_u32(counters + 1) == 0) {
            if (++polls >= MK_SPIN_LIMIT) {
                __trap();
            }
        }
    }
    worker_sync();
    const float* urow = reinterpret_cast<const float*>(table->ptr[RW_GU_U]);
    const float* factors = reinterpret_cast<const float*>(table->ptr[RW_GU_U_RF]);
    const float* w = reinterpret_cast<const float*>(table->ptr[RW_GU_NORM]);
    float* out = reinterpret_cast<float*>(task.c);
    const uint32_t first = j * MK_GATE_UP_NORM_ROWS;
    const uint32_t end = first + MK_GATE_UP_NORM_ROWS < task.rows ? first + MK_GATE_UP_NORM_ROWS : task.rows;
    for (uint32_t e = first * RW_HIDDEN + worker_id(); e < end * RW_HIDDEN; e += MK_WORKERS) {
        out[e] = __ldg(w + e % RW_HIDDEN) * (__ldcg(urow + e) * __ldcg(factors + e / RW_HIDDEN));
    }
    worker_sync();
    // The last norm item sets the word of the row factors back to 0 (the rule of `om_finisher_item`).
    if (worker_id() == 0 && merge_arrive(counters + 2, norm_items)) {
        asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(counters + 1), "r"(0u) : "memory");
    }
}

__device__ __forceinline__ void op_gate_up(const MkTaskDescriptor& task, const MkTaskTable* table, uint32_t item) {
    const uint32_t rows = task.rows;
    const uint32_t gates = task.n;
    const bool norm = (task.flags & FLAG_NORM) != 0;
    const uint32_t norm_items = (rows + MK_GATE_UP_NORM_ROWS - 1) / MK_GATE_UP_NORM_ROWS;
    const bool spread = norm && task.items == RW_GU_TILES + norm_items;
    if (worker_count() != MK_WORKERS || table == nullptr || rows == 0 || rows > RW_GATE_MAX_ROWS || gates == 0 || gates > 3 ||
        (task.items != gates * RW_GU_TILES && !spread) || task.k != RW_GD_RANK ||
        task.item_bytes != (spread ? 0u : RW_GU_ITEM_BYTES) ||
        (task.flags & ~FLAG_NORM) != 0 || (norm && (gates != 1 || table->ptr[RW_GU_NORM] == 0 || (task.c & 3) != 0)) ||
        dynamic_smem_bytes() < RW_SMEM_BYTES || (task.a & 7) != 0 || (task.b & 15) != 0 || (task.f & 3) != 0) {
        __trap();
    }
    for (uint32_t i = 0; i < gates; ++i) {
        if (table->ptr[RW_GU_A + i] == 0 || table->ptr[RW_GU_M + i] == 0 || table->ptr[RW_GU_U + i] == 0 ||
            table->ptr[RW_GU_U_RF + i] == 0) {
            __trap();
        }
    }
    if (item >= gates * RW_GU_TILES) {
        gu_norm_item(task, table, item - RW_GU_TILES, norm_items);
        return;
    }
    float* scratch = reinterpret_cast<float*>(mk_smem);
    uint32_t* flag = reinterpret_cast<uint32_t*>(mk_smem + RW_SUM_FLOATS * 4);

    const uint32_t gate = item / RW_GU_TILES;
    const uint32_t tile = item % RW_GU_TILES;
    const uint32_t warp = worker_id() >> 5;
    const uint32_t lane = worker_id() & 31;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3;
    const uint8_t* weights = reinterpret_cast<const uint8_t*>(task.b);
    const uint64_t next = mk_next_item();
    // A norm item has no weights to prefetch.
    if (worker_id() == 0 && next < gates * RW_GU_TILES) {
        bulk_prefetch_l2(weights + next * RW_GU_ITEM_BYTES, RW_GU_ITEM_BYTES);
    }
    const uint8_t* mine = weights + static_cast<uint64_t>(item) * RW_GU_ITEM_BYTES + (warp * 4 * 32 + lane) * 16;
    const float* gin = reinterpret_cast<const float*>(task.a) + static_cast<uint64_t>(gate) * rows * RW_GD_RANK;

    const uint32_t channel = tile * 64 + warp * 8 + g;
    uint4 a[4];
#pragma unroll
    for (uint32_t s = 0; s < 4; ++s) {
        a[s] = ld_global_nc_v4(mine + s * 512);
    }

    // The weights are read once, and each row tile of 16 rows reuses them.
    const uint32_t row_tiles = (rows + MM_ROW_TILE - 1) / MM_ROW_TILE;
    for (uint32_t rt = 0; rt < row_tiles; ++rt) {
        const uint32_t base = rt * MM_ROW_TILE;
        const uint32_t in_tile = rows - base < MM_ROW_TILE ? rows - base : MM_ROW_TILE;
        const bool two_tiles = in_tile > 8;
        const bool valid0 = g < in_tile;
        const bool valid1 = g + 8 < in_tile;
        const float* row0 = gin + static_cast<uint64_t>(base + g) * RW_GD_RANK + 2 * t;
        const float* row1 = row0 + 8 * RW_GD_RANK;
        float acc[2][4] = {};
#pragma unroll
        for (uint32_t s = 0; s < 4; ++s) {
            const uint32_t k0 = s * MM_K_STEP;
            mm_step(acc[0], a[s], rw_load_x(row0 + k0, valid0), rw_load_x(row0 + k0 + 8, valid0));
            if (two_tiles) {
                mm_step(acc[1], a[s], rw_load_x(row1 + k0, valid1), rw_load_x(row1 + k0 + 8, valid1));
            }
        }

        // The result of a lane: channel `channel`, the tokens `8 h + 2 t + c` of the tile. The forget is `acc[h][c]`
        // and the gain is `acc[h][2 + c]`.
        float squares[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t h = 0; h < 2; ++h) {
#pragma unroll
            for (uint32_t c = 0; c < 2; ++c) {
                const uint32_t token = h * 8 + 2 * t + c;
                if (token < in_tile) {
                    const float forget = tanhf(acc[h][c]);
                    const float gain = tanhf(acc[h][2 + c]);
                    const uint64_t at = static_cast<uint64_t>(base + token) * RW_HIDDEN + channel;
                    const float u = (1.0f - forget) * __ldcg(reinterpret_cast<const float*>(table->ptr[RW_GU_A + gate]) + at) +
                                    gain * __ldcg(reinterpret_cast<const float*>(table->ptr[RW_GU_M + gate]) + at);
                    __stcg(reinterpret_cast<float*>(table->ptr[RW_GU_U + gate]) + at, u);
                    squares[h * 2 + c] = u * u;
                }
            }
        }
        // The sum over the 8 channels of a warp (the lanes with the same `t`), then over the 8 warps.
#pragma unroll
        for (uint32_t k = 0; k < 4; ++k) {
#pragma unroll
            for (uint32_t offset = 16; offset >= 4; offset >>= 1) {
                squares[k] += __shfl_xor_sync(0xFFFFFFFFu, squares[k], offset);
            }
            if (g == 0) {
                scratch[(k / 2 * 8 + 2 * t + k % 2) * RW_WARPS + warp] = squares[k];
            }
        }
        worker_sync();
        if (worker_id() < in_tile) {
            __stcg(reinterpret_cast<float*>(task.f) + RW_GU_COUNTERS + static_cast<uint64_t>(item) * rows + base + worker_id(),
                   rw_tree8(scratch + worker_id() * RW_WARPS));
        }
        // The next row tile writes the scratch again.
        worker_sync();
    }
    if (!rw_finisher_arrive(reinterpret_cast<uint32_t*>(task.f) + gate, RW_GU_TILES, flag)) {
        return;
    }
    // The last item of the gate does the work of the whole row.
    const float* partials = reinterpret_cast<const float*>(task.f) + RW_GU_COUNTERS;
    const float* urow = reinterpret_cast<const float*>(table->ptr[RW_GU_U + gate]);
    float* factors = reinterpret_cast<float*>(table->ptr[RW_GU_U_RF + gate]);
    for (uint32_t r = worker_id(); r < rows; r += MK_WORKERS) {
        const float total =
            rw_ordered_sum(partials + static_cast<uint64_t>(gate) * RW_GU_TILES * rows + r, RW_GU_TILES, rows);
        __stcg(factors + r, rw_factor(total, RW_HIDDEN));
    }
    if (spread) {
        // The norm items write `h_e`. The barrier orders the stores of the row factors before the release add of
        // worker 0, which publishes them and `u` to the norm items.
        worker_sync();
        if (worker_id() == 0) {
            red_release_gpu_add_u32(reinterpret_cast<uint32_t*>(task.f) + 1, 1);
        }
        return;
    }
    if (norm) {
        worker_sync();
        const float* w = reinterpret_cast<const float*>(table->ptr[RW_GU_NORM]);
        float* out = reinterpret_cast<float*>(task.c);
        for (uint32_t e = worker_id(); e < rows * RW_HIDDEN; e += MK_WORKERS) {
            out[e] = __ldg(w + e % RW_HIDDEN) * (__ldcg(urow + e) * __ldcg(factors + e / RW_HIDDEN));
        }
    }
}

// OP_MIX_OUT: the output residual: one query over the stack of `k` rows (the 4 planes and the row of the last run). It
// is OP_MIX with `n` = 1 and no message mix. `a` = the mixed rows and `b` = their row factors, for the norm of the head.
__device__ __forceinline__ void op_mix_out(const MkTaskDescriptor& task, const MkTaskTable* table, uint32_t item) {
    if (task.n != 1 || task.kt != 0) {
        __trap();
    }
    rw_mix_dispatch(task, table, item, 1, task.k, 0, 0);
}
