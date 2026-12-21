# Research: the next passes of Inkling 2 on the GB10

This doc lists the ways to make the GB10 engine of Inkling 2 Mini faster or more able. It is research. Each item is
a proposal until @tobert decides it. A later session takes one item, measures it first, and then builds it.

Decided 2026-11-27: the order of the last section stands, and the drafts of the MTP head (D1) no longer wait. The
engine finds its own design for each item. The GB10 ends at its memory bandwidth, so the items that cut bytes for
each token count most.

The engine is `nagaya-mk-inkling2-sm121`, on the interpreter `nagaya-mk-cuda`. Milestone 37 of `docs/milestones.md`
built it. Its "tuning list" holds the gaps that the card gates found. This doc adds a measure of a prefill block,
the ideas of another engine, and an order.

Each item gives four things:

- the fact, with its source;
- the idea;
- the gain, as an estimate from the fact;
- the first measure, which a session makes before it writes code.

An item also says whether it moves bits. An item that moves bits changes the engine identity.

## The measure of 2026-11-27

The test `cuda_pass_profile` of the engine crate printed these times. The build was a release build of `234eb511`,
with the profile cubin, an `f32` cache and 3 cycles. The context was short: at most 1,024 positions.

| call | time | tokens each second |
|---|---:|---:|
| a decode step of 1 row | 27.3 ms | 36.6 |
| a block of 16 rows | 68.4 ms | 234 |
| a block of 512 rows, at position 512 | 733 ms | 699 |

The profile cubin adds about 0.8 ms to a decode step. The binding gives 26.5 to 26.7 ms with no profile
(`docs/engine-abi.md`, "The pass as built").

The times of each op, in ms for the whole call. A call has 48 runs:

| op | 1 row | 16 rows | 512 rows | share at 512 rows |
|---|---:|---:|---:|---:|
| `OUT_MIX` | 3.35 | 6.98 | 191.9 | 26% |
| `UP`, NVFP4 (44 runs) | 5.18 | 25.04 | 157.9 | 22% |
| `DOWN`, NVFP4 (44 runs) | 3.18 | 11.97 | 128.2 | 17% |
| `PROJ` | 7.69 | 9.69 | 81.4 | 11% |
| `ATTN` | 0.78 | 1.05 | 59.7 | 8% |
| `UP`, MXFP8 (4 runs) | 0.78 | 3.61 | 26.2 | 4% |
| `DOWN`, MXFP8 (4 runs) | 0.44 | 1.71 | 16.7 | 2% |
| the four gate ops | 0.85 | 1.90 | 42.3 | 6% |
| `ROUTE` | 0.71 | 1.16 | 12.3 | 2% |
| `MIX` | 0.22 | 0.44 | 8.9 | 1% |
| `QUANT` | 0.31 | 0.32 | 3.3 | 0.5% |
| `HEAD` (one row of logits) | 4.00 | 4.14 | 4.0 | 0.5% |
| sum | 27.5 | 68.0 | 733.0 | |

What the table says:

- A decode step at 1 row is near its floor. The weights of a step are 5.49 GB, which take 21.8 ms at 252 GB/s. The
  step is at 80% of that rate. No change of an op can give more than 25%.
- A block of 512 rows is far from its floor. The next section gives the floor: about 190 ms.
- The experts take 45% of a block, and `OUT_MIX` takes 26%. These two are the first work of a prefill.

## The measure of 2026-11-29

A lane of 2026-11-28 and 2026-11-29 (branch `gb10-prefill`) took the block of a prefill. The same test printed
these times, with the profile cubins, an `f32` cache, 3 cycles and at most 1,024 positions. No bit moved.

| call | 2026-11-27, `b657db49` | 2026-11-29 | tokens each second |
|---|---:|---:|---:|
| a decode step of 1 row | 27.6 ms | 27.4 ms | 36.5 |
| a block of 16 rows | 65.9 ms | 65.8 ms | 243 |
| a block of 512 rows, at position 512 | 620.8 ms | 405.8 ms | 1,262 |

The times of each op of the block of 512 rows, in ms for the whole call:

| op | `b657db49` | 2026-11-29 | what changed |
|---|---:|---:|---|
| `UP`, NVFP4 (44 runs) | 157.9 | 92.2 | the block form: the rows and the facts of a pair staged, runs of 3 pairs |
| `DOWN`, NVFP4 (44 runs) | 131.4 | 63.1 | the block form: 16 rows in a pass, the stage, finisher items |
| `UP` and `DOWN`, MXFP8 (4 runs each) | 43.1 | 23.3 | the same |
| `OUT_MIX` | 74.0 | 30.7 | the split form: a block-form matmul task (21.7), then the rest (9.0) |
| `PROJ` | 82.9 | 80.2 | nothing (the two measures differ by the noise of a run) |
| `ATTN` | 59.6 | 57.5 | nothing |
| the four gate ops | 43.4 | 28.5 | the norm items of `GATE_UP_e` (20.9 to 4.9) |
| `ROUTE`, `MIX`, `QUANT`, `HEAD` | 28.7 | 30.2 | nothing |
| sum | 620.9 | 405.7 | |

The same block on PG-19 text, with the cubins that an engine loads (no profile), after 1,024 positions, as the
median of 5 calls (`the_time_of_a_block_of_many_rows` of `cuda_block_cost`):

| rows | `f32` cache | tokens each second | `e4m3` cache | tokens each second |
|---:|---:|---:|---:|---:|
| 17 | 76.3 ms | 223 | 76.9 ms | 221 |
| 64 | 121.2 ms | 528 | 119.7 ms | 535 |
| 128 | 169.6 ms | 755 | 167.7 ms | 763 |
| 256 | 257.8 ms | 993 | 249.0 ms | 1,028 |
| 512 | 428.2 ms | 1,196 | 417.0 ms | 1,228 |

Two runs of this report differed by up to 4% in a cell before the last change. The same blocks of 512 rows in the
first cubin take about 590 ms.

A decode step of 1 row takes 25.7 to 26.2 ms with those cubins (38.2 to 38.9 tokens each second, 3 runs of
`cuda_pass_cache` with each cache format), and 16 rows give 225 to 229 tokens each second. The commit before the
lane, `b657db49`, measured the same night in the same way: 25.8 to 26.5 ms, and 225 to 229 tokens each second at
16 rows. So the lane did not move a decode step.

Through the service (2026-11-29, the build of `e4b8f71a`, the profile of the DGX Spark with its `f32` cache, one
request at a time): a generation with a PG-19 text as its prompt and 1 token of reply, as the wall time of the
whole request. It holds the tokenizer, the HTTP call and the decode step.

| prompt tokens | wall | tokens each second |
|---:|---:|---:|
| 1,968 | 1.97 s | 999 |
| 4,268 | 4.00 s | 1,068 |
| 4,346 | 3.99 s | 1,091 |
| 8,440 | 7.71 s | 1,094 |
| 17,064 | 16.49 s | 1,035 |
| 17,143 | 16.41 s | 1,045 |
| 27,167 | 27.79 s | 977 |
| 35,291 | 38.08 s | 927 |

The rate falls with the length of the prompt because the 8 full runs of a block read each position before it,
and their MMAs bound that work (below). So a prompt of 4,000 to 17,000 tokens runs above 1,000 tokens each second,
and a prompt of 27,000 tokens or more runs below it. P7 is the item for that cost. An `e4m3` or a `bf16` cache
halves the MMAs of a full run (3 for each product tile against 6): a block of 512 rows at 16,384 positions took
506 ms with `e4m3` and 544 ms with `f32`. The cache format is a choice of the profile, and it moves bits.

The engine alone, with no service (`the_time_of_a_prefill_of_a_whole_prompt` of `cuda_block_cost`, the same
build): a whole prompt of PG-19 text in blocks of 512 rows from position 0, in tokens each second, and the time
of its last block with the `f32` cache.

| prompt tokens | `f32` | `bf16` | `e4m3` | the last block, `f32` |
|---:|---:|---:|---:|---:|
| 2,048 | 1,236 | 1,252 | 1,265 | 432 ms |
| 4,096 | 1,192 | 1,217 | 1,224 | 452 ms |
| 16,384 | 1,050 | 1,095 | 1,099 | 558 ms |
| 27,136 | 954 | 1,009 | 1,014 | 659 ms |
| 35,328 | 889 | 953 | 959 | 732 ms |

A block costs about 8.6 ms more for each 1,000 positions before it, in each format. So no change of the other ops
holds a rate at every length: the rate of a prompt of 131,072 tokens is set by the full runs alone. The service
adds about 0.2 s to a request (999 tokens each second at 1,968 tokens against 1,236 here).

What the lane measured about a block of many rows:

- **The kernel of 288 threads has 168 registers because of one partition.** Its 9 warps put 3 in one of the 4
  register partitions of a multiprocessor. A kernel in blocks of 256 threads puts 2 warps in each, and `ptxas` gives
  it up to 255 registers. In that shape a decode step of 1 row takes 30.8 ms against 27.6 ms, because the producer
  warp is gone. Thus the engine has two cubins: the first runs a call of 16 rows or fewer, and the block cubin runs
  a call of more rows ("The register structure" of the binding).
- **The expert ops of a block are not bound by DRAM.** A second pass over a tile that the block had just read
  took the time of the first.
- **They are not bound by the latency of one load.** With the weights of 4 groups in flight (`cp.async` into shared
  memory), a pass took the same time. With the weights of 6 groups in registers before their MMAs, `UP` gained 5%
  and `DOWN` lost 4%.
- **`cp.async` of 16 bytes is not a way to more loads in flight.** A chunk of about 20 of them took 1.9 us for
  each warp: the instructions cost more than the latency that they hide.
- **A load from L2 takes about a microsecond, and a pass paid many that were the same for each tile.** The rows of
  x, read by each of the 4 warps of a half for each of the 36 tiles. The expert, the count and the row numbers of
  the pair, before the first weight. The slot, the route weight and the amax of each token, in the epilogue. The
  pair of the next item, in the lead lane of each warp, for the prefetch. An item now loads each of these once.
- **What was left in `UP` was the weights.** Worker 0 still waited 0.6 ms of a run at the join for the slowest
  warp. A pass read 83 KB of weights for 16 rows, and a pair of the same expert read them again. At 512 rows on a
  text that repeats, about 305 pairs read the weights of about 90 experts.
- **The finishers of the tiles of `DOWN` were a tail.** The block that arrived last at a tile ran its finisher,
  and the blocks with the last items of a task ran theirs one after the other. With one finisher item for each
  tile, which waits for the pairs of its tile, the blocks share them: `DOWN` of NVFP4 takes 1.43 ms a run (was
  1.73).
- **The attention of a block at depth is bound by its MMAs.** A step of 4 tiles of 16 keys for each pair of
  barriers, with the softmax still tile by tile (the same bits, 240 registers), did not help: a block of 512 rows
  at 16,384 positions took 520 ms with `e4m3` and 552 ms with `f32`, against 506 and 544. The rule of the `f32`
  trunk gives 3 MMAs for each product tile with an `e4m3` or a `bf16` cache and 6 with an `f32` cache. So the cost
  of P7 is the count of the MMAs, and fewer barriers or more loads in flight do not cut it.
- **Each part of a full run at depth is arithmetic.** Clocks in the block of 512 rows at 16,384 positions gave,
  for the 8 full runs of the block with the `f32` cache: the scores 37 ms, the softmax 42 ms, the output 41 ms and
  the two barriers 15 ms. With `e4m3`: 23, 43, 29 and 15 ms. The softmax does not read the cache: each of its 256
  threads takes one row and one key, with two exponentials and eight shuffles for each tile of 16 keys. So no wait
  is left to take out of a full run, and a faster one needs less work for each key: several row tiles for one read
  and one split of the keys (P7), or fewer keys (L2).
  Two smaller changes with the same bits were measured on a prompt of 35,328 tokens and not taken: no exponential
  for the factor of a tile that does not raise the maximum of its row (879 tokens each second against 889), and
  that with 2 tiles for each pair of barriers (862).
- **The tails that are left in a block of 512 rows.** For each task, the time from the end of the median block to
  the end of the last block (the profile times of each block, 2026-11-29): `UP` 343 us of a span of 2,251,
  `ROUTE` 187 us of 274, `GATE_UP` 137 us of 454, `GATE_DOWN` 99 us of 349, and 60 us or less for each other op.
  Together about 30 ms of a block. In `UP` the last item of a pair quantizes its rows one after the other, with
  the barriers of a block for each row. In `ROUTE` one block builds the list of pairs, and the thread of an expert
  walks its rows alone. With all of these gone, a prompt of 27,136 tokens would run at about 995 tokens each second
  with the `f32` cache. Measured and not taken: a quantizer of the finisher of `UP` where each warp takes a row by
  itself, with the same bits, gave 91.6 ms for the 44 runs of `UP` against 92.2. So the rows of the quantizer are
  not the tail of `UP`, and its cause is not known.
- **A run of pairs reads the weights of a tile once.** The pairs of an expert are next to each other in the list.
  An item of the first pair of each 3 pairs of an expert (2 for MXFP8) runs the tiles of all of them, up to 48
  columns in a pass. `UP` of NVFP4 takes 2.09 ms a run (was 2.48). The same for `DOWN` was slower: its weights are
  half of those of `UP`, and the other costs of a pass grow with the columns (79, 81 and 84 ms of a block for runs
  of 1, 2 and 4 pairs).

## The prefill

### What another engine does

`erisinky` is an engine of Inkling 2 Mini in Rust and Metal, for Apple silicon
(<https://github.com/Eriskii/erisinky>, read at commit `0e8c39d`). Its license is GPL-3.0-or-later. We read it to
learn, and we copy no code from it.

Its README gives 2,200 tokens each second for a prompt of 2,394 tokens on an M5 Pro. It gives 63 tokens each second
for a decode step. Its weights are Q4_K, about 3.2 GB for each token, and its activations are `fp16`. Thus its decode
number does not compare with ours. Its prefill number does: our block of 512 rows gives 699 tokens each second on a
GPU with more tensor throughput.

The parts of its prefill that matter here:

- **One batch for the prompt.** A block has up to 4,096 tokens. Our largest block has 512 rows (`MAX_ROWS`,
  `crates/nagaya-mk-cuda/src/attn.rs:31`).
- **The experts by tile.** A counting sort on the GPU puts the pairs of a token and an expert in the order of the
  expert. Then each expert runs its tokens as tiles of a GEMM, and the weight tile stays on the chip.
- **Epilogues in registers.** The activation, the route weight and the gates run on the accumulators of the GEMM.
- **A tail on the last layer.** Only the last 8 rows of a block run the attention and the experts of the last run.
  The keys and the values of that run still cover each row.
- **Memory by demand.** The cache of the full runs grows in steps of 64 positions. The activation arena of a prefill
  exists only while a prefill runs.

### The floor of a block

A block of 512 rows picks each of the 128 experts in each run. Thus it reads all the weights once: about 33 GB with
the head, which take 131 ms at 252 GB/s. The bytes do not grow with the rows.

The MMA work grows with the rows. One row needs about 290 MFLOP in each run. The dense matmuls take 161 of them,
with the three terms of design rule 9, and the experts take 127. That is 13.9 GFLOP for each row. The tensor cores
give 126 TFLOP/s in `bf16`, so the MMA bound is about 9,000 rows each second with no attention.

| rows of a block | bytes | MMA | floor | tokens each second |
|---:|---:|---:|---:|---:|
| 512 | 131 ms | 57 ms | about 190 ms | 2,700 |
| 2,048 | 131 ms | 228 ms | about 360 ms | 5,700 |

These floors are estimates from counts, with no attention and no epilogue. A fair target is half of each floor:
1,300 tokens each second at 512 rows, and 2,800 at 2,048 rows.

### P1. The finisher of `OUT_MIX` runs the rows one after another

- Fact: `OUT_MIX` takes 4.0 ms for each run at 512 rows, and 192 ms of a block. One block of threads mixes every
  row, in order (`crates/nagaya-mk-cuda/kernels/ops_out_mix.cuh:22`). The matmul part needs about 0.13 ms.
- Idea: give the rows to all SMs, in chunks. A chunk needs only the 3 rows before it for the state of the
  convolution. The finisher of `DOWN` runs chunks of 64 rows in this way.
- Gain: about 185 ms of 733 ms.
- Bits: no change. Each row keeps its sums.
- First measure: the time of the finisher alone at 512 rows, from the profile clocks of its block.
- Done (2026-11-27): finisher items of 2 rows each, after the 576 matmul items. `OUT_MIX` at 512 rows takes 1.53 ms
  (was 4.01), and a block of 512 rows takes 615 ms (was 735): 832 tokens each second. 1 row is unchanged; no bits
  moved. The tile phase (about 1.4 ms at 512 rows) is the next part: the matmul, the merge of the 4 slices and the
  convolution.
- Done (2026-11-29): the split form. A block of 28 rows or more runs the matmul as a block-form matmul task, and
  `OUT_MIX` then has items for the convolution and the finisher. The two tasks take 0.64 ms a run at 512 rows.

### P2. The experts of a block read each weight tile many times

- Fact: `UP` and `DOWN` take 329 ms of a block. A pair holds at most 16 rows of one expert
  (`crates/nagaya-mk-cuda/src/protocol.rs:207`). At 512 rows an expert has about 32 rows, thus two pairs or more.
  Each pair reads the weights of its expert again. A pair of 9 to 16 rows reads them two times.
- Fact: the bytes of a run take 2.0 ms at the peak rate, for NVFP4. `UP` and `DOWN` take 6.5 ms together.
- Idea: a block form of the expert ops, as the dense matmul has. One item holds one weight tile and loops over each
  row tile of its expert. The weight tile comes from memory once and stays in shared memory.
- Gain: about 200 ms of 733 ms, if the ops reach 90% of the peak rate.
- Bits: no change, if each chain keeps the order of the decode form. The block form of the dense matmul kept it.
- First measure: the count of pairs and the bytes read in a block of 512 rows, against the bytes of the weights.
- Measured (2026-11-27): at 512 rows about 305 pairs and 556 passes read the weights of a run about 4.4 times. The
  route is skewed: 84 to 93 of 128 experts get rows, and the hottest gets 400 to 480 of 512 (on a text that repeats;
  a PG-19 measure is to do). A first form that puts the passes of one expert next to each other, with no ring, gives
  the bits of the decode form but is slower (a block of 830 ms against 733): the cost of a pass does not change
  when its tile comes from L2, so the loss is the latency of one load in flight for each warp, not the bytes.
- Next: a ring of weight stages in shared memory, with a hot-first order of the items from `ROUTE` (work on branch
  `gb10-expblock`, not merged). The ring code spills 4 to 12 bytes at the bound of 168 registers when it shares a
  cubin with the decode paths; each form alone fits.
- P2b: the finisher of `DOWN` runs as a tail of about 0.43 ms a run (about 19 ms of a block). Done (2026-11-29):
  finisher items in the block form.
- Done (2026-11-29), in another way than the ring: the block form of the block cubin ("The measure of
  2026-11-29"). `UP` and `DOWN` take 179 ms of a block of 512 rows (were 332). The ring of `gb10-expblock` is not
  needed for this: it staged the weights with `cp.async`, which the measures above rule out, and the registers
  that it lacked are in the block cubin.
- Next: `UP` is at 2.09 ms a run, and the weights of the live experts take about 1.1 ms at the peak rate. The
  shared memory of a block bounds a run at 3 pairs of NVFP4, because the stage holds the rows of each pair. Ideas,
  none measured: a run of 4 pairs with the sums of the halves in the bytes of the first form (they are free in
  the block form); the weights of a half tile in registers (18 vectors for each lane compile with no spill, at 254
  registers) with the rows of one pair after the other from L2; items in the order of the experts with the most
  rows first, so that the long items do not end a task.

### P3. `PROJ` in the block form

- Fact: `PROJ` takes 1.7 ms for each run at 512 rows in the pass. The design gave 0.7 ms. The tuning list of
  milestone 37 names the causes: one sync for each stage, and the split in the chain of each warp.
- Idea: the repack by group of the tuning list, so that one bulk copy loads a stage.
- Gain: about 45 ms of 733 ms.
- Bits: no change.

### P4. The small ops at many rows

- Fact: the gate ops, `ROUTE` and `MIX` take 64 ms of a block. `GATE_UP_e` alone takes 0.82 ms for each run.
- Idea: the same as P1. Find the part of each op that one block runs for all rows, and give it to all SMs.
- Gain: about 40 ms of 733 ms.
- Bits: no change.
- Done (2026-11-29) for `GATE_UP_e`: norm items write `h_e`, 8 rows each, after the row factors. The op takes
  0.21 ms a run (was 0.85). Open: `ROUTE` (0.28 ms a run), `GATE_UP` (0.47), `GATE_DOWN` (0.34) and `MIX` (0.20),
  42 ms of a block together. None was measured in parts.

### P5. A larger block

- Fact: the bytes of a block do not grow with its rows, so a larger block pays them for more rows.
- Idea: raise `MAX_ROWS` to 2,048. The scratch of the attention and the work term grow with the rows. The work term
  is 238 MB at 512 rows.
- Gain: none before P1 and P2. After them, the table of the floor gives about 2 times.
- Bits: no change (design rule 4).
- Limit: a block must end inside `max_quantum_ms`, or it must declare a bound. At depth, a larger block is a longer
  pass. The engine picks the rows of a block from the position.
- First measure: the op table at 1,024 and 2,048 rows after P1 and P2.

### P6. The tail of the last run

- Fact: nothing after the block reads the output of the last run, except its last rows. The convolution states need
  the last 3 rows, and the logits need the last row.
- Idea: this is for a block that gives one row of logits. Run `ATTN`, `OUT_MIX` and the experts of the last run
  for the last 16 rows only. `PROJ` still writes the keys and the values of each row.
- Gain: about 2% of a block, from one run of 48.
- Bits: no change for the rows that run.

### P7. The attention of a block at depth

- Fact: with an `e4m3` cache, a block of 512 rows takes 764 ms at 1,024 positions. At 409,600 positions it takes
  3,815 ms (`docs/engine-abi.md`, "The latency by position and format"). The 8 full runs take the 3,050 ms between
  them: about 380 ms each.
- Fact: the MMA work of one full run of that block is about 7.7 TFLOP, which is about 61 ms at 126 TFLOP/s.
- Fact: 60 to 70% of the time is the latency of one step of 16 keys (milestone 37, the tuning list).
- Idea: stage the keys and the values of a chunk in shared memory with bulk copies. Then a step can hold 64 keys or
  more, and the read of the cache does not wait in the chain of the MMA.
- Idea: let one warp compute the whole score of its rows, with 8 chains. The parts then add in registers in the
  order of today, and the first sync goes.
- Gain: 2 to 3 times at depth. A prefill of 409,000 positions takes 1,853 s today.
- Bits: no change, if the order of the channels and of the chunks stays.
- First measure: the probe of the MMA from shared memory exists (`tests/cuda_probe_prefill.rs`). Add a probe of one
  step of 64 keys with staged operands, and read its registers from `ptxas`.

### P8. The prefill that does not run

- Fact: a restore of a snapshot of 409,000 positions takes 10 s with an `e4m3` cache. The prefill takes 1,853 s
  (`docs/engine-abi.md`, "The retrieval of a fact from early in 400K positions").
- Fact: the restore reads 6.83 GB in those 10 s, which is 0.68 GB/s. An NVMe drive reads faster.
- Idea: measure where the 10 s go: the read of the file, the BLAKE3 check, and the part writes. Then read the file
  into pinned memory in pieces, and hash and write the pieces in parallel.
- Idea: the store holds the state of a context by its recipe (spec 6). A long system prompt or a document that many
  requests share is one entry. Check that the GB10 engine serves such a prefix from the store with no prefill.
- Gain: a stored prefix costs seconds, not minutes.
- Bits: no change. A restore gives the bits of the prefill.

### P9. Inkling 2 cartridges

[Pre-Processed KV Cartridges & Sparse Paging](https://eriskii.net/research/inkling-ikv) measures independent
prefill on Inkling 2 Mini. Global keys have no RoPE phase to undo at a new position. Their contents still depend
on the build prefix, and earlier full runs can propagate that dependence into later sliding runs. Long-context
query scaling also depends on position. A cartridge therefore defines a different computation from straight prefill.

**Proposed.** Start on BMG while sm121 serves inference. Use one engine and its native state format. Compile a
whole file behind a disposable eight-token prefix, discard those global KV rows, and save the global rows of the
file, the last 1,024 sliding rows, the convolution state and the cycle count. At mount, assemble a fresh slot:
keep the live prefix's global rows, append the cartridge's global rows at their destination positions, and take
the sliding and convolution state from the cartridge. Start with files of at least 1,024 tokens. Use the current
part writes and coverage checks. Read out logits by feeding the same live suffix after each variant.

1. Check bit-exact restoration at the same prefix and position. Compare straight prefill, a bare standalone
   cartridge, the eight-token prefix variant and a boundary repair. The report found that stripping a prefix
   reduced mean KL from 0.029 to 0.015 in one stitching probe, while a 16-token repair made a separate probe worse.
   The [BMG probe](../crates/nagaya-mk-inkling2-bmg/tests/xe_cartridge.rs) exercises the exact, bare and
   eight-token controls in memory. File I/O and repair follow the initial probe.
2. Start with the 32K PG-19 comparison in 4K and 8K chunks and add source files and near-identical logs. Compare
   top-token agreement and KL over 256 teacher-forced tokens, exact symbol retrieval and file attribution.
   Vary the destination prefix and cross the 8,192-position query scaling threshold. Test live file headers
   when attribution fails. Add EOF tails next, then mid-file slices with a live 1,024-token suffix to rebuild
   sliding and convolution state at the cut.
3. Time compile, warm and cold mount (including disk read, host assembly and device copy), and the time from
   request to first token. Record artifact bytes, peak staging bytes, subsequent decode speed and reuse count.
   The article measured 1.76 s for the same 46.4K-token read against 94.57 s of raw prefill on its sparse control.
   On its coding task, the best cartridge run took 366.4 s against 467.7 s sparse and 402.3 s dense, with
   different trajectories and rubric scores. Dense EOF and mid-file probes reported 8.9x and 3.04x respectively.
   Measure the break-even point on BMG using the native format and charge offline compile to the first reuse.
4. Trial an explicit ordered cartridge input to council builds after the dense probe. Use the existing object
   transport for bytes. Bind the manifest to source tokens, producer identity, state format, cycle count and
   compilation policy. The Recipe includes the object ContentId, ordered placement, span and repair policy.
   Report bytes and positions in a dry run and refuse incompatible or over-budget inputs before slot writes.
   An explicit mount has distinct replay identity. Cross-engine import needs a common format and parity evidence.

**BMG result, 2026-11-28.** One 1,991-token Rust file, 16 teacher-forced readouts and matching pass boundaries
for the exact control. These mounts copy state through host memory. The native artifact is about 448 MiB,
and the largest working buffer is under 8 MiB. The timed mount excludes disk I/O and the live suffix, which
takes about 0.20 s in each mounted case.

| Mount | Live file prefill | In-memory mount | Top token | Mean KL |
| --- | ---: | ---: | ---: | ---: |
| Same prefix and position | 2.70 s | 56 ms | 16/16 | 0 |
| Changed prefix, bare compile | 2.71 s | 56 ms | 10/16 | 0.1362 |
| Changed prefix, strip eight tokens | 2.72 s | 98 ms | 14/16 | 0.0484 |

The exact replay kept every logit bit. Zeroing the first convolution part before mounting made the exact
control fail with a maximum logit gap of 0.352 on the first checked row. Build times were 2.69–2.78 s.
This probe measures the cost of state
transfer and the change in the distribution. Cold mount and multi-file attribution still need measurement.

**Repository navigation probe.** The full-source corpus is four files covering BMG's bit and ring tests,
sm121 cache packing, and Nagaya snapshot parking. The source map lists workspace crates plus the paths, line
numbers and item signatures of those four files. Score the next-token choice among three candidate paths for
each question. Compare raw source, separate file cartridges with live headers and footers, file cartridges with
an additional manifest, raw map, and one disk-backed map cartridge. Measure the first question readout alongside
body ingestion. For the disk run, sync the artifact and advise the kernel to evict its cached pages before the
first mount, then mount it again with the pages warm. The revision probe reads two copies of one path, renaming
one public function in the second copy, and asks which symbol each read contained.

**Navigation result, 2026-11-28.** One B70 run, four three-choice path questions. The artifact was compiled separately
for each cartridge condition. The table times body ingestion, excluding live headers and footers. The first
question readout took 0.27–0.29 s across the five conditions.

| Input | Body tokens | Body ingestion | Paths correct |
| --- | ---: | ---: | ---: |
| Raw source | 16,665 | 24.98 s | 2/4 |
| Source cartridges | 16,665 | 0.620 s in memory | 3/4 |
| Source cartridges with manifest | 16,665 | 0.619 s in memory | 3/4 |
| Raw map | 1,594 | 2.32 s | 2/4 |
| Map cartridge | 1,594 | 37 ms warm, 70 ms after eviction advice | 2/4 |

Full-source cartridge compilation took 23.77 s without the manifest and 23.84 s with it. Map compilation
including artifact writes took 2.43 s. The map cartridge missed the two latter path questions. Its speed makes
it a candidate for providing context, but exact symbol routing should use the map as an index and retrieve
source for verification.
The raw and mounted maps each got two answers right, on different questions. The four questions do not
establish a general accuracy difference.

With two revisions of the same path, raw source scored 1/2 and cartridges scored 0/2, swapping the two symbols.
The source digests differed. A content-addressed lookup can distinguish which bytes went into each artifact, but
the model still needs explicit revision labels and a check against source when it compares versions.

**Code-loaded heads.** Build a fixed context from excerpts of the BMG state writer, its coverage rules, and its
restore tests. Save the assembled state to a local artifact, then restore a fresh slot for each question. Compare
a head built by straight prefill with one built by mounting the same excerpts. Native state is the reference.
This tests repeated reasoning over an already loaded body of code. Server-side source reads are a separate
Council feature. Mounted KV is visible through existing attention. Learned cartridge routing would require a
model that can select the memory, while an engine can score available KV pages at inference time.

**Code-loaded result.** Three excerpts totaled 12,984 body tokens. Both heads answered all three
multiple-choice questions correctly: the write order, the count and coverage checks, and the unit test that
covers the restore. Straight body prefill took 18.89 s. After 18.34 s of separate compilation, mounting the
excerpts took 0.435 s. Both 13,225-position heads took about 0.21 s to write and were 1.12 GiB each. Warm restores
took 0.177–0.181 s per question. The first question readout added 0.28 s. Headers and footers were live in both
paths. This tests a small set of constrained questions with separate branches from each saved head.

**Seat variants.** Three serial seats answered the same three questions, one per seat. A shared cartridge-built
head took 435 ms to mount and 209 ms to save, then 171–172 ms per restore. One disk-backed library of the same
three excerpts took 18.69 s to compile and write. With the library warm, seats with different live prefixes
mounted it in 370–375 ms per seat. Both variants scored 3/3, as did the shared raw-prefill control. Their first
question readouts took 270–306 ms after the restore or build. These measurements exclude live headers and
footers from the mount timings. The probe did not measure concurrent GPU use or answer synthesis.

## The decode step at short context

The step is at 27.3 ms against a floor of 21.8 ms. The items below are in the order of their gain.

### D1. Drafts, checked as rows

- Fact: a block of 16 rows costs 2.5 times a step of 1 row. Thus 8 more rows cost less than 1 more step.
- Fact: design rule 4 gives each row the bits of its decode step. Thus a checked draft is exact: an accepted token
  has the bits of the plain decode.
- Idea: draft `K` tokens, run the last token and the drafts as one block, and keep the drafts that the model
  confirms. Two sources of drafts exist:
  - a lookup in the context: the tokens that followed the last match of the newest tokens. It needs no model.
  - the MTP head of the checkpoint, which drafts blocks of 8 tokens. "The draft head" below gives its facts.
- Gain: with `a` accepted drafts for each block, the speed grows by `(a + 1) / cost(K + 1)`. At `a` of 3 and a cost
  of 1.8, that is 2.2 times. This is the only item that can pass the floor of the bytes.
- Open: a refused draft wrote its keys, its values and its convolution states. The slot must go back. The sliding
  ring has spare rows for a block, so the keys of the window survive. Check this before the design.
- Open: with a sampler, a draft is accepted when it equals the sampled token. The rate falls with the temperature.
- First measure: on the host, with texts that the engine wrote. Count the accepted tokens of the lookup for `K` of
  2, 4 and 8. Then measure `cost(K + 1)` on the GPU for 2, 4, 8 and 16 rows (milestone 37 step 12 measures this).

#### The draft head

The facts come from `mtp_config` of the checkpoint, from the header of `mtp.safetensors`, and from the path of vLLM
(`vllm/models/inkling2/nvidia/dspark.py` and `configs.py`, Apache-2.0). vLLM names the head DSpark.

- The file `mtp.safetensors` holds 54 tensors in `bf16`, 636 MB in all. A draft reads them once: about 2.5 ms at
  the peak rate.
- The head is a dense transformer of 3 layers, with a width of 2,304 and an MLP of 9,216. Layers 0 and 2 have a
  sliding window of 1,024, and layer 1 reads each position. It uses RoPE, and the trunk does not.
- A block is one anchor token and 7 mask tokens. Each mask predicts the token at its own position. Thus a draft has
  at most 7 tokens, and the head runs once for a block, not once for each token.
- The head reads features of the trunk at the layer visits 5, 23 and 41, and the output of the final norm (48). A
  matrix of 4 by 4 (`fuse_weight`) mixes them. The head has its own key and value projections for this context
  (`k_proj_ctx`, `v_proj_ctx`), so a slot holds a draft cache too.
- A Markov head follows: an RNN state of rank 256 and a table of 201,024 rows of 256 values (103 MB). Each token of
  the draft depends on the one before it.
- The visits are fixed, so the head works only at 3 cycles. A context with another count of cycles gets no drafts.
- The reference of transformers that our oracle uses holds no code for the head. The path of vLLM is the only
  source of its rules.

The cost of a block is an estimate. The head and its Markov table take about 3 ms. The base logits of the 7 masks
share one read of the head matrix, about 4 ms. The check of 8 rows costs about 1.8 steps. That is about 56 ms in
all. With 3 accepted drafts, 4 tokens take 56 ms: about 71 tokens each second.

The steps of D1, in order:

1. The lookup drafts on the host, as the first measure above. This gives the acceptance of drafts that cost nothing.
2. An oracle of the head. Run the path of vLLM on the CPU for the golden prompts, and record the features, the
   draft ids and the logits. Measure the count of accepted drafts for each block on the texts of step 1.
3. Go or stop: build the head only if step 2 shows a clear gain over the lookup.
4. The rule of the slot after a refused draft (the open question above), in the binding, with the mark Proposed.
5. The head as ops of the megakernel. Its matmuls are the dense matmul that exists. Its attention with RoPE is new.
6. The draft cache as a part of the slot, with its bytes in the plan and its place in a snapshot.

Measured (2026-11-27), steps 1 and 2, on 38 greedy texts of the engine (20,679 tokens: chat, code, prose, summary,
thinking). The tools: `tools/prompt_lookup_sim.py`, `tools/inkling2_dspark.py`, `tools/inkling2_dspark_run.py`, and
the GPU report `cuda_block_cost` of the engine crate.

- The cost of a block, measured (release, 3 cycles, short context, median of 9): 1, 2, 3, 4, 5, 8 and 16 rows cost
  1.00, 1.17, 1.29, 1.40, 1.51, 1.77 and 2.50 decode steps with an `f32` cache, and the same within 2% with
  `e4m3`. Each row past the first costs about 3 ms, so a block of 2 rows is not free.
- The lookup accepts 0.25 to 0.31 drafts a block. Its best speed is about 1.10 times, at 2 drafts.
- The head, by the CPU oracle on 9 texts (1,729 blocks): 1.30 accepted drafts in a block of 7. P(the first draft is
  right) is 0.58, and each later draft is right about 0.55 times when the one before it was. vLLM's references for
  other models are 3 to 4 accepted drafts on GSM8K. The oracle reads its features from the CPU reference, whose
  argmax agrees with the engine's text on 88 to 96% of positions, so the measure is likely low.
- The speed with the measured costs and a head cost of 0.26 steps (an estimate): with 3 drafts a block, 1.25 times
  in all, 1.45 times on code, about 1.18 times on chat and prose. A block of 8 rows gives 1.13 times. The break-even
  head cost at 3 drafts is about 0.48 steps.
- So a design checks 2 to 3 drafts in a block of 3 to 4 rows, and runs the head once for each block.
- Open: the head cost on the card, and the acceptance with the features of the engine (the taps of step 13). Both
  can move the 1.25.
- Decided 2026-11-27: build the head (step 3: go), through every stage, whatever the first measures give.
- Stage (a), measured (2026-11-27): the engine exports the four features (taps) with copy tasks, with no bit of the
  logits or the slot moved. On the same 9 texts, the head on the engine's own taps accepts 1.31 drafts in a block of
  7 (1.30 with the CPU features), so the CPU measure was not low. With 3 drafts: 2.13 tokens a block, and about
  1.23 times at a head cost of 0.33 steps (chat 1.16, code 1.46, prose 1.15). The matmuls of the head read 1.73 GB
  a block: 0.29 steps. The break-even head cost at 3 drafts is 0.67 steps.
- The plan of the build (branch `gb10-mtp`): (b) the slot goes back after a refused draft (a ring of 8 rows for the
  convolution states, and a save of at most 4 rows of the sliding rings); (c) the head as ops in a cubin of its own;
  (d) the loop of the job, with the lookup first and the head when the lookup has no draft; (e) the draft cache in
  the plan; (f) the speed gates.

### D1b. The DFlash2 drafter instead of the DSpark head

- Fact: `incoai/Inkling-2-Mini-DFlash2` (rev 4f9088ea, Apache-2.0) is a third-party drafter for the model: 990 MB of
  `bf16`, 4 taps (the inputs of visits 5, 23, 41 and the final-norm output) through `fc` 9216 -> 2304, 5 bidirectional
  layers with a 2,048-position sliding window and 2-tap grouped convs, a block of 8 rows (the anchor and 7 masks),
  the target's unembedding, and a low-rank path selector over the top 16 of each row. Each draft has a confidence:
  the softmax probability of the chosen candidate among the 16 of its step.
- Its tap 48 is our fourth tap: `sglang_inkling_dflash2.py` (shipped with the weights) captures the same features as
  DSpark and requires the last id to be the visit count (48 at 3 cycles), the final-norm output. Stage (a)'s export
  serves it as is.
- Decided 2026-11-30: no fallback to the DSpark head. When the drafter is not confident, the engine drops the draft
  and may skip the drafter for a token or two (backoff).
- Measured 2026-11-30 (CPU oracle `tools/inkling2_dflash2.py`, `f32`, greedy, on the engine's own taps of the 9 texts
  of stage (a); `tools/inkling2_dflash2_run.py` drafts at every anchor, so each policy below is simulated exactly):
  - Acceptance on the chain of stage (a) (K = 7, 1,332 blocks): **1.99** drafts a block of 7, against 1.31 for
    DSpark. Chat 1.72, code 3.00, prose 1.60, summary 1.93, thinking 2.10. P(draft d right | the drafts before it
    right) is 0.65 to 0.73 at every depth (q1 0.68), not falling with depth as DSpark's 0.58 then 0.55.
  - Calibration (3,972 anchors): a confidence of at least 0.9 (about half of the first drafts) is right 0.93 to 0.97
    times at every depth. Lower bins are over-confident and more so with depth: 0.7 reads 0.67 at depth 1 and 0.47
    to 0.61 at depths 4 to 7. So the policy calibrates per depth (here leave one text out), not the raw value.
  - Head cost, estimated from the bytes a block reads: layers 741 MB + unembedding 922 MB + commit of the accepted
    rows (`fc` and the context keys and values, 90 MB) + the context reads (21 MB at 1K positions, 42 MB at most:
    every layer is sliding, so the cost stops growing at 2,048) = 1.77 to 1.80 GB, 7.6 to 7.7 ms at 232 GB/s, plus
    about 95 small tasks: **0.29 to 0.30 steps** of 26.6 ms, as DSpark's 0.287. A step without the drafter still
    commits its row: 0.015 steps (90 MB) plus a launch, or nothing extra if the rows wait for the next drafter run.
  - Speed against plain decode, with the measured block costs (6 and 7 rows interpolated), at head costs 0.20 / 0.29
    / 0.33 / 0.40 / 0.48 steps, and the break-even head cost (speed 1.0) and the head cost that gives DSpark's 1.23:

    | policy | 0.20 | 0.29 | 0.33 | 0.40 | 0.48 | break-even | = 1.23x |
    |---|---|---|---|---|---|---|---|
    | fixed K = 2 | 1.49 | 1.41 | 1.37 | 1.31 | 1.25 | 0.93 | 0.52 |
    | fixed K = 3 | 1.60 | 1.51 | 1.48 | 1.42 | 1.36 | 1.15 | 0.67 |
    | fixed K = 4 (best fixed) | 1.61 | 1.53 | 1.50 | 1.45 | 1.39 | 1.25 | 0.73 |
    | fixed K = 7 | 1.52 | 1.46 | 1.43 | 1.38 | 1.33 | 1.22 | 0.67 |
    | confidence-truncated K (0 to 7) | **1.73** | **1.64** | **1.60** | **1.54** | **1.48** | 1.40 | 0.87 |
    | truncated + backoff 1 | 1.64 | 1.57 | 1.54 | 1.49 | 1.44 | 1.45 | 0.85 |
    | truncated + backoff 2 | 1.61 | 1.54 | 1.52 | 1.47 | 1.43 | 1.55 | 0.88 |
    | truncated + backoff 4 | 1.49 | 1.45 | 1.43 | 1.40 | 1.36 | 1.59 | 0.81 |
    | lookup (K 2, n >= 1) first, then truncated | 1.43 | 1.38 | 1.36 | 1.33 | 1.30 | 1.42 | 0.65 |
    | lookup (K 2, n >= 3) first, then truncated | 1.70 | 1.62 | 1.58 | 1.52 | 1.46 | 1.41 | 0.86 |

    Backoff with a commit cost of 0.03 a skipped step reads 0.01 lower. The truncated policy keeps 3.6 drafts a
    block and drops the whole draft in 1% of blocks. By kind at 0.33: chat 1.49, code 2.06, prose 1.42, summary
    1.56, thinking 1.61 (DSpark at K = 3: 1.16, 1.46, 1.15 for chat, code, prose).
  - Backoff loses at every head cost in range: after a refused block the next first draft is still right 62% of the
    time (437 cases), so a skipped drafter loses more tokens than the head it saves. Backoff 1 passes the truncated
    policy only near a head cost of 1.0 step. Prompt lookup first loses too: with matches of 1 token its drafts are
    worse than the drafter's; with matches of 3 or more it takes 5% of blocks and still reads 0.02 lower.
- Limits of the measure: greedy only (inkspren, github.com/orual/inkspren at 8e35492, read only, reports 1.34 times
  greedy and 1.20 sampled on an RX 9070 XT); 9 texts under 1,300 tokens, so the window never binds; an `f32` oracle
  against a `bf16` head to come; the cost of 6 and 7 rows is interpolated.
- **Proposed** (for @tobert): build DFlash2 in place of the DSpark head for stages (c) to (f), with the K of each
  block cut by the per-depth calibrated confidence (rows 1 to 8; `DraftLimits.max_k` 7), and no backoff and no
  lookup in v1. Reason: 1.60 times at the 0.33 head cost of the design against 1.23 for DSpark, with a break-even
  head cost of 1.40 steps, so even a head twice the estimate keeps 1.4 times. The drafter needs no global layer, so
  its context is a ring of 2,048 positions (5 layers x 4 KB = 42 MB) and its cost does not grow with depth.
- Credits: the confidence-gated width follows the idea in inkspren `docs/rocm-architecture.md:108`; the shape of the
  drafter, the confidence and the embedding of the anchor follow inkspren `docs/rocm-architecture.md:83-108` and the
  nib DFlash2 sources vendored there (Chromadera/nib, Apache-2.0); the layer math follows vLLM's DFlash2 (Apache-2.0)
  and the model's own config and sglang patch. No code or constant table was copied.

- Measured 2026-12-01, stage f (the speed gates, `DESIGN-DFLASH2.md` section 7), through the real job: the release
  `nagaya` on the card, `/council/v2/generations` streamed, one request at a time, the `e4m3` cache, one slot of
  131,072 positions, 3 cycles. Rate = reply tokens after the first / the client's time from the first to the last
  token (the prefill is left out), summed over the texts. Three configs: **A** the deployed profile (`dense = mxfp8`,
  no drafter), **B** `bf16` dense with no drafter, **C** `bf16` dense with the drafter, drafts on (the drafter
  refuses `mxfp8`, so A against C is the lift a deploy sees). C's binary holds the measured cost table below. Texts:
  the 38 of D1 at 4K (their own prompts, the reference lengths, 20,158 tokens); at 32K and 128K, 10 of them (two of
  each kind) after a PG-19 system message of 32,000 or 127,000 tokens marked `snap`, replies of 256 tokens. Sampled:
  seed 7, `top_p` 1, replies of 256 tokens, `drafts_max_temperature` 1.0 for the measure. Every C reply equals its B
  reply token for token and in its finish (38/38 at 4K greedy, 0.7 and 1.0; 10/10 for each depth run). A's replies
  differ from B's, since `mxfp8` moves bits. Tokens a second:

  | run | A | B | C | C/B | C/A | C/B by kind: chat, code, prose, summary, think |
  |---|---:|---:|---:|---:|---:|---|
  | 4K greedy | 39.95 | 35.01 | 55.47 | **1.584** | **1.389** | 1.451, 1.890, 1.428, 1.646, 1.553 |
  | 4K, 0.7 | - | 31.26 | 43.06 | 1.377 | - | 1.304, 1.635, 1.287, 1.410, 1.285 |
  | 4K, 1.0 | - | 31.30 | 37.71 | 1.205 | - | 1.251, 1.411, 1.121, 1.077, 1.231 |
  | 32K greedy | 34.39 | 30.33 | 42.48 | 1.401 | 1.235 | 1.300, 1.403, 1.319, 1.470, 1.539 |
  | 32K, 0.7 | - | 27.14 | 35.12 | 1.294 | - | 1.260, 1.296, 1.184, 1.390, 1.362 |
  | 128K greedy | 26.89 | 24.32 | 28.78 | 1.183 | 1.070 | 1.151, 1.336, 1.148, 1.192, 1.114 |
  | 128K, 0.7 | - | 22.33 | 24.71 | 1.107 | - | 1.107, 1.293, 1.051, 1.144, **0.985** |

  C/A by kind, 4K greedy: chat 1.273, code 1.647, prose 1.250, summary 1.450, think 1.363; at 128K the lowest is think
  at 1.011. The depth rows have two texts a kind, so a kind's ratio there is a sample, not a gate.
- The drafts in the job (the line that each drafted reply logs): kept drafts a block, mean `K`, blocks with `K` 0,
  tokens a block; 4K greedy 2.13, 3.36, 13.7%, 3.14 (with the Proposed table before it: 2.28, 3.92, 3.4%, 3.29, and
  the same speed within 0.2%); 4K at 0.7 1.77, 2.92, 14.9%, 2.78; at 1.0 1.28, 2.56, 17.5%, 2.29; 32K greedy 1.89,
  3.08, 14.4%; 32K at 0.7 1.65, 2.73, 16.2%; 128K greedy 1.87, 3.11, 13.4%; 128K at 0.7 1.57, 2.78, 16.7%. The
  blocks with `K` 0 include the last block of each reply that ends at `max_tokens`, which checks no draft and calls
  no drafter (one a reply, 0.6% of the 4K blocks). The sim's 1.99 of 7 at `K` 7 compares with the 2.28 that the job kept at a mean `K` of 3.9. At depth the drafter starts
  each reply with only the reply's own prompt as context (the PG-19 prefix came back from a snapshot, and a restore
  sets `draft_from`), and still keeps 1.9 drafts a block.
- The cost of a verify pass in decode order, every logit row read (`tests/cuda_verify_cost.rs`, through
  `Engine::pass`, the same engine, PG-19 text, medians of 9), in steps of the engine's pass of 1 row (taps on):

  | depth | step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 rows | draft (h) |
  |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
  | 4K | 28.85 ms | 1.000 | 1.294 | 1.464 | 1.640 | 1.820 | 1.929 | 2.027 | 2.159 | 10.20 ms (0.353) |
  | 32K | 32.56 ms | 1.000 | 1.247 | 1.482 | 1.680 | 1.911 | 2.061 | 2.243 | 2.463 | 10.22 ms (0.314) |
  | 128K | 40.75 ms | 1.000 | 1.410 | 1.798 | 2.157 | 2.562 | 2.896 | 3.238 | 3.565 | 10.26 ms (0.252) |

  A block in decode order costs more than the block order of D1 (1.77 at 8 rows), since each row reads the keys
  again: at 128K a row past the first costs 0.37 steps. `DraftLimits.block_cost` takes the 4K row and `draft_cost`
  0.353 (Measured, `sm121/src/spec.rs`); the job has one table, so its `K` is long at depth. The rewind is host work
  (under 1 us). Host costs: the job's 4K greedy block takes 56.4 ms (6,431 blocks, 362.7 s), against about 59 ms for
  the engine calls alone at the mean `K` of 3.36 (cost(4.36) + h = 2.06 steps), so the job adds no time that this
  measure can see. A job-level decode step is 25.0 ms for A and 28.6 ms for B at 4K (22.75 and 26 in D2 for the pass
  alone). A sampled step of B is 3.7 ms slower than a greedy one (31.3 against 35.0 tokens a second): the host draw.
- The bar (decided 2026-11-30): greedy at 4K 1.58 times (at least 1.25: **pass**); no kind below 1.0 at 4K (lowest
  prose 1.43) and no depth below 1.0 (128K 1.18; lowest kind think 1.11): **pass**. Against the deployed `mxfp8`
  profile the lift is 1.39, 1.24 and 1.07 times at 4K, 32K and 128K. Sampled threshold by the rule of 1.7 (the highest
  measured temperature whose ratio stays at or above 1.0): **1.0** (1.21 at 4K, every kind at least 1.08), set in
  `deploy/dgx-spark/profile.toml`. Not measured: 1.0 at depth; at 128K and 0.7 one kind (think, two texts) reads
  0.985.
- Not measured in stage f: the commit-only launch alone, a profile table of the drafter's ops (stage c3 printed one),
  the time of each of the three quanta of a block apart, and drafts off on an engine with the drafter loaded
  (`drafts = false`; it still writes taps and commits). B is a `bf16` engine with no drafter.

### D2. Fewer bytes in the dense weights

- Fact: the dense weights are 2.79 GB of the 5.49 GB of a step, in `bf16`. The head is 0.92 GB.
- Idea: quantize the dense weights to 8 bits with a block scale, as MXFP8. A step then reads about 4.1 GB.
- Gain: about 5.5 ms of a step, thus about 46 tokens each second. A format of 4 bits gives about 52.
- Bits: they move. This is the "custom quant" that the plan of milestone 37 puts last. It needs the gate of
  coherence, and a measure of quality that is wider than 15 prompts.
- First measure: on the host, the gap of the logits with the dense weights in 8 bits, by the reference.
- Done (2026-11-29): the engine key `dense = "mxfp8"` (engine-abi "The host spec"). The activations of `J`, `wo` and
  the head are MXFP8 too, so the MMA is the block-scaled `m16n8k32`. Weights 18.89 -> 17.83 GB. A decode step of 1
  row (`e4m3` cache, 3 cycles): 26 -> 22.75 ms at short context, 35 -> 28.7 ms at 32K, 48 -> 36.6 ms at 131K (with
  L1). Gate of coherence (`cuda_kv_quality`, against the `f32` cache): KL mean 5.0e-2 / 2.6e-2 / 9.8e-3 at 4K / 32K
  / 128K, against 1.6e-2 / 1.9e-2 / 6.9e-3 for `e4m3` alone; the same accuracy against the text. The GB10 profile
  takes it. Not done: the block form for the MXFP8 cubins (a prefill runs PROJ and the matmul of OUT_MIX in the
  decode form), and a measure of the prefill.

### D3. The tails of `UP` and `DOWN`, and the small ops

- Fact: `DOWN` of NVFP4 reads at 66% of the peak rate and `UP` at 80%. `GATE_UP`, the two `_e` gates and `ROUTE`
  read at 16 to 48%. `OUT_MIX` reads at 81%.
- Gain: about 3 ms of a step if each reaches 90%. The tuning list of milestone 37 holds these items.
- Bits: no change.

### D4. The sampler on the device

- Fact: the host reads 800 KB of logits for each step, which takes most of 0.5 ms.
- Idea: a greedy step takes the top token on the device and feeds it to the next step. Two steps can then be in
  flight, with no wait on the host. A sampled step reads only the top `k` logits.
- Gain: 0.5 ms of a step, about 2%.
- Bits: no change for a greedy step.

### D5. The head in two stages

- Fact: the head takes 4.0 ms, 15% of a step.
- Idea: keep a copy of the head in 8 bits (0.46 GB). Score each row with it, and then score the best rows again with
  the `bf16` head. A bound on the error of the first stage tells which rows the second stage must read.
- Gain: about 1.9 ms of a step, when the sampler needs only the top rows.
- Bits: no change for the rows of the second stage. The sampler must not read the others.
- First measure: the count of rows inside the error bound, on the logits of the golden prompts.

## The decode step at depth

At depth the cache sets the speed. A step at 409,600 positions takes 88 ms with an `e4m3` cache, against 30 ms at
1,024 positions.

### L1. The read of the `e4m3` cache

- Fact: the 8 full runs read 6.7 GB of keys and values in 58 ms. That is 116 GB/s, 46% of the peak rate.
- Idea: the staged step of P7. A decode step has only 3 rows for each KV head, so the MMA work is small. The read
  must run as a stream, as the weight reads do.
- Gain: at 90% of the peak rate, the step takes about 60 ms: 16.7 tokens each second, from 11.4.
- Bits: no change.
- Done (2026-11-29), with bits that move: a decode step of a full run takes `op_attn_decode_row`, a warp per key with
  chunks widened to at most 48 for each KV head (engine-abi "OP_ATTN"). The `e4m3` cache read at 65,536 positions is
  185 GB/s, from 120. A step at 409,600 positions takes 63.0 ms, from 88. A decode row no longer has the bits of
  the same row in a block (Decided 2026-11-29; spec 6.14 allows it).

### L2. Fewer keys for each step

- Fact: `erisinky` holds experiments that score the far keys of the full runs and keep a share of them. Its README
  gives no result for them.
- Fact: our retrieval at 409,000 positions mixes up needles in each format, and in `f32` too.
- Idea: measure how peaked the attention of the full runs is. If a few chunks hold nearly all the weight, a first
  stage can pick the chunks, and the second stage reads only those.
- Gain: not known. It can be large, because the step is bound by the bytes of the cache.
- Bits: they move, and retrieval can break. This item is an experiment for the gate of retrieval.
- First measure: for each head of the full runs, the share of the chunks that hold 99% and 99.9% of the softmax
  weight. Restore a snapshot of about 409,000 positions (no prefill), and run some decode steps on a variant cubin
  that writes the weight of each chunk of keys.

### L3. A format for the keys and another for the values

- Fact: the keys set the softmax, and the values only add. The formats table of milestone 37 says that 4-bit keys
  move the softmax.
- Idea: keep the keys in `e4m3` and try the values in 4 bits, or keep `bf16` keys with `e4m3` values.
- Gain: up to 25% of the cache bytes, or a better retrieval at the same bytes.
- Bits: they move. It needs the gates of coherence and retrieval.

### L4. More needles for the gate of retrieval

- Fact: 14 needles do not rank the formats (milestone 37, step 11).
- Idea: one context can hold many more needles for the cost of one prefill. Ask each question from the same
  snapshot.
- Gain: a rate with an error bar, so that L2 and L3 have a gate.

### L5. A cache in tiers

- Fact: a decode step at 409,600 positions reads 6.7 GB of keys and values (L1). The bytes grow with the position.
- Idea: if L2 shows a peaked attention, keep a small summary of the keys of each chunk on the card (a few bits), and
  keep the chunks themselves in a compact format, part of them on NVMe. A step scores the summaries, then reads only
  the chunks it picks, in a finer format.
- Gain: a cache that is not bound by the RAM of the card, and fewer bytes for each step. Not known before L2.
- Bits: they move. It needs the gates of coherence and retrieval (L4).
- First measure: the measure of L2. Then the read rate of NVMe for chunks of 64 to 1,024 positions. Measure
  dense native, dense quantized, and quantized with deterministic query-aware top-K selection on the same inputs,
  before adding NVMe reads. Start with 64-token pages. Report page-scoring time, bytes fetched, decode throughput,
  and exact and multi-hop retrieval. The [IKV report](https://eriskii.net/research/inkling-ikv) shows a crossover
  around 85K–95K positions on Apple Silicon that needs measuring on each backend. At 10M positions, the needle
  page ranked first in all three trials and exact recall was 0/3.

**B70 RAM staging probe.** The ignored `pinned_ram_bf16_page_staging` Xe test
measures one full-attention run with one decode row. It uses synthetic BF16
K/V, two marked far pages, zero relative bias and a 1,024-row recent suffix.
The oracle selects both markers and compacts the far pages. Compare resident
selected pages against the same data staged from pinned host USM. The dense
65,536-position run took 2.34 ms. Timings below are medians of 31 runs.

| Selected far rows | K/V per run | Resident attention | Coalesced DMA | Coalesced DMA + attention | Per-page DMA + attention |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 2 MiB | 0.47 ms | 0.09 ms | 0.57 ms | 0.69 ms |
| 2,048 | 8 MiB | 0.61 ms | 0.31 ms | 0.92 ms | 1.34 ms |
| 8,192 | 32 MiB | 0.68 ms | 1.19 ms | 1.87 ms | 3.56 ms |

Both DMA paths reproduced every selected-resident output bit. At 8,192 far
rows the coalesced path used two copies, one per plane. The per-page path
synchronized each of its 256 copies. The timings exclude page selection and
host gathering. This measures one kernel with synthetic markers. It does not
measure model retrieval or decode at original, noncontiguous page positions.

**Original-position model probe.** The offline `oracle-pages` feature masks
full-attention scores in place. On a 15K-token Mini fixture it keeps two
1,024-token far spans and the newest 1,024 tokens for each query. The two
spans contain source fragments at positions 64 and 8,192. Dense BF16 and the
oracle both returned the exact identifiers `ORCHID_ROUTE` and
`archive_heliotrope`. The masked run preserved absolute positions, including
their contributions to relative bias. Its first readout took 220 ms against
219 ms for dense. The mask still uses the dense kernel schedule.
A third run copied the selected K/V for all eight full-attention runs to
pinned RAM, cleared the selected device spans and restored them to their
original addresses. The 64 MiB upload took 2.60 ms and the first logits
matched the resident oracle bit for bit. The generated identifiers also
matched. This staging run keeps the original dense VRAM allocation.

**Compact active history on B70.** The offline engine can move a populated
slot's full-attention K/V allocations to pinned RAM and free their original
device allocations. Each full-attention run gathers the fixed far windows
and the aligned recent tail into one reusable compact GPU allocation. The
kernel keeps original positions and chunk reduction order and skips loads
for omitted tiles. Sliding and convolution state stay resident on the card.

| Mini, 15K code fixture | First readout | Mean of 16 forced decode tokens |
| --- | ---: | ---: |
| Dense BF16, VRAM | 218.93 ms | 38.80 ms/token |
| Original-position mask, VRAM | 220.05 ms | 38.92 ms/token |
| Compact fixed pages, pinned RAM | 229.11 ms | 41.51 ms/token |

For one 16K slot at three cycles the move released 512 MiB of device
allocations. The reusable staging allocation was about 14 MiB at a 512-row
block limit, for about 498 MiB reclaimed. The compact first logits and the
decoded answer matched the original-position oracle. These are single-run
results, with a dense prefill before the move.

**Direct RAM cartridge mount on B70.** The offline engine can open two
128K RAM-backed slots and report 8 GiB of pinned full-attention history in
its mandatory host memory terms. It allocates and accounts for the GPU
staging and recent-window rings at open. Mount writes global K/V directly
to pinned RAM, with sliding and convolution state in VRAM. The GPU-resident
recent mirror is seeded at mount/activation and updated as new rows arrive.

The 6,003-token artifact mounted in 35.75 ms into the RAM slot and 33.82 ms
into the VRAM slot, one warm sample each. The fixture chained the artifact
from a RAM prefix into a second RAM slot at 12,006 positions. The first
readout, readout after remount, and readout after advancing across the
recent-window wrap matched the VRAM masked reference bit for bit.

**Proposed serving work.** The offline path uses two fixed 1,024-token far
spans. Use the announced host and device costs for admission and connect
the RAM-slot mount operation to explicit Council selection. Measure
decode across longer contexts and varied repository questions before
enabling query-aware page selection.

**BF16 page ranking probe.** On a synthetic 64K context, a 512-byte BF16
min/max sketch per 64-token page bounded every exact key score for one head
and query. Scoring and ranking took about 0.12 ms on the host versus 3.4 ms
for an exact K scan. With 32 far pages and a resident 1K tail, both planted
needles were selected and 99.1% of dense attention mass was retained in that
fixture. The diffuse fixture retained only 4.8% and selected 3 of its exact
top 32 pages. This probe is offline and does not test model answers or
transfer. It leaves the fixed-page model path in place.

**Model-query replay.** The offline capture records the actual BF16 keys,
queries, relative-bias projection and sinks of one dense Mini full-attention
run. It recomputes attention mass on the host with the original positions,
including the recent 1K tokens and the sink in every budget. The fixture has
two source fragments separated by repository text. These are separate
captures at different full-attention runs, with 24 heads per capture.

| Context and run | Far pages | Sketch median mass | Best mass at same budget | Heads selecting both evidence pages |
| --- | ---: | ---: | ---: | ---: |
| 32K, first | 8 | 8.3% | 36.6% | 0/24 |
| 32K, first | 32 | 22.8% | 58.5% | 2/24 |
| 32K, first | 128 | 58.2% | 90.8% | 13/24 |
| 64K, last | 8 | 32.5% | 66.9% | 1/24 |
| 64K, last | 32 | 46.3% | 84.7% | 8/24 |
| 64K, last | 128 | 82.8% | 94.7% | 17/24 |

Median host sketch scoring and sorting took 0.053 ms/head at 32K and
0.107 ms/head at 64K. At 128 pages the worst head retained only 30.3% and
6.7%, respectively. Best mass uses the exact dense per-page sums, a
reference for the budget rather than a candidate implementation.
The probe measures coverage, not generated answers or transfer cost.

**Quality gate for page selection.** Prefill the full BF16 code fixture once,
save its snapshot, and restore the same bits before each answer. Compare dense
attention, two pinned 1,024-token evidence spans, and two spans chosen using
exact attention mass from a captured question query. Keep the newest 1,024
tokens in the selected paths. Check an exact symbol and a cross-file answer
separately. The automatic control uses one dense capture and a static page
list, with no online ranking claim. If the dense control passes but pinned
pages fail, revisit the budget or add recent and anchor coverage. If pinned
pages pass but exact-mass selection fails, test evidence-aware ranking before
spending time on a cheaper sketch or a 128K run. When all three pass, replay
at 128K and measure scoring, staging, and decode separately.

The gate passed both questions at 16K and at 65,527 tokens. The exact-mass
selector chose 64-token page starts 0 and 24 for the constant question,
and 0 and 128 for the cross-file question, at both depths. At 64K the
question prefill to first logits was 205–210 ms dense, 178–182 ms pinned,
and 180–182 ms with the selected windows. Computing the selection from the
already-captured query and keys took 9.9–12.6 ms on the host. The selected
readout timing excludes the dense pass and transfers used for capture.

At 131,063 tokens on the B70, both answers passed in all five modes.
The exact-mass selector chose page starts 0 and 128 for both questions.
Each decode number is the median over 16 forced tokens, reported as a
range across the two questions. Timings are in milliseconds.

| Mode | Snapshot restore and activation | Question to first logits | Median decode per token |
| --- | ---: | ---: | ---: |
| Dense, VRAM | 397–398 | 241–248 | 68.6 |
| Pinned pages, VRAM | 397–398 | 182–186 | 42.0 |
| Exact-mass pages, VRAM | 396–398 | 182–186 | 42.0 |
| Pinned pages, RAM | 257–258 | 193–198 | 45.2 |
| Exact-mass pages, RAM | 257–258 | 194–198 | 45.1–45.2 |

Host scoring took 17.8–21.5 ms after capture. The VRAM selection reduced
decode time by about 39% and RAM-backed selection by about 34% versus
dense VRAM. This fixture supports testing explicit page selection on
larger code tasks. Before enabling automatic selection, measure answer
quality with evidence spread across the prefix and include ranking and
transfer costs in end-to-end latency.

**64K distractor gate.** Two questions required matching a production
constant to a dispatch target in a distant file. Each had lookalike mock
entries. All selected paths had two 1,024-token windows plus the recent
window. The BF16 extrema sketch normalized far-page scores within each
head, then summed scores across heads to choose the two windows.

| Mode | Exact answers | Evidence pages found | Restore to answer |
| --- | ---: | ---: | ---: |
| Dense | 2/2 | 4/4 | 687–692 ms |
| Pinned | 2/2 | 4/4 | 605–608 ms |
| Exact attention mass | 2/2 | 3/4 | 1,109–1,115 ms |
| BF16 extrema sketch | 0/2 | 1/4 | 1,101–1,104 ms |

The automatic totals include a separate dense restore and query capture
(493–495 ms), ranking, and the selected replay. Sketch construction took
6.0–8.2 ms and scoring took 0.63–0.76 ms. The sketch chose the same two
windows for both questions, starting at pages 0 and 63. Exact attention
mass found both dispatch targets but missed the second production
constant. The second answer was still correct, so answer accuracy alone
would overstate evidence coverage. The sketch failed the 64K quality
gate.

**64K source-index replay.** Build a fixture index from production
declarations and dispatch annotations with token offsets. Look up the exact
identifier in the question, follow its route key, and select one window per
source location. The lookup used neither the expected answer nor a dense
query capture. Both answers were exact and all four evidence pages were
present. The index selected windows at pages 1 and 128 for ORCHID_ROUTE
and 512 and 896 for IRIS_ROUTE.

| Mode | Exact answers | Evidence pages found | Restore to answer including selection |
| --- | ---: | ---: | ---: |
| Dense | 2/2 | 4/4 | 686–696 ms |
| Pinned | 2/2 | 4/4 | 606–609 ms |
| Source index | 2/2 | 4/4 | 608–609 ms |

Lookup took 1.7–2.0 µs on this two-binding fixture. Index construction
took 5.5 µs and ran before the timed requests. This measures selection
from explicit relations in synthetic source. To test repository discovery,
build the index from actual Rust source and use questions whose answers
require following references across files.

**64K real-source replay.** Place four unchanged function excerpts from
three Nagaya Rust files at distant offsets in a mixed source prefix. A
lexical index selects a named caller and its unique cross-file callee
among those excerpts. With the same two-window budget, the index found
all four evidence windows. Dense, pinned, and indexed replay all gave
the exact answers.

| Question | Indexed pages | Dense | Pinned | Indexed |
| --- | --- | ---: | ---: | ---: |
| Budget tiers inserted by the store constructor called by `open_store` | 1, 512 | 740 ms | 638 ms | 637 ms |
| Method used to publish the row count by the snapshot writer called by `rewind` | 128, 896 | 634 ms | 564 ms | 564 ms |

Times include restore and answer generation. Indexed times also include
lookup, which took 3.1–3.9 µs. The corpus uses curated excerpts in repeated
source filler. The index only resolves exact names and unique cross-file
calls among indexed excerpts. A repository-scale test should index whole
files and measure resolution with duplicate names, aliases, and missing
or ambiguous references.

**Whole-file replay.** Index complete `park.rs`, `council/build.rs`, and
`nagaya-store/src/lib.rs` source files and map definition lines to BF16
cache pages. The three files filled 72,687 tokens. Resolve the named caller,
follow explicit imports and qualified calls, and select one window per
definition. The probe rejects multiple candidate callers or callees.
Host tests cover an import alias, same-name exports in two namespaces,
an ambiguous caller, an ambiguous callee, and missing symbols.

| Question | Indexed pages | Dense | Pinned | Indexed |
| --- | --- | ---: | ---: | ---: |
| Budget tiers inserted by the constructor called by `open_store` | 14, 732 | 769 ms | 660 ms | 660 ms |
| Row-count method used by the snapshot writer called by `rewind` | 446, 569 | 664 ms | 582 ms | 582 ms |

All modes answered both questions exactly. The index selected the same
four evidence windows as the pinned control. Index construction took
0.52 ms offline. Indexed times include lookup (10–15 µs), restore, and
generation. This lexical probe covers three files and two named callers.
It does not perform Rust name resolution for arbitrary modules, macros,
traits, or re-exports.

## Memory

### M1. Slots that grow

- Fact: the engine declares the cache of every slot as one mandatory term (`src/spec.rs:462` of the engine crate).
  The profile of the DGX Spark example has 4 slots of 131,072 positions: 9.1 GB, also for a chat of 100 tokens.
- Fact: a position costs 16 KB in the 8 full runs with an `e4m3` cache. The 40 sliding rings have a fixed size.
- Fact: the spec has the mechanism. An elastic term has a unit, a minimum and a maximum, and it changes size only
  between quanta (spec 4.2, 4.4, 4.5). The bits of this engine do not depend on the size of a slot.
- Idea: make the full planes of a slot an elastic term, with a unit of some thousand positions. The attention
  reads the cache in chunks of keys, so a plane can be a table of chunks.
- Gain: more slots in the same budget. The rows of milestone 37 step 12 need one slot for each row, and 16 slots of
  131,072 positions take 36 GB today.
- Bits: no change.
- This is not particular to the model. Each engine with a cache that grows by position can declare it this way.
- First measure: whether the driver commits the pages of an allocation at once on this GPU. Read `MemAvailable`
  before and after an open. If the pages come at the first touch, only the ledger needs the change.

### M2. The scratch of a prefill

- Fact: the spec lets a term change its bytes by the kind of quantum (spec 4.2). The work term is small today.
- Idea: when P5 raises the block, declare the scratch of a prefill as its own term, so that a decode does not hold
  it.

### M3. Touch each weight page at the load

- Fact: `erisinky` reads each page of the weights from the GPU at load. It reports a slow first read of an expert
  that no token picked before.
- First measure: the time of the first decode steps after an open against later steps, by expert.

## Intelligence

These items change what the model can do, not how fast a step runs.

### I1. The cycles as a dial

- Fact: the engine runs 1 to 5 cycles, and a context picks the count. A step at 5 cycles takes 44 ms at short
  context, against 30 ms at 3 (the latency table of the binding). A step at 1 cycle runs 24 runs, not 48.
- Idea: measure the quality at each count of cycles on one set of tasks. Then map the effort of a request to a
  count of cycles.
- Open: the model card and the varloop research model say what the cycles are trained for. Read them first.
- First measure: the loss of the next token on PG-19 text at 1 to 5 cycles, on the GPU. It needs no new code.

**Related architecture.** [Mixture-of-Loops Transformer](https://arxiv.org/abs/2611.34923) trains a loop to
restart from embeddings and read preceding-loop KV only at earlier positions. This removes the same-position
feedback dependency and permits single-traversal decode. Its U-MoLT latency result (996.6 ms versus 1,000.6 ms
for non-looped OLMo3) measures a 4,096-token prefill and 64 decode steps at about 113M parameters.
Inkling 2's recurrence still runs at each position. Keep cycle count in the cartridge manifest and measure the
cycle dial on Inkling separately. A future engine with trained cross-loop memory would need its own state layout.

### I2. Many rows for one answer

- Fact: 16 rows give 234 tokens each second in all, 6.4 times the rate of 1 row.
- Idea: run several samples of one question as rows, and let a vote or a judge pick. `docs/swarm-ideas.md` holds
  such ideas for another engine. They need M1, because each sample is a slot, and a fork of a slot copies its cache.

### I3. The parts that are not built

- The vision tower, the taps and the control vectors are step 13 of milestone 37.
- The MTP head is D1. It no longer waits (2026-11-27).

## The order

1. P1, then P2: the two largest parts of a block. They move no bits, and the profile test shows each gain. Done
   (2026-11-29) to 1,196 tokens each second on PG-19. What is left of a block of 512 rows: the experts 179 ms,
   `PROJ` 80 ms, `ATTN` 57 ms, the gates and `ROUTE` and `MIX` 51 ms, `OUT_MIX` 31 ms.
2. D1: steps 1 and 2 of "The draft head", then the go or stop of step 3. They need no kernel work, so they run
   beside item 1.
3. P7 and L1 together: one staged step serves the prefill and the decode at depth.
4. M1, with the rows of step 12.
5. P3 to P6 and D3 to D5: small gains, in any order.
6. I1 and L4: measures that need GPU time and no kernel work. They can run between the lanes.
7. D2, L2 and L3 last: they move bits, and they need the wider gates of L4.
8. P9 runs on BMG alongside the GB10 work. L5 follows L2 and starts with dense and sparse cache controls.

## The tools

- `cuda_pass_profile` prints the op table for 1, 16 and 512 rows. Its header gives the command. Run it in a release
  build, with `nagaya.service` stopped.
- `cuda_latency` gives the times by position and format. `cuda_retrieval` gives the retrieval and the snapshots.
- `cuda_probe_prefill` holds the probes of the block form.
- `cuda_verify_cost` prints the cost of a verify pass in decode order (1 to 8 rows, every logit row) and of a draft,
  through the engine with the drafter, at 4K, 32K and 128K (`--ignored`; D1b, stage f).
- `cuda_block_cost` prints the time of a block of 17 to 512 rows on PG-19 text (`--ignored`,
  `the_time_of_a_block_of_many_rows`). `NAGAYA_TEST_NO_BLOCK_CUBIN=1` runs each block in the first cubin.
- To time the parts of an op, add clocks behind a define of the profile build: worker 0 adds `%globaltimer` to
  words of shared memory, and the flat shape writes them in place of the block stats. The lane of 2026-11-29 did
  this for the up op and did not keep it. A read of the timer must depend on a value that the part before it
  made, or it runs early (`globaltimer_after` of `megakernel.cu`).
