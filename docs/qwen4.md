# Qwen4-35B-A3B on `gfx1151` — Working Plan (Ephemeral)

> **Status:** Ephemeral working plan for Milestone 38 (`nagaya-family-qwen4` + `nagaya-mk-qwen4-gfx1151`). Normative rules live in `docs/engine-abi.md` ("Qwen4") and `docs/milestones.md` (Milestone 38). Remove or fold into normative docs once Milestone 38 closes.

## 1. Role and Hardware Target

- **Primary target:** `gfx1151` unified memory (128 GB host RAM, 112 GiB nagaya pool). This machine is dedicated to high-precision, long-context persistent-agent runs on `Qwen/Qwen4-35B-A3B-FP8`, paired across the cluster with `Inkling-2-Mini` on `sm121` and smaller/quantized models on `bmg` cards.
- **Portability:** Keeping the host spec, FP8/PLE formats, safetensors reader, and `f32` host reference forward cleanly separated from `hip/` lets future `sm121` (native FP8 tensor cores) or `bmg` ports reuse the same family crate, oracle fixtures, and checkpoint layout.
- **Full nagaya integration goal:** Text engine -> conformance & oracle -> Council v2 (`gogi-conformance`) -> context records, decoded head, shared prefix, multi-reply forks -> long contexts (256K–512K+) -> lab taps (`residual`, `fold`), control vectors, latent steps -> vision tower (ViT) -> MTP speculative drafting.

## 2. Checkpoint Comparison: Official FP8 vs BF16 vs Unsloth `Q8_0`

Measured on 2026-12-04 from Hugging Face repo metadata and local 33-shard header validation:

| Variant | Format | Total Size | Sensitive Layers | Oracle & Portability |
|---|---|---:|---|---|
| **`Qwen/Qwen4-35B-A3B-FP8`** (chosen) | Safetensors (33 shards, official Qwen) | **60.16 GB** (37.87 GB text + 20.48 GB PLE + 0.89 GB ViT + 0.91 GB MTP) | **All BF16/F32**: `embed_tokens`, `lm_head`, all GDN, all full-attention QKV/O & indexer, all hyper-connections, MoE router, shared experts, PLE projections, ViT, MTP | Direct `transformers` `qwen4_moe` oracle; native FP8 on `sm121`; clean register unpack on `gfx1151`/`bmg`; single unified checkpoint |
| `Qwen/Qwen4-35B-A3B` | Safetensors (BF16) | 113.65 GB | All BF16/F32 | Exceeds usable headroom of a 112 GiB pool once store + KV slots are counted; 2x active bandwidth per decode token |
| `unsloth/Qwen4-35B-A3B-GGUF` (`Q8_0`) | GGUF (2 shards + separate `mmproj` + `MTP/`) | 59.99 GB (+ 0.90 GB `mmproj-BF16`) | Depends on converter recipe | 7-bit linear mantissa per 32 weights (8.5 bpw) can have slightly lower uniform noise on outlier-free blocks, but lacks native FP8 tensor-core path on `sm121`, splits vision/MTP into sidecars, and diverges from the `transformers` safetensors oracle |

**Why FP8 wins for `nagaya-mk-qwen4-gfx1151`:**
1. Official Alibaba FP8 calibration keeps every non-expert, non-PLE weight in full `BF16`/`F32` (`embed_tokens`, `lm_head`, all GDN, all full-attention QKV/O and QSA indexer projections, all hyper-connections, router, shared experts, PLE projections, vision tower), quantizing only the routed MoE experts (`[128, 128]` block `F8_E4M3`) and the 20B PLE n-gram table (scalar `BF16` scale over `F8_E4M3`).
2. Keeping the 20.48 GB PLE table mmap'd (`MADV_RANDOM` + per-pass `MADV_WILLNEED`, as in `nagaya-mk-qwen38-gfx1151`) puts GPU-resident text weights at **37.87 GB (35.27 GiB)**.
3. With the default long-context slot pool (`2 x 32K + 2 x 256K` = 26.26 GiB, configurable in `[engines.config]`, decided 2026-12-04) plus 296 MiB pass scratch and 10 MiB control table, total mandatory memory is **61.86 GiB** — fitting alongside `qwen-image-fusal` (~34.82 GiB) and the 2 GiB host store inside the 112 GiB pool with ~13.3 GiB free.
4. Active weight reads per decode token are ~3.8–4.5 GB in FP8 vs ~7.6+ GB in BF16 (roughly 2x higher bandwidth-bound decode ceiling on `gfx1151`).
5. **Exact `gfx1151` WMMA match:** Every finite FP8 E4M3FN value (`2^-9` to `448`, 3-bit mantissa) is **bit-exact in `f16`** (`2^-14` to `65504`, 10-bit mantissa). Because each `[128, 128]` block shares a single `weight_scale_inv`, prefill and batched decode can feed exact E4M3-as-`f16` weights directly into `v_wmma_f32_16x16x16_f16` (just like `qmmh.h` in `nagaya-mk-qwen38-gfx1151`) and apply `weight_scale_inv` once per 128 K-elements in `f32`.

## 3. Architecture Delta vs `nagaya-mk-qwen38-gfx1151` (`qwen4_exp` -> `qwen4_moe`)

`Qwen3.8-Flash-Next` (`qwen4_exp`) was the prototype for Qwen4. `Qwen4-35B-A3B` (`qwen4_moe`) keeps the same structural skeleton with cleaner dimensions and five key differences to watch:

| Component | `qwen38` (`qwen4_exp`) | `qwen4` (`qwen4_moe`) | Implementation note |
|---|---|---|---|
| Layers | 48 (36 GDN + 12 QSA) | **40** (30 GDN + 10 QSA, `il % 4 == 3`) | Smaller state, fewer launches |
| Hidden / HC | `2560`, 4 streams (`10240`), rank `320` | **`2048`**, 4 streams (`8192`), rank **`256`** | Same `Qwen4MoeTextGatedResidual` math |
| GDN heads & gate | 16 K / 48 V (`head_dim = 128`), sigmoid gate, GGUF tiled `kh = p % 16` | 16 K / **32 V** (`head_dim = 128`), **`output_gate_type = "sigmoid"`**, safetensors `repeat_interleave` **`kh = p / 2`** | Verify `kh = p / 2` vs GGUF's `p % 16` when porting `gdn.h` |
| QSA heads | 24 Q / 2 KV (`head_dim = 256`), RoPE 64 | **16 Q** / 2 KV (`head_dim = 256`), RoPE 64, M-RoPE `[11, 11, 10]` | Indexer unchanged: 4 Q / 1 KV x 128, ratio 4, budget 2048 |
| MoE | 512 experts, top-10, `ff = 640` | **256 experts, top-8**, `ff = 512`, shared `512` | Softmax routing with `norm_topk_prob = true` |
| PLE n-gram | Layer 1, 16x160=2560, GGUF table | **Layer 1** (`ple_layer_ids = [2]`), 16x128=2048, 128 shards `[1_250_028, 128]` `F8_E4M3` + scalar `BF16` scale | Hash multipliers derived via `splitmix64` (`seed = 1234`, primes >= 10,000,000) |
| Weights | GGUF `UD-IQ4_XS` (65.5 GB) | Safetensors `F8_E4M3` `[128, 128]` (31,616 tensors) + `BF16` (1,254 tensors) | Pure Rust strict sharded reader; reject NaN codes `0x7F`/`0xFF` |
| Tokenizer & Chat | GGUF BPE + Jinja template | **`tiktoken.model`** (248,044 base + 276 special = 248,320) + segment-based `Qwen4ChatEncoder` (`encoding_qwen4.py`) | Native segment encoder prevents `<think>`/`<tool_call>` injection and matches training token IDs |

### State Budget per Slot (`f32`)

- Fixed: `gdn_state` (62,914,560 B) + `gdn_conv` (2,949,120 B) + `ple_conv` (294,912 B) + `ple_hist` (8 B) = **66,158,600 B (~63.1 MiB)**
- Per token: `kv` (40,960 B) + `idx_keys` (5,120 B) + `idx_pooled` (1,280 B) = **47,360 B (46.25 KiB)**

| Slot Capacity | State Bytes | GiB |
|---:|---:|---:|
| 32,768 | 1,618,051,080 | 1.51 GiB |
| 131,072 | 6,273,728,520 | 5.84 GiB |
| 262,144 | 12,481,298,440 | 11.62 GiB |
| 524,288 | 24,896,438,280 | 23.19 GiB |
| 1,048,576 | 49,726,717,960 | 46.31 GiB |

## 4. Phased Execution Checklist

Each phase ends with `cargo fmt --all`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace --tests`, and `cargo test --workspace --tests --no-default-features` green (plus `--features hip` checks once HIP code lands).

### Phase 0: Download, Spec, and Crate Scaffolding (Done)
- [x] Download `Qwen/Qwen4-35B-A3B-FP8` (60.16 GB, 33 shards).
- [x] Record **Proposed** ABI in `docs/engine-abi.md` ("Qwen4") and Milestone 38 in `docs/milestones.md`.
- [x] Create `crates/nagaya-family-qwen4`: `tiktoken.model` BPE tokenizer + `Qwen4ChatEncoder` + `parse_assistant_response_ids`. Validated exact 36-token match against `README-tokenizer.md`.
- [x] Create `crates/nagaya-mk-qwen4-gfx1151`: `formats.rs` (E4M3FN + `[128, 128]` block & scalar PLE expansion), `ple.rs` (splitmix64 + prime table + row IDs), `safetensors.rs` (strict sharded reader), `spec.rs` (`config.json` validator + `Limits` planner). Validated all 33 shards, 128 PLE shard shapes, and real FP8 expert expansion.

### Phase 1: CPU Reference Oracle & Family Fixtures (Done)
- [x] Prepare an isolated CPU Python venv with `transformers` containing `qwen4_moe` + `tiktoken` (never edit external repos; run with `PYTHONDONTWRITEBYTECODE=1 nice -n 19 ionice -c3`).
- [x] Write `tools/qwen4_family_fixture.py`: capture `Qwen4Tokenizer` + `Qwen4ChatEncoder` + `parse_assistant_response_ids` outputs across multi-turn chats, thinking effort levels (`off`/`low`/`high`/`xhigh`), `preserve_thinking`, tool schemas, tool calls, tool-result reordering, and control-token injection cases. Keep fixtures < 1 MB.
- [x] Write `tools/qwen4_reference.py` & `tools/qwen4_oracle_fixture.py`: run 5 oracle prompts on CPU in `f32` (expanding FP8 weights via the reference loader) and capture top-64 logits, logsumexp, and intermediate per-layer residuals (including layer 1 PLE output, layer 0 GDN, layer 3 QSA, and final `hyper_connection_mixer` output).

### Phase 2: Complete `nagaya-family-qwen4` (`impl Family`) (Done)
- [x] Implement `nagaya_council::family::Family` (`render`, `decision_read`, `raw_read`, streaming `ReplyParser`, `tokenize`, `tokenize_special`, `detokenize`, `pieces`, `template_id`, `vocab_size`, `thinks`).
- [x] Map `thinking: false` -> `reasoning_effort = "off"`, `thinking: true` -> `reasoning_effort = "high"` (`preserve_thinking = true`), keeping `ReasoningEffort` typed for future council extensions.
- [x] Support continuations (`continue: true`), control-text reporting (`control_hits`), and canonical `template_id` stability tests.
- [x] Gate every behavior against the Phase 1 reference fixtures.

### Phase 3: Pure-Rust Host Reference Forward (`nagaya-mk-qwen4-gfx1151/src/host.rs`) (Done)
- [x] Implement host `f32` forward pass reading real safetensors weights:
  - `embed_tokens` + `hc_count = 4` stream broadcast
  - Layer 1 PLE (`ngram_embedding` FP8 gather -> `key_proj`/`value_proj` -> grouped norms -> sqrt-sign gate -> dilated causal conv1d)
  - `Qwen4MoeTextGatedResidual` (grouped `+1` RMSNorm, `silu(down/4)`, `sigmoid(up)`, mean mix, `2 * sigmoid(inject/4)`)
  - `Qwen4MoeTextGatedDeltaNet` (conv1d kernel 4 + SiLU, L2-normalized Q/K, gated delta recurrence, `RMSNormGated` with **`sigmoid`** gate)
  - `Qwen4MoeTextAttention` + `Qwen4MoeTextQSAIndexer` (Q+gate split, `+1` Q/K norm, 64-dim split-half `rotate_half` RoPE, 4x compressed mean->norm->RoPE indexer, ReLU top-512 block selection, causal sparse attention, `sigmoid(gate)`, `o_proj`)
  - `Qwen4MoeTextSparseMoeBlock` (softmax top-8 router with `norm_topk_prob = true`, FP8 `[128, 128]` routed SwiGLU experts, BF16 sigmoid-gated shared expert)
  - Final `hyper_connection_mixer` + `lm_head`
- [x] Gate host forward against the Phase 1 CPU oracle (every intermediate layer residual + top-64 logits + logsumexp) and verify multi-step KV/GDN/PLE cache equivalence against full-sequence prefill.

### Phase 4: `gfx1151` HIP Kernels & Persistent Megakernel (`hip/`, `--features hip`) (Done)
- [x] Add `build.rs` compiling `hip/` with `hipcc --offload-arch=gfx1151 -ffp-contract=off -fno-fast-math` (gated on `CARGO_FEATURE_HIP`), recording compiler/HIP versions and archive SHA-256 for `Identity::numbers`.
- [x] Build weight uploader & mmap'd PLE table loader (`arena.rs`, `ple.rs` host gather with `MADV_RANDOM`/`MADV_WILLNEED`), keeping GPU-resident weights packed (`F8_E4M3` + `weight_scale_inv` + `BF16`, 35.28 GiB locked in 2.2–3.3 s).
- [x] Port/implement `gfx1151` device ops with per-op GPU tests gated against the Phase 3 host forward:
  - FP8 `[128, 128]` dequant-in-register GEMV/GEMM (`mm_fp8`, exact F32 + WMMA F16/BF16) and BF16 GEMV/GEMM (`mm_bf16`)
  - Hyper-connection mix/inject + grouped `+1` RMSNorm + PLE block
  - Gated DeltaNet (conv1d + recurrent delta rule + **`sigmoid`** gated RMSNorm)
  - Qwen Sparse Attention + 4x compressed indexer + top-512 block selection
  - MoE top-8 routing + FP8 routed experts + BF16 shared expert
  - Persistent megakernel task ring (`mega.hip`: 181 VGPRs, 107 SGPRs, 0 B scratch, ~10.4 KiB LDS, grid 80) supporting batched decode segments (`max_segments <= 16`) and split-invariant checkpoint grain (`256`).
- [x] Implement `nagaya_abi::Engine` (`parts`, `coverage`, `slots`, `last_error`, `pass`), `residual`/`fold` taps, device control vectors (`Add`/`Ablate`/`Clamp`), and canary checks (`Identity::canary_hash` recorded for both `QWEN4_FAST_MM=1` and `0`).
- [x] Run `nagaya-conformance` (8/8 applicable gates pass, 0 fail) and oracle bench on `gfx1151`:
  - `QWEN4_FAST_MM=1` (default WMMA): 554.3 tok/s prefill, 13.36 tok/s batch=1 decode (74.86 ms/tok), 23.79 tok/s batch=2 decode; 5/5 exact argmax & 8/8 top-8-in-top-16; 27 vs 16+11 split bit-exact (`0.0000e0`).
  - `QWEN4_FAST_MM=0` (exact F32): 197.1 tok/s prefill, 17.98 tok/s batch=1 decode (55.60 ms/tok), 28.69 tok/s batch=2 decode; 5/5 oracle prompts within `max_top64_diff = 9.54e-6..2.48e-5`.

### Phase 5: Council Integration, Long Context & Deployment (Done)
- [x] Add `crates/nagaya/src/qwen4.rs` (`Qwen4Factory`, `served_names`, `open_problem`, `describe`, `open_family`) and register in `Registry::compiled_in` (`--features hip`) and `FamilyRegistry::compiled_in`.
- [x] Verify `2×32K + 2×256K` slot pool allocation on `gfx1151` (`3,088 MiB + 23,808 MiB` slots, `292.15 MiB <= 296.00 MiB` pass scratch, `35.28 GiB` locked weights, ~61.86 GiB mandatory total — fits alongside `qwen-image-fusal` and 2 GiB store inside the 112 GiB pool).
- [x] Add example profile entries in `deploy/strix-halo/` and update `docs/deploy.md`, `docs/engine-abi.md`, & `AGENTS.md`.
- [x] Run `hip_qwen4_process` (`gogi-conformance` with clean park-and-restart) against `mk-qwen4-gfx1151` on `gfx1151`: **490 OK, 15 SKIP, 0 FAIL** (reopened in 5.0 s).

### Phase 6: Lab Routes, Vision, and MTP Speculative Drafting
- [ ] **Lab routes & latent steps:** Engine-side `residual` (4x2048 streams) and `fold` (2048 post-mixer row) taps and device control vectors (`add`, `ablate`, `clamp`) are verified bit-exact against host; wire latent steps and `project`/`trace` lab routes as needed.
- [ ] **Vision (`model.visual.*`, 0.89 GB):** 27-layer ViT (`hidden_size = 1152`, patch 16, spatial merge 2, `out_hidden_size = 2048`), 3D M-RoPE (`mrope_section = [11, 11, 10]`), `tokens+rows` engine inputs, image preprocessing in `nagaya-family-qwen4`, gated against `transformers` `AutoProcessor` + vision oracle.
- [ ] **MTP Drafting (`mtp.*`, 0.91 GB):** 1-layer full-attention + MoE MTP drafter integrated via `nagaya_abi` drafts capability (`spec 6.14`), verifying bit-exact equivalence with undrafted greedy/sampled outputs and measuring net decode speedup.
