# Reviews

This doc records each review of the nagaya's docs, the spec of an exokernel for megakernels, and what we did with
each finding. The reviews read the drafts against the first Qwen3.8 engine and mkviolet, the two learning megakernels
that `docs/ontology.md` defines.

## 2026-10-17: kaibo consult on the first drafts

Cast `deepseek` (explorer and synth `deepseek-flash`), 539k tokens in, 83k out. kaibo could read only gmk. Thus we
staged the drafts there for the review. We added copies of `capi.hip` and `engine.h` of the first Qwen3.8 engine, and
of `gemma4.rs`, `held.rs`, `protocol.rs` and `hot_handoff.rs` of mkviolet. We deleted the copies after the review.

Verdict: the inventory of both engines was largely right. That covers names, part numbers, fork sharing, slots,
the 0-14 / 15-29 split, the priority locks, arena attach and `FDSTORE`. The generalizations were not right.
"The first engine that breaks the ABI is the second one, not the third."

| # | Finding | What we did |
|---|---|---|
| 1 | The first Qwen3.8 engine reads cells whole (no range), so one of its snapshots is about 316 MB at n = 3584, not "fixed + new rows" | ontology: storage per engine; ABI: `cells_read(from, n)` |
| 2 | Parking by sealing changes the first Qwen3.8 engine's bits; `fused` and `QWEN38_FAST_QMM` change bits too | ontology: seal vs park, six conditions for identical bits; ABI D7; bit settings in identity |
| 3 | mkviolet's id omits slot geometry; the same chain joins for one slot size and fails for another (checked: `held.rs:312-325`, `gemma4.rs:1692-1693`) | D3: `geometry_key` in the id; later corrected: geometry changes coverage, not bits, and ids became content ids |
| 4 | The call list was the first Qwen3.8 engine's `Context`; mkviolet has slots, no fork, no seal | ABI split into core and declared capabilities |
| 5 | `stage_pass` lacks positions, meta, logit rows, snapshot, slot | D1: mkviolet starts with (a) |
| 6 | Sliding layers are rings, not append-only | fourth part kind: ring |
| 7 | mkviolet has 60 slabs and a spot check (checked: `gemma4.rs:284-287`) | arena = named fd set with check strength |
| 8 | `open` needs config and devices; the first Qwen3.8 engine has no device argument | `open(config)`; the wrapper sets the HIP device |
| 9 | Taps are single-segment, unfused only on the first Qwen3.8 engine | taps declared with conditions |
| 10 | The first Qwen3.8 engine needs token ids for PLE even with rows | D2: tokens, rows, or both |
| 11 | "One thread per card" was not mkviolet's rule | stated as a new nagaya rule |
| 12 | mkviolet stores no token count (`kv_high`, `pos0`) | slot entry corrected |
| 13 | mkviolet's `memfd` arena is host state, not weights | arena entry corrected |
| 14 | A branch block is not a segment: one slot, overwritten rows | segment entry: atomic, not a snapshot |
| 15 | Missing nouns: pass, stage, boundary, residual; "build" overloaded; pin vs lease | added; build = binary, history = chain; pin is a lease on a snapshot |
| 16 | Streams need period, deadline, late policy | stream entry; ABI "not covered" |

Unverified by the review (files outside the copies): the 256-token target, `YieldHook`, mkviolet `docs/03`
bandwidths, `council_v2.rs`, `stage.h`, `test_segments.py`, `docs/painter.md`.

## 2026-10-17: consistency pass (Claude, after D1 and D3)

@tobert asked for a read of every file for consistency and use of the ontology.

- The first Qwen3.8 engine's "stage" (`stage.h`, "A stage is one op with its arguments") is our op. Noted in Op; ABI
  telemetry is `op_times()`.
- Weights became a state object, but State object listed two kinds. Now three: weights, context, snapshot. (The
  identity's weights hash was the weights' content id. spec 12.2 later replaced it with two weight ids.)
- Leftovers from geometry in the id:
  - Boundary said that boundaries are in the id. Now they are in the recipe.
  - Quantum condition 4 said "same slot geometry". Now it says "a slot the coverage fits".
  - "Layout" and "geometry" named one thing. Now the term is geometry.
- Content id: the parent's id is hashed only for a piece of a chain; the first Qwen3.8 engine's whole snapshots have no
  parent.
- D1 said per-card use makes mkviolet two engines; Gemma 4 does not fit on one card, so per-card means smaller
  engines. D2 deferred to the first port. Decision status listed: D4-D7 not yet reviewed with @tobert.
- Machines: the third lab machine is the DGX Spark; the Strix Halo machine and the Spark are 128 GB unified LPDDR5X.
- References into other repos named their repo (mkviolet `docs/03`, `council_v2.rs`; the first Qwen3.8 engine
  `docs/painter.md`).
- README said the ABI "names as a contract" the residual boundary; it does not, D1 defers it.

## 2026-10-17: kaibo consult on the spec (job-1)

Cast `deepseek` (explorer and synth `deepseek-flash`), 238k tokens in, 85k out. kaibo read all seven files whole:
the spec, the ontology, the ABI, the README, `CLAUDE.md`, and the prior art. We asked for contradictions, gaps,
rules that cannot work, ontology misuse, and STE problems that the length checker cannot see.

kaibo listed about 95 findings. Claude checked the claims about the text. The triage:

| Verdict | About | Examples |
|---|---|---|
| Real, and changes the design | 12 | below |
| Real and small | 50 | D10 not in the "D1-D9" pointer; two weight ids against `weights_hash`; Store, Geometry, Loan, Owner and Chain not defined; span prefix `nagaya.job.` against span name `nagaya.job`; "weight" for D9 and for weights; "batch" with four meanings |
| Duplicates | 15 | the thread and ledger findings, three times each |
| Not right | 15 | below |

The 12 that change the design, and what we did:

| # | Finding | What we did |
|---|---|---|
| 1 | The ledger must admit `open`, but `limits()` exists only after `open` | a static `plan(config) -> limits` call |
| 2 | No thread writes the host and NVMe parts of the ledger | one ledger owner; device threads send requests |
| 3 | A D1(a) pass on two cards breaks one thread per device | one thread per device group |
| 4 | The audit's fresh process is a second GPU client | the audit runs after each start, in-process |
| 5 | v0 scope differs between the spec, README and ABI | image batch and training are in v0; the ABI gains both sections |
| 6 | D10 shapes by slot capacity, so equal coverage gives different content ids | cells and ring parts are shaped by coverage |
| 7 | D10 stores ring parts whole in a delta | a delta holds the rows after its parent's end |
| 8 | A refused restore would quarantine a good entry | quarantine only when verification fails |
| 9 | A lookup returns one entry, but a delta needs its chain | lookup returns the covering chain |
| 10 | An engine whose bits depend on cache size cannot have an elastic cache | that term is mandatory |
| 11 | The watchdog runs on the thread that it watches | the watchdog has its own thread |
| 12 | systemd reads `FileDescriptorStoreMax` before the nagaya starts | the unit file sets it, from the profile; fds drop only after a cold load fits |

Not right:

- Reclaim does not park through `part_write`. A park out uses `part_read`, which changes nothing. We kept one part:
  the device copy is freed only after the lower-tier copy is durable.
- `set_n` and `cells_write` do not allocate: the first Qwen3.8 engine sizes a context at `ctx_new(max)`. `attach` and
  `ctx_copy` do allocate, and we added them to admission.
- The count of six conditions in this file's first review is a dated record. It was right at that time.
- ds4's failed fit used medians per cell, and Theil-Sen was the correction. The fault was our wording.
- Boundaries need no ABI declaration. Clients mark them (`snap: true`); the engine only seals.

@tobert's answers:

- v0 is inference, image batch and training.
- The audit runs across restarts.
- D9's number is a "share".
- An engine that spans devices gets one thread for its device group.

The checker gap that kaibo found: `tools/ste_check.py` applies 25 words to every sentence. CLAUDE.md says 20 for an
instruction. The checker cannot yet tell an instruction from a description.

## 2026-10-18: kaibo consult on the agent brief (`AGENTS.md`)

Cast `deepseek` (explorer and synth `deepseek-flash`), 253k tokens in, 46k out. We asked kaibo to read the docs as
the deepseek-flash agent that writes the first code. It could not reach the first Qwen3.8 engine, so Claude checked its
claims in `capi.hip`. They hold, and its attach call takes a `/proc/<pid>/fd/<n>` path.

kaibo listed 24 findings. We corrected these in `AGENTS.md`:

- the fake engine's parts, slots, seal and determinism class; a broken fake engine for the gates;
- a `nagaya-conformance` crate, and milestones for store entries and conformance;
- the scheduler as a state machine, not a pure order function;
- the engine library through `libloading`, its shards in `QWEN38_SHARDS`, and no build of that engine by the agent;
- the ledger as an owned type with no lock;
- a commit prefix for changes to more than one crate, and `.gitignore` for weights;
- a rule for gaps: the agent writes a **Proposed** choice into the doc and commits it alone.

@tobert decided the nine design gaps in an interview on the same day:

| Gap | Decision | Where |
|---|---|---|
| trait shape | a core trait, one trait per capability, accessors that return `Option`; config is a TOML table | ABI "Rust shape" |
| memory terms | each term has a tier (`device(i)` or `host`) and kinds | spec 4.2 |
| byte rules | tensors in name order, data from a 4 KiB boundary, no padding between tensors | ABI D10 |
| recipe | BLAKE3 derive-key, tagged fields, chained at boundaries, tokens not text | spec 6.2 |
| join windows | 0 ms in v0, in the bootstrap config | spec 5.7 |
| shares | per engine, then by each term's minimum bytes; round down; report the rest | spec 4.4 |
| coverage | in the content id; fit is not | ABI D10, ontology |
| `close()` | a capability; the first Qwen3.8 engine does not declare it | ABI "Capabilities" |
| writes of the first Qwen3.8 engine | the wrapper checks preconditions first, then reads poison | ABI "How the Qwen3.8 engine maps" |

Claude also renamed the `admission` capability to `pass_check`, so "admission" names only the ledger's check. Check
strength is one enum: `full`, `spot` or `none`.

## 2026-11-15: kaibo consults on the work of 2026-11-14 and 2026-11-15

Two consults on the cast `gemini` (explorer `gemini-flash-latest`, synth `gemini-pro-latest`), another model family
than the one that wrote the changes. A consult on the cast `gpt` did not end: its account had no credits.

The first consult read the attention with no score buffer (`OP_ATTN_STREAM`, `kernels/lfm3_ops.cl`). It found no
defect in the barriers, the team scratch, the softmax, the masks, the scratch bound and the determinism.

| # | Finding | What we did |
|---|---|---|
| 1 | The x coordinate of each 2D block read is in elements, and the extension takes bytes | Not a defect. The three ops use the same form, and both forms match the reference to 2e-6 on the card |
| 2 | A block read of 16 rows passes the end of a ring that is not a multiple of 16 rows | No change. The first key is on a grid of 128, and the ring of the engine has 2,048 rows. The op states the rule, and no host check holds it for another caller |

The second consult read the row threads, the release of a device and the refused job. It found the row threads
sound: the position check, the state between the draw and its use, and the pool threads.

| # | Finding | What we did |
|---|---|---|
| 3 | A reclaim ended the release before its loads. After a refused load, the next reclaim answered that nothing was left | Repaired: the device stays released, and the next reclaim tries again. A test showed the defect first |
| 4 | A refused job ended as `Completion::Failed`, so its span had the status ERROR | Repaired: `Completion::Refused`, with the span outcome `refused` and no error status |

Not read by a review: the test cards, the change of the Gemma 4 engine to its two cards, and the profile changes.

## 2026-12-22: kaibo consult on Milestone 39 and spec approval

Cast `gpt-plan` (synth `gpt-6.2-sol`), 583k tokens in, 6.2k out, reading branch `m39-polish` (`docs/summarize.md`,
`crates/nagaya-council/src/summarize.rs`, `crates/nagaya/src/summarize.rs`, `crates/nagaya/src/http/summarize.rs`,
`crates/nagaya-family-lfm3/src/media/window.rs`, and `docs/spec.md`). Static review; `git` was unavailable inside the
sandbox.

| # | Finding | What we did |
|---|---|---|
| 1 | A 30-minute video stayed one `PreparedItem::Media` and could exceed a 32K Omni slot inside Map-Reduce | Repaired: added `split_windowed_video` / `VideoWindow` (`<= 8,192` multimodal positions, min cap `4,096`) with time-ranged `[mm:ss.t–mm:ss.t]` prefixes and per-slice ephemeral ids |
| 2 | `rendition_id` omitted effective `context_tokens`, `decision_context_tokens`, `text_tokens`, and `questions_per_spec` limits | Repaired: hashed all four limits in `RenditionSpec` / `derive_rendition_id` (`v2`) and updated `spec 11.20` |
| 3 | `EphemeralMap::insert` overwrote existing `Arc` values; single-window real IDs bypassed validation's guarded set and `recipe_mime` could reread an evicted object | Repaired: kept existing `Arc` immutable on duplicate registration, stored `(rows, resampled)` in `ephemeral_audios`, checked it first in `recipe_mime`, and passed `guarded_set` (separate from `ephemeral_set`) to validation |
| 4 | Peer forwarding carried top-level `object` inputs only, not objects nested inside stored `context` inputs | Documented in `spec 11.20`: `context` inputs resolve on the target node from its local record book and object store |
| 5 | `cite: true` returned `[]` when inputs produced zero non-empty source spans | Repaired: emit every extracted claim with `grounded: false, sources: []`; documented `MAX_CLAIMS = 32` and bullet extraction rules |
| 6 | The `timeout_ms: 0` `audio_out` test could time out during text generation before entering speech | Repaired: added a delayed `SpeechFrames::frame` test verifying `frame_calls >= 1`, HTTP 504, and 0 sealed WAV files; clarified shared scheduler deadline (`spec 5.8`) |
| 7 | Map-Reduce `keep_record: true` stores final synthesis digests rather than original media items | Documented in `spec 11.20` and `docs/summarize.md` (`record_id` holds the final synthesis context so it always fits `context_tokens`) |
| 8 | `section_heading_match` missed closing ATX `#` hashes; `parse_sections_markdown` parsed headings inside fenced code blocks; `sections_spec` had an undocumented 5th `complete` `noul` question | Repaired closing-hash trimming and fence tracking with unit tests; documented the 5th `noul` question required by the decision API |

Also repaired from the notes: used per-object ffmpeg version strings in `ephemeral_id`, removed the imprecise `spec 8.5`
citation on `rendition_id`, clarified `Part::Cartridge` flattening vs `spec 11.21`, labeled the 2026-12-21 live trial
table as pre-`v2`, and cleaned stale `Proposed` markers in `docs/milestones.md` and `crates/nagaya/tests/summarize_route.rs`.

