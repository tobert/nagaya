# Swarm ideas

This doc holds ideas, not rules. Milestone 29 builds some of them (`AGENTS.md`). @tobert asked for it on 2026-11-09.
The source is SwarmEvolve (arXiv 2611.08483): its parallel processing and its merge.

## The paper

*SwarmEvolve: Latent Agent Swarms for Evolutionary Discovery and Optimization*, by Qile Jiang and George Em
Karniadakis, arXiv 2611.08483, 2026-11-05. The code is `github.com/Qile-J/SwarmEvolve`.

It is an evolutionary search for programs, as AlphaEvolve is. Each round runs 10 swarms of 45 agents on one model:

- Each agent reads the problem, a focus prompt and one parent program. The agents of a parent share its KV cache.
- Each agent takes 40 latent steps. In a latent step, the last hidden state becomes the next input embedding, after a
  map and a rescale (LatentMAS). No text decodes.
- A novelty filter keeps the 30 agents of each swarm whose mean hidden states are the farthest apart.
- A summarizer reads one KV cache: the problem, the 30 agents, the parents and its instruction. It rotates the keys
  of each agent block to the offset of that block. Then it writes one program, and a CPU evaluator scores it.

The numbers, from the paper:

- The 450 agents of a round take about 4 s. A round takes about 1 minute.
- It reaches the 60-minute scores of OpenEvolve, ShinkaEvolve and CodeEvolve in a median of 3 to 8 minutes.
- With text agents of 40 tokens, the mean score is 0.796, against 0.804 with latent steps (Supplementary Table 1).
  Thus latent steps give speed more than quality.
- The paper names hybrid models as a limit, because their state is a summary of the past.

## LFM3 and the paper's limit

LFM3 is a hybrid of a friendly kind (`config.json` of `LFM3-1.7B`):

- The 13 convolution layers have a kernel of 7. Their state is the last 6 inputs, not a summary of the past.
- The 6 full attention layers see every block of a merged context.
- The 5 sliding attention layers see the last 256 positions only.

Thus the signal between agents flows through 6 of the 24 layers. Whether that is enough is a question for a trial.

The embeddings of LFM3 are tied. Then the map of a latent step is close to the identity for a small ridge weight. A
latent step is about this: take the last hidden state, and scale it to the mean norm of the embedding rows.

## What the nagaya has now

- **Decisions** run in parallel and merge at the output. A decision reads one case after each of up to 8 contexts,
  each from its own held snapshot (`nagaya-api` decisions). The pool merges the answer distributions: `linear`, or
  `loglinear`, where one context can veto. `leave_one_out` shows how much each context moves the result.
- **Branch blocks** feed a shared tail and several branches in one pass on Gemma 4 (spec 6.14, "Branch blocks").
- **The store** keeps each prefix once, by its recipe. Agents with one problem and one parent share that prefix.
- **The residual tap** reads the residual after a layer (spec 13.1). The mean hidden state of an agent comes from it.
- **Media rows** put rows of numbers at positions of a context (spec 11.11). A latent step is a row of this kind.
- **Segments.** The ABI lets several segments share a pass (`Engine::pass`, engine-abi `max_segments`). The scheduler
  joins them only when the engine declares `segments_exact` (spec 5.7).

A decision is the nearest thing to a swarm today. Its contexts are the agents, and its held snapshots are their KV
caches. The difference is the place of the merge. A decision merges probabilities after each read. SwarmEvolve merges
the caches, so one read attends to every agent.

## Batched passes on the LFM3 engine

A survey of the engine on 2026-11-09 found these facts:

- The engine refuses more than one segment: `MAX_SEGMENTS` is 1 (`nagaya-mk-lfm3-bmg/src/spec.rs:50`).
- The process sends one segment to each pass (`nagaya/src/service/build.rs:1131`).
- The weight ops already take `n` rows, and the shared buffers hold 512 rows. A prompt pass is already a matrix
  multiply of many rows. Thus a decode step of B contexts reads the weights once for B tokens.
- The state of a context is its slot: the convolution state, and the K and V planes. The rest is shared.
- The per-row work is small, and its ops exist. Each row needs a rotation at its position, an attention task on its
  slot, and a convolution task on its state.
- The head gives at most 16 logit rows (`spec.rs:53`), so B is at most 16. The task count at B = 16 is about 1,300,
  under the limit of 2,048.

The hard part is the bits, not the kernels. The matrix multiply takes another path for each range of row counts
(`nagaya-mk-bmg/kernels/megakernel.cl:785`, `:803`, `:827`). Thus the bits of a context would depend on its
neighbors in the pass. That breaks `segments_exact`, and the rule that a job and a seed give the same bits.

Two ways out:

1. A decode path whose sum order for a row does not change with the row count, also for one row. This is a new
   identity and one refill, and maybe a slower decode of one context.
2. Accept bits that depend on the batch for some served models, and declare it.

The steps, smallest first:

1. Decide the bits question.
2. Write `model::pass` over a list of slot and position pairs, behind `MAX_SEGMENTS` above 1. The card gate: B
   segments give the bits of B single passes.
3. Give each row its own control list, or join only segments with equal lists.
4. Declare `segments_exact`, and let `build.rs` pack the ready segments into one pass.
5. If the task count is too high: a rotation that reads a buffer of positions, and attention over many rows.

Batched passes help every client, not only a swarm. kaijutsu's seats and a text swarm would gain the most.

## Latent steps

A latent step could be a call: "take N latent steps on this context". The engine loops on the card. It takes the last
hidden state, scales it, and feeds it as the input row of the next position.

- The steps sample nothing, so they are deterministic. A recipe item can name the count and the map. Then the store
  keeps the result and shares it like any prefix.
- The client reads the mean hidden state of the steps through a tap. The novelty filter runs in the client.
- With batched passes, the agents of a swarm take their steps together, as the paper does.

What a latent step gives, from the paper and from the LFM3 engine (senpai, 2026-11-09):

- **A message that carries more.** A hidden state holds the whole leaning of the model at a step, not one sampled
  token. The paper measured a small gain: 0.804 against 0.796 for text agents of 40 tokens.
- **A little speed.** A latent step is still a pass through all 24 layers. It skips the head and the sampler. The head
  is the table of 128,000 rows of width 2,048, about 15% of the weights that a step reads. The paper's larger gain in
  speed comes from its Python loop.
- **Fixed bits.** A latent step samples nothing, so the store keeps and shares it like a prefix. Two agents with the
  same prompt give the same states, so the diversity comes from their prompts only.
- **A need for the merge.** No text comes out, so only a context that attends to the agents' K and V rows reads them.
  A text swarm needs no merge: its summarizer reads the texts as a prompt.

The read along the way. LFM3 has no separate encoder: its head is its embedding table. Thus a latent step can also
give its logit row, and a client can read the top token of each step as text. The text does not go back into the
context. It is a view of the agent, as the trace of the J-Lens is.

A held latent context is an ordinary context. It can continue in tokens and put its state into words. A decision can
read its case after latent steps, too.

## The merge

A merge makes one context from blocks of several held contexts. The summarizer then continues it. On LFM3, the
survey found that the host can build it with calls that exist:

- Read the K and V rows of each block with `cells_read` (`nagaya-mk-lfm3-bmg/src/engine.rs:944-1015`).
- Rotate each key by the offset of its block, in the rotated pairs only, with the theta of its layer. The values do
  not change.
- Write the rows into the new slot with `cells_write`, then set its length with `set_n`.
- The sliding layers keep the last 256 positions of the result. The convolution state comes from the block before
  the summarizer's instruction, and that instruction replaces it after 6 tokens.

Rules for a design:

- A merged context is not the bits of a contiguous prompt pass, because two rotations round differently from one. It
  is a recipe of its own: the content id of each block, its offset, and the order.
- Do not leave a gap of empty rows. Attention reads each row before the position, with no mask.
- A merge reads blocks of one engine identity only. The KV caches of two models do not mix.

## A merged read

A decision with a merge could read the case once, after the concatenation of its contexts. That is the decision of
today with an early merge. The fields of a decision stay. A new pool method, such as `merged`, names the change.
`leave_one_out` keeps its meaning: read the merge again without one block. `nagaya-api` writes such a contract first.

## A text swarm

@tobert is thinking about a text swarm in kaijutsu. The nagaya gives it these parts now:

- The store shares the prefix of a problem and a parent across the agents.
- `continuation` and generations write each agent's short text. The paper's 40 tokens of text came close to its
  latent steps.
- A decision pools the agents' answers to a fixed question.

Milestone 27 added batched passes, so 8 agents of a round decode in one pass on `lfm3`.

## The first trials

Milestone 29 step 1 ran on 2026-11-09 and 2026-11-10, on the B70 machine. The task is online bin packing, after
FunSearch: 5 sets of 5,000 items, with sizes from a Weibull shape. A program is one numpy expression that scores
each bin. The score is the percent of excess bins over the lower bound. Best fit scores 4.08 on the train seed and
4.14 on the test seed. A sandbox with no network runs each program on the CPU.

Each run had 20 minutes on `lfm3`. The modes:

- **direct:** 8 calls at once. Each call mutates a parent into a new program.
- **swarm:** 16 agents write ideas. A novelty filter keeps 8, and one summary writes the code from all 8.
- **hint:** direct, with one focus line at random.
- **pick:** 8 agents write ideas, one idea is picked, and one call codes it. The pick is by consensus (the idea
  nearest the others in embedding space) or by vote (the model names a number).

| Mode | Seed | Programs | Valid | Train | Test |
|---|---|---|---|---|---|
| direct | 1 | 2,488 | 82% | 1.58 | 1.26 |
| direct | 2 | 2,521 | 92% | 3.92 | 3.92 |
| swarm | 1 | 193 | 43% | 4.08 | 4.14 |
| swarm | 2 | 191 | 67% | 4.08 | 4.14 |
| hint | 1 | 2,682 | 61% | 3.92 | 3.94 |
| hint | 2 | 2,422 | 95% | 2.81 | 2.83 |
| pick, consensus | 1 | 341 | 60% | 3.95 | 3.92 |
| pick, consensus | 2 | 335 | 76% | 4.08 | 4.14 |
| pick, vote | 1 | 320 | 88% | 1.20 | 0.97 |
| pick, vote | 2 | 325 | 77% | 4.08 | 4.14 |

What the logs show:

- The summary of 8 ideas never beat best fit. 30% of its programs were a constant, such as `return 0.0`. Direct
  gave 1% constants, and pick by vote gave 4%.
- In the summary prompt, the parent program ends 434 tokens before the first code token. LFM3's sliding layers see
  256 positions, and its convolutions are local. Thus only the 6 full attention layers see the program that changes.
  In pick mode, the gap is 128 tokens. This is a hypothesis, and a trial with the parent last tests it.
- 91% of the valid programs of direct scored the same as their parent. Only 0.2% to 0.6% of valid programs improved.
- The best result is pick by vote on seed 1. Each mode won on at most one seed, so two seeds decide nothing.

## Plan, then code

LFM3 writes good ideas at a high temperature, but it loses precision in a long context. Thus a
round has three parts:

1. **Swarm 1 thinks.** Agents write short ideas at a high temperature.
2. **One step distills.** A vote picks one idea, or one call combines the ideas into one plan of two sentences.
3. **Swarm 2 codes.** Forks of one context code the plan. The store shares their prefix, so a fork costs little.

The forks of swarm 2 can end in two ways:

- **Independent forks** give K programs, and the evaluator or a vote picks after. This needs no nagaya code.
- **Joined forks** give one reply. Each step combines the K logit rows into one, the sampler picks one token, and
  all K contexts take it. This needs a lab route (`docs/lab.md`, "`ensemble`").

Joined forks can also do the distill step. Each fork holds the problem, the parent and one idea, and together they
write the plan. No one context reads every idea, so the sliding window does not cut the parent.

Two ideas wait for another day. A small tune of the distill step could learn from the logged plans and the scores of
their code. `LiquidAI/LFM3-1.7B-Base` could become a narrow coder.

## The second trials

The trials of 2026-11-10 ran the recipes of `tools/swarm` on bin packing. Each run had 20 minutes alone on one card.
The table gives the test excess for seeds 1, 2 and 3. Best fit scores 4.14.

These runs marked no snapshot boundary, so each call fed most of its prompt again. Think fed 10% to 100% of its
prompt tokens, and distill and act fed 72% to 100%. The scores stay valid for these recipes.

The recipe member `snapshots` (`tools/swarm/README.md`) marks the boundaries. On 3 rounds of `s2s-combine` on
2026-11-11, it cut the tokens that think and act fed by 75%. The time of act went from 7.1 s to 5.8 s, and the time
of think stayed at 9.6 s. So the decode sets most of the time of a round, and the gain in rounds is small. A recipe
with `snapshots` also sends two user messages in place of one, so its scores do not compare exactly with this table.

| Recipe | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| `s2s-combine`: think 8, combine with the parent last, 4 forks at T 1.0 | **0.66** | **2.00** | **1.04** |
| warm: system prompts, the card's think and distill, forks at T 0.7 | 0.72 | 3.85 | 3.95 |
| warm with 16 latent steps on the distill | 3.94 | 3.94 | 1.60 |
| warm with a prime pass of 384 tokens | 3.24 | 4.11 | 3.93 |
| card: forks at T 0.1, top_k 50 | 4.14 | | |
| ladder: forks at T 0.3, 0.6, 0.9 and 1.2 | 1.89 | 4.21 | 3.94 |
| contrast: each fork is a joined pair, the plan against no plan | 3.97 | 3.90 | 2.83 |

What the trials show:

- `s2s-combine` won each seed. It is the only recipe that is strong on all three.
- Care costs exploration. The recipes with more valid programs found less. The card's forks gave 146 programs of
  1,576 that differ, and 88% had the score of their parent. The best runs had 57% to 73% valid programs.
- A prime pass costs too many rounds: about 420 programs in 20 minutes, against about 850.
- Latent steps on the distill won one seed of three. They are not a reliable gain on this task.
- The ladder spread its rare gains over each temperature. Fixed forks at T 1.0 did better.
- Contrast pushed the forks off the parent, but mostly into code that fails: 34% to 45% valid.
- The joined distill of 8 contexts needs each slot of its card at once. Beside 4 rounds in flight, it stayed busy, and
  each of the 3 runs stopped after about 18 minutes with no gain. A joined call needs a reserved slot set, or fewer
  contexts.

## Swarms on both cards

The profile of the B70 machine names `lfm3-1`, a second `LFM3-1.7B` on card 1. It is resident,
because the process builds no text model on demand. Thus a swarm has 16 slots: 8 on each card. It holds about 12 GB,
and an SDXL engine plans 21 GB. Thus an image engine of card 1 needs `lfm3-1` unloaded first, through the load routes
(spec 3.3b).

- A client spreads its agents over `lfm3` and `lfm3-1`. The two engines have the same identity, so a prefix that one
  held can serve the other from the store.
- Joined forks stay on one card, because the rows of one step share one pass.

## An agent's interface to a swarm

The answer has three layers.

**1. Calls with their knobs.** The nagaya gives the parts, and each call takes its own settings:

- a generation: `temperature`, `top_p`, `min_p`, `seed`, and a prefill;
- `ensemble`: `combine`, `weights`, `strength`, and `latent` (`docs/lab.md`);
- a decision: the log probability of each option, which gives a soft vote;
- an embedding: a vector for the novelty filter.

**2. A recipe for a round.** A round is a small JSON object. An agent writes it, and a driver runs it:

```json
{"models": ["lfm3", "lfm3-1"],
 "think":   {"agents": 8, "foci": ["…"], "max_tokens": 48, "temperature": 1.0, "latent": 0},
 "select":  {"by": "vote", "keep": 1},
 "distill": {"by": "combine", "latent": 16, "max_tokens": 64, "temperature": 0.7},
 "act":     {"forks": 4, "by": "plain", "max_tokens": 96, "temperature": 1.0},
 "loop":    {"minutes": 20, "in_flight": 4, "parent": "tournament of the top 5"}}
```

- `think` is swarm 1. `select` is `vote`, `novelty` or `all`. `distill` is `pick`, `combine` or `joined`.
- `act` is swarm 2. `by` is `plain` (independent forks), `contrast` or `joined`.
- Each stage can take latent steps. Thus one recipe field tunes the step loop for that stage.

**3. A driver and its numbers.** The driver runs the rounds and the evaluator, and it logs each stage. The numbers are
the valid share, the share of constants, the share that improves, the tokens and the time. An agent reads them and
changes the recipe between runs. For example, it raises `distill.latent` when the constants rise. The driver is a
client first, such as `tools/swarm` or a kaijutsu tool. A route that runs a whole round on the server comes later,
when the round trips cost more than the decode.

## A swarm in the chat of the web app

The stages map to a chat with no evaluator: the user judges.

- **Think:** agents answer from other angles, such as tone, point of view or a turn of the plot.
- **Select:** the chat shows each idea, and the user picks. A vote or the novelty filter can pick instead.
- **Distill:** one call merges the chosen ideas into an outline.
- **Act:** forks write the passage, and the user picks one. Joined forks can write one blended draft.
- **Knobs:** the settings of each stage, the ladder, latent steps and the cards. They are the fields of a recipe, so
  the chat can save a session as a recipe.

## Open questions

- Is a context's bits dependent on its batch acceptable for any served model?
- Do the 6 full attention layers of LFM3 carry enough between agents? A trial on the card can answer this.
- Does the summary fail because the parent is outside the sliding window? The trial with the parent last answers it.
- Which rule of joined forks helps: the sum of the log probabilities, the mean of the probabilities, or a contrast?
- Is the merge a `/v1/nagaya` feature, or a lab route first (`/v1/nagaya/lab/`)?
- Does a swarm round run as one job, or does the client drive it with many requests?

## Code-loaded seats

**Proposed.** Kaijutsu selects an immutable source revision and an ordered set of excerpts for one round. Give
the seats a shared corpus and test two placements of seat-specific instructions:

- **Shared head.** Build the common corpus once, seal a held head, and append the seat role and question on each
  fork. Use the existing Council build, restore and read paths (spec 11.3c). A raw prefill already provides this
  mode. Cartridges reduce the cost of constructing the head when the corpus changes.
- **Private prefix.** Put the seat role or private context before the corpus. Reuse one library of immutable
  artifacts and assemble a different head for each seat. Each build records the ordered cartridge ContentIds
  and logical spans in its Recipe. Initially, the BMG worker copies native state into a private slot for
  each seat. A cache on the execution node can share the artifact bytes, and concurrent seats still need
  their own GPU state.

Use one BMG engine identity for the first path. Add explicit mounts as a build operation on the engine's group
thread, using the existing copy budget and store lifecycle. The worker checks the manifest, total positions,
and part coverage before it publishes a head. The accounting includes mount bytes and staging separately from
tokens fed. Keep source revision and excerpt boundaries in the manifest so the evaluator can verify citations.

Next measure a complete swarm round: warm and cold builds, time to first readout, total slot and host bytes,
and whether the final synthesis identifies the correct file and symbol. Compare against private-prefix raw
prefill to separate role placement from the effect of stitching. The probe uses native state, serial seats, and
independent question readouts. Its results are in [Inkling 2 cartridges](gb10-research.md#p9-inkling-2-cartridges).

**Partitioned round.** One B70 engine ran three seats serially. Each seat mounted one excerpt from a shared
library, for 12,984 body tokens across the round instead of 38,952 when every seat read all three. Warm body
mounts took 46–79 ms per seat, 190 ms in total. Compilation and disk writes took 18.43 s once. The specialists
answered all three constrained questions correctly. The harness attached the path, symbol and excerpt digest
to each selected answer. The synthesizer read the 320-token packet and answered the combined coverage question
correctly, then attributed the regression test to the wrong reviewer. This fixture leaves citation verification
to the host and does not gate free-form synthesis quality.

**Proposed agent flow.** Kaijutsu reads Council identity and selects a model that advertises cartridge support.
It pins a source revision, indexes paths and symbols, and asks a compatible engine to compile selected UTF-8
excerpts in the background. The compiler returns a manifest and an artifact ContentId. Council can reuse the
existing object transfer and keep routes for these bytes. An ordered cartridge part in a context identifies
the artifact and its logical span. Council expands it between live path and revision labels and returns a head
with usage and mount costs. A dry run checks positions and compatibility before a real build.

Kaijutsu keeps the ordinary transcript. For a file tool result it looks up the exact returned bytes and emits a
cartridge part only when the model and artifact match. `/v1/nagaya` currently takes the full context on each
generation request and finds the held prefix from the Recipe. Appending a question to the same context follows
that path. An explicit missing or incompatible mount fails before slot writes. Kaijutsu can submit a separate
text request for cache misses. In a specialist round it assigns excerpt manifests per seat, collects findings
with source revision, path, symbol and excerpt digest, and sends those findings to a synthesis context. It
verifies cited symbols against the pinned checkout. Server-executed file reads can be added independently.

### Discovery and synthesis implementation plan

**Proposed.** Use cartridges for read-heavy orientation, investigation and planning. A round starts with a
question and a checkout revision. Kaijutsu resolves exact names with the source index, assigns related evidence to
specialists, and asks a synthesizer for findings, uncertainties and an implementation plan. Evidence travels as
stable IDs attached to revision, path, source range and digest. Kaijutsu resolves those IDs for display and opens
the live source before an edit. The main agent edits, runs commands and validates the result through its ordinary
tools. A changed file gets a new source digest, and a later read can compile the new revision independently.

**First implementation.** Move native BMG artifact compilation and mounting out of the GPU probe into a local
Nagaya path. Start with complete excerpts of at least one sliding window, one engine identity, one cycle count
per build, and a versioned manifest. Keep source digest and rendered token identity in the manifest alongside
the producer and compilation policy. Write and seal immutable artifacts on NVMe, and reuse the existing part
coverage checks when assembling a fresh slot. Validate compatibility, lengths and context fit before the first
write. A partial failure must leave the slot unusable until cleared. Save an assembled head through the existing
snapshot lifecycle so follow-up questions can share it. Keep the artifact encoding and mount operation behind a
local entry point while the format and failure behavior are exercised.

The local Rust entry points are [native compile and mount](../crates/nagaya-mk-inkling2-bmg/src/cartridge.rs).
The [artifact store](../crates/nagaya-store/src/cartridge.rs) publishes whole blobs by ContentId and verifies
their bytes when opened. The native adapter checks the current source digest, producer identity, layout,
cycle count and slot fit. Callers can save the mounted state with the ordinary snapshot API.

The first end-to-end fixture runs one discovery round against pinned Nagaya source. It builds three specialist
contexts from different excerpts and sends structured findings to a synthesis context. Ask for a cross-file
explanation, an implementation plan and evidence IDs, then resolve every cited ID against the fixture's source.
Run the same discovery round with raw text as the control. Compare warm and cold time to first readout, compile
and staging cost, correctness of the plan, and citation resolution. Include a same-prefix bit-exact replay,
an edited-source cache miss, and incompatible and truncated artifacts that fail before slot writes. Record
results from concurrent seats separately when the serial fixture is working.

**Council and Kaijutsu integration.** Once the local round works, expose one ordered cartridge input through
the Council build and generation paths and reuse object transport for the bytes. Include the mounts in the
Recipe and make the dry run account for their logical positions and staging. Kaijutsu can use the same planning
round for shared heads and specialist subsets. A file read with no compatible artifact uses an ordinary text
input. Later experiments can evaluate compact storage per workload, internal source reads and page selection
independently.

**Local discovery result.** On B70, three native artifacts took 19.09 s to compile, hash and seal, totaling
1.74 GiB of payload. Peak per-part staging was 21.9 MiB. The fixture measured from seat setup through the first
answer logit, including content verification for each mount.

| Specialist input | Time to first readout |
| --- | ---: |
| Raw source | 4.59–8.35 s |
| Native artifact after eviction advice | 0.69–0.75 s |
| Warm native artifact | 0.67–0.72 s |

All three modes produced a two-step instrumentation plan, explained the whole-restore gate, named the regression
test and cited three resolvable evidence IDs. The cartridge plan was less specific about which coverage fields
to log. The fixture starts at the answer marker and compares one task with a fixed output budget. A separate
test verified same-prefix bit-exact replay through both the mount and standard snapshot APIs, and refused a
changed source digest, incompatible producer and truncated payload before changing the destination.

**Compact global KV.** The same B70 discovery task used native FP32 rings and convolution state in all modes.
FP16 and BF16 each reduced the aggregate payload from 1.74 GiB to 1.34 GiB. The mount timings include opening
and hashing each artifact, host conversion, and copying the resulting native parts into the slot.

| Global storage | Warm mount, three excerpts | Mount after eviction advice | Warm first readout |
| --- | ---: | ---: | ---: |
| FP32 | 150–215 ms | 175–244 ms | 664–722 ms |
| FP16 | 206–321 ms | 227–342 ms | 721–827 ms |
| BF16 | 178–266 ms | 200–289 ms | 692–772 ms |

Both compact variants produced a usable two-step plan, named the exact test, and cited all three evidence IDs.
On this workload BF16 mounted faster than FP16 on each excerpt, and native FP32 was faster than both. The
compact paths widen on the host. This comparison measures storage and mount, with no packed attention result.

**Proposed default.** Target BF16 for B70 cartridge storage and as the first packed live-cache candidate.
Use the current FP32 attention path as the reference, and compare BF16 and FP16 at the same long-context
lengths with FP32 accumulation. Measure decode bandwidth and exact retrieval before choosing the live-cache
default. The storage probe favors BF16 among the 16-bit formats tested on the three source excerpts.

**Packed live-cache probe on B70.** Inkling 2 Mini ran with the FP32 cache and with
`cache = "bf16"` on the same card. Both recalled the exact label `cobalt-613` after a
12,000-token code distractor. Decode measures 32 single-token passes near position
12,049 with the same explicit inputs. Slot memory is for a 16,384-position slot
with 24 reserve runs.

| Live format | Slot bytes | Prefill | Decode |
| --- | ---: | ---: | ---: |
| FP32 | 2,084,208,640 | 17.63 s | 39.36 ms/token |
| BF16 | 1,044,021,248 | 18.14 s | 44.68 ms/token |

The packed path keeps global and sliding K and V in BF16 from the cache writer
through the DPAS inputs, with FP32 accumulation. It saves about 50% of slot
memory and took about 14% longer per decode token in this run. This probe used
one prompt, one context depth, and one sample per format. The first packed
attention path used scalar V loads and included zero terms in the DPAS arithmetic.
A native BF16 cartridge mount and a restored canonical snapshot also reproduced
every logit bit of same-prefix BF16 prefill on the source fixture.


**Decided 2026-11-28.** Default the B70 Inkling 2 live cache to BF16. A subgroup
block read replaces the scalar V loads, and the packed attention path uses
three DPAS products while preserving their accumulation order. With the same
12K code fixture, optimized BF16 took 38.20 ms/token against 40.13 ms/token for
FP32. Both prefills took 17.85 s and both recalled the exact label. The slot
memory reduction stays at about 50%. These are single-run timings. Explicit
`cache = "f32"` selects the FP32 cache. Cartridge compatibility follows the
producer engine identity, so rebuild artifacts for the new engine. The optimized
path retained exact cartridge replay and matched separate decode rows bit for
bit when batched at positions 41 and 2,289.

**B70 grouped expert decode probe.** The existing row kernel reuses an expert
weight tile across two routed rows. The grouped decode path widens that reuse
to eight while preserving the FP32 accumulation order. With eight rows and
fully overlapping routes, expert-stage latency fell from 736 to 407 µs for
NVFP4 and from 650 to 430 µs for MXFP8. Disjoint routes were effectively flat.
All 12 microbench configurations matched the row reference bit for bit.

| Batched BF16 decode at about 1K positions | Existing | Wider reuse |
| ---: | ---: | ---: |
| 2 rows | 47.72 ms | 47.63 ms |
| 4 rows | 69.83 ms | 68.80 ms |
| 8 rows | 111.36 ms | 106.09 ms |

The full Mini model matched every compared logit bit across the 2-, 4-, and
8-row cases. Timings are medians of 16 steps per case after one warm-up,
measured on one B70. Wider reuse is enabled for batched decode.
