# Add an engine, a family, a card or a machine

This doc is the checklist for the next engine, family, card or machine. Each item has its reason. The rules are in
`docs/spec.md`, `docs/engine-abi.md` and `AGENTS.md`. This doc points at them and does not repeat them.

This doc names the first Gemma 4 engine, `nagaya-api` and kaijutsu. `docs/ontology.md`, "The other projects", defines each one.

Read `AGENTS.md` first. Its rules apply to every step here: a test first, a falsified test, no silent fallback, and
no edit in another repository.

## 1. Before step one

- Agree on the copy list and the order of the ports first. Write each answer into the milestone as a rule.
- Write the spec first. A rule that the docs leave open gets a **Proposed** note with the simplest choice. Do not
  choose in code.
- Use a reference implementation only to make fixtures. The code comes from the spec and from the crates in this
  tree.
- Work in lanes on a branch for the machine, with one worktree for each lane. Each merge names what it proved.
- Commit the evidence. A merge body names the measurement with its unit. A commit body names each mutation that failed a
  test (`AGENTS.md`, "Git").

## 2. Names and crates

- A crate is `nagaya-<kind>-<model>-<target>`. The kind `mk` is a megakernel engine. The model is the family and
  version with no dot. The target is the compiler's device target: `gfx1151`, `bmg` (`AGENTS.md`, "Layout").
- The engine kind in a profile is the crate name: `mk-qwen38-gfx1151`, `mk-gemma4-bmg`
  (`crates/nagaya/src/qwen38.rs:12`, `crates/nagaya-mk-gemma4-bmg/src/spec.rs:24`). The engine name in the profile is
  short: `qwen38`, `gemma`.
- A family library is `nagaya-family-<family>`. Its name in the identity is the family: `qwen38`, `gemma4`, `toy`
  (`crates/nagaya-mk-gemma4-bmg/src/spec.rs:30`). The first family libraries held only text logic and had the prefix
  `nagaya-text-`; on 2026-11-27 each one moved to `nagaya-family-`. Reason: a family library holds all the logic of a
  model that needs no card, and some of it is not text, such as the beat times of `nagaya-family-beatthis`.
- One engine crate for each vendor and device (spec 8.3).

A port adds these things:

| Thing | Where |
|---|---|
| the engine crate | `crates/nagaya-<kind>-<model>-<target>/` |
| the family library, when the family is new | `crates/nagaya-family-<family>/` |
| the factory module and the family opener | `crates/nagaya/src/<engine>.rs`, as `qwen38.rs` and `gemma4.rs`, named in `crates/nagaya/src/lib.rs` |
| the kind in the engine registry | `crates/nagaya/src/admission.rs:191` (`Registry::compiled_in`) |
| the family in the family registry | `crates/nagaya/src/serving.rs:53` (`FamilyRegistry::compiled_in`) |
| the cargo feature that registers both | `crates/nagaya/Cargo.toml`, as `hip` and `xe` |
| the fixtures and their tools | `crates/<crate>/tests/fixtures/`, `tools/` |
| the probe tree of the machine | `crates/nagaya/tests/fixtures/probe/<machine>/` |
| the unit, the config and the profile | `deploy/<machine>/` |
| the install and the roll back | `docs/deploy.md` |
| the rows and the sections of `AGENTS.md` | section 8 below |

**Pure logic stays out of the engine crate.** The ledger, the store, the scheduler and the model/API logic run in tests
with no GPU (`AGENTS.md`, "Layout"). The engine crate holds the device code and the trait on it. Its `spec.rs`
holds the plan, the limits and the checks that need no card (`crates/nagaya-mk-gemma4-bmg/src/spec.rs:3`). Reason:
the host checks run on every machine, and a defect in a plan shows before a card is busy.

## 3. The family library

The family library turns text into tokens and tokens into text. The engine never sees text (spec 11.3, D2). One
library serves every engine of its family, on any vendor's card.

**The interface.** The library implements `Family` in `crates/nagaya-model/src/family.rs:297`: `render`,
`decision_read`, `raw_read`, `reply_parser`, `tokenize`, `tokenize_special`, `detokenize`, `pieces`, `template_id`
and `vocab_size`. The vocabulary size is here, not in `limits()` (engine-abi "Logit outputs").

- **Tokenizer.** Read the model's own tokenizer file, or the tokenizer keys of its GGUF. Reason: the tokenizer file of
  another model gives a hash that names the wrong file (spec 12.3). Hash the whole file, and write `sha256:` and 64 hex
  digits (spec 12.3). The engine computes the same hash, and the registry compares the two at start. A difference exits
  3 (spec 11.3, "The engine registry").
- **Template.** Take the template text from the model: the GGUF key `tokenizer.chat_template`, or the file in
  `assets/`. Do not write a copy by hand. Run it with `nagaya-jinja`, the one interpreter for every family (spec
  11.3). A feature that the template needs and the interpreter lacks is a step with a test that fails first. Gemma
  4 needed `dict.get` (`crates/nagaya-jinja/tests/dict_get.rs`).
- **Escapes.** Client text that spells a marker is content. Refuse all 66 Unicode noncharacters, and name the
  character and its offset in the error (spec 11.3, "The Gemma 4 choices").
- **Reply parser.** Write it from the rules of spec 11.3 ("The finish", "The reply parser"), with the parsers in
  this tree as the pattern: `crates/nagaya-family-qwen38/src/reply.rs` and
  `crates/nagaya-family-gemma4/src/model/reply.rs`. Name its stop tokens, its phases and the finish map. Test it
  against a fixture of the reference implementation (`tools/reply_fixture.py`).
- **Context rendering.** Follow spec 11.3a with the family's tokens. The code is in this tree:
  `crates/nagaya-family-qwen38/src/model/` and `crates/nagaya-family-gemma4/src/model/`. Keep one form across
  families. A failed tool result renders as `Error: ` and the content, unless the model's template has its own form
  (spec 11.3, "One form in every family").
- **Template id.** `nagaya:<hash>+<family>-chat:<hash>` (`crates/nagaya-model/src/template_id.rs`). The
  first hash is over the tokens of a fixed set of test renders that the library keeps. Test that a comment edit keeps
  the id, and that a token change changes it. Reason: a client's thresholds are
  fitted to one id.
- **The registry.** The identity's `family` selects the library. The table `[engines.family]` of the profile names
  its files: `gguf` for `qwen38`, `model_dir` for `gemma4`. With no key, the library reads the environment, as the
  engine does (spec 11.3, "Registry choices"). Reason: a new kind needs no change in `serving.rs`.

**Fixtures.** A fixture holds fixed outputs of the reference implementation. A tool in `tools/` makes it, with the
reference's own Python, with no service and no GPU job (`tools/oracle_fixture.py`, `tools/gemma4_text_fixture.py`).

- Run the tool with `PYTHONDONTWRITEBYTECODE=1 nice -n 19 ionice -c3 <venv python> -I`. The tool reads the reference
  repository and never writes into it.
- The fixture records its source: the revision of the reference and the files it read
  (`crates/nagaya-family-qwen38/tests/fixtures.rs`).
- A crate's fixtures stay under 1 MB in total. This is a convention of the two family crates, not a rule of the
  spec. Each crate has a test for it (`crates/nagaya-family-qwen38/tests/fixtures.rs:24`,
  `crates/nagaya-family-gemma4/tests/model_skip.rs:40`).
- A fixture lives in the family crate when each engine of the family reads it. The oracle fixture is one
  (`crates/nagaya-family-gemma4/tests/fixtures/oracle.json`).

**The oracle.** Each family has one reference that runs on the CPU (spec 8.3, "One oracle for each family"). Its
fixture holds five prompts with the top-64 logits and the logsumexp of the last position, in the format of
`tools/oracle_fixture.py`. Follow these rules:

- Measure the gap first, with a spike. The reference does not give the bits of a GPU, so the oracle has a tolerance.
  The Qwen3.8 gap is 1e-3 on the exact path. The Gemma 4 gap is 1e-2 (spec 8.3).
- Keep the prompts under the length where the gap is explained. Past about 640 tokens, the Qwen3.8 engine and its
  reference differ by 0.29, and the cause is not known (spec 15 item 8). The fixtures stop at 596 and 586 tokens.
- Test that the ids of the fixture are the ids of the library (`crates/nagaya-family-gemma4/tests/oracle.rs`). Then a
  tokenizer change shows in the fixture test, not in the engine gate.
- The engine's bench compares the engine with the fixture and exits 1 when a gate breaks
  (`crates/nagaya-mk-qwen38-gfx1151/benches/oracle.rs`).

**Model files.** A host test that needs a model file skips when the file is absent, and prints one line to stderr.
Only absence skips. A path that exists but does not read fails the test (`AGENTS.md`, "Tests that need a model
file"). The helpers are `crates/nagaya-family-qwen38/tests/common/model.rs`,
`crates/nagaya-family-gemma4/tests/common/model.rs` and `crates/nagaya-mk-gemma4-bmg/tests/common/mod.rs`. Each test
calls `absent()` first.

The variable is one for each family: `NAGAYA_QWEN38_GGUF` and `GEMMA4_MODEL_DIR` have no default.
Before a merge that touches the crates of a model, run the checks with `NAGAYA_REQUIRE_MODELS=1` on the machine
that holds the model.

## 4. The engine crate

**The shape.** The engine is a Rust type that implements `Engine` (engine-abi "Rust shape"). The core calls are
`identity`, `limits`, `pass` and `last_error`. Each capability is its own trait with one accessor, so an engine has
no stub method. An engine in another language exports a C ABI, and a thin wrapper implements the trait on it (the
Qwen3.8 engine). An engine in Rust implements the trait directly (Gemma 4).

**The factory.** The factory lives in the `nagaya` crate (`crates/nagaya/src/admission.rs`). It has `plan`, `open`,
`arena_parts` and `attach`, and each one gets the group's devices with their PCI addresses (engine-abi "The factory
gets its devices").

- `plan` reads no weights. It reads the config and the tensor headers (`crates/nagaya-mk-gemma4-bmg/src/spec.rs:259`).
  What the code cannot compute goes in the config as a measured value: the Qwen3.8 engine's `weights_bytes` (engine-abi
  "The factory plans from `weights_bytes`"). `open` compares the real size with the plan, and a difference exits 3 with
  the real size in the message.
- The config refuses a key that it does not know (`crates/nagaya/src/gemma4.rs:46-54`).
- The engine finds each card by its PCI address, and it refuses a count that is not its own. It never sees a machine
  device id. `limits().devices` holds group indexes 0 to n - 1 (spec 2.4, "One name for each device"). A Level Zero
  engine maps the address with `zeDevicePciGetPropertiesExt` (`crates/nagaya-mk-gemma4-bmg/src/level_zero.rs:821`).
  Reason: the runtime's device order can differ from the PCI order.
- `limits()` after `open` equals the result of `plan` (engine-abi "Core").

**How the two engines map.** Read engine-abi "How the Qwen3.8 engine maps" and "How the Gemma 4 engine maps" before you
map the next one. The two engines took different capabilities for the same rule:

| Rule | Qwen3.8 engine | Gemma 4 |
|---|---|---|
| a live state | a context in a slot; `contexts` not bound | a slot; no contexts |
| segments in a pass | 16, `segments_exact: true` | 1, `segments_exact: false` |
| bits and the split of a pass | the same for any split; a checkpoint grain of 256 | depend on the token count; a feed rule, `block` 512 (D11) |
| seal | `qwen38_ctx_round_gdn_bf16` changes bits | none |
| parts | 4 fixed, 2 cells, 1 derived; snapshots whole | `k.<ll>`, `v.<ll>` for 30 layers; cells on global layers, rings on sliding layers |
| coverage | rows 0 to n | per part; a ring holds the last 4,096 positions |
| stages | one | two, one card each; the residual through host memory |
| arena | one sealed memfd, not exported | 31 DMA-BUF slabs, spot check |
| `max_quantum_ms` | 10,000, its own watchdog | 2,000, measured on the longest stage quantum |
| checkpoint digest | `spot-sha256:` of the shard headers | `blake3:` over the canonical config and each tensor |

- **Determinism.** The engine declares `always` or `pinned` (D3). When the bits depend on the token count of a
  pass, declare a feed rule, `segments_exact: false`, and no grain (D11 rule 4). When the split does not change the
  bits, declare `segments_exact: true` and a measured grain (spec 6.13). Measure each claim on the card.
  The Qwen3.8 engine's grain has two GPU tests. The Gemma 4 feed rule has a measurement of three splits (D11).
- **Terms.** Declare every byte in `limits().memory`: the weights, the slots, the scratch, the pinned host buffers
  and the residual (spec 4.2). A pass never allocates. Measure a term that the code cannot sum: the Qwen3.8 engine's
  context pool (`examples/context_pool.rs`) and pass scratch (`examples/pass_scratch.rs`). `open` refuses a pool that
  takes more than it declares. Leave room in the budget (`docs/deploy.md`, "The memory budgets").
- **Identity.** Fill the fields of spec 12.1: `model`, `checkpoint_digest`, `tokenizer_hash`, `template`, `family`,
  `numbers`, the plan table lineage, the bit settings with their class, `canary_hash` and `build`. `numbers` holds the
  kernel's SHA-256, the compiler versions and the driver version. The plan table names the PCI ids of the card
  (engine-abi "The first Gemma 4 binding"). The digest does not cover `family`.
- **Build facts.** The canary decides for a new build, and
  the digest does not cover the member `build`. The Qwen3.8
  engine has its canary, so it keeps its build facts in `build`. Another engine gives an empty `build` until it has a
  canary. Its build facts stay in `numbers`, and thus in the digest (spec 12.1).
- **The family crate.** The engine crate depends on its family crate. The identity's `template` is the family's
  template text, and the engine hashes the tokenizer file with the family's function
  (`crates/nagaya-mk-gemma4-bmg/Cargo.toml:17-18`, `crates/nagaya-mk-gemma4-bmg/src/engine.rs:93`). Reason: one
  hash function, so the registry's check at start compares like with like.
- **Stages.** An engine that spans devices declares `stages` and gives one `StageHandle` for each stage with
  `take_handles` (D1). Each part names its stage, and a handle reads and writes only its parts. After `take_handles`,
  `Engine::pass` refuses. The residual buffers are a mandatory host term, two for each boundary. An engine with
  stages declares no seal and no grain (engine-abi "The stage path in v0"). The process checks the limits with
  `Limits::check` at open (`crates/nagaya-abi/src/lib.rs:420`).
- **Arenas through a restart.** Declare `arena` when the weights can outlive the process (spec 10.2). `arena_export`
  gives one fd for each part, and the process names it `<engine>/device<id>/<part>`. `arena_parts` gives the names
  before the open, so admission counts them against `FileDescriptorStoreMax`. `attach` checks first and opens
  nothing on a mismatch. Give every part a slab, because a part with no slab uploads again at each restart.
- **Coverage.** Declare `coverage` when the row parts of a slot hold different rows, as rings do (engine-abi
  "Per-part coverage"). `cells_write` takes `from`, and a write that cannot place its rows refuses and changes
  nothing (engine-abi "The first row of a cells write").
- **Seal.** Declare `seal` only when the boundary rule changes bits. A park never seals (D7).
- **Threads.** Every call to a device comes from one thread: the group thread, or the stage thread of the device
  (spec 3.2). Call the runtime's init on that thread. A thread that a runtime starts keeps the mask of the thread
  that starts it (spec 3.2b).
- **Refuse, do not abort.** A pass that the wrapper refuses returns `PassError`, not `Ok` (engine-abi "A refused
  pass returns an error"). Check every precondition before a C call that aborts the process: the Qwen3.8 engine's worker
  runs `host::segments_problem` before `qwen38_launch_fused` (`AGENTS.md`, "The Qwen3.8 engine on gfx1151"). A bad write
  returns `Refused` and changes nothing, and a failure after a change poisons the state (D6).
- **Close.** An engine whose runtime teardown segfaults declares no `close`, and its `Drop` frees nothing
  (engine-abi "Capabilities"). The binary ends through one exit path with `_exit` (spec 10.4, "One exit path").
- **The wake call.** A card that idles between the quanta of a job loses speed at its next command. The call and its
  shape are in engine-abi, and it is not built yet (engine-abi "The wake call", "The shape of the wake call").

**Copy first, then port.** Copy the reference engine with no change in behavior, and prove the bits before the
trait. The Gemma 4 trait test keeps the hashes of the copy's logits in the test
(`crates/nagaya-mk-gemma4-bmg/tests/xe.rs`, `the_trait_gives_the_bits_of_the_copy`). The golden tests of the
reference move into the crate, one test for each file. Device memory is free only when the process exits, so two
engines do not fit (`crates/nagaya-mk-gemma4-bmg/tests/common/mod.rs`). Then port host code one part at a time,
each with the gates green.

**Design batched decode early in kernel performance passes (Decided 2026-12-05).** Introduce multi-segment batched
decode (`nt = 2..16`) alongside single-token decode in the first performance pass rather than deferring batching to a
late follow-up pass. Reason: optimizing `nt = 1` GEMV in isolation encourages row-major streaming loops that stall on
weight bandwidth and re-read weights across rows, whereas designing for batched `nt >= 2` from the start drives
read-once tiled weight layouts (e.g. load-time 16-row wave-packed tiles), LDS activation staging, and balanced wave
occupancy that raise both single-token and batched throughput together. Even when a milestone schedules full batch
tuning later, keep batched decode shapes in the plan and benchmarks from pass 1.

## 5. The build

- **One feature for each engine.** The engine crate has a feature for its device: `hip`, `xe`. The `nagaya` crate
  has a feature of the same name that registers the kind and the family (`crates/nagaya/Cargo.toml`). With no
  feature, `cargo test --workspace --tests` needs no GPU and no compiler of the vendor (`AGENTS.md`, "Checks").
  Reason: a machine without the card builds and tests the workspace.
- **What builds with no feature.** The config parse, the plan, the limits and the family opener build with no
  feature, so the host tests cover them.
- **`build.rs` compiles the kernels.** It runs the vendor's compiler only when `CARGO_FEATURE_<X>` is set, and it
  links the runtime library only then (`crates/nagaya-mk-gemma4-bmg/build.rs`). It writes the compiler versions into
  environment variables for the identity: `GEMMA4_OCLOC_VERSION`, `GEMMA4_IGC_REVISION`. It names the source in
  `rerun-if-changed`. A compiler that is missing stops the build with a message that names the feature.
- **Keep the reference's float flags.** The gates compare bits, so the kernels keep the flags of the reference. For the
  Qwen3.8 engine, they are `-ffp-contract=off -fno-fast-math` (`AGENTS.md`, "The Qwen3.8 engine on gfx1151"). For Gemma
  4, they are the `ocloc` options of the first Gemma 4 engine (`crates/nagaya-mk-gemma4-bmg/build.rs`).
- **No CMake.** `build.rs` calls the compiler itself.
- **A static link.** Both engines link at build time. The Gemma 4 engine links Level Zero. The Qwen3.8 engine links its
  own HIP code statically, with its own flags, and a test checks the flags (`crates/nagaya-mk-qwen38-gfx1151/build.rs`,
  `tests/build_flags.rs`). Build objects to stdout from the crate directory, so the archive digest does not take in
  the build directory.
- **`serde_json` features.** Cargo joins the features of one build, so a workspace build has `preserve_order` and
  `float_roundtrip` (spec 11.3a). A build of one crate alone has only what its own `Cargo.toml` names. Every crate
  that parses or writes tool schemas or config JSON names both features in its own `Cargo.toml`.
- **The clippy check with the feature** runs only on a machine that has the compiler: `ocloc` for `xe`
  (`AGENTS.md`, "Checks").
- **The workspace members.** Add the crate to `members` in the workspace `Cargo.toml`. Every crate under `crates/`
  is a member of `Cargo.toml`.

## 6. Tests

**The conformance gates** (spec 8.3) are generic over `Engine` in `crates/nagaya-conformance/src/lib.rs`:
`park_and_restore`, `seal_only_at_boundaries`, the four quantum gates, `admission_refusal_changes_nothing`,
`segments_exact_bits`, `stage_path_bits` and `feed_rule_bits`. `run_all` makes a fresh engine for each gate. A
gate that an engine's limits do not reach gives "not applicable".

- Each new gate adds its own broken fake, which the gate must fail (engine-abi "Fake engines"). `FakeFeed` has a
  feed rule in one stage or two, and its broken variants reverse the residual or read their history.
- A gate that restores state restores it through `Store::restore`, the path that production uses (spec 8.3).
- The suite compares by integer bit pattern. NaN fails, also against NaN (spec 8.3).
- Run the suite on the card in the engine's GPU test (`crates/nagaya-mk-qwen38-gfx1151/tests/hip.rs`,
  `crates/nagaya-mk-gemma4-bmg/tests/xe.rs`).

**The host layers.** Each port adds tests that need no card:

- the plan, the limits and the checks, as unit tests in the engine crate's `spec.rs`;
- the factory: the config, the plan with no card, and the family opener (`crates/nagaya/tests/gemma4_factory.rs`);
- the text routes with the real tokenizer and template of the family (`crates/nagaya/tests/extensions_qwen38.rs`);
- the deploy files, read with the real loaders (`crates/nagaya/tests/deploy.rs`);
- the probe tree of the machine, with the check that all trees stay under 200 KB
  (`crates/nagaya/tests/probe.rs:229`).

**GPU tests.** They sit behind the feature, and they run with `--test-threads=1`, because the tests share one engine and
the weights fill the card (`crates/nagaya-mk-gemma4-bmg/tests/xe.rs:4`). Before a run, check the GPU clients. Stop a
service only as `AGENTS.md`, "The lab", allows (`AGENTS.md`, "The Qwen3.8 engine on gfx1151", "The engines on the B70
cards"). Do not close the engine in a test when the runtime's teardown segfaults (spec 3.3).

**Process tests.** A process test starts the binary with the profile of the machine on a free loopback port. It serves a
decision and a generation, and it runs the conformance suite (`crates/nagaya/tests/xe_process.rs`). A restart test
plays systemd: it keeps the fds of `FDSTORE=1` and starts the next process with them at fd 3 and up
(`crates/nagaya/tests/xe_restart.rs`).

**The oracle bench.** Run it on the exact path for the gate, and on the fast path for the numbers (`AGENTS.md`,
"Checks"). It opens the engine once and exits 1 when a tolerance breaks.

**The report.** Name the tests run, the tests passed, and the tests that skipped for a missing model. Name each thing
that you chose not to do (`AGENTS.md`, "Rules"). On the card, give the counts of `nagaya-api-conformance`: ok, FAIL and skip
(`docs/deploy.md`).

## 7. The machine

**The inventory probe** reads files under a root path and opens no GPU runtime (spec 2.1, "The probe reads files").
For a new machine:

- Capture its tree into `crates/nagaya/tests/fixtures/probe/<machine>/`: only the files that the probe reads, with
  symlinks resolved. Keep the trees well under 200 KB in total; a test checks it
  (`crates/nagaya/tests/fixtures/probe/README.md`).
- A tree made by hand marks each guessed value, and the test for that machine shows each guess when a capture
  replaces it.
- Know what the probe cannot see for the vendor (spec 2.1, "What the file probe cannot see"). NVIDIA gives no
  memory size without NVML. Xe has no size file, so the probe reads a BAR. AMD needs two files to tell unified from
  dedicated memory. The probe gives a true size or stops.
- The probe has code for each vendor: `Vendor` (`crates/nagaya/src/probe.rs:13`), `amd_devices` (`:310`),
  `xe_devices` (`:391`) and `nvidia_devices` (`:456`). A new vendor is a step in that file, with a test on its tree.
  A new NVIDIA model goes in `UNIFIED_NVIDIA_MODELS` (`:516`) when its memory is unified. The probe refuses another
  model and names the list (spec 2.1, "What the file probe cannot see").
- Read a PCIe link from the upstream port of the card's switch. The endpoint of a B70 reports 2.5 GT/s x1 behind
  its switch (spec 2.2).

**Devices.** The device ids follow the PCI address for every vendor (spec 2.1). A GPU that drives the display goes
in `ignore_devices` of the bootstrap config. It keeps its id and stays in the inventory. It gets no budget, no
thread and no work. An address that the probe does not find exits 3 (spec 2.1, "Ignored devices"). Set no runtime
variable that hides a card, such as `ZE_AFFINITY_MASK` (`deploy/b70-pair/nagaya.service`).

**CPU sets.** The housekeeping set is the two lowest online CPUs, and the pool set is the rest (spec 3.2a). A machine
with two cards or more gives each stage thread a set of its own, from `local_cpulist` or one L3 domain (spec 3.2b).
A machine with one card keeps the pool set. Measure the masks of the threads that the runtime starts
(spec 15 items 14 and 17).

**The profile** (spec 2.4) has three tables. Each `[[engines]]` entry has `name`, `kind`, `devices` (machine device
ids), `config` and `share`. Each `[[budgets]]` entry has the tiers of one pool and its bytes. The
`[store]` table has the store's budgets.

A machine with unified memory pools `device(0)` and `host` in one budget. A machine with discrete cards has one budget
for each card and one for host memory (`deploy/b70-pair/profile.toml`). The host safety floor of spec 4.7 is a runtime
check of `MemAvailable`, 12 GiB in the Qwen3.8 engine. It sets no size, and the ledger does not check it yet.

The two example profiles keep a margin of their own, and each says why in a comment. The pool of the Strix Halo machine
is 112 GiB of 125.1 GiB (`deploy/strix-halo/profile.toml`). The host budget of the B70 machine is 96 GiB of 123.5 GiB
(`deploy/b70-pair/profile.toml`). The test `crates/nagaya/tests/deploy.rs` reads the real files with the real
loaders.

**The unit.** One unit file for each machine, in `deploy/<machine>/` next to its config and profile (spec 10.1).
Copy the unit of `deploy/strix-halo/` or `deploy/b70-pair/`, and keep its comments. Set `FileDescriptorStoreMax` and
`FileDescriptorStorePreserve=restart` when the engine declares an arena. Set the model variable of the family in
the unit. Keep the OTLP line a comment until a collector listens (`deploy/b70-pair/nagaya.service`).

**The only GPU client** (spec 3.1). Before a GPU test and before the first start, check that `nagaya.service` is
inactive, with `--user`. A card test can run with the unit active on a card that no engine of the active profile names
(`NAGAYA_TEST_CARDS`, `AGENTS.md`). List the holders of the render nodes with `fuser`. The display server holds the
iGPU, and that is correct (`docs/deploy.md`).

**The first start.** Write the install and the roll back into `docs/deploy.md` before the first start. The first
start has these steps:

1. Check the GPU clients.
2. Enable the unit, and read the log.
3. Ask for the identity.
4. Run `nagaya-api-conformance`.
5. Read the kernel log for card errors.
6. Check that the clients' fitted thresholds match the served `template` id. The id changes only when the rendered
   tokens change (spec 11.3a). kaijutsu's gate holds such thresholds (`docs/deploy.md`, "The kaijutsu gate").

Do not start, stop or enable a service yourself, except as `AGENTS.md`, "The lab", allows.

## 8. The `AGENTS.md` updates

- Add the crate rows to the table under "Layout", with the spec sections of each.
- Add the clippy check with the new feature under "Checks", and say where it runs. Add the GPU test command with
  `--test-threads=1`.
- Add a machine section, as "The Qwen3.8 engine on gfx1151" and "The engines on the B70 cards". It names the reference
  repository as read-only, the services to check, and the display device to leave alone. It names the model
  variable, the feature and the reference venv.
- Add the model to "Tests that need a model file": which machine holds it, the variable, and its default or the lack
  of one.
- Add the milestone with its steps in order, and who does the first start.

## 9. Open

These items are places where the docs and the code do not agree, or where a choice is still open. This doc does not
choose.

- **Open:** spec 8.3, "The Gemma 4 oracle", says that a bench reports the Gemma 4 oracle numbers.
  No test or bench in `crates/nagaya-mk-gemma4-bmg` reads `oracle.json`. Only
  `crates/nagaya-family-gemma4/tests/oracle.rs` reads it.
- **Open:** spec 6.14 makes drafts a setting of the served model. A test on the B70 cards must still show
  that drafts change no bit of Gemma 4.
- **Open:** three copies of the model-file helper exist (section 3). `AGENTS.md`, "Tests that need a model file", names
  only the Qwen3.8 copy. Where the helper of the third model lives is not decided.
