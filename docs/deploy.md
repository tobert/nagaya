# Deploy

This doc tells how to build the nagaya and install it as a systemd user unit. The rules are in `docs/spec.md` 2.1,
2.4, 3.3 and 10.1-10.4. The directory `deploy/` holds three examples:

- `deploy/strix-halo/`: an AMD Strix Halo machine, with one gfx1151 GPU and 128 GB of unified memory. Qwen-Image 2.1
  is resident, and the Qwen3.8 and Qwen4 engines are on demand.
- `deploy/b70-pair/`: a machine with two Intel Arc Pro B70 cards and an iGPU that drives the display. LFM3, LFM3-Omni,
  SDXL and EmbeddingGemma 2 are resident. Gemma 4 is on demand on both cards, and Inkling 2 Mini on card 0.
- `deploy/dgx-spark/`: an NVIDIA DGX Spark, with one GB10 GPU and 128 GB of unified memory. One engine,
  `inkling2-mini-gb10`, is resident: Inkling 2 Mini in 4 slots of 131,072 positions, with the `e4m3` cache.

The first two examples form one cluster: each names the gossip address of the other as its seed peer. The DGX Spark
example has no seed peer, so its first start is a cluster of one. To join, write the gossip address of a member in
`seed_peers`. The addresses are of RFC 5737, and the paths under `/srv` are examples. Change them for your machine.

## The files

Each example directory holds three files:

| File | What it is |
|---|---|
| `nagaya.service` | The systemd user unit. `Type=notify` (spec 10.1). |
| `nagaya.toml` | The bootstrap config (spec 2.1). The unit sets `NAGAYA_CONFIG` to `~/.config/nagaya/nagaya.toml`. |
| `profile.toml` | The placement profile (spec 2.4). The process reads its copy in the store directory. |

`deploy/wait-address.sh` waits for the address of `http_bind`. Each unit runs it before the process starts.

The test `crates/nagaya/tests/deploy.rs` reads the example files with the real loaders. A change to a schema breaks
it.

The unit is a user unit, so each `systemctl` command has `--user`. A command without `--user` talks to the system
manager, and it says "inactive" for a user unit. Check the unit with `systemctl --user is-active nagaya.service`.

## The address

The routes have no authentication. Bind `http_bind` and `gossip_bind` to an address that only your clients can
reach. A VPN, such as a tailnet, is one way.

- The gossip address is a UDP port on the same address as HTTP. The loader refuses `0.0.0.0`, because no peer can
  reach it.
- A user unit cannot order itself after a system unit, such as the unit of a VPN. Thus at boot the address can be
  missing.
- A bind to a missing address exits 3, and the unit stays down (spec 10.4). Thus the unit runs
  `wait-address.sh <address> 120` first.
- The script checks `ip -o addr show` once a second for 120 s. Then it fails with the address in the message, and
  the unit starts again after 30 s.

## Build

Build the release binary in the clone of the repository. The unit runs `%h/src/nagaya/target/release/nagaya`, so put
the clone at `~/src/nagaya`, or change the paths of the unit.

For the Strix Halo example:

```
cd ~/src/nagaya
nice -n 10 cargo build --release -p nagaya --features hip
```

For the B70 example:

```
cd ~/src/nagaya
nice -n 10 cargo build --release -p nagaya --features xe,video
```

For the DGX Spark example:

```
cd ~/src/nagaya
PATH=/usr/local/cuda/bin:$PATH nice -n 10 cargo build --release -p nagaya --features cuda
```

- The feature `hip` registers the kinds `mk-qwen38-gfx1151`, `mk-qwen4-gfx1151`, and `qwenimage21`. The build compiles
  the HIP code of the Qwen3.8 and Qwen4 engines with ROCm's `clang++` and links them statically. It needs ROCm at
  `/opt/rocm`.
- The feature `xe` registers the kinds `mk-gemma4-bmg`, `qwen3tts-bmg`, `mk-sdxl-bmg`, `mk-embeddinggemma2-bmg`,
  `mk-lfm3-bmg` and `mk-inkling2-bmg`. `build.rs` compiles the kernels with `ocloc`.
- The feature `cuda` registers the kind `mk-inkling2-sm121`. `build.rs` compiles the kernels with `nvcc` 13.2 for
  `sm_121a`, and the build needs the CUDA Driver API library `libcuda`. The run needs no `nvcc`.
- The feature `video` lets `lfm3-omni` read video parts with ffmpeg's libraries (spec 11.11). The machine needs
  ffmpeg and libclang.
- A build without an engine feature has one engine kind, `mk-beatthis-cpu`, which runs in the CPU group (spec 3.2c,
  11.19). It needs no GPU.
- The release profile needs no setting beyond the default (`opt-level = 3`).

A restart runs the file in `target/release` as it is. Build it again before each restart, or the unit runs the old
code. Build tests into another target directory (`CARGO_TARGET_DIR`), because a test build replaces that file.

At start, the binary reads the inventory of the machine from files under `/` (spec 2.1). It opens no GPU runtime for
this. A probe error exits 3 with the message "cannot read the inventory of this machine".

## Install

Do these steps once. The example commands are for `strix-halo`; use `b70-pair` or `dgx-spark` for the others.

1. Copy the bootstrap config. Change `http_bind`, `gossip_bind`, `store_dir` and `seed_peers`. On the B70 example,
   change `ignore_devices` to the PCI address of your display GPU. The loader does not expand `~`, so `store_dir`
   is an absolute path. Put the store directory on an NVMe disk.

   ```
   mkdir -p ~/.config/nagaya
   cp ~/src/nagaya/deploy/strix-halo/nagaya.toml ~/.config/nagaya/nagaya.toml
   ```

2. Copy the profile into the store directory, and change the model paths.

   ```
   mkdir -p <store_dir>
   cp -n ~/src/nagaya/deploy/strix-halo/profile.toml <store_dir>/profile.toml
   ```

3. Copy the unit. Change the paths of the models, the store directory and the address of `wait-address.sh`. Then
   ask systemd to read it, and start it.

   ```
   cp ~/src/nagaya/deploy/strix-halo/nagaya.service ~/.config/systemd/user/nagaya.service
   systemctl --user daemon-reload
   systemd-analyze --user verify nagaya.service
   systemctl --user enable --now nagaya.service
   ```

Copy each file. Do not link it.

- The unit and the config are copies, so a pull of the repository never changes a running machine.
- The nagaya writes `profile.toml` again when a client swaps the profile (spec 2.3). After a swap, that file is the
  active profile, and the example is only the first one. The `-n` flag keeps a profile that is already there.

Without a `profile.toml`, the process starts with an empty profile and sends `READY=1` (spec 10.1). It then serves
no engine.

The Strix Halo unit sets `OTEL_EXPORTER_OTLP_ENDPOINT` to `http://127.0.0.1:4317`, for a collector on the machine. The
nagaya exports OTLP over gRPC (spec 9.1). Without a collector, the exporter logs a transport error every 5 s, so
remove the line. In the B70 unit the line is a comment. Remove the `#` when a collector runs.

## The web app

`deploy/nagaya-web.service` runs `tools/nagaya_web.py` on `127.0.0.1:8096` with `--auth tailscale-serve`.
`tailscale serve` on the same machine gives it an HTTPS address on the tailnet and sets `Tailscale-User-Login` on each
request. The app answers 401 to a request without it (the docstring of `tools/nagaya_web.py`). One machine of the
cluster is enough: the app finds the other nagayas from the cluster route.

```
printf 'NAGAYA_URLS=http://<http_bind>\n' > ~/.config/nagaya/web.env
cp ~/src/nagaya/deploy/nagaya-web.service ~/.config/systemd/user/nagaya-web.service
systemctl --user daemon-reload
systemctl --user enable --now nagaya-web.service
tailscale serve --bg --https=443 http://127.0.0.1:8096
```

- `tailscale serve` needs root or the tailscale operator: run `sudo tailscale set --operator=$USER` once. The serve
  config persists in tailscaled through a reboot, so it needs no unit.
- The page is then at `https://<machine>.<tailnet>.ts.net/`. `tailscale serve status` shows it.
- The login gates the web app only. The nagaya ports still have no authentication, so limit who reaches them with
  tailnet ACLs (below).
- The app logs to the journal: `journalctl --user -u nagaya-web.service`. Restart it with
  `systemctl --user restart nagaya-web.service`.

### Tailnet ACLs

Tag each nagaya machine `tag:nagaya`, then grant in the tailnet policy file: users reach the web app on 443, and only
the nagaya machines reach HTTP and gossip. The web app's calls to the other nagayas come from its machine, so they fall
under the second grant. The ports are those of the examples; use yours.

```json
{
  "tagOwners": { "tag:nagaya": ["autogroup:admin"] },
  "grants": [
    { "src": ["autogroup:member"], "dst": ["tag:nagaya"], "ip": ["tcp:443"] },
    { "src": ["tag:nagaya"], "dst": ["tag:nagaya"], "ip": ["tcp:8090-8092", "udp:8090-8092"] }
  ]
}
```

A client that calls the native API directly, such as `tools/swarm/` or a `nagaya-api` client, needs a grant to the HTTP port too.
Add its user or tag to the `src` of a third grant with `tcp:<http port>`.

## Check a start

1. Read the state of the unit and its log.

   ```
   systemctl --user status nagaya.service
   journalctl --user -u nagaya.service -b --no-pager | tail -40
   ```

   The log has the line "ready with N engines", with the count of resident engines. On the B70 example, it also has
   a line for the ignored iGPU.

2. Ask for the identity, and run the conformance suite.

   ```
   curl -s http://<address>:<port>/v1/nagaya/identity
   cargo run --release -p nagaya-api-conformance -- http://<address>:<port>
   ```

   Run the restart check of the suite with `--allow-restart 'systemctl --user restart nagaya.service'`. The HTTP
   server listens before the engines open, and it answers 503 `unavailable` until they are ready (spec 10.1). The
   process sends `READY=1` after the routes attach, so the suite can run when `restart` returns.

3. On the B70 example, look for card errors in the kernel log. Any hang or reset after the start is a failed check.

   ```
   journalctl -k -b --no-pager | grep -i -E 'xe .*(hang|reset|timeout|wedge)|drm.*(hang|reset)' | tail -20
   ```

## Rules for every restart

- Build the release binary again before each restart, with the features of the machine.
- Nothing else may hold the GPU while the nagaya runs (spec 3.1). A tool that needs the GPU stops the unit first:
  `systemctl --user stop nagaya.service`. It starts the unit again when it ends.
- Never start a second process that uses the GPU. On the Strix Halo machine, a second process on the GPU can stop the
  SMU (spec 3.1).
- On the B70 example, do not run work on the iGPU. It drives the display.
- On the DGX Spark example, the nagaya is the only compute client of the GB10 (spec 3.1). Check
  `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv` before a start. Stop the unit before
  each GPU test.
- A new profile that loads or reloads an engine makes the process exit with code 4 and restart (spec 3.3, "Which
  actions run in place", 10.4). systemd counts that start.
- systemd allows 3 starts of the unit in 600 s. A fourth start in 600 s fails, and the unit stays down.
- Exit code 3 is a refusal to start: a bad config, a profile that does not fit, or a canary that differs from its
  record. The unit does not restart. Read the log, and fix the cause. Run
  `systemctl --user reset-failed nagaya.service`, then start the unit.
- A unit that waits at boot waits for its address. Check that the VPN gives the machine its address.

## The canary of the Qwen3.8 engine

The Qwen3.8 engine runs a canary at each load of its weights (spec 8.1). It runs fixed token ids through the engine
and hashes the logits. The open fails when the hash differs from the record in the table of `src/canary.rs` of the
engine crate. At start the process exits with code 3, and the unit does not restart.

The canary adds about 1.9 s to a load on the fast path and about 4.2 s on the exact path. A load takes about 28 s.
The log has one line at each load: the canary hash, its milliseconds and the facts of the build.

When the canary refuses an open, for example after an update of ROCm or a change of the kernels:

1. Read the message. It gives the key, the record, the measured hash and the 19 row hashes.
2. Decide if the change of bits is intended. If it is not, the build or the driver changed the result. Do not serve
   it.
3. If it is intended, replace the value in the table in a commit that says that the bits moved. The identity digest
   then changes, and each held context of the engine fills again once.
4. A checkpoint or a setting with no record gives an error that names the key. Measure it with the second form of the
   open: `cargo test -p nagaya-mk-qwen38-gfx1151 --features hip --test hip_canary -- --nocapture`, with
   `QWEN38_SHARDS` set and `nagaya.service` stopped. Add the line that it prints to the table, in a commit that
   records the bits of that checkpoint.

The card tests of a deploy open the engine in the checked form, so a deploy finds a mismatch before the service does.
A mismatch at a swap after the start stops the process, as each failed open of a swap does.

## The Qwen4 engine (`mk-qwen4-gfx1151`)

The Qwen4 engine serves `Qwen/Qwen4-35B-A3B-FP8` (text + 27-layer ViT vision + optional 1-layer MTP speculative
drafting) from a sharded safetensors directory. Set `QWEN4_MODEL_DIR` in the unit environment (required when `qwen4` is
`on_demand`, since an on-demand text engine has no `[engines.family]` table), or set `model_dir` in both
`[engines.config]` and `[engines.family]` for a resident engine. Its served model name is the final component of the
model folder path (for example `Qwen4-35B-A3B-FP8`). `[engines.config]` accepts optional `model_dir`, `weights_bytes`
(defaults to the exact deterministic arena size of the selected head: `37,876,834,304` bytes / `35.28 GiB` with `QWEN4_HEAD8=0`, about `34.81 GiB` with `QWEN4_HEAD8=1`), `slots` (defaults to
`2 x 32,768 + 2 x 262,144`, `26.28 GiB`, or `15.03 GiB` with `QWEN4_KV_F16=1`), and `mtp` (boolean, defaults to
`false`).

- **Memory budget:** With the default `2 x 32K + 2 x 256K` slot pool, Qwen4 declares `35.28 GiB` of locked text weights,
  `0.94 GiB` of resident vision tower + workspace (`model.visual.*`, up to `1024 x 1024` px / 1,024 image tokens),
  `26.28 GiB` of slots, `300 MiB` of pass scratch, and `10 MiB` of control table (`~62.80 GiB` total). Together with
  `qwen-image-fusal` (`~34.82 GiB`) and the `2 GiB` host store (`~99.62 GiB` total), both fit inside the `112 GiB`
  Strix Halo pool with `~12.4 GiB` free. Setting `mtp = true` adds the mandatory `"mtp"` term (`~4.95 GiB`: `1.33 GiB`
  drafter arena with its `0.47 GiB` E4M3 draft head + per-slot 1-layer KV and 4-slot recurrent rewind buffers +
  scratch), bringing Qwen4 to `~67.75 GiB` (still fitting alongside `qwen-image-fusal` and the `2 GiB` store with
  `~7.4 GiB` free). Qwen3.8 (`78.0 GB`) and Qwen4
  cannot be co-loaded in the `112 GiB` pool; unload one before loading the other.
- **Canary:** Like Qwen3.8, Qwen4 runs a fixed-token canary at each open (`crates/nagaya-mk-qwen4-gfx1151/src/canary.rs`,
  ~1.1 s with `QWEN4_FAST_MM=1` or ~2.4 s with `QWEN4_FAST_MM=0`) and refuses to start (exit 3) on mismatch or when a
  checkpoint has no recorded canary (including `describe` for an unloaded engine). Measure a new checkpoint or setting
  with `cargo test -p nagaya-mk-qwen4-gfx1151 --features hip --test hip_canary -- --nocapture`.
- **Precision vs speed (`QWEN4_FAST_MM` and `mtp`):** Unset (`1`, default) uses load-time 16-row tiled weights and
  8-wave WMMA matmuls (`828.8 tok/s` prefill, `21.0 tok/s` batch=1 decode, `34.9 tok/s` batch=2 decode, `655 ms` for a
  `512 x 512` image ViT + prefill; with `mtp = true`, `~29.5 tok/s` batch=1 decode at 1.46x speedup with bit-exact
  verify/rewind on the 64-token `hip_drafts` bench, `~38 tok/s` over 256 tokens). `QWEN4_FAST_MM=0` uses exact F32
  matmuls (`~197 tok/s` prefill, `~18.0 tok/s` batch=1 decode,
  `<= 2.5e-5` top-64 logit diff against CPU F32, `7.4e-6` GPU ViT max diff vs PyTorch). `QWEN4_FAST_MM` is part of the
  engine identity (both modes have recorded canaries); `mtp` changes zero output bits (`rows_exact = true`) and lives
  only in `Identity::build`. `QWEN4_HEAD8=1` (experiment, off by default) stores `lm_head` as `int8 g128`: `lm_head`
  2.2 ms instead of 4.9 ms per decode step, `0.47 GiB` less in the weight arena and, with `mtp = true`, in the
  `"mtp"` term; it moves output bits, so it is part of the identity and has its own canary record. The server plans
  the head that the knob selects; set it in the unit environment of the process. `QWEN4_KV_F16=1` (experiment, off by
  default) stores the attention K and V cells as f16: the default slot pool declares `15.03 GiB` instead of
  `26.28 GiB`. It moves output bits, so it is part of the identity, has its own canary records (with either head),
  and parked states of one setting do not restore under the other (the store quarantines them as another identity).
  The server plans the slot bytes that the knob selects; set it in the unit environment of the process.

## The kaijutsu gate

kaijutsu is a client whose gate council reads decisions from a nagaya. Its gate config names the address of the
nagaya in its `[council]` table, for example `server = "http://<address>:8090"`. Each client that holds a threshold
does the same check.

A threshold is fitted for one identity (`docs/spec.md`, `nagaya-api`). A threshold that names only its spec, and no
identity fields, stays valid after a new engine identity. Do these steps after each deploy:

1. Read the identity from `GET /v1/nagaya/identity`.
2. If a `[[council.threshold]]` entry names `weight_hash`, `engine`, `tokenizer_hash` or `template`, compare them.
3. If one differs, the gate has no threshold for that identity. Fit the threshold again, or remove the entry.

## The memory budgets

These numbers are of the Strix Halo example. The profile has one pool for `device(0)` and `host` (spec 4.1): 112 GiB,
or 120,259,084,288 bytes. The host has about 125.1 GiB. The host safety floor is 12 GiB (spec 4.7). That leaves
113.1 GiB, and the pool is a whole count of GiB below it. The store takes 2 GiB of host memory from the pool, and
50 GiB of NVMe.

The Qwen3.8 engine declares its terms in `limits().memory`. The terms are these:

- the weights: 65,490,227,200 bytes (`weights_bytes` in the profile);
- the context pool of 12 contexts of 4,096 tokens and 4 of 32,768: 12,198,215,680 bytes;
- the pass scratch: 324,009,984 bytes.

The sum is 78,012,452,864 bytes. The binding fixes the context pool, so the profile names no context count. A new
context and a staging copy (spec 4.2) take their bytes from the free room of the pool. A copy of a 32,768-token
context is about 1.93 GB.

Qwen-Image declares 29,873,193,256 bytes of weights and 7 GiB of scratch, 37,389,386,024 bytes in all.
`examples/measure.rs` of its crate measures the scratch. A job of 1440 by 1440 peaks at 3.63 GiB over the loaded
engine, with the picks of the GEMMs in the plan table. The open loads 28.11 GiB in about 9.5 s.

The sum of both engines and the store is 117,549,322,536 bytes. The pool has 120,259,084,288, so 2.71 GB stay free.
A staging copy of a context of 32,768 tokens still fits.

- A store budget of 4 GiB leaves 0.56 GB, too little for that copy. A pool above 113.1 GiB breaks the floor.
- The NVMe budget of the store is 50 GiB, so a parked context still has a place. A host victim moves to the NVMe
  tier (spec 6.9), so the snapshots of the Qwen3.8 engine stay in the store.
- A conditioning of Qwen-Image (spec 6.16) takes at most 7.9 MiB.

If a change makes the sum larger than the pool, the process refuses the profile and exits 3. The log gives the
shortfall in bytes. Then raise the pool in `profile.toml`, or lower `store.host`. Keep the pool 12 GiB below
`MemTotal`.

## Two engines on one GPU

The Qwen3.8 engine and Qwen-Image share the unified memory of the Strix Halo machine. The profile can load both, and
the API manages the swaps. The example keeps one resident and one on demand.

- The start loads `qwen-image-fusal` only. A client swaps to the Qwen3.8 engine with
  `POST /v1/nagaya/engines/qwen38/load` and the body `{"unload": ["qwen-image-fusal"]}`. The way back is the same.
- The open of the Qwen3.8 engine needs the bytes of its shards and its floor in MemAvailable: 93.68 GB and 12.88 GB.
  With Qwen-Image loaded, the machine has less, so a load of the Qwen3.8 engine beside it fails. To have both, load
  the Qwen3.8 engine first.
- With both loaded, MemAvailable is about 16 GiB. The engine stops a pass below 12 GiB. KFD stops its queues when
  the kernel moves the pages of its arena. A large build on the machine can do this, so do no build while both are
  loaded.
- Before a large build, unload `qwen-image-fusal` with `POST /v1/nagaya/engines/qwen-image-fusal/unload`
  (spec 3.3b), or stop the nagaya.

## The weights size

The engine config of the Qwen3.8 engine in `profile.toml` has one key, `weights_bytes`: the size of its weight arena
(spec 2.4, `docs/engine-abi.md` "v0 binding choices"). The plan reads no weights, so the profile must give the size.
The ledger holds these bytes for the weights term.

The Strix Halo example holds the size of the UD-IQ4_XS shards: 65,490,227,200 bytes, or 60.99 GiB. After a new build
of the engine or new weights, a start can exit 3 with another size. Do these steps then:

1. Start the unit. The Qwen3.8 engine loads its weights, which takes about 35 s.
2. The process finds another arena size and exits 3. The log says: "the weight arena of the Qwen3.8 engine is N bytes,
   and the profile plans M bytes; set `weights_bytes = N` in the config of the engine".
3. Write N in the copy of the profile in the store directory, `<store_dir>/profile.toml`.
4. Run `systemctl --user reset-failed nagaya.service`, then start the unit again.

A change to the HIP code of the engine can change the arena size, and the same exit 3 follows. Do the same steps
then.

## Settings left unset

The unit leaves two settings of the Strix Halo text engines unset. Set either with a drop-in file:
`systemctl --user edit nagaya.service`.

- `QWEN38_FAST_QMM=0` selects the exact path of Qwen3.8. Unset means the fast path, an approximation. The identity
  carries the setting (`docs/engine-abi.md`). A change of it changes the identity.
- `QWEN4_FAST_MM=0` selects the exact F32 path of Qwen4. Unset (`1`) selects the WMMA fast-prefill path. Both modes are
  recorded in `canary.rs` and carried in the identity.

The B70 unit sets no Level Zero variable. `ZE_AFFINITY_MASK` would hide a card, and the engine finds its cards by PCI
address.

## Arenas through a restart

The B70 unit keeps the arenas of the engines through a restart (spec 10.2). It sets `FileDescriptorStoreMax=512` and
`FileDescriptorStorePreserve=restart`, and the process stores its fds.

- `systemctl --user restart` attaches the stored arenas, for example the 31 slabs of Gemma 4, in about 1.2 s.
- `systemctl --user stop` clears the fd store, so the next start loads cold.

Neither the Qwen3.8 nor the Qwen4 engine exports an arena, so the Strix Halo unit sets no fd store. Each restart loads
the weights again.

## The B70 example

- Device 0 is card 0, and device 1 is card 1. The engines find their cards by PCI address. Device 2 is the ignored
  iGPU.
- Card 1 holds the image engine `autismmix-1`, `embeddinggemma-2` and `lfm3-omni`. Card 0 holds `lfm3`. Each is
  resident, so each start loads it. `embeddinggemma-2` is pinned too (spec 11.10).
- `lfm3` has eight slots of 32,768 positions, so a batched decode pass holds eight contexts. `lfm3-omni` has four.
- The entry of `lfm3` names its J-Lens in `[engines.lab]`, as an absolute path (`docs/lab.md`, "The rules of the
  J-Lens"). `tools/lfm3_jlens_fit.py` fits it on the CPU. The lab reads it at its first use, outside the ledger.
- The unit gives the checkpoint folders of Gemma 4, Qwen3-TTS, SDXL and EmbeddingGemma 2 in its environment. It
  also gives a folder of Inkling 2 for the family of an Inkling 2 engine on demand (spec 11.18).
- Each card has 32 GiB (34,359,738,368 bytes), and the budget of a card is all of it. The host budget is 96 GiB. The
  store takes 64 GiB of it and 300 GiB of NVMe.

`gemma` of kind `mk-gemma4-bmg` has stage 0 on device 0 and stage 1 on device 1. It has one slot of 4,096 positions
and one of 65,536, and a block holds 512 tokens. It is on demand, and it loads only through the load routes
(spec 3.3b). It does not fit beside the other engines that are not pinned, so its load names them in `unload`:

```
curl -s -X POST http://<address>:8091/v1/nagaya/engines/gemma/load \
  -d '{"unload": ["autismmix-1", "lfm3-omni", "lfm3"]}'
```

The way back is a load of `lfm3` with `{"unload": ["gemma"]}`, then a load of each of the other two. A load that does
not fit is refused, and the refusal names each engine in the way. A swap waits for the jobs that run on its engines.
No request starts a load, and no engine swaps back by itself (spec 3.3, "Explicit loads", and 3.3a, "Explicit
layout").

`inkling2-mini` of kind `mk-inkling2-bmg` serves Inkling 2 Mini on device 0 (spec 11.18). It has two slots of 32,768
positions and the reserve of 3 cycles, so it takes 25,543,784,132 bytes of its card. It is on demand, and it does not
fit beside `lfm3`:

```
curl -s -X POST http://<address>:8091/v1/nagaya/engines/inkling2-mini/load -d '{"unload": ["lfm3"]}'
```

The way back is a load of `lfm3` with `{"unload": ["inkling2-mini"]}`. The start describes the engine with no load, so
the service serves it as `unloaded` (spec 3.3a). The description reads each tensor of the checkpoint for its digest,
about 20 GB at each start. The research model is a second engine of the same kind, with its own folder. A reserve of
48 runs (`extra_runs = 48`) lets a context run 1 to 5 cycles, and it adds 1,578,975,232 bytes to each slot.

## The DGX Spark example

The profile has one engine, `inkling2-mini-gb10`, of the kind `mk-inkling2-sm121`. It is resident, so each start loads
the weights. The name differs from `inkling2-mini` of the B70 example, so both can serve in one cluster.

- The slots are a list: `slots = [131072, 131072, 131072, 131072]` gives 4 slots of 128K positions. A count of slots
  gives slots of 32,768 positions.
- The cache is `e4m3`. The slots take 9,258,926,080 bytes. An `f32` cache takes about four times as many.
- The engine drafts with the DFlash2 drafter, so the dense weights are `bf16` ("Drafts on the DGX Spark", below).
- The plan is 29,895,437,320 bytes. It has five terms (`the_dgx_spark_profile_admits_on_the_probed_gb10_machine` prints
  them and pins the sum):
  - the weights: 18,889,360,896 bytes;
  - the slots: 9,258,926,080 bytes;
  - the work of a pass: 283,128,068 bytes (18,876,416 of them the tap region of the drafter);
  - pinned host memory: 67,639,296 bytes;
  - the drafter: 1,396,382,980 bytes.
- The pool of `device(0)` and `host` is 109 GiB, or 117,037,858,816 bytes. The host has 127,598,640 kB, and the safety
  floor is 12 GiB (spec 4.7). The store takes 4 GiB of host memory from the pool.
- The profile names the model folder twice: in `model_dir` of the engine, and in the family table. The unit sets no
  model variable.
- The unit has no fd store, because the engine exports no arena. The unit stops in 60 s at most.

The test `the_dgx_spark_profile_admits_on_the_probed_gb10_machine` plans the profile on a recorded GB10 machine. It
reads the model folder from `INKLING2_MODEL_DIR` and the drafter folder from `DFLASH2_DIR`, and it skips when one is
unset.

### Drafts on the DGX Spark

The engine drafts with the DFlash2 drafter (`docs/engine-abi.md`, the GB10 binding, "The drafts"). The drafts change no
token and no bit of a kept row. The example profile turns them on (decided 2026-12-01). Stage f measured their speed
(`docs/gb10-research.md` D1b, 2026-12-01), greedy: 1.58, 1.40 and 1.18 times the `bf16` reply with no drafts at 4K,
32K and 128K, and 1.39, 1.24 and 1.07 times the `mxfp8` reply with no drafts (the profile before drafts). Only a
request at 3 cycles drafts (the drafter reads the taps of 3 cycles); a request at 1 or 2 cycles is served with no
drafts. To turn them on in another profile:

1. Download `incoai/Inkling-2-Mini-DFlash2` at rev 4f9088ea (Apache-2.0) into the Hugging Face cache of the host.
2. In `[engines.config]`, add `drafter = "<the folder of the snapshot>"`, and delete `dense = "mxfp8"`: the
   drafter's cubin reads `bf16` items, so the engine refuses a drafter with `mxfp8` dense weights. `max_block` must
   be 8 or more (the default is 512).
3. Optional, in `[engines.family]`: `drafts = false` keeps the drafter loaded and drafts nothing, for an A/B with the
   same engine config (each change of the key reloads the engine). `drafts_max_temperature = <t>` lets a sampled request
   at a temperature up to `t` draft. The default is 0: only greedy requests (temperature 0 or `top_k` 1) draft. The
   example profile sets 1.0, the value that stage f measured (the highest temperature measured with drafts at or above
   the speed of no drafts).
   A text engine on demand has no family table, so it keeps the defaults.
4. Change the profile (below). A change of `[engines.config]` or `[engines.family]` reloads the engine.

What changes:

- The `dense` key is a bit setting, so its removal changes the identity of the engine, and the store keeps no state
  of the old identity. The `drafter` key changes no identity number and no bit setting. The identity's `build`
  names the drafter (`drafter_digest`, `drafter_cubin_blake3`).
- The plan grows by 1,415,521,540 bytes with 4 slots and blocks of 512 rows: the term `drafter` of 1,396,382,980
  bytes on `device(0)` (989,967,360 of weights, 47,185,920 a slot of context rings, 217,671,940 of work), the tap
  region of 18,876,416 bytes in `work`, and 262,144 bytes of `pinned`. The pool of the example holds it.
- The plan refuses a folder whose `config.json` or tensors differ from rev 4f9088ea, with the key or the tensor named.
  The plan runs at the start and at a profile change, so a missing or wrong drafter folder stops the start (or refuses
  the new profile), not only the open of the engine. The open refuses weights with another SHA-256, and a machine that
  cannot hold the plan, with the bytes that are short and the drafter's part of them; remove `drafter` to serve with no
  drafts.

## A card test beside the service

A card test needs a card that no loaded engine uses (spec 3.1). Release the card, run the test, and reclaim it:

1. `POST /v1/nagaya/devices/0/release` unloads each engine that names device 0 (spec 3.3b, "The release of a
   device").
2. Run the test with `NAGAYA_TEST_CARDS` set to the PCI address of that card only.
3. `POST /v1/nagaya/devices/0/reclaim` loads the resident engines of the device again.

A pinned engine blocks a release. The release is not stored, so a start of the unit ends it.

## Change the profile

The process reads the copy in the store directory, so a new example file in `deploy/` changes nothing alone. Use one
of these two ways:

- Send the profile as JSON with `PUT /v1/nagaya/profile` (spec 2.3). The process writes the new copy. A change that
  loads or reloads an engine restarts the process with exit 4.
- Stop the unit, copy the new file, and start the unit. On the B70 example, the stop clears the stored arenas, so
  `gemma` loads cold.

  ```
  systemctl --user stop nagaya.service
  cp <new profile> <store_dir>/profile.toml
  systemctl --user start nagaya.service
  ```

Before a copy, compare the copy in the store directory with your last file. A profile swap of a client writes the copy
(spec 2.3), so a difference that you did not make is a swap. Keep it, or replace it on purpose.

## Roll back

Keep the previous binary and the previous profile before each deploy:

```
cp ~/src/nagaya/target/release/nagaya ~/src/nagaya/target/nagaya.prev
cp <store_dir>/profile.toml <store_dir>/profile.toml.prev
```

To roll back, stop the unit, put both files back, and start the unit:

```
systemctl --user stop nagaya.service
cp ~/src/nagaya/target/nagaya.prev ~/src/nagaya/target/release/nagaya
cp <store_dir>/profile.toml.prev <store_dir>/profile.toml
systemctl --user reset-failed nagaya.service
systemctl --user start nagaya.service
```

Then do the steps of "Check a start".
