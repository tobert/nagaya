# Summarize: deterministic multimodal renditions on LFM3 and LFM3-Omni

Normative reference for `POST /nagaya/v1/analysis/summarize` (`spec 11.20`, Decided 2026-12-22): one deterministic
extension route that turns text, context records, or content-addressed media objects (`image/png`, `image/jpeg`,
`audio/wav`, `video/mp4`, `video/webm`, or UTF-8 text objects) — singly or in mixed bundles — into a compact rendition
for kaijutsu's rendition shadow cache (`kind = 'summary'`).

## What exists today

- **`lfm3` and `lfm3-omni` (`spec 11.11`, `engine-abi` "LFM3"):**
  - `lfm3` (`LFM3-1.7B`, 8 slots of 32,768 tokens) runs 8-way joined decode passes (~321 tokens/s with 8 members).
  - `lfm3-omni` (`LFM3-Omni-2B`, 4 slots of 32,768 tokens) projects images (`image/png`, `image/jpeg`, up to 2,048
    positions each), audio clips (`audio/wav`, 12.5 positions/s, up to 2,048 positions / 16,384 mel frames / ~164 s),
    and videos (`video/mp4`, `video/webm`, 2 fps with synchronized `ClipPart` audio behind `--features video`) into the
    same 2,048-wide backbone residual stream before layer 0.
  - Both models support `describe` text questions (`spec 11.11`, "Text questions of the LFM3 family"), `decisions` with
    `leave_one_out` and `case_media`, and `layer_loops` (`spec 11.16`, e.g. `{start: 6, end: 10, count: 2}`).
  - `lfm3-omni` holds device-side caches for the last encoded image (`HeldRows`) and last encoded audio clip
    (`HeldAudio`), plus an 8-entry host LRU cache of `AudioRows` keyed by `ContentId` and 4-thread bit-identical mel
    extraction.
  - `lfm3-omni` also supports spoken `audio/wav` output (`LiquidCodec`, 24 kHz mono PCM, 1,920 samples/frame).
- **Beats (`spec 11.19`):** `POST /nagaya/v1/analysis/beats` returns deterministic beat and downbeat timestamps in
  seconds for music tracks.
- **Objects, records, and forwarding (`spec 6.15`, `6.17`, `11.1a`):** Objects and context records are
  content-addressed, and peer forwarding copies missing objects with forwarded requests.

## Why a dedicated route instead of raw prompts

- **Uniform rendition contract:** Every kaijutsu Media block — image, voice recording, music track, screen capture,
  markdown document, or mixed bundle — gets one cache key (`rendition_id`) and one response shape.
- **Host-side windowing:** Long audio and video exceed single-span encoder caps (`MAX_FRAMES` mel frames) and long
  documents exceed one slot. Windowing belongs on the call thread, not duplicated across clients.
- **No context-book churn:** Background rendition jobs default to `keep_record: false` so they do not evict live chat
  records from the 10,000-entry context book.
- **Grounded output:** Optional `cite: true` attributes each summary claim to specific input/window snapshots via
  `reads` / `leave_one_out` log-probability gain.

## Request and reply contract

`POST /nagaya/v1/analysis/summarize` (extension route under `spec 11.4a`; moves to `/council/v2/analysis/summarize`
when gogi adopts the contract).

### Request

```json
{
  "model": "lfm3-omni",
  "inputs": [
    {"type": "object", "id": "blake3:...", "mime": "audio/wav", "label": "mix-v3"},
    {"type": "text", "text": "124 BPM, 4/4, key of D minor", "label": "notes"}
  ],
  "shape": "bullets",
  "focus": "arrangement and instrumentation changes",
  "max_tokens": 384,
  "window_s": 30.0,
  "beats": [0.48, 0.96, 1.45],
  "loop": true,
  "cite": true,
  "audio_out": false,
  "keep_record": false,
  "class": "batch",
  "priority": 0,
  "timeout_ms": 120000
}
```

- `model`: name of a served council model (on any node in the cluster; forwards under `spec 11.1a`).
- `inputs`: `1..=64` items in order:
  - `{"type": "text", "text": string, "label"?: string}`
  - `{"type": "object", "id": "blake3:...", "mime": string, "label"?: string}` (checked by gogi object rules 1–4;
    accepts the model's `media.inputs` plus UTF-8 `text/plain`, `text/markdown`, and `application/json`).
  - `{"type": "context", "id": "blake3:...", "label"?: string}` (resolved from the local context-record book; 404
    naming `inputs[i]` when absent).
- `shape`: `"brief"` (default `max_tokens: 160`), `"bullets"` (default, `max_tokens: 384`), or `"sections"` (default
  `max_tokens: 512`, returning `overview`, `key_points`, `timeline`, and `open_questions`).
- `focus`: optional instruction fragment, at most 512 bytes.
- `max_tokens`: optional positive integer within the model's generation limit.
- `window_s`: optional target window length in seconds (`5.0..=40.0`, default `30.0` when windowing triggers).
- `beats`: optional strictly rising `f64` timestamps in seconds (e.g. downbeats from `POST /nagaya/v1/analysis/beats`).
- `loop`: optional `bool` or `{"start": u32, "end": u32, "count": u32}`. `true` resolves to `{start: 6, end: 10,
  count: 2}` on a 24-layer LFM3 model when `layer_loops` covers it; refused with 400 naming `loop` when unsupported.
- `cite`: optional `bool` (default `false`).
- `audio_out`: optional `bool` (default `false`). Refused with 400 naming `audio_out` when `media.outputs` lacks
  `audio/wav`.
- `keep_record`: optional `bool` (default `false`).
- `class` (default `"batch"`), `priority`, `timeout_ms` (default `120_000`) follow `spec 5.3`, `5.4`, and `5.8`.

### Reply

```json
{
  "model": "lfm3-omni",
  "rendition_id": "blake3:...",
  "shape": "bullets",
  "summary": "- 00:00-00:31: sparse pad intro...\n",
  "sections": null,
  "claims": [
    {
      "text": "00:00-00:31: sparse pad intro...",
      "grounded": true,
      "sources": [{"input": 0, "start_s": 0.0, "end_s": 31.2, "score": 2.41}]
    }
  ],
  "audio": null,
  "record_id": null,
  "usage": {"windows": 6, "chunks": 1, "prompt_tokens": 2340, "completion_tokens": 182, "ms": 4810}
}
```

- `sections` is omitted (or `null`) unless `shape == "sections"`.
- `claims` is omitted unless `cite == true`.
- `audio` (`{"id": "blake3:...", "mime": "audio/wav", "duration_s": f64}`) is omitted unless `audio_out == true`.
- `record_id` is omitted unless `keep_record == true`.

## Host-side media windowing

Windowing removes single-span encoder limits while keeping every prepared row in memory (no temporary objects written
to `ObjectStore`).

- **Text objects:** Objects stored as `text/plain`, `text/markdown`, or `application/json` are read directly as UTF-8
  text parts without client re-upload. Invalid UTF-8 is a 400 naming `inputs[i]`.
- **Context records:** Flattened deterministically in message order. Any nested object whose MIME is a UTF-8 text
  object or readable by `model` is read fail-fast (404 when absent, 400 on invalid UTF-8); unreadable object MIMEs
  format deterministically as `[object <id> (<mime>)]`, and nested `Part::Cartridge` items flatten to
  `[cartridge <id>]` text markers rather than mounting KV state (`spec 11.21`).
- **Images (`image/png`, `image/jpeg`):** Pass through the model's existing image processor (`<= 2,048` positions per
  image). Each image is tagged with its input index and optional `label`.
- **Audio (`audio/wav`, up to 1,800 s / 30 min):** Decoded and resampled once to 16 kHz mono on a call thread
  (`clip_samples`). A clip within `MAX_FRAMES` enters as a single span `[00:00.0–mm:ss.t]` unless both `beats` and
  `window_s` request musical section windows; single-window clips reuse their real `ObjectStore` id in a refcounted
  immutable in-memory guard (`EphemeralMediaGuard`) carrying `(rows, resampled)` so validation and `recipe_mime` never
  lose metadata on eviction, KV snapshots share with `/council/v2/generations`, and `keep_record` keeps the real object
  id. Longer clips cut deterministically into windows of at most `window_s` (and at most `MAX_FRAMES` mel frames):
  1. **Beat-snapped (music):** When `beats` is provided, cut at the latest beat in `[cursor + 0.5 * window_s,
     cursor + window_s]`, falling back to silence snap if no beat falls in range, so stems and songs do not split
     mid-bar.
  2. **Silence-snapped (speech and general audio):** Choose the 160-sample hop frame with minimum RMS energy in
     `[cursor + window_s - 2.0, cursor + window_s]` (ties broken by the latest frame), falling back to exact
     `window_s`.
  Each window becomes an `AudioRows` span preceded by `[mm:ss.t–mm:ss.t]` under a `v2` ephemeral id folding in that
  object's resampler version. At 12.5 positions/s, 30 minutes of audio is 22,500 tokens — fitting inside one 32,768-token
  `lfm3-omni` slot.
- **Video (`video/mp4`, `video/webm`, `--features video`, up to 1,800 s / 30 min):** `ffmpeg` extracts sampled frames
  (`4..=384` inside the 25,165,824-pixel budget) and the 16 kHz mono soundtrack. When the soundtrack exceeds
  `MAX_FRAMES` mel frames, it splits into consecutive `AudioRows` windows aligned to the `<t seconds>` frame-pair
  markers. Short single-window videos within the slice cap (`<= 8,192` multimodal positions) reuse the real
  `ObjectStore` id inside the refcounted guard; multi-window or larger videos split into bounded `VideoWindow` slices
  (`<= 8,192` positions, min cap `4,096`) carrying `[mm:ss.t–mm:ss.t]` prefixes and `(input, start_s, end_s)` citation
  spans under `v2` ephemeral ids folding in that object's ffmpeg decoder versions.

## Execution: single-pass and batched Map-Reduce

- **Single-pass (`prompt_tokens + max_tokens + 256 <= context_tokens`):**
  - Build one context with `snap: true` at the end of the inputs turn and generate greedily (`thinking: false`,
    `temperature: 0`, fixed seed `0`, optional resolved `loop`).
  - When `shape == "sections"` on a model declaring `describe`, run an in-memory `describe` spec containing 4 `text`
    questions (`overview`, `key_points`, `timeline`, `open_questions`) plus 1 trailing `complete` `noul` question
    (required by the decision API because every decision must ask at least one non-text question) starting from the
    held head of the inputs turn (`spec 11.11`, "Text questions of the LFM3 family") with a heading-free `case` prompt.
    Both `describe` and Markdown-fallback sections normalize through `clean_section_body` / `render_sections` to strip
    redundant leading headings (including closing ATX `#` hashes) and ignore heading-like lines inside fenced code
    blocks.
- **Hierarchical Map-Reduce (`> context_tokens`):**
  - Partition inputs and windows at clean item, window, or paragraph boundaries into chunks of at most
    `min(16_384, context_tokens / 2)` tokens.
  - Run map extractions in waves of up to `min(slots, replies_per_generation)` parallel contexts (`Service` multi-context
    batching, joining up to 8 decode rows per pass on `lfm3` and 4 on `lfm3-omni`).
  - Tag each chunk digest with its input indices and timestamp range, then run one final synthesis pass (recursing if
    the joined digests still exceed `context_tokens`).
- **Spoken briefing (`audio_out: true`):** Runs one short synthesis pass in `audio/wav` output mode (`speech` or
  `interleaved`, matching `spec 11.11`, "The generation modes") from the finished `summary`, enforcing `timeout_ms` via
  `Service::speak_with_deadline` and capping generated frames proportionally to summary word count via
  `(words * 8 + 50).clamp(100, 500)` (`8.0..=40.0 s` at `12.5 fps`, flushing `CodecEnd` cleanly; Decided 2026-12-22),
  and returns the sealed output object's `ContentId` and duration. Plain `/council/v2/generations` speech mode stays
  uncapped.

## Provenance and grounding (`cite: true`)

- Split the finished `summary` into at most 32 unique claims (bullet lines for `"bullets"` with sentence fallback
  when no bullets exist, section lines/sentences for `"sections"`, bullet/sentence lines for `"brief"`), skipping
  punctuation-only lines with no alphanumeric character.
- Using unlooped in-memory `noul` decisions (clearing `loop`, matching `audio_out` speech synthesis, so layer loops do
  not distort binary `yes`/`no` calibration, with explicit grounding `criteria`) over the held input or window
  snapshots against an `(empty)` baseline, compute each claim's normalized `ln P(yes | source)` and log-probability gain
  `score = ln P(yes | source) - ln P(yes | empty)`. Input items omit a trailing newline after the final item while
  keeping `\n` separators between items.
- When inputs yield no non-empty source spans, every extracted claim returns `grounded: false` with empty `sources`.
- Otherwise a source qualifies only when `ln P(yes | source) > -ln 2` (`P(yes | source) > 0.5`) and `score >= 0.05`.
- Keep up to 3 supporting sources per claim sorted by descending `score` (ties broken by input order and start time).
  Nested media within a `context` input attributes to that `context` input's index.
- Set `grounded: false` when no source qualifies, flagging unsupported or weakly supported statements for the caller.

## Determinism, `rendition_id`, and retention

- `rendition_id` is `blake3:` with derive-key `"nagaya summarize rendition v1"` over:
  - the engine `Identity` digest,
  - the prompt-schema version (`v4`),
  - `shape`, `focus`, resolved `loop`, `window_s`, and `beats`,
  - each input's `ContentId` (or BLAKE3 of raw text/context bytes), `mime`, and `label`,
  - `max_tokens`, `cite`, `audio_out`,
  - `ffmpeg` decoder/resampler versions (`swresample=...`, `avformat=...`) whenever resampling or video decode ran,
    and
  - effective service limits (`context_tokens`, `decision_context_tokens`, `text_tokens`, `questions_per_spec`).
- Equal `rendition_id` inputs yield bit-identical deterministic rendition content (`summary`, `sections`, `claims`,
  `audio`); retention and timing fields (`record_id`, `usage.ms`) are excluded from `rendition_id`.
- `keep_record: false` (default) writes no entry into the context-record book (`spec 6.17`). `keep_record: true` stores
  the final synthesis context (preserving resolved `loop`; sanitized inputs on single-pass with multi-window ephemeral
  media replaced by deterministic `[windowed <mime> <source_id> <span?>]` text markers, or tagged chunk digests on
  Map-Reduce so the record always fits `context_tokens`) and returns `record_id`, preparing for future LFM3 KV
  cartridge export (`docs/lab.md`, "`cartridges`").

## Kaijutsu integration

- **Rendition shadow cache:** `(cas_hash, 'summary', 'nagaya', model, preset)` maps directly to `rendition_id`.
- **Music workflows:** Call `POST /nagaya/v1/analysis/beats` on a track to get downbeats, then pass the track object,
  `beats`, and optional stem/chart/notes inputs to `POST /nagaya/v1/analysis/summarize`.
- **Mobile voice briefings:** Set `audio_out: true` on `lfm3-omni` to get both markdown text and a playable
  `audio/wav` summary in one round trip.

## Live trial (2026-12-22, `v3`)

Verified live on `b70host` (`lfm3` + `lfm3-omni`, build `51883c15`) with beat analysis from `gfx1151host` (`beatthis-gpu`).
Persisted specs stayed unchanged (`5,445` before and after), cluster conflicts were `0`, and repeated text calls
produced identical `rendition_id`, `summary`, `sections`, and `claims` bits with no doubled `## Overview` headings.
Running `cite: true` unlooped and dropping the trailing newline after the final input recovered `lfm3` text grounding
from `0/28` (observed in the initial `v2` live run on `b6b365ea`) to `16/32`:

| Workload | Model | Latency | Windows | Claims (grounded / total) | Positive gain range | Notes |
|---|---|---:|---:|---:|---:|---|
| Text + `loop: true` + `sections` + `cite: true` | `lfm3` | 9,431 / 8,985 ms | 0 | 16 / 32 | 0.4861–2.5508 | Bit-identical repeat; no doubled `## Overview` |
| Text + `loop: true` + `sections` + `cite: true` | `lfm3-omni` | 5,885 / 5,432 ms | 0 | 11 / 12 | 8.4861–12.4691 | Bit-identical repeat; no doubled `## Overview` |
| Image (256×256 PNG) + `bullets` + `cite: true` | `lfm3-omni` | 1,147 ms | 1 | 5 / 5 | — | Single-window image |
| 195 s WAV (22.05 kHz) + 293 downbeats + `cite: true` | `lfm3-omni` | 5,180 ms | 7 | 4 / 5 | — | `beatthis-gpu`: 394 ms (318 beats / 293 downbeats, queried on `gfx1151host` directly because `b70host` serves no `beatthis-gpu`) |
| 6 s synthetic MP4 + `cite: true` | `lfm3-omni` | 1,630 ms | 1 | 3 / 3 | — | Single-window video + audio |
| Mixed (PNG + 8 s WAV + text) + `loop: true` + `cite: true` + `audio_out: true` | `lfm3-omni` | 28,552 ms | 2 | 3 / 3 | — | Spoken `audio/wav`: 129.68 s (vs. 17.84 s on the 2026-12-21 `2b91664a` run) |

### Live `v4` check (2026-12-22, `9701b0ca`)

Deployed `9701b0ca` on `b70host` (`0` cluster conflicts, `5,445` persisted specs unchanged before and after):
- `lfm3` text (`loop: true`, `sections`, `cite: true`): `10,236 / 9,727 ms`, **16 / 32** grounded (`0.4861–2.5508`), bit-identical repeat.
- `lfm3-omni` text (`loop: true`, `sections`, `cite: true`): `6,718 / 5,753 ms`, **11 / 12** grounded (`8.4861–12.4691`), bit-identical repeat.
- `lfm3-omni` PNG: `1,185 ms`, 1 window, `5 / 5`; 195 s WAV (`beatthis-gpu` `396 ms`, 318 beats / 293 downbeats): `5,480 ms`, 7 windows, `4 / 5`; 6 s MP4: `1,725 ms`, 1 window, `3 / 3`.
- Mixed + `loop: true` + `cite: true` + `audio_out: true`: **`10,230 ms`** (down from `28,552 ms` on `v3`), 2 windows, `3 / 3`, spoken `audio/wav` **`39.20 s`** (capped under `40.0 s`, down from `129.68 s`).
- 30-case labeled calibration: **29 / 30** (`TP = 11`, `FP = 1`, `TN = 18`, `FN = 0`).

### Labeled grounding calibration (2026-12-22, unlooped `v3` rule)

Evaluated 30 labeled claims against `(empty)` vs. source with `ln P(yes | source) > -ln 2` and `score >= 0.05`
(no layer loop, no trailing newline): **29 / 30 correct** (`TP = 11`, `FP = 1`, `TN = 18`, `FN = 0`):

- `lfm3` text: **9 / 9** (`TP = 3`, `TN = 6`)
- `lfm3-omni` text: **9 / 9** (`TP = 3`, `TN = 6`)
- `lfm3-omni` PNG: **5 / 5** (`TP = 2`, `TN = 3`)
- `lfm3-omni` WAV: **2 / 3** (`TP = 1`, `FP = 1`, `TN = 1`; the single false positive was `"Water boils at 100 degrees Celsius at sea level."`, `prior = -7.7187`, `src = -0.0001`, `gain = +7.7186`)
- `lfm3-omni` MP4: **4 / 4** (`TP = 2`, `TN = 2`)

Prior pre-`v2` baseline (2026-12-21, `b70host` build `2b91664a`): text `lfm3` `8,544 / 8,557 ms` (`19/20`), text
`lfm3-omni` `7,762 / 7,641 ms` (`10/10`), PNG `874 ms` (`5/5`), 195 s WAV `6,168 ms` (`5/5`, `beatthis-gpu` `412 ms`),
MP4 `1,856 ms` (`4/4`), mixed + `audio_out` `6,099 ms` (`3/3`, `17.84 s`).

## Decided (2026-12-22)

- **Reply caching:** Keep `POST /nagaya/v1/analysis/summarize` stateless per call; caching finished JSON replies
  keyed by `rendition_id` belongs exclusively in kaijutsu's shadow cache.
- **LFM3 KV cartridges:** Deferred / not pursued. LFM3's `theta = 1e6` RoPE and 18 gated short-conv layers break
  splice bit-exactness, and `snap: true` prefix snapshots on LFM3 are already fast and bit-exact.
