# Voice: speech to text for a mobile client

This doc holds a design, not rules. Every rule here is **Proposed**. It started on 2026-12-16 (Claude Opus 5.5), from
one goal: a kaijutsu app on a phone with a voice mode. The phone joins the tailnet and connects as the other kaijutsu
frontends do. It streams the microphone to kaijutsu. The nagaya finds the speech and its end, and turns it into text,
so kaijutsu can act on the text. The same path keeps a plain recording.

## What exists today

**In the nagaya:**

- `lfm3-omni` reads `audio/wav` parts in a context: 16 kHz mono, at most 4,096 mel frames, which is about 41 s
  (engine-abi "The longest clip"). A generation with a clip and an instruction gives text. There is no transcription
  contract, no timestamps and no word times.
- The route `POST /nagaya/v1/analysis/beats` (spec 11.19) is the pattern for a specialized model. It takes the
  content id of a WAV object and gives JSON. The family reads the WAV and splits it into chunks, and each chunk is one
  quantum on the CPU group (3.2c). The engine sees feature rows only.
- Objects are whole and content-addressed (6.15, gogi "Objects and keeps"). The API streams output (server-sent
  events of a generation) but no input. Nothing appends to an object, and no request holds a session open.

**In kaijutsu:**

- Its frontends connect over SSH with Cap'n Proto RPC. Its council client puts an object (HEAD, then PUT) and names
  it in a request. It already sends `audio/wav` to `lfm3-omni` for its listening players.
- It has no microphone capture, no stream of audio from a client into the kernel, and no speech-to-text. The audio
  daemon has output devices only. The design of the phone side is kaijutsu's own; this doc names only what the nagaya
  needs from it.
- A fault from the first live run: on 2026-11-26 a listening player sent a WAV of 47.25 s. The engine refused it
  inside a pass, the process stopped (spec 8.5), kaijutsu read a 500, retried, and stopped it again. The branch
  `wav-limit` makes that clip a 400 before any work.

## The models, as of 2026-12

Numbers are those of the sources below, as each reports them. They disagree by up to a point of WER. Measure on our
own clips before a choice is final.

| Model | Size | Kind | English WER | Streams | License | Fit for the nagaya |
|---|---|---|---|---|---|---|
| LFM3-Omni-2B (served now) | 2B | speech LLM | 6.36 (one aggregator; LFM3-Audio-2B reports 6.23) | no | check the model card | No new engine. 41 s a clip. Decodes text token by token. |
| Qwen3-ASR-1.7B | 1.7B (Qwen3-1.7B and an encoder of about 300M) | speech LLM | 5.4 to 5.8 | yes: encoder windows of 1 to 8 s, one model for both | Apache 2.0 | A dense Qwen3 decoder, which our Qwen work knows. The encoder is new. |
| Nemotron 3.5 ASR Streaming 0.6B | 0.6B | cache-aware FastConformer, transducer | no figure found | yes: chunks of 80 ms to 1.12 s | OpenMDW-1.1 | A new kind of engine. Small: a candidate for the CPU group. 40 locales. |
| Voxtral Mini 4B Realtime | 4B | speech LLM | 7.7 (FLEURS at 480 ms delay: 8.7) | yes | open weights | Larger, and less exact than the two above when it streams. |
| Kyutai STT 2.6B | 2.6B | streaming decoder | 6.4 | yes | open weights | Close to the others; no reason to pick it first. |
| Nemotron 3.5 Transcribe 30B-A4B | 30B, about 4B active | speech LLM, mixture of experts | 4.7 to 5.3 (first among open models) | no | open weights (check the card) | Best for a later pass over a whole recording. Speaker attribution in the same model. |

Around the recognizer:

- **Speech activity: Silero VAD.** MIT, about 1 ms for each chunk of 32 ms on a CPU (one secondary source). It is still the
  default of open voice stacks.
- **The end of a turn: Smart Turn (pipecat-ai, v3.2).** Open weights, data and training code. It reads raw PCM, and it
  runs only in a silence that Silero found. It tells "a pause to think" from "done".
- **Speakers, later: Streaming Sortformer** (NeMo, up to 4 speakers) or the speaker attribution of Nemotron 3.5
  Transcribe.

**Proposed choice.** Phase 0 uses `lfm3-omni` as it is. The first new engine is Qwen3-ASR-1.7B: it is the most exact
small model, Apache 2.0, one checkpoint for streaming and whole clips, and its decoder is a plain Qwen3. Silero and
Smart Turn run on the CPU group, as Beat This! does. Nemotron 3.5 ASR Streaming is the fallback if the delay of the
first text matters more than its accuracy. Nemotron 3.5 Transcribe is the later pass for a recording to keep.

## The shape

```
phone ──Opus over the kaijutsu frontend connection──▶ kaijutsu
                                                          │ decode to 16 kHz mono PCM; keep the recording
                                                          ▼
                                                        nagaya
                                         speech: Silero, then Smart Turn (CPU group)
                                         transcribe: Qwen3-ASR (a card)
                                                          │ segments, the end of a turn, text
                                                          ▼
                                                      kaijutsu acts on the text
```

- **The phone talks only to kaijutsu.** The nagaya stays a server of the tailnet with one client per use. Reason: the
  phone already needs the kaijutsu connection, and the nagaya has no identity of a phone.
- **Kaijutsu decodes.** The nagaya takes PCM in a WAV, 16 kHz mono 16-bit, as spec 11.19 takes a fixed rate. Reason:
  the nagaya does no codec work that a client can do (11.19, "The nagaya does not resample").
- **Kaijutsu owns the recording.** It keeps the whole audio in its CAS as a Media block, whatever the nagaya does with
  it. A plain recording is that alone, with no request to the nagaya, or with one transcription at its end.
- **The nagaya owns the models.** Speech activity, the end of a turn and the text all run in the nagaya, with oracles
  and canaries as every engine has. Reason: one place for model bits, and kaijutsu stays free of model runtimes.

## The rule that keeps the bits

**A final text is the transcription of one content-addressed segment of audio.** A stream gives two kinds of output:

- A **final**: a segment of speech that has ended. Its audio is an object with a content id. Its text is the reply of
  the batch route to that object, with the same model and options. Thus a final has a recipe, the same bits each time
  (8.5), a place in the store, and a test: the stream's final equals the batch reply.
- A **partial**: text of speech that has not ended, for a live display. It is advisory. It holds no record, no
  content id and no promise of bits. A client never acts on a partial.

Reason: the rest of the nagaya is a function of content ids. A stream that made its own text would be the one thing
with no recipe. With this rule a stream is only a way to cut the audio sooner.

## The API, in phases

### Phase 0: no change

Kaijutsu puts each utterance as a WAV object and asks `lfm3-omni` for a generation, with an instruction to transcribe
and greedy sampling. It cuts the utterances itself, by energy, until phase 1. Needs: `wav-limit` deployed, so a long
clip is a 400 that kaijutsu does not retry. Measure here: the time from the end of speech to the text, and the WER on
a few of our own clips.

**The contract of phase 0.**

- The audio is a WAV of PCM, 16-bit little-endian, mono, 16,000 Hz. Thus the strict reader takes it, with no ffmpeg,
  and its rows are the same each time. Kaijutsu decodes the codec of the phone and resamples with one fixed resampler:
  another resampler moves the bits.
- The request has `thinking` off, temperature 0, a fixed seed, `max_tokens` 256, no `parent`, and one fixed
  instruction with a version. The instruction is part of the recipe.
- The hard bound is 4,096 frames: 655,600 samples, 40.975 s. The soft cap is 30 s an utterance, cut at a silence, as
  the beats route cuts chunks of 30 s. Kaijutsu sends no clip shorter than about 0.3 s. 30 s is about 960 KB.
- A speech endpoint is not consent to submit a turn. Kaijutsu decides what a text does.

**Retention today.** The nagaya keeps more than a voice path wants:

- **Objects.** Each WAV is a file of the store (6.15). It stays across restarts. A cached object leaves only when the
  budget of objects is full (200 GiB on the B70 host), least recently used first. A forwarded request copies it to
  the target node (11.1a).
- **Context records.** Each generation holds a record (6.17, gogi "Context records"): its context, with the object
  id, and its reply, which is the transcript. The book holds 10,000 records and drops the least recently named.
- **Snapshots.** Model state from the audio, in the store, evicted by budget. A pin lasts at most a day.
- **Logs.** A sample of the failures of 2026-11-26 holds counts and the text of the failure, with no audio, no
  transcript and no object id. No rule of the spec forbids content in a log.
- **Deletion.** The council has `DELETE` for specs, pins and keeps. It has none for objects or records.

**Proposed rules of retention.**

1. Kaijutsu owns the recording. The nagaya holds voice audio as cache only: no keeps on it.
2. gogi gains `DELETE /council/v2/objects/{id}` (a 409 while a keep holds it; the delete reaches each node that holds
   a copy, and drops each snapshot whose recipe names the object) and `DELETE /council/v2/contexts/{id}`.
3. Until then, a profile key bounds the age of cached objects and records of a media type, such as `audio/*` at 24
   hours. The spec gains a rule: logs and spans carry ids and counts, never media bytes, message text or reply text.
4. The transcribe route of phase 1 holds no context record. Its reply is the one copy of the text.

### Phase 1: two routes of analysis

Both follow 11.19: an extension of the nagaya (11.4a), one route per task, moved to `/council/v2/analysis/<task>` when
gogi has the contract.

**`POST /nagaya/v1/analysis/speech`**

```json
{"model": "silero-vad", "audio": "blake3:…", "turn_model": "smart-turn", "class": "interactive"}
-> {"model": "silero-vad", "segments": [{"start": 0.42, "end": 3.10}], "turn": {"end": true, "p": 0.93},
    "frames": 97, "usage": {"chunks": 1, "ms": 4}}
```

- `segments` are the times of speech in seconds. `turn` judges the end of the audio: has the speaker finished?
- The work is small: about 1 ms of Silero for each 32 ms of audio. One quantum holds a whole request up to the bound
  of 11.19 (600 s).

**`POST /nagaya/v1/analysis/transcribe`**

```json
{"model": "qwen3-asr", "audio": "blake3:…", "language": "en", "prompt": "names: kaijutsu, nagaya",
 "segments": [{"start": 0.42, "end": 3.10}], "timestamps": "segment"}
-> {"model": "qwen3-asr", "language": "en", "text": "…",
    "segments": [{"start": 0.42, "end": 3.10, "text": "…"}], "usage": {"chunks": 1, "audio_s": 2.68, "tokens": 14}}
```

- `language` is optional; without it the model detects it, and the reply names it.
- `prompt` is context for the decoder, such as names and words. Qwen3-ASR takes one; a model that takes none refuses
  a non-empty `prompt` with a 400.
- `segments` is optional. Without it the route finds the speech itself (the model of the speech route), so a long
  recording needs one request. Each segment longer than the model's window splits at a silence. Each piece is one
  quantum, which keeps quanta within 1 to 10 s.
- `timestamps` is `none` or `segment` for now. Word times wait for a model that gives them.

### Phase 2: a stream

This is the one change of the API's shape: input that arrives over time. A stream lives for one recording.

```
POST   /nagaya/v1/streams                 {"rate": 16000, "speech": {…}, "transcribe": {…}} -> {"id": "stream:…"}
PUT    /nagaya/v1/streams/{id}/chunks/{n} <PCM s16le, mono>              -> 204
GET    /nagaya/v1/streams/{id}/events     server-sent events
POST   /nagaya/v1/streams/{id}/end        -> {"audio": "blake3:…", "finals": [...]}
```

- **Chunks** are numbered from 0. A chunk is 20 ms to 1 s of PCM. A chunk out of order waits for the gap; a repeat of
  a number with the same bytes is a 204, and with other bytes a 409. Reason: a phone on a cellular link resends.
- **Events:** `speech_start`, `speech_end`, `partial` (text, advisory), `final` (a segment: its times, the content id
  of its audio, its text, as the batch route would give), `turn_end` (with the score of the turn model), `error`.
- **The end** seals the stream. The whole audio becomes an object, with its content id, and the stream is gone.
- **The state** of a stream is the PCM since the last final and the state of the models. A stream holds a slot of the
  transcription engine while it is open. Bounds go in `identity.limits`: `streams`, the most open at once, and
  `stream_idle_ms`, after which a silent stream ends.
- **Kaijutsu** forwards the chunks as they arrive from the phone, and reads the events. It acts on `final` and
  `turn_end`.

Without phase 2, kaijutsu gets the same finals by phase 1 alone: it puts a short window of audio to the speech route
every half second or so, and puts each ended segment to the transcribe route. The cost is the round trips and the
speech model running again on audio it saw before. Phase 2 removes both, and adds partials.

## The kaijutsu shape

This is kaijutsu's design to make; the nagaya side above fits it as follows.

- **A transcript is a rendition of an audio block.** Kaijutsu has media description shadows (`kind = 'description'`,
  `kj shadow describe`). They render a Media block with a model slot of the context, and cache the rendition by
  `(cas_hash, kind, backend, model, preset)`. A transcript is the same thing with `kind = 'transcript'`: the audio
  block is the source, and the text is its rendition. The cache key matches the nagaya rule above: the same audio and
  the same model give the same text.
- **A second rendition makes it coherent.** A shadow of `kind = 'transcript-edit'` takes the raw transcript, the recent
  conversation and the personal lexicon (below), and makes the smallest edit that fixes names, words and punctuation.
  Then the text goes into the editor buffer for the user, or into the conversation.
- **The second pass must not invent.** A text model that only reads the draft can turn a wrong word into a fluent
  wrong sentence. Two guards: keep the raw transcript beside the edit, so the user sees the diff; and give the pass the
  audio too, with `lfm3-omni`, so it checks the words against the sound, not only against the conversation. A cheaper
  third way: the recognizer gives a few candidates, and a read of the council (`reads`) scores each in the context of
  the conversation. That picks among things the model heard; it writes nothing new.

## Tuning to one speaker

Four steps, cheapest first. Each needs the one before it to measure against.

1. **A lexicon in the request.** Qwen3-ASR was trained to take context words in its system prompt: names, terms,
   spellings. Order matters, and a long list hurts. Nemotron ASR Streaming takes a list of up to about 500 boosted
   words in a request, with scores, and maps of a wrong token to a wanted word. This is the `prompt` of the transcribe
   route. Kaijutsu builds the list: the names of contexts and characters, the words of the project, and each word
   that the user corrected.
2. **The corrections are the training data.** Each final gives a triple: the content id of the audio segment, the raw
   text, and the text that the user kept after the edit. Kaijutsu keeps the triples, and the nagaya keeps the audio
   (keeps, gogi "Objects and keeps"). This costs nothing at the time and is the input of steps 3 and 4. It is also the
   test set: a WER on the user's own speech, before and after each change.
3. **Few-shot in the prompt.** A few of the user's own segments with their kept text, in the context of the request.
   Research shows it for atypical speech; for a typical voice the gain is not known. Cheap to try once step 2 holds
   data.
4. **A LoRA of the recognizer.** Papers adapt Qwen3-ASR with LoRA on its encoder and decoder (rank 16), and conformer
   transducers with LoRA or DoRA on 5 to 10 minutes of one speaker. Most of that work is on atypical speech, where the
   gains are large; on a typical voice expect less, and measure. The training runs offline, outside the nagaya. The
   nagaya serves the result: the LoRA is an object with a content id, and the recipe names it, as the image engines do
   (11.9c). Thus the engine for the ASR model takes a LoRA from its first version. The text engines of the nagaya
   take no LoRA today.

## For gogi

The council contract needs these, when the routes move from the nagaya to gogi:

- The capabilities `speech`, `transcribe` and `streams` in identity, and the limits above.
- The analysis routes as a family of routes, each with its own request and reply (11.19 begins this).
- Streams of input. Nothing in the council takes input over time now. This is the largest change, and it can stay a
  nagaya extension until a second server needs it.

Unchanged: objects, keeps, content ids, errors, and request ids all serve as they are.

## Where it runs

- **Silero and Smart Turn:** the CPU group, beside Beat This!. They need no card.
- **Qwen3-ASR:** a card that holds it resident. The 1.7B model in 16 bits is about 4 GB with its encoder. On the B70
  host, card 1 holds `lfm3-omni` and other small engines; the fit with them is not checked.
- **Nemotron 3.5 Transcribe:** on demand, for a recording to keep, where a card has room for a mixture of experts.

## Open

- Measure phase 0: the delay from the end of speech to the text with `lfm3-omni`, and its WER on our own clips.
- Pick the first engine after phase 0: Qwen3-ASR-1.7B (proposed) or Nemotron 3.5 ASR Streaming 0.6B.
- Whether a refused pass should still stop the process (spec 8.5). The voice path makes client audio a common input.
- Opus in the nagaya: no for now (kaijutsu decodes). Revisit if the CPU of the kaijutsu host is short.
- The phone side, the stream into the kaijutsu kernel, and the delivery of the text into a context are kaijutsu's
  design.

## Sources

- Open ASR Leaderboard and its 2026 updates: <https://arxiv.org/html/2510.06961v2>;
  MarkTechPost's comparison of open ASR models (2026-07-23):
  <https://www.marktechpost.com/2026/07/23/best-open-speech-recognition-asr-models-in-2026-wer-languages-latency-and-license-compared/>
- Qwen3-ASR technical report: <https://arxiv.org/pdf/2601.21337v2>
- Nemotron 3.5 ASR Streaming: <https://www.marktechpost.com/2026/06/06/nvidia-releases-nemotron-3-5-asr-a-600m-parameter-cache-aware-streaming-model-transcribing-40-language-locales-in-real-time/>
- Nemotron 3.5 Transcribe: <https://research.nvidia.com/labs/nemotron/NVIDIA-Nemotron-3.5-Transcribe/>
- Voxtral Realtime and Kyutai STT, streaming WER: the MarkTechPost comparison above;
  <https://www.thundercompute.com/blog/best-open-source-speech-to-text-models>
- LFM3: <https://huggingface.co/LiquidAI/LFM3-Omni-2B>, <https://benchlm.ai/models/lfm3-omni-2b>,
  technical report <https://arxiv.org/pdf/2612.00514>
- Smart Turn: <https://github.com/pipecat-ai/smart-turn>; Silero VAD with a turn model:
  <https://docs.livekit.io/agents/logic/turns/vad.md>
- Qwen3-ASR context biasing and order: <https://arxiv.org/pdf/2608.05759>; a LoRA of Qwen3-ASR (encoder and decoder):
  <https://arxiv.org/pdf/2612.10578>; hotword retrieval for LLM ASR: <https://arxiv.org/pdf/2512.21828v1>
- Nemotron ASR word boosting: <https://docs.nvidia.com/nim/speech/latest/asr/customization/customization.html>,
  <https://docs.nvidia.com/nemo/speech/latest/asr/asr_customization/word_boosting.html>
- Speaker personalization with LoRA and DoRA: <https://research.samsung.com/blog/Speaker-Personalization-for-Automatic-Speech-Recognition-using-Weight-Decomposed-Low-Rank-Adaptation>;
  few-shot in context: <https://arxiv.org/html/2509.15516v2>; full fine-tune vs LoRA on one speaker:
  <https://arxiv.org/pdf/2606.31722>
- Streaming Sortformer: <https://developer.nvidia.com/blog/identify-speakers-in-meetings-calls-and-voice-apps-in-real-time-with-nvidia-streaming-sortformer>
