#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate the 5-prompt CPU f32 oracle fixture for `Qwen4-35B-A3B-FP8` (spec 8.3, milestone 38).

Runs all 5 prompts (`plain`, `code`, `chat`, `long`, `longer`) through a single layer-by-layer
sweep over the 40 layers (loading each layer's FP8 experts once) in f32 on CPU, recording for
each prompt:
  - token ids (encoded by Qwen4's own `Qwen4Tokenizer` / `Qwen4ChatEncoder`)
  - top-64 logits (ids and f32 values) at the last position
  - `logsumexp` over the full 248,320 vocabulary in f64

Also optionally saves full intermediate tensors (`embed`, `L0.out`, `L1.ple`, `L1.out`, `L3.out`,
`L39.out`, `final_fold`, `logits_last`) for `plain` into `--golden-out` for Phase 3 host-forward
and Phase 4 GPU-op validation.

Run with the isolated reference venv:
    PYTHONDONTWRITEBYTECODE=1 nice -n 19 ionice -c3 <venv>/bin/python -I tools/qwen4_oracle_fixture.py \
        --model "$QWEN4_MODEL_DIR" \
        --out crates/nagaya-family-qwen4/tests/fixtures/oracle.json \
        --golden-out /tmp/qwen4-golden/plain.safetensors
"""

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

import transformers
import transformers.models.qwen4_moe.modeling_qwen4_moe as mq4
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from qwen4_family_fixture import TRANSFORMERS_COMMIT, load_qwen4_tokenizer_and_encoder
from qwen4_reference import PREFIX, Shards

TOP = 64


def load_prose_prompts():
    spec = importlib.util.spec_from_file_location("oracle_fixture", ROOT / "tools/oracle_fixture.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.LONG, mod.LONGER, mod.AUTHOR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=os.environ.get("QWEN4_MODEL_DIR"))
    ap.add_argument("--out", type=Path, default=ROOT / "crates/nagaya-family-qwen4/tests/fixtures/oracle.json")
    ap.add_argument("--golden-out", type=Path, default=None)
    args = ap.parse_args()
    if args.model is None:
        ap.error("pass --model DIR or set QWEN4_MODEL_DIR")

    torch.set_grad_enabled(False)
    t_start = time.time()
    tok, enc_mod = load_qwen4_tokenizer_and_encoder(args.model)
    encoder = enc_mod.Qwen4ChatEncoder(tok)
    long_text, longer_text, author = load_prose_prompts()

    chat_msgs = [{"role": "user", "content": "Name three colors."}]
    chat_segs = encoder.encode(chat_msgs, None, add_generation_prompt=True, enable_thinking=False)
    chat_text = "".join(s.text for s in chat_segs)
    chat_ids = encoder.to_tokens(chat_segs)

    prompts = [
        ("plain", "The capital of France is", "fixed in this tool", tok.tokenize_segment("The capital of France is", allow_special=False)),
        ("code", "def fibonacci(n):\n    if n < 2:\n        return n\n    return", "fixed in this tool", tok.tokenize_segment("def fibonacci(n):\n    if n < 2:\n        return n\n    return", allow_special=False)),
        ("chat", chat_text, "Qwen4ChatEncoder thinking=off", chat_ids),
        ("long", long_text, "prose " + author, tok.tokenize_segment(long_text, allow_special=False)),
        ("longer", longer_text, "prose " + author, tok.tokenize_segment(longer_text, allow_special=False)),
    ]

    cfg_raw = json.loads((args.model / "config.json").read_text())
    config = Qwen4MoeTextConfig(**cfg_raw["text_config"])
    config._attn_implementation = "eager"
    shards = Shards(str(args.model))
    rotary = mq4.Qwen4MoeTextRotaryEmbedding(config=config)

    # Prepare per-prompt tensors and masks once.
    embed_slice = shards.get_slice(PREFIX + "embed_tokens.weight")
    states = []
    golden_plain = {}
    for name, text, source, ids in prompts:
        seq_len = len(ids)
        print(f"prompt {name:8s}: {seq_len} tokens", flush=True)
        input_ids = torch.tensor([ids], dtype=torch.long)
        embed_rows = torch.cat([embed_slice[t : t + 1, :].to(torch.float32) for t in ids], dim=0)
        inputs_embeds = embed_rows.unsqueeze(0)
        position_ids = torch.arange(seq_len, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
        pos_emb = rotary(inputs_embeds, position_ids)
        mask_kwargs = {"config": config, "inputs_embeds": inputs_embeds, "attention_mask": None, "cache": None}
        indexed_mask = create_compression_mask(**mask_kwargs)
        conv_mask = create_recurrent_attention_mask(**mask_kwargs)
        hidden = inputs_embeds.repeat(1, 1, config.hc_count)
        if name == "plain" and args.golden_out is not None:
            golden_plain["input_ids"] = torch.tensor(ids, dtype=torch.int64)
            golden_plain["embed"] = embed_rows.clone()
        states.append({
            "name": name,
            "text": text,
            "source": source,
            "ids": ids,
            "input_ids": input_ids,
            "pos_emb": pos_emb,
            "indexed_mask": indexed_mask,
            "conv_mask": conv_mask,
            "hidden": hidden,
        })

    dump_golden_layers = {0, 1, 2, 3, 39}
    for l in range(config.num_hidden_layers):
        t0 = time.time()
        has_ple = config.ple_layer_ids is not None and (l + 1) in config.ple_layer_ids
        if has_ple:
            with torch.device("meta"):
                layer = mq4.Qwen4MoeTextDecoderLayer(config, l)
            layer.ple.ple_embedding = torch.nn.Identity()
            layer = layer.to_empty(device="cpu").float()
            with torch.device("meta"):
                ple_emb = mq4.Qwen4MoeTextNGramEmbedding(config, config.ple_embed_dim, l, config.ple_layer_ids.index(l + 1))
            layer.ple.ple_embedding = ple_emb
        else:
            layer = mq4.Qwen4MoeTextDecoderLayer(config, l).float()

        state_dict = shards.layer_state(l, config.num_experts)
        missing, unexpected = layer.load_state_dict(state_dict, strict=False, assign=has_ple)
        allowed_missing = {"ple.ple_embedding.ngram_embedding.weight"} if has_ple else set()
        bad_missing = [k for k in missing if k not in allowed_missing]
        if bad_missing or unexpected:
            raise RuntimeError(f"layer {l} state mismatch: missing={bad_missing}, unexpected={unexpected}")

        if has_ple:
            def gather_forward(in_ids, cache, **kw):
                in_ids_l = in_ids.long()
                prev = in_ids_l.new_full((in_ids_l.shape[0], ple_emb.context_len), ple_emb.eos_token_id)
                hist = torch.cat([prev, in_ids_l], dim=-1)
                shifted = [ple_emb._shift_right_ignore_eos(hist, s, **kw) for s in range(ple_emb.ngram_size)]
                blocks = []
                for ngram in range(2, ple_emb.ngram_size + 1):
                    s0 = (ngram - 2) * ple_emb.heads_per_ngram
                    s1 = s0 + ple_emb.heads_per_ngram
                    mixed = shifted[0] * ple_emb.layer_multipliers[0]
                    for pos in range(1, ngram):
                        mixed = torch.bitwise_xor(mixed, shifted[pos] * ple_emb.layer_multipliers[pos])
                    h_sizes = ple_emb.ngram_heads_vocab_sizes[s0:s1]
                    h_offs = ple_emb.ngram_heads_offsets[s0:s1]
                    nids = torch.remainder(mixed.unsqueeze(-1), h_sizes.view(1, 1, -1))
                    blocks.append(nids + h_offs.view(1, 1, -1))
                ngram_ids = torch.cat(blocks, dim=-1)[:, -in_ids_l.shape[1] :]
                return shards.gather_ple_embeddings(ngram_ids, l)

            ple_emb.forward = gather_forward

        for st in states:
            if has_ple:
                ple_delta = layer.ple(st["hidden"], st["input_ids"], cache=None, conv_mask=st["conv_mask"])
                if st["name"] == "plain" and args.golden_out is not None:
                    golden_plain[f"L{l}.ple"] = ple_delta[0].clone()
                saved_ple = layer.ple
                layer.ple = None
                st["hidden"] = layer(
                    st["hidden"] + ple_delta,
                    position_embeddings=st["pos_emb"],
                    attention_mask=st["indexed_mask"],
                    conv_mask=st["conv_mask"],
                    cache=None,
                    ple_input_ids=st["input_ids"],
                )
                layer.ple = saved_ple
            else:
                st["hidden"] = layer(
                    st["hidden"],
                    position_embeddings=st["pos_emb"],
                    attention_mask=st["indexed_mask"],
                    conv_mask=st["conv_mask"],
                    cache=None,
                    ple_input_ids=st["input_ids"],
                )
            if st["name"] == "plain" and args.golden_out is not None and l in dump_golden_layers:
                golden_plain[f"L{l}.out"] = st["hidden"][0].clone()

        del layer, state_dict
        gc.collect()
        if l in (0, 1, 3, 19, 39):
            print(f"  layer {l:2d}/40: {time.time() - t0:.2f}s (elapsed {time.time() - t_start:.1f}s)", flush=True)

    mixer = mq4.Qwen4MoeTextGatedResidual(config, use_combine=False).float()
    mp = PREFIX + "hyper_connection_mixer."
    mixer.load_state_dict({k[len(mp) :]: shards.get(k).to(torch.float32) for k in shards.weight_map if k.startswith(mp)}, strict=True)
    lm_head = shards.get("lm_head.weight").to(torch.float32)

    entries = []
    for st in states:
        folded = mixer(st["hidden"])
        logits = torch.matmul(folded[0, -1], lm_head.t()).contiguous()
        if st["name"] == "plain" and args.golden_out is not None:
            golden_plain["final_fold"] = folded[0].clone()
            golden_plain["logits_last"] = logits.clone()
        top = torch.topk(logits, TOP)
        entries.append({
            "name": st["name"],
            "source": st["source"],
            "text": st["text"],
            "ids": st["ids"],
            "top_ids": top.indices.tolist(),
            "top_logits": top.values.tolist(),
            "logsumexp": torch.logsumexp(logits.double(), -1).item(),
        })
        top0_id = top.indices[0].item()
        print(f"  {st['name']:8s}: top1 id={top0_id} ({tok.decode([top0_id])!r}) logit={top.values[0].item():.4f}", flush=True)

    document = {
        "format": 1,
        "layers": config.num_hidden_layers,
        "vocab": config.vocab_size,
        "transformers": transformers.__version__,
        "transformers_commit": TRANSFORMERS_COMMIT,
        "torch": torch.__version__,
        "reference_sha": hashlib.sha256((ROOT / "tools/qwen4_reference.py").read_bytes()).hexdigest()[:16],
        "tokenizer_sha256": hashlib.sha256((args.model / "tiktoken.model").read_bytes()).hexdigest(),
        "seconds": round(time.time() - t_start),
        "prompts": entries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(document, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes) in {time.time() - t_start:.1f}s", flush=True)

    if args.golden_out is not None:
        args.golden_out.parent.mkdir(parents=True, exist_ok=True)
        save_file(golden_plain, str(args.golden_out))
        print(f"wrote {args.golden_out} ({len(golden_plain)} tensors)", flush=True)


if __name__ == "__main__":
    main()
