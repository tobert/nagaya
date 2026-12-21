#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Layer-by-layer f32 CPU reference for `Qwen/Qwen4-35B-A3B-FP8` (`qwen4_moe`).

Runs HF transformers' own `Qwen4MoeTextDecoderLayer` and `Qwen4MoeTextGatedResidual`
one layer at a time in `f32` (expanding routed FP8 `[128, 128]` expert weights and
gathering only the needed 16 PLE n-gram rows per token from the 128 FP8 shards), so
peak host memory stays under ~4 GiB.

Writes a safetensors file containing:
  input_ids         [S] (I64)
  embed             [S, 2048]
  L{l}.out          [S, 8192]   4-stream hyper-connection residual leaving layer l
  final_fold        [S, 2048]   output of `hyper_connection_mixer`
  logits_last       [248320]    logits at the last position (f32)
  L{l}.ple          [S, 8192]   layer 1 PLE output (if layer 1 ran)

Run with the isolated reference venv:
    PYTHONDONTWRITEBYTECODE=1 nice -n 19 ionice -c3 <venv>/bin/python -I tools/qwen4_reference.py \
        --model "$QWEN4_MODEL_DIR" --ids 248045,8678,198 --out /tmp/qwen4_ref.safetensors
"""

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import transformers.models.qwen4_moe.modeling_qwen4_moe as mq4
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

sys.dont_write_bytecode = True

PREFIX = "model.language_model."
FP8_BLOCK = 128


def expand_fp8_block(weight_fp8: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    """Expand [R, C] F8_E4M3 weight with [ceil(R/128), ceil(C/128)] F32 weight_scale_inv -> f32."""
    r, c = weight_fp8.shape
    w = weight_fp8.to(torch.float32)
    s = scale_inv.to(torch.float32)
    s_rep = s.repeat_interleave(FP8_BLOCK, dim=0)[:r].repeat_interleave(FP8_BLOCK, dim=1)[:, :c]
    return w * s_rep


class Shards:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
            self.weight_map = json.load(f)["weight_map"]
        self.handles = {
            name: safe_open(os.path.join(model_dir, name), framework="pt")
            for name in sorted(set(self.weight_map.values()))
        }

    def get(self, name: str) -> torch.Tensor:
        return self.handles[self.weight_map[name]].get_tensor(name)

    def get_slice(self, name: str):
        return self.handles[self.weight_map[name]].get_slice(name)

    def gather_ple_embeddings(self, ngram_ids: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """Gather [B, S, 16] ngram_ids directly from the 128 FP8 PLE shards -> [B, S, 2048] f32."""
        base = f"{PREFIX}layers.{layer_idx}.ple.ple_embedding.ngram_embedding"
        scale = self.get(f"{base}.weight_scale").to(torch.float32).item()
        shard0 = self.get_slice(f"{base}.shard_0.weight")
        shard_rows, head_dim = shard0.get_shape()
        flat_ids = ngram_ids.reshape(-1).tolist()
        rows = []
        slice_cache = {}
        for gid in flat_ids:
            sidx = gid // shard_rows
            local = gid % shard_rows
            if sidx not in slice_cache:
                slice_cache[sidx] = self.get_slice(f"{base}.shard_{sidx}.weight")
            row_fp8 = slice_cache[sidx][local : local + 1, :]
            rows.append(row_fp8.to(torch.float32) * scale)
        out = torch.cat(rows, dim=0).reshape(*ngram_ids.shape, head_dim)
        return out.flatten(-2)

    def layer_state(self, layer_idx: int, num_experts: int) -> dict[str, torch.Tensor]:
        p = f"{PREFIX}layers.{layer_idx}."
        state: dict[str, torch.Tensor] = {}
        for k in self.weight_map:
            if not k.startswith(p):
                continue
            rel = k[len(p) :]
            if rel.startswith("mlp.experts.") or ".ngram_embedding.shard_" in rel or rel.endswith(".ngram_embedding.weight_scale"):
                continue
            t = self.get(k)
            if t.dtype in (torch.int64, torch.int32):
                state[rel] = t.clone()
            else:
                state[rel] = t.to(torch.float32)

        # Assemble 3D expert tensors matching `Qwen4MoeTextExperts`:
        # gate_up_proj: [E, 2*ff, H] = cat(gate_proj, up_proj, dim=0) per expert
        # down_proj:    [E, H, ff]
        gate_up_list = []
        down_list = []
        for e in range(num_experts):
            ep = f"{p}mlp.experts.{e}."
            g = expand_fp8_block(self.get(f"{ep}gate_proj.weight"), self.get(f"{ep}gate_proj.weight_scale_inv"))
            u = expand_fp8_block(self.get(f"{ep}up_proj.weight"), self.get(f"{ep}up_proj.weight_scale_inv"))
            d = expand_fp8_block(self.get(f"{ep}down_proj.weight"), self.get(f"{ep}down_proj.weight_scale_inv"))
            gate_up_list.append(torch.cat([g, u], dim=0))
            down_list.append(d)
        state["mlp.experts.gate_up_proj"] = torch.stack(gate_up_list, dim=0)
        state["mlp.experts.down_proj"] = torch.stack(down_list, dim=0)
        return state


def run_forward(model_dir: str, ids: list[int], n_layers: int | None = None, dump_layers: set[int] | None = None):
    torch.set_grad_enabled(False)
    cfg_raw = json.loads(Path(model_dir, "config.json").read_text())
    config = Qwen4MoeTextConfig(**cfg_raw["text_config"])
    config._attn_implementation = "eager"

    total_layers = config.num_hidden_layers if n_layers is None else n_layers
    dump_layers = dump_layers or set()
    shards = Shards(model_dir)
    input_ids = torch.tensor([ids], dtype=torch.long)
    seq_len = len(ids)

    out: dict[str, torch.Tensor] = {"input_ids": torch.tensor(ids, dtype=torch.int64)}

    embed_slice = shards.get_slice(PREFIX + "embed_tokens.weight")
    embed_rows = torch.cat([embed_slice[t : t + 1, :].to(torch.float32) for t in ids], dim=0)
    inputs_embeds = embed_rows.unsqueeze(0)  # [1, S, 2048]
    out["embed"] = embed_rows.clone()

    rotary = mq4.Qwen4MoeTextRotaryEmbedding(config=config)
    position_ids = torch.arange(seq_len, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
    position_embeddings = rotary(inputs_embeds, position_ids)

    mask_kwargs = {
        "config": config,
        "inputs_embeds": inputs_embeds,
        "attention_mask": None,
        "cache": None,
    }
    indexed_mask = create_compression_mask(**mask_kwargs)
    conv_mask = create_recurrent_attention_mask(**mask_kwargs)

    hidden = inputs_embeds.repeat(1, 1, config.hc_count)  # [1, S, 8192]

    for l in range(total_layers):
        t0 = time.time()
        # Instantiate layer on meta first for PLE so we never allocate a 20B f32 embedding table!
        has_ple = config.ple_layer_ids is not None and (l + 1) in config.ple_layer_ids
        if has_ple:
            with torch.device("meta"):
                layer = mq4.Qwen4MoeTextDecoderLayer(config, l)
            # Materialize everything except ngram_embedding.weight on CPU.
            ple_emb = layer.ple.ple_embedding
            layer.ple.ple_embedding = torch.nn.Identity()
            layer = layer.to_empty(device="cpu").float()
            # Rebuild lightweight PLE embedding module without the giant nn.Embedding parameter.
            with torch.device("meta"):
                ple_emb = mq4.Qwen4MoeTextNGramEmbedding(config, config.ple_embed_dim, l, config.ple_layer_ids.index(l + 1))
            layer.ple.ple_embedding = ple_emb
        else:
            layer = mq4.Qwen4MoeTextDecoderLayer(config, l).float()

        state = shards.layer_state(l, config.num_experts)
        missing, unexpected = layer.load_state_dict(state, strict=False, assign=has_ple)
        allowed_missing = {"ple.ple_embedding.ngram_embedding.weight"} if has_ple else set()
        bad_missing = [k for k in missing if k not in allowed_missing]
        if bad_missing or unexpected:
            raise RuntimeError(f"layer {l} state mismatch: missing={bad_missing}, unexpected={unexpected}")

        if has_ple:
            # Replace ngram_embedding lookup with direct on-demand FP8 shard gather.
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
            ple_delta = layer.ple(hidden, input_ids, cache=None, conv_mask=conv_mask)
            if l in dump_layers:
                out[f"L{l}.ple"] = ple_delta[0].clone()
            # Run decoder layer with PLE already added so we don't run it twice.
            saved_ple = layer.ple
            layer.ple = None
            hidden = layer(
                hidden + ple_delta,
                position_embeddings=position_embeddings,
                attention_mask=indexed_mask,
                conv_mask=conv_mask,
                cache=None,
                ple_input_ids=input_ids,
            )
            layer.ple = saved_ple
        else:
            hidden = layer(
                hidden,
                position_embeddings=position_embeddings,
                attention_mask=indexed_mask,
                conv_mask=conv_mask,
                cache=None,
                ple_input_ids=input_ids,
            )

        if l in dump_layers or l == total_layers - 1:
            out[f"L{l}.out"] = hidden[0].clone()

        del layer, state
        gc.collect()
        if l in (0, 1, 3, total_layers - 1):
            print(f"  layer {l:2d}/{total_layers}: {time.time() - t0:.2f}s", flush=True)

    if n_layers is None:
        mixer = mq4.Qwen4MoeTextGatedResidual(config, use_combine=False).float()
        mp = PREFIX + "hyper_connection_mixer."
        mixer_state = {k[len(mp) :]: shards.get(k).to(torch.float32) for k in shards.weight_map if k.startswith(mp)}
        mixer.load_state_dict(mixer_state, strict=True)
        folded = mixer(hidden)  # [1, S, 2048]
        out["final_fold"] = folded[0].clone()

        lm_head = shards.get("lm_head.weight").to(torch.float32)  # [248320, 2048]
        logits_last = torch.matmul(folded[0, -1], lm_head.t())
        out["logits_last"] = logits_last.contiguous()

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", required=True, help="comma-separated token ids")
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--dump-layers", default="0,1,3,39")
    args = ap.parse_args()

    ids = [int(x) for x in args.ids.split(",")]
    dump = {int(x) for x in args.dump_layers.split(",") if x}
    t0 = time.time()
    tensors = run_forward(args.model, ids, n_layers=args.layers, dump_layers=dump)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, args.out)
    print(f"wrote {args.out} ({len(tensors)} tensors) in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
