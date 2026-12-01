# SPDX-License-Identifier: MIT
"""CPU oracle of the DFlash2 drafter for Inkling 2 Mini (docs/gb10-research.md, D1b). torch, f32 math throughout.

The model is `incoai/Inkling-2-Mini-DFlash2` at rev 4f9088ea (Apache-2.0); its config.json gives every size and
switch read here, and the weights give every value. This file is our own code, written from that config and the
math. Sources we learned from, and the idea taken from each (no code, kernel or constant table copied):
- the model card and `sglang_inkling_dflash2.py` shipped with the weights: the 4th feature (id 48) is the
  final-norm output, the same feature capture as the DSpark head; the candidate path is limited to the unpadded
  vocabulary; `selector_softcap_mode = after_correction` caps the sum of the unary logit and the edge score.
- vLLM (Apache-2.0) `models/beam/nvidia/dflash2.py`, `model_executor/models/qwen3_dflash2.py` and
  `v1/worker/gpu/spec_decode/dflash2/speculator.py`: the layer order (grouped conv around attention and MLP, each
  with two kernel halves from one projection of the normalized input), the context keys and values from
  `hidden_norm(fc(features))`, the edge score `unary + <pred[prev] * proj(h), succ[cand]>`, the greedy walk that
  follows the chosen slot, and the symmetric sliding window of a non-causal layer.
- inkspren (github.com/orual/inkspren at 8e35492, GPL-3.0, read only) docs/rocm-architecture.md:83-108 and the
  nib DFlash2 sources vendored there (Chromadera/nib, Apache-2.0): the overall shape of the drafter (4 taps,
  fc 9216 -> 2304, 5 layers, block of 8, top-16 selector), the per-draft confidence as the softmax probability of the
  chosen candidate among the 16 scores of its step, and the anchor and mask rows embedded with the target's
  embedding and its norm.

A block drafts 7 tokens after an anchor token at position P (the token the target sampled; features are known up to
P - 1). Rows: the anchor and 7 mask tokens at positions P..P+7. Each of the 5 layers attends, without a causal mask,
over the block's own keys and the context keys of positions P+i-(W-1).. for row i (W = 2048). The 7 mask rows go
through the target's unembedding (the unpadded rows only); the top 16 of each row are rescored against the previous
step's candidates, and a greedy walk picks one token per step.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class Config:
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    layers: int
    intermediate: int
    eps: float
    theta: float
    window: int
    block: int
    conv_taps: int
    conv_group: int
    softcap: float
    softcap_after: bool
    mask_token: int
    rank: int
    top_k: int
    n_taps: int
    vocab: int  # the unpadded vocabulary of the target (its rows past this are padding)

    @classmethod
    def from_json(cls, c, vocab):
        """The drafter's config.json as read here. Refuses any switch this oracle does not model."""
        f = c["dflash_config"]
        rope = c["rope_parameters"]
        checks = [
            (c.get("is_causal") is False, "is_causal must be false (the block attends both ways)"),
            (all(t == "sliding_attention" for t in c["layer_types"]) and len(c["layer_types"]) == c["num_hidden_layers"],
             "every layer must be sliding_attention"),
            (rope.get("rope_type") == "default", f"rope_type {rope.get('rope_type')!r} is not modelled (default only)"),
            (c.get("hidden_act", "silu") == "silu", "hidden_act must be silu"),
            (f["selector_softcap_mode"] in ("after_correction", "before_correction"),
             f"selector_softcap_mode {f['selector_softcap_mode']!r} is unknown"),
        ]
        for ok, why in checks:
            if not ok:
                raise ValueError(f"DFlash2 config not supported: {why}")
        return cls(hidden=c["hidden_size"], heads=c["num_attention_heads"], kv_heads=c["num_key_value_heads"],
                   head_dim=c["head_dim"], layers=c["num_hidden_layers"], intermediate=c["intermediate_size"],
                   eps=float(c["rms_norm_eps"]), theta=float(rope["rope_theta"]), window=c["sliding_window"],
                   block=f["block_size"], conv_taps=f["conv_kernel_size"], conv_group=f["conv_group_size"],
                   softcap=float(f["final_logit_softcapping"]),
                   softcap_after=f["selector_softcap_mode"] == "after_correction", mask_token=f["mask_token_id"],
                   rank=f["selector_rank"], top_k=f["selector_top_k"], n_taps=len(f["target_layer_ids"]), vocab=vocab)


def rms(x, weight, eps=1e-6):
    """RMSNorm over the last axis with a plain weight, f32."""
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight.float()


def rope(x, positions, theta):
    """Neox RoPE (the halves rotate) on x [T, heads, D], f32."""
    d = x.shape[-1]
    inv = theta ** (-torch.arange(0, d, 2, dtype=torch.float64) / d)
    angle = (positions.double()[:, None] * inv[None, :]).float()
    cos, sin = angle.cos()[:, None, :], angle.sin()[:, None, :]
    x1, x2 = x[..., : d // 2].float(), x[..., d // 2:].float()
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def grouped_conv(x, delta, base, block, group):
    """The 2-tap grouped depthwise conv over the rows of blocks. x [R, H]; delta [R, taps, H / group] (the row's own
    projection); base [taps, H]. out[r] = sum over tap t of (base[t] + delta[r, t, group]) * x[r - t], where the term
    exists only when row r - t is in the same block (r % block >= t)."""
    rows, width = x.shape
    taps = base.shape[0]
    coef = base.float()[None] + delta.float().repeat_interleave(group, dim=-1)  # [R, taps, H]
    out = coef[:, 0] * x.float()
    inside = torch.arange(rows) % block
    for t in range(1, taps):
        shifted = torch.zeros_like(out)
        shifted[t:] = x.float()[:-t]
        out = out + coef[:, t] * shifted * (inside >= t).float()[:, None]
    return out


def window_start(first_pos, window):
    """The first context position that any row of a block at `first_pos` reads (row 0 reads the widest range)."""
    return max(0, first_pos - (window - 1))


def window_mask(first_pos, lo, block, window):
    """[block, first_pos - lo + block] bool: row i (position first_pos + i) reads the key at position p iff
    |p - (first_pos + i)| <= window - 1. Keys are the context positions lo..first_pos-1, then the block's rows."""
    keys = torch.arange(lo, first_pos + block)
    rows = first_pos + torch.arange(block)
    return (keys[None, :] - rows[:, None]).abs() <= window - 1


def attention(q, k, v, mask):
    """Masked softmax attention with grouped KV heads. q [B, h, D], k and v [Tk, kv, D], mask [B, Tk] -> [B, h * D]."""
    group = q.shape[1] // k.shape[1]
    kk = k.float().repeat_interleave(group, dim=1)
    vv = v.float().repeat_interleave(group, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q.float(), kk) * q.shape[-1] ** -0.5
    scores = scores.masked_fill(~mask[None], float("-inf"))
    return torch.einsum("hqk,khd->qhd", scores.softmax(-1), vv).reshape(q.shape[0], -1)


def top_candidates(logits, vocab, k):
    """The k largest logits of each row over the first `vocab` columns (the unpadded vocabulary): (values, ids)."""
    return torch.topk(logits[:, :vocab].float(), k, dim=-1)


def edge_scores(pred, succ, cand, unary, hidden, anchor):
    """[steps, k (predecessor slot), k (candidate)]: unary[s, c] + <pred[prev] * hidden[s], succ[cand[s, c]]>, where the
    predecessor of step 0 is the anchor (in every slot) and of step s the candidate in that slot of step s - 1."""
    steps, k = cand.shape
    prev = torch.cat([torch.full((1, k), int(anchor), dtype=cand.dtype), cand[:-1]])
    p = pred[prev].float() * hidden.float()[:, None, :]  # [steps, k, r]
    s = succ[cand].float()  # [steps, k, r]
    return unary.float()[:, None, :] + torch.einsum("spr,scr->spc", p, s)


def cap_scores(unary, edge, cap, after):
    """`after_correction`: cap * tanh((unary + edge) / cap). `before_correction`: cap * tanh(unary / cap) + edge."""
    if after:
        return cap * torch.tanh((unary + edge) / cap)
    return cap * torch.tanh(unary / cap) + edge


def walk(scores, cand):
    """Greedy path: step s reads the score row of the slot chosen at step s - 1 (slot 0 at step 0, where every slot is
    the anchor), takes its argmax (first index on ties) and its softmax probability among the k scores (the
    confidence). Returns (tokens, confidences) as lists."""
    prev, tokens, conf = 0, [], []
    for s in range(scores.shape[0]):
        row = scores[s, prev].double()
        i = int(row.argmax())
        tokens.append(int(cand[s, i]))
        conf.append(float(row.softmax(0)[i]))
        prev = i
    return tokens, conf


class Drafter:
    """The weights and one block's draft. `w` maps the checkpoint's names to tensors; embed, embed_norm and unembed are
    the target's (the drafter ships none)."""

    def __init__(self, cfg, w, embed, embed_norm, unembed, embed_eps=None):
        self.cfg = cfg
        self.embed_eps = cfg.eps if embed_eps is None else embed_eps  # the target's rms_norm_eps
        f = lambda n: w[n].float()
        H, G = cfg.hidden, cfg.hidden // cfg.conv_group
        want = {"fc.weight": (H, cfg.n_taps * H), "candidate_selector.hidden_projection.weight": (cfg.rank, H)}
        for name, shape in want.items():
            if tuple(w[name].shape) != shape:
                raise ValueError(f"{name} has shape {tuple(w[name].shape)}, the config says {shape}")
        self.fc, self.hidden_norm, self.norm = f("fc.weight"), f("hidden_norm.weight"), f("norm.weight")
        self.sel = f("candidate_selector.hidden_projection.weight")
        self.pred = w["candidate_selector.predecessor_codebook"]
        self.succ = w["candidate_selector.successor_codebook"]
        self.layers = []
        for i in range(cfg.layers):
            p = f"layers.{i}."
            L = {n: f(p + n + ".weight") for n in
                 ("input_layernorm", "post_attention_layernorm", "self_attn.q_proj", "self_attn.k_proj",
                  "self_attn.v_proj", "self_attn.o_proj", "self_attn.q_norm", "self_attn.k_norm", "mlp.gate_proj",
                  "mlp.up_proj", "mlp.down_proj")}
            for conv in ("attention_conv", "mlp_conv"):
                L[conv + ".base"] = f(p + conv + ".base_kernel")
                L[conv + ".proj"] = f(p + conv + ".kernel_projection.weight")
                if tuple(L[conv + ".base"].shape) != (2, cfg.conv_taps, H) or L[conv + ".proj"].shape[0] != 2 * cfg.conv_taps * G:
                    raise ValueError(f"{p}{conv} does not match conv_kernel_size {cfg.conv_taps}, group {cfg.conv_group}")
            self.layers.append(L)
        self.embed, self.embed_norm = embed, embed_norm.float()
        # All rows, padding too, as a kernel over the stored matrix would read them; top_candidates drops the padding.
        self.unembed = unembed.float()

    @classmethod
    def load(cls, drafter_dir, target_dir):
        """The drafter folder (config.json, model.safetensors) and the target checkpoint folder (its embedding, the
        embedding norm, the unembedding and its unpadded vocabulary)."""
        from safetensors import safe_open

        drafter_dir, target_dir = Path(drafter_dir), Path(target_dir)
        tc = json.loads((target_dir / "config.json").read_text())
        tc = tc.get("text_config", tc)
        cfg = Config.from_json(json.loads((drafter_dir / "config.json").read_text()), vocab=tc["unpadded_vocab_size"])
        with safe_open(str(drafter_dir / "model.safetensors"), "pt") as fh:
            w = {k: fh.get_tensor(k) for k in fh.keys()}
        index = json.loads((target_dir / "model.safetensors.index.json").read_text())["weight_map"]
        with safe_open(str(target_dir / index["model.llm.unembed.weight"]), "pt") as fh:
            unembed = fh.get_tensor("model.llm.unembed.weight")
            embed = fh.get_tensor("model.llm.embed.weight")
            embed_norm = fh.get_tensor("model.llm.embed_norm.weight")
        return cls(cfg, w, embed, embed_norm, unembed, embed_eps=float(tc["rms_norm_eps"]))

    def embed_rows(self, tokens):
        return rms(self.embed[torch.tensor(tokens)].float(), self.embed_norm, self.embed_eps)

    def context_kv(self, features, ring_bf16=False):
        """Per layer, (keys with k_norm and RoPE, values) [T, kv, D] of the context positions 0..T-1.
        features [T, taps, H] in the order of target_layer_ids (visits 5, 23, 41 and the final-norm output).
        ring_bf16: round the keys and values to bf16 (nearest even), as the GB10 engine's context ring stores them."""
        c = self.cfg
        T = features.shape[0]
        ctx = rms(features.reshape(T, -1).float() @ self.fc.T, self.hidden_norm, c.eps)
        pos = torch.arange(T)
        out = []
        for L in self.layers:
            k = rms((ctx @ L["self_attn.k_proj"].T).reshape(T, c.kv_heads, c.head_dim), L["self_attn.k_norm"], c.eps)
            v = (ctx @ L["self_attn.v_proj"].T).reshape(T, c.kv_heads, c.head_dim)
            k = rope(k, pos, c.theta)
            if ring_bf16:
                k, v = k.to(torch.bfloat16).float(), v.to(torch.bfloat16).float()
            out.append((k, v))
        return out

    def _conv(self, L, name, h):
        c = self.cfg
        delta = (h @ L[name + ".proj"].T).reshape(h.shape[0], 2, c.conv_taps, c.hidden // c.conv_group)
        first = grouped_conv(h, delta[:, 0], L[name + ".base"][0], c.block, c.conv_group)
        return first, lambda y: grouped_conv(y, delta[:, 1], L[name + ".base"][1], c.block, c.conv_group)

    def block(self, anchor, first_pos, kv, hidden_out=False, trace=False):
        """The 7 drafts after `anchor` at position `first_pos` (= P), and their confidences. kv: context_kv of at least
        positions 0..P-1 (later positions are not read). hidden_out: return the final-norm rows [8, H] instead.
        trace: also return the residual rows [8, H] after the embedding and after each attention and each mlp (the
        stages the GB10 engine's gate compares), as (drafts, confidences, [residual, ...])."""
        c = self.cfg
        x = self.embed_rows([anchor] + [c.mask_token] * (c.block - 1))
        pos = torch.arange(first_pos, first_pos + c.block)
        lo = window_start(first_pos, c.window)
        mask = window_mask(first_pos, lo, c.block, c.window)
        residual = x
        stages = [residual]
        h = rms(x, self.layers[0]["input_layernorm"], c.eps)
        for i, L in enumerate(self.layers):
            a, finish = self._conv(L, "attention_conv", h)
            q = rms((a @ L["self_attn.q_proj"].T).reshape(c.block, c.heads, c.head_dim), L["self_attn.q_norm"], c.eps)
            k = rms((a @ L["self_attn.k_proj"].T).reshape(c.block, c.kv_heads, c.head_dim), L["self_attn.k_norm"], c.eps)
            v = (a @ L["self_attn.v_proj"].T).reshape(c.block, c.kv_heads, c.head_dim)
            ck, cv = kv[i]
            keys = torch.cat([ck[lo:first_pos], rope(k, pos, c.theta)])
            values = torch.cat([cv[lo:first_pos], v])
            o = attention(rope(q, pos, c.theta), keys, values, mask) @ L["self_attn.o_proj"].T
            residual = residual + finish(o)
            stages.append(residual)
            h = rms(residual, L["post_attention_layernorm"], c.eps)
            m, finish = self._conv(L, "mlp_conv", h)
            g = m @ L["mlp.gate_proj"].T
            m = (torch.nn.functional.silu(g) * (m @ L["mlp.up_proj"].T)) @ L["mlp.down_proj"].T
            residual = residual + finish(m)
            stages.append(residual)
            nxt = self.layers[i + 1]["input_layernorm"] if i + 1 < len(self.layers) else self.norm
            h = rms(residual, nxt, c.eps)
        if hidden_out:
            return h
        rows = h[1:]
        vals, ids = top_candidates(rows @ self.unembed.T, c.vocab, c.top_k)
        edge = edge_scores(self.pred, self.succ, ids, torch.zeros_like(vals), rows @ self.sel.T, anchor)
        scores = cap_scores(vals[:, None, :], edge, c.softcap, c.softcap_after)
        tokens, conf = walk(scores, ids)
        return (tokens, conf, stages) if trace else (tokens, conf)
