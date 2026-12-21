# SPDX-License-Identifier: MIT
"""The numeric gate of the GB10 drafter's commit (DFlash2 design, stage c1): the context keys and values that the engine
committed into its ring equal the f32 oracle's `context_kv` (tools/inkling2_dflash2.py) of the same features.

  python3 inkling2_dflash2_commit_check.py DFLASH2_DIR EXPORT_DIR NAME...

EXPORT_DIR/NAME.safetensors is written by the card test `export_commits_for_the_oracle` of
crates/nagaya-mk-inkling2-sm121/tests/cuda_drafter_commit.rs: "feat" [T, 4, 2304] f32 (the engine's own taps, so the
oracle reads the very input of the commit), and "k", "v" [5, T, 8, 128] bf16 (the ring rows of positions 0..T-1).

The tolerance (design 8, (c1)): each value within 1 bf16 ulp of the oracle's value plus 1e-5 of the row's scale. A row
is the 128 values of one head at one position of one layer, and its scale is its largest absolute value (Proposed:
the design does not name the scale; the largest value bounds what a rounding of the row can move). The ring rounds
the engine's f32 to bf16, so a value next to a rounding edge may land one ulp off; more than that is a defect.

Exit status 0 when every value of every text is within the tolerance, 1 otherwise.
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

import inkling2_dflash2 as oracle

# The unpadded vocabulary of the trunk; context_kv does not read it.
VOCAB = 200_058


def bf16_ulp(x):
    """The spacing of bf16 values at |x| (8 bits of significand)."""
    e = torch.floor(torch.log2(x.abs().clamp_min(torch.finfo(torch.float32).tiny)))
    return torch.pow(2.0, e - 7)


def load_drafter(drafter_dir):
    cfg = oracle.Config.from_json(json.loads((Path(drafter_dir) / "config.json").read_text()), vocab=VOCAB)
    w = load_file(str(Path(drafter_dir) / "model.safetensors"))
    # The embedding and the unembedding are the trunk's; the commit reads neither.
    none = torch.zeros(1, 1)
    return oracle.Drafter(cfg, w, none, torch.zeros(1), none)


def check(drafter, path):
    t = load_file(str(path))
    feat, k_eng, v_eng = t["feat"].float(), t["k"].float(), t["v"].float()
    kv = drafter.context_kv(feat)
    worst, bad, total, equal = 0.0, 0, 0, 0
    for l, (k_ref, v_ref) in enumerate(kv):
        for name, eng, ref in (("k", k_eng[l], k_ref), ("v", v_eng[l], v_ref)):
            scale = ref.abs().amax(-1, keepdim=True)
            bound = bf16_ulp(ref) + 1e-5 * scale
            err = (eng - ref).abs()
            ratio = (err / bound).max().item()
            worst = max(worst, ratio)
            over = int((err > bound).sum())
            bad += over
            total += eng.numel()
            equal += int((eng == ref.to(torch.bfloat16).float()).sum())
            if over:
                i = int((err / bound).argmax())
                print(f"  {path.stem} layer {l} {name}: {over} values out of the tolerance; the worst at flat index {i}: "
                      f"engine {eng.flatten()[i].item()}, oracle {ref.flatten()[i].item()}")
    return worst, bad, total, equal


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    torch.set_grad_enabled(False)
    drafter = load_drafter(sys.argv[1])
    export = Path(sys.argv[2])
    failed = False
    for name in sys.argv[3:]:
        worst, bad, total, equal = check(drafter, export / f"{name}.safetensors")
        print(f"{name}: {total} values, {equal / total:.4%} equal to the oracle rounded to bf16, the worst error "
              f"{worst:.3f} of the tolerance, {bad} out of it")
        failed |= bad > 0
    print("commit check:", "FAILED" if failed else "passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
