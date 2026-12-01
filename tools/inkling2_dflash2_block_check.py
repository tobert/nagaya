# SPDX-License-Identifier: MIT
"""The numeric gates of the GB10 drafter's block and drafts (DFlash2 design, stages c2 and c3): the engine's residual
rows, drafts and confidences against the f32 oracle (tools/inkling2_dflash2.py) on the 9 texts of D1b.

  python3 inkling2_dflash2_block_check.py oracle DFLASH2_DIR MODEL_DIR TEXTS_JSON RING_DIR ORACLE_DIR NAME...
  python3 inkling2_dflash2_block_check.py check TEXTS_JSON ORACLE_DIR EXPORT_DIR NAME...

`oracle` runs the oracle's block at every anchor of each text (ids[start:-1], as `inkling2_dflash2_run.py draft`) with
the engine's committed ring rows as its context keys and values: RING_DIR/NAME.safetensors "k", "v" [5, T, 8, 128] bf16,
written by the card test `export_commits_for_the_oracle` (stage c1) or `export_drafts_for_the_oracle` (c2, c3). That is
the design's `--ring-bf16` (the oracle's context in the ring's rounding), taken from the engine's own ring so that the
gate of the block does not carry the 1-ulp rounding edges of the commit, which stage c1 gates. It writes
ORACLE_DIR/NAME.safetensors: the drafts and confidences of every anchor, the residual rows after the embedding and each
half layer (11 stages of [8, 2304]) of every 16th anchor, and the SHA-256 of the ring bytes it read. A NAME whose file
exists is skipped, so the run goes in pieces.

`check` compares EXPORT_DIR/NAME.safetensors (written by `export_drafts_for_the_oracle` of
crates/nagaya-mk-inkling2-sm121/tests/cuda_drafter_block.rs) with the oracle's file:
1. the engine's ring rows are the bytes the oracle read (else the comparison means nothing);
2. c2: every residual row of every traced anchor within 1e-4 of the row's rms (design 8, (c2): "within 1e-4 of the
   row's rms"; Proposed: applied to every stage, not only the final rows, as the lane's gate asks);
3. c3: the first draft equals the oracle's at 98% of anchors or more; the confidences within 1e-3 at the steps where
   the path so far agrees;
4. c3: the acceptance (accepted drafts a block of 7 on the chain of K = 7, and P(draft d right | before right) per
   depth) within 0.05 of the oracle's on the same ring, and within 0.05 of D1b's 1.99;
5. c3: the confidence-truncated policy's speed at h = 0.33 (D1b's cost table, leave-one-out calibration) within 0.05
   of the oracle's.
Exit status 0 when every gate passes, 1 otherwise.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

DEPTHS = 7
STAGES = 11
TRACE_EVERY = 16
D1B_ACCEPTANCE = 1.99
COST_TABLE = "1:1.0,2:1.17,3:1.29,4:1.40,5:1.51,8:1.77,16:2.5"  # D1b's measured block costs (6, 7 interpolated)
REF_HEAD = 0.33


def ring_digest(k_bytes, v_bytes):
    h = hashlib.sha256()
    h.update(k_bytes)
    h.update(v_bytes)
    return h.hexdigest()


def first_agreement(eng, ref):
    """The share of anchors whose first draft is the same. eng, ref: lists of 7-token lists."""
    return sum(e[0] == r[0] for e, r in zip(eng, ref)) / len(eng)


def agreeing_steps(e, r):
    """The steps 0..s whose drafts 0..s are all the same (the walk took the same path)."""
    n = 0
    while n < len(e) and e[n] == r[n]:
        n += 1
    return n


def row_ratio(eng, ref):
    """For rows [..., H]: the largest |eng - ref| of each row over the row's rms, as a flat list."""
    import torch

    rms = ref.pow(2).mean(-1).sqrt().clamp_min(1e-30)
    return ((eng - ref).abs().amax(-1) / rms).flatten().tolist()


def oracle_main(drafter_dir, model_dir, texts_json, ring_dir, oracle_dir, names):
    import time

    import torch
    from safetensors.torch import load_file, save_file

    import inkling2_dflash2 as df

    texts = {t["name"]: t for t in json.load(open(texts_json))}
    todo = [n for n in names if not os.path.exists(f"{oracle_dir}/{n}.safetensors")]
    if not todo:
        print("all names done", flush=True)
        return 0
    torch.set_grad_enabled(False)
    drafter = df.Drafter.load(drafter_dir, model_dir)
    for name in todo:
        t = texts[name]
        ids, start = t["ids"], t["start"]
        raw = Path(f"{ring_dir}/{name}.safetensors")
        ring = load_file(str(raw))
        k, v = ring["k"], ring["v"]
        if k.shape[1] != len(ids):
            sys.exit(f"{raw} holds {k.shape[1]} positions for {len(ids)} ids")
        digest = ring_digest(k.contiguous().view(torch.int16).numpy().tobytes(),
                             v.contiguous().view(torch.int16).numpy().tobytes())
        kv = [(k[l].float(), v[l].float()) for l in range(k.shape[0])]
        t0 = time.time()
        anchors, drafts, conf, trace_anchors, trace = [], [], [], [], []
        for a in range(start, len(ids) - 1):
            want_trace = (a - start) % TRACE_EVERY == 0
            out = drafter.block(ids[a], a, kv, trace=want_trace)
            anchors.append(a)
            drafts.append(out[0])
            conf.append(out[1])
            if want_trace:
                trace_anchors.append(a)
                trace.append(torch.stack(out[2]))
        save_file({"anchors": torch.tensor(anchors, dtype=torch.int32),
                   "drafts": torch.tensor(drafts, dtype=torch.int32),
                   "conf": torch.tensor(conf, dtype=torch.float32),
                   "trace_anchors": torch.tensor(trace_anchors, dtype=torch.int32),
                   "trace": torch.stack(trace).float().contiguous()},
                  f"{oracle_dir}/{name}.safetensors", metadata={"ring_sha256": digest})
        print(f"{name}: {len(anchors)} anchors, {(time.time() - t0) / len(anchors):.2f} s/anchor (host CPU)", flush=True)
    return 0


def check_main(texts_json, oracle_dir, export_dir, names):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file

    import inkling2_dflash2_run as sim
    import prompt_lookup_sim as lookup

    texts = {t["name"]: t for t in json.load(open(texts_json))}
    failed = []
    eng_texts, ref_texts = [], []
    all_eng, all_ref, ratios_by_stage = [], [], [[] for _ in range(STAGES)]
    worst_conf = 0.0
    for name in names:
        ref_path = f"{oracle_dir}/{name}.safetensors"
        ref = load_file(ref_path)
        with safe_open(ref_path, "pt") as fh:
            ref_digest = fh.metadata()["ring_sha256"]
        eng = load_file(f"{export_dir}/{name}.safetensors")
        digest = ring_digest(eng["k"].contiguous().view(torch.int16).numpy().tobytes(),
                             eng["v"].contiguous().view(torch.int16).numpy().tobytes())
        if digest != ref_digest:
            failed.append(f"{name}: the engine's ring is not the ring the oracle read; rerun `oracle` on this export")
            continue
        if not torch.equal(eng["anchors"], ref["anchors"]) or not torch.equal(eng["trace_anchors"], ref["trace_anchors"]):
            failed.append(f"{name}: the anchors of the engine and the oracle differ")
            continue
        e_tr, r_tr = eng["trace"], ref["trace"]
        for s in range(STAGES):
            ratios_by_stage[s].extend(row_ratio(e_tr[:, s], r_tr[:, s]))
        e_d, r_d = eng["drafts"].tolist(), ref["drafts"].tolist()
        e_c, r_c = eng["conf"].tolist(), ref["conf"].tolist()
        all_eng.extend(e_d)
        all_ref.extend(r_d)
        for e, r, ec, rc in zip(e_d, r_d, e_c, r_c):
            for s in range(agreeing_steps(e, r)):
                worst_conf = max(worst_conf, abs(ec[s] - rc[s]))
        t = texts[name]
        anchors = eng["anchors"].tolist()
        base = {"ids": t["ids"], "start": t["start"], "kind": t["kind"], "name": name}
        eng_texts.append(dict(base, rows={a: (d, c) for a, d, c in zip(anchors, e_d, e_c)}))
        ref_texts.append(dict(base, rows={a: (d, c) for a, d, c in zip(anchors, r_d, r_c)}))
        print(f"{name}: {len(anchors)} anchors, first drafts equal {first_agreement(e_d, r_d):.4f}, worst row "
              f"{max(max(row_ratio(e_tr[:, s], r_tr[:, s])) for s in range(STAGES)):.2e} of its rms")

    if not all_eng:
        failed.append("no text to compare")
    else:
        print("\nc2: the residual rows against the oracle (largest |engine - oracle| of a row over the row's rms)")
        for s in range(STAGES):
            what = "embedding" if s == 0 else f"layer {(s - 1) // 2} after its {'attention' if s % 2 else 'mlp'}"
            worst = max(ratios_by_stage[s])
            print(f"  stage {s:2} ({what}): worst {worst:.2e}, median {sorted(ratios_by_stage[s])[len(ratios_by_stage[s]) // 2]:.2e}")
            if worst > 1e-4:
                failed.append(f"c2: stage {s} ({what}) has a row {worst:.2e} of its rms from the oracle (gate 1e-4)")
        agree = first_agreement(all_eng, all_ref)
        full = sum(e == r for e, r in zip(all_eng, all_ref)) / len(all_eng)
        print(f"\nc3: first drafts equal at {agree:.4%} of {len(all_eng)} anchors (gate 98%); all 7 equal at {full:.4%}; "
              f"the largest confidence gap on an agreeing path {worst_conf:.2e} (gate 1e-3)")
        if agree < 0.98:
            failed.append(f"c3: first drafts equal at {agree:.4%}, below 98%")
        if worst_conf > 1e-3:
            failed.append(f"c3: a confidence {worst_conf:.2e} from the oracle's (gate 1e-3)")

        def acceptance(ts):
            bl = [b for t in ts for b in sim.chain(t, sim.Fixed(DEPTHS))]
            q = []
            for d in range(DEPTHS):
                reach = [b for b in bl if b.accepted >= d and b.drafted > d]
                q.append(sum(b.accepted > d for b in reach) / len(reach) if reach else float("nan"))
            return sum(b.accepted for b in bl) / len(bl), q, len(bl)

        ea, eq, en = acceptance(eng_texts)
        ra, rq, rn = acceptance(ref_texts)
        print(f"c3: accepted a block of 7: engine {ea:.3f} ({en} blocks), oracle on the same ring {ra:.3f} ({rn}), D1b "
              f"{D1B_ACCEPTANCE}")
        print("    q by depth: engine " + " ".join(f"{x:.3f}" for x in eq) + "; oracle " + " ".join(f"{x:.3f}" for x in rq))
        if abs(ea - ra) > 0.05:
            failed.append(f"c3: acceptance {ea:.3f} against the oracle's {ra:.3f} (gate 0.05)")
        if abs(ea - D1B_ACCEPTANCE) > 0.05:
            failed.append(f"c3: acceptance {ea:.3f} against D1b's {D1B_ACCEPTANCE} (gate 0.05)")
        for d in range(DEPTHS):
            if abs(eq[d] - rq[d]) > 0.05:
                failed.append(f"c3: q{d + 1} {eq[d]:.3f} against the oracle's {rq[d]:.3f} (gate 0.05)")
        pts = lookup.parse_points(COST_TABLE)
        es = sim.speed([b for bs in sim.truncate_chain(eng_texts, pts, REF_HEAD)[0].values() for b in bs], pts, REF_HEAD, 0.0)
        rs = sim.speed([b for bs in sim.truncate_chain(ref_texts, pts, REF_HEAD)[0].values() for b in bs], pts, REF_HEAD, 0.0)
        print(f"c3: the truncated policy at h {REF_HEAD}: engine {es:.3f} times, oracle {rs:.3f} times")
        if abs(es - rs) > 0.05:
            failed.append(f"c3: the simulated speed {es:.3f} against the oracle's {rs:.3f} (gate 0.05)")
    for f in failed:
        print("FAILED:", f)
    print("block check:", "FAILED" if failed else "passed")
    return 1 if failed else 0


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("oracle", "check"):
        sys.exit(__doc__)
    if sys.argv[1] == "oracle":
        if len(sys.argv) < 8:
            sys.exit(__doc__)
        sys.exit(oracle_main(*sys.argv[2:7], sys.argv[7:]))
    if len(sys.argv) < 6:
        sys.exit(__doc__)
    sys.exit(check_main(*sys.argv[2:5], sys.argv[5:]))


if __name__ == "__main__":
    main()
