# SPDX-License-Identifier: MIT
"""Runs the DFlash2 drafter (inkling2_dflash2.py) over texts whose trunk features are saved, and simulates the speed
of drafting policies with a measured cost table (docs/gb10-research.md, D1b).

  python3 inkling2_dflash2_run.py draft DRAFTER_DIR MODEL_DIR TEXTS_JSON FEATS_DIR OUT_DIR NAME...
  python3 inkling2_dflash2_run.py sim --cost rows:steps,... TEXTS_JSON OUT_DIR NAME...

`draft` runs the drafter once at EVERY anchor position a of ids[start:] (the anchor is ids[a] at position a; the
features of positions 0..a-1 are its context) and writes OUT_DIR/dflash2-NAME.json with the 7 drafts and the 7
confidences of each anchor. That makes the simulation of any policy exact: the next anchor of a block follows the
accepted drafts, and its drafts are already known. A NAME whose file exists is skipped, so the run goes in pieces.
TEXTS_JSON and FEATS_DIR are those of inkling2_dspark_run.py ("feat" [T, 4, 2304] bf16).

`sim` prints the acceptance (accepted drafts per block of 7 on the M1 chain, q_d by depth, by kind), the calibration
of the confidence per depth, and the speed of each policy against a head cost range, with the break-even head cost.
A block of `d` drafts costs cost(d + 1) + head steps; a step with no drafter run (a backoff step, or a block of
prompt-lookup drafts) costs cost(rows) + skip, where `skip` is the drafter's commit of the new rows to its context.
"""
import json
import os
import sys
from dataclasses import dataclass

import prompt_lookup_sim as lookup

cost = lookup.cost
DEPTHS = 7


def accepted(draft, truth):
    """The longest prefix of `draft` that equals `truth` (`truth` may be shorter at the end of the text)."""
    n = 0
    while n < min(len(draft), len(truth)) and draft[n] == truth[n]:
        n += 1
    return n


@dataclass(frozen=True)
class Block:
    anchor: int
    drafted: int  # draft rows checked (0: a plain decode step)
    accepted: int
    head: bool  # the drafter ran for this block (its cost is paid even when it keeps no draft)

    @property
    def tokens(self):
        return self.accepted + 1


class Fixed:
    """Keep the first K drafts."""

    def __init__(self, k):
        self.k = k

    def keep(self, conf):
        return self.k


class Calibration:
    """P(draft d is right | drafts before d are right, confidence of d in a bin), per depth d, from counts.
    The estimate of a bin is (hits + 0.5) / (n + 1): a bin with no data reads 0.5, not 0 or 1."""

    def __init__(self, depths=DEPTHS, edges=(0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0)):
        self.edges = list(edges)
        self.n = [[0] * (len(edges) - 1) for _ in range(depths)]
        self.hits = [[0] * (len(edges) - 1) for _ in range(depths)]
        self.conf_sum = [[0.0] * (len(edges) - 1) for _ in range(depths)]

    def bin(self, c):
        for i in range(len(self.edges) - 2):
            if c < self.edges[i + 1]:
                return i
        return len(self.edges) - 2

    def add(self, drafts, conf, truth):
        for d in range(min(len(self.n), len(truth))):
            b = self.bin(conf[d])
            self.n[d][b] += 1
            self.conf_sum[d][b] += conf[d]
            if drafts[d] != truth[d]:
                return
            self.hits[d][b] += 1

    def p(self, d, c):
        b = self.bin(c)
        return (self.hits[d][b] + 0.5) / (self.n[d][b] + 1)


class Truncate:
    """Keep the longest prefix whose every added draft is worth its row: draft d + 1 is kept while its expected
    tokens, P(drafts 1..d+1 all right) by the calibration, exceed `rate` x (cost(d + 2) - cost(d + 1)), the steps
    that the row adds valued at the run's own rate in tokens a step. K = 0 drops the draft."""

    def __init__(self, cal, pts, rate, max_k=DEPTHS):
        self.cal, self.pts, self.rate, self.max_k = cal, pts, rate, max_k

    def keep(self, conf):
        prod, k = 1.0, 0
        for d in range(self.max_k):
            prod *= self.cal.p(d, conf[d])
            if prod <= self.rate * (cost(d + 2, self.pts) - cost(d + 1, self.pts)):
                break
            k = d + 1
        return k


def chain(text, policy, backoff=0, lookup_cfg=None, policy_of=None):
    """The blocks of the real process over ids[start:]. text: {"ids", "start", "rows": {anchor: (drafts, conf)}}.
    backoff: after a block where the drafter ran and kept no draft or had all refused, the next `backoff` steps run
    without it. lookup_cfg (K, min_n): a prompt-lookup draft, when there is one, goes first and the drafter does not
    run. policy_of: a function anchor -> policy, overriding `policy` (for per-text calibrations)."""
    ids, rows = text["ids"], text["rows"]
    n, a, out, rest = len(ids), text["start"], [], 0
    while a + 1 < n:
        left = n - 1 - a
        truth = ids[a + 1:a + 1 + DEPTHS]
        look = lookup.draft(ids, a + 1, lookup_cfg[0], lookup_cfg[1], 4)[:left] if lookup_cfg else []
        if look:
            b = Block(a, len(look), accepted(look, truth), False)
        elif rest > 0:
            b = Block(a, 0, 0, False)
        else:
            drafts, conf = rows[a]
            k = min((policy_of(a) if policy_of else policy).keep(conf), left)
            b = Block(a, k, accepted(drafts[:k], truth), True)
        if rest > 0:
            rest -= 1
        if b.head and backoff and (b.drafted == 0 or b.accepted == 0):
            rest = backoff
        out.append(b)
        a += b.tokens
    return out


def speed(blocks, pts, head, skip):
    """Tokens per step, relative to plain decode of one row a step."""
    return sum(b.tokens for b in blocks) / spent(blocks, pts, head, skip)


def spent(blocks, pts, head, skip):
    return sum(cost(b.drafted + 1, pts) + (head if b.head else skip) for b in blocks)


def break_even(blocks, pts, skip, target=1.0):
    """The head cost at which the blocks reach `target` speed (for a policy that does not depend on the head cost).
    None when the drafter never ran."""
    runs = sum(b.head for b in blocks)
    if not runs:
        return None
    return (sum(b.tokens for b in blocks) / target - spent(blocks, pts, 0.0, skip)) / runs


def load_text(texts, out_dir, name):
    t = dict(texts[name])
    raw = json.load(open(f"{out_dir}/dflash2-{name}.json"))
    t["rows"] = {int(a): (r["d"], r["c"]) for a, r in raw["rows"].items()}
    return t


def draft_main(args):
    import time

    import torch
    from safetensors.torch import load_file

    import inkling2_dflash2 as df

    texts = {t["name"]: t for t in json.load(open(args.texts))}
    missing = [n for n in args.names if n not in texts]
    if missing:
        sys.exit(f"inkling2_dflash2_run: {missing} not in {args.texts}; it holds {sorted(texts)}")
    todo = [n for n in args.names if not os.path.exists(f"{args.out_dir}/dflash2-{n}.json")]
    if not todo:
        print("all names done", flush=True)
        return
    drafter = df.Drafter.load(args.drafter_dir, args.model_dir)
    for name in todo:
        t = texts[name]
        ids, start = t["ids"], t["start"]
        feats = load_file(f"{args.feats_dir}/{name}.safetensors")["feat"]
        if feats.shape[0] != len(ids):
            sys.exit(f"inkling2_dflash2_run: {name} has {feats.shape[0]} feature rows for {len(ids)} ids")
        t0 = time.time()
        with torch.no_grad():
            kv = drafter.context_kv(feats)
            rows = {}
            for a in range(start, len(ids) - 1):
                d, c = drafter.block(ids[a], a, kv)
                rows[str(a)] = {"d": d, "c": c}
        json.dump({"name": name, "rows": rows}, open(f"{args.out_dir}/dflash2-{name}.json", "w"))
        print(f"{name}: {len(rows)} anchors, {(time.time() - t0) / max(1, len(rows)):.2f} s/anchor (host CPU)", flush=True)


def calibrate(texts, skip_name=None, edges=None):
    cal = Calibration() if edges is None else Calibration(edges=edges)
    for t in texts:
        if t["name"] == skip_name:
            continue
        for a, (dr, cf) in t["rows"].items():
            cal.add(dr, cf, t["ids"][a + 1:a + 1 + DEPTHS])
    return cal


def truncate_chain(texts, pts, head, skip=0.0, backoff=0, lookup_cfg=None, rounds=6):
    """({name: blocks}, rate) of the confidence-truncated policy, each text calibrated on the OTHER texts (leave one
    text out). The rate of the rule starts at 1.0 and takes the run's own speed at `head` and `skip` for `rounds`
    rounds; the blocks returned are made with the last rate."""
    cals = {t["name"]: calibrate(texts, skip_name=t["name"]) for t in texts}

    def run_at(rate):
        return {t["name"]: chain(t, Truncate(cals[t["name"]], pts, rate), backoff, lookup_cfg) for t in texts}

    rate = 1.0
    for _ in range(rounds):
        rate = speed([b for bs in run_at(rate).values() for b in bs], pts, head, skip)
    return run_at(rate), rate


def sim_main(args):
    pts = lookup.parse_points(args.cost)
    texts_by = {t["name"]: t for t in json.load(open(args.texts))}
    texts = [load_text(texts_by, args.out_dir, n) for n in args.names]
    kinds = sorted({t["kind"] for t in texts})
    heads = [float(h) for h in args.heads.split(",")]
    skips = [float(s) for s in args.skips.split(",")]

    print("\n## Acceptance on the M1 chain (K = 7; the next anchor follows the accepted drafts)")
    print(f"{'kind':8} {'blocks':>6} {'acc/blk':>8} " + " ".join(f"{'q' + str(d + 1):>5}" for d in range(DEPTHS)))
    for kind in kinds + ["all"]:
        bl = [b for t in texts if kind in ("all", t["kind"]) for b in chain(t, Fixed(7))]
        q = []
        for d in range(DEPTHS):
            reach = [b for b in bl if b.accepted >= d and b.drafted > d]
            q.append(sum(b.accepted > d for b in reach) / len(reach) if reach else float("nan"))
        print(f"{kind:8} {len(bl):>6} {sum(b.accepted for b in bl) / len(bl):>8.2f} " + " ".join(f"{x:>5.2f}" for x in q))

    cal = calibrate(texts)
    print("\n## Calibration over every anchor position: per depth, bins of confidence -> n, mean confidence, "
          "P(right | earlier drafts right)")
    for d in range(DEPTHS):
        cells = []
        for b in range(len(cal.edges) - 1):
            n = cal.n[d][b]
            if n:
                cells.append(f"[{cal.edges[b]:.1f},{cal.edges[b + 1]:.1f}) n={n} c={cal.conf_sum[d][b] / n:.2f} "
                             f"p={cal.hits[d][b] / n:.2f}")
        print(f"d{d + 1}: " + "; ".join(cells))

    def report(label, blocks_of_head):
        for skip in skips:
            row = []
            for h in heads:
                bl = blocks_of_head(h, skip)
                row.append(speed(bl, pts, h, skip))
            bl0 = blocks_of_head(args.ref_head, skip)
            be = break_even(bl0, pts, skip, 1.0)
            vs = break_even(bl0, pts, skip, args.dspark)
            runs = sum(b.head for b in bl0) / len(bl0)
            ran = [b for b in bl0 if b.head]
            kept = sum(b.drafted for b in ran) / max(1, len(ran))
            dropped = sum(b.drafted == 0 for b in ran) / max(1, len(ran))
            print(f"{label:34} skip={skip:<5} " + " ".join(f"{s:>5.3f}" for s in row)
                  + f"  | drafter runs {runs:.2f}/blk, kept {kept:.2f}, dropped {dropped:.2f}; break-even h {be:.3f}, "
                  f"h for {args.dspark}x {vs:.3f}")

    def flat(d):
        return [b for t in texts for b in d[t["name"]]]

    print(f"\n## Speed vs plain decode (cost table {args.cost}); columns: head cost {heads} steps")
    print(f"   break-even columns use the policy's blocks at head {args.ref_head}; DSpark reference {args.dspark}x")
    for k in range(1, DEPTHS + 1):
        report(f"fixed K={k}", lambda h, s, k=k: [b for t in texts for b in chain(t, Fixed(k))])
    cache = {}

    def trunc(h, skip, backoff=0, lk=None):
        key = (round(h, 6), skip, backoff, lk)
        if key not in cache:
            cache[key] = flat(truncate_chain(texts, pts, h, skip, backoff, lk)[0])
        return cache[key]

    report("confidence-truncated", lambda h, s: trunc(h, s))
    for n in (1, 2, 4):
        report(f"truncated + backoff {n}", lambda h, s, n=n: trunc(h, s, n))
    for lk in ((2, 1), (7, 1), (2, 3), (7, 3)):
        report(f"lookup(K={lk[0]},min_n={lk[1]}) then truncated", lambda h, s, lk=lk: trunc(h, s, 0, lk))

    print("\n## By kind at head", args.ref_head, "skip", skips[0])
    by_text = truncate_chain(texts, pts, args.ref_head, skips[0])[0]
    for kind in kinds:
        sub = [t for t in texts if t["kind"] == kind]
        f3 = [b for t in sub for b in chain(t, Fixed(3))]
        names = {t["name"] for t in sub}
        tr = [b for name, bs in by_text.items() if name in names for b in bs]
        print(f"{kind:8} fixed K=3 {speed(f3, pts, args.ref_head, skips[0]):.3f}  truncated "
              f"{speed(tr, pts, args.ref_head, skips[0]):.3f}  mean kept {sum(b.drafted for b in tr if b.head) / max(1, sum(b.head for b in tr)):.2f}")


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Draft with DFlash2 at every anchor, or simulate drafting policies.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draft")
    d.add_argument("drafter_dir")
    d.add_argument("model_dir")
    d.add_argument("texts")
    d.add_argument("feats_dir")
    d.add_argument("out_dir")
    d.add_argument("names", nargs="+")
    s = sub.add_parser("sim")
    s.add_argument("--cost", required=True, help="measured cost table rows:steps,...")
    s.add_argument("--heads", default="0.20,0.29,0.33,0.40,0.48", help="head costs in decode steps")
    s.add_argument("--skips", default="0.0,0.03", help="commit costs of a step without the drafter")
    s.add_argument("--ref-head", type=float, default=0.33, help="the head cost of the break-even columns' policy")
    s.add_argument("--dspark", type=float, default=1.23, help="the DSpark speed to compare against")
    s.add_argument("texts")
    s.add_argument("out_dir")
    s.add_argument("names", nargs="+")
    args = ap.parse_args()
    try:
        (draft_main if args.cmd == "draft" else sim_main)(args)
    except (ValueError, OSError) as e:
        sys.exit(f"inkling2_dflash2_run: {e}")


if __name__ == "__main__":
    main()
