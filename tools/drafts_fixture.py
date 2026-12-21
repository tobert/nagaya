# SPDX-License-Identifier: MIT
"""Write the fixture of the K choice of the drafting loop (crates/nagaya/src/council/drafts.rs) from the simulation.

The oracle is the simulation of the DFlash2 drafter, `tools/inkling2_dflash2_run.py` (on branch `gb10-dflash2` until
stage (a) merges): its `Calibration` (bins of confidence per depth, the estimate `(hits + 0.5) / (n + 1)`, and `add`,
which stops at the first wrong draft) and `Truncate.keep` (the longest prefix whose every added draft is worth its
row), with the cost table of `prompt_lookup_sim.cost`. The Rust port must give the same bins and the same K.

The fixture is a fixed seeded input: a list of `add` calls (drafts, confidences, the reply's tokens after the anchor,
which can be shorter than 7 at the end of a reply), the counts `n` and `hits` after them, and a list of `keep` cases
(confidences, rate) with the K that `Truncate` gives on that calibration and the D1b cost table. Every float goes as
its bits, so the Rust side reads the same values: a confidence as an f32 (the engine gives f32), a rate and a cost as
an f64. No GPU, no weights:

    python3 -I tools/drafts_fixture.py [--sim DIR] [--out OUT]

With --prior, the tool prints instead the counts of the calibration of the D1b texts (every anchor of the drafter's
output files), which drafts.rs freezes as its prior:

    python3 -I tools/drafts_fixture.py --sim DIR --prior TEXTS_JSON OUT_DIR NAME...

DIR holds `inkling2_dflash2_run.py` and `prompt_lookup_sim.py` (default: this tool's own directory).
"""
import argparse
import json
import random
import struct
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
DEFAULT_OUT = TOOLS.parent / "crates/nagaya/tests/fixtures/drafts_truncate.json"
# The D1b cost table of the design (docs/gb10-research.md, D1b): 6 and 7 rows interpolate between 5 and 8.
COST = "1:1.0,2:1.17,3:1.29,4:1.40,5:1.51,8:1.77,16:2.5"
SEED = 20261130
ADDS = 600
CASES = 400


def f32(x):
    """The f32 nearest to x, as a Python float, and its bits."""
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    return struct.unpack("<f", struct.pack("<I", bits))[0], bits


def f64_bits(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def confidence(rng):
    """A confidence: mostly uniform, often an edge of a bin or a value next to one, sometimes 0 or 1."""
    roll = rng.random()
    if roll < 0.55:
        x = rng.random()
    elif roll < 0.75:
        x = 0.9 + 0.1 * rng.random()
    elif roll < 0.95:
        edge = rng.choice([0.2, 0.4, 0.6, 0.8, 0.9])
        x = edge + rng.choice([-1e-7, 0.0, 1e-7])
    else:
        x = rng.choice([0.0, 1.0])
    return f32(x)


def make(sim):
    run = sim.inkling2_dflash2_run
    pts = sim.prompt_lookup_sim.parse_points(COST)
    rng = random.Random(SEED)
    cal = run.Calibration()
    adds = []
    for _ in range(ADDS):
        drafts = [rng.randrange(6) for _ in range(run.DEPTHS)]
        confs = [confidence(rng) for _ in range(run.DEPTHS)]
        # The truth agrees with each draft 70% of the time; the end of a reply leaves fewer than 7 tokens.
        length = run.DEPTHS if rng.random() < 0.85 else rng.randrange(run.DEPTHS)
        truth = [d if rng.random() < 0.7 else (d + 1) % 6 for d in drafts[:length]]
        cal.add(drafts, [c for c, _ in confs], truth)
        adds.append({"drafts": drafts, "conf": [b for _, b in confs], "truth": truth})
    cases = []
    for _ in range(CASES):
        confs = [confidence(rng) for _ in range(run.DEPTHS)]
        rate = rng.choice([0.0, 0.5, 1.0, 1.4, 1.6, 2.0, 3.0, 8.0, None])
        if rate is None:
            rate = 3.0 * rng.random()
        k = run.Truncate(cal, pts, rate).keep([c for c, _ in confs])
        cases.append({"conf": [b for _, b in confs], "rate": f64_bits(rate), "k": k})
    return {
        "source": "tools/drafts_fixture.py: Calibration and Truncate of tools/inkling2_dflash2_run.py",
        "seed": SEED,
        "edges": cal.edges,
        "cost_table": COST,
        "cost": [f64_bits(run.cost(rows, pts)) for rows in range(1, run.DEPTHS + 2)],
        "adds": adds,
        "n": cal.n,
        "hits": cal.hits,
        "cases": cases,
    }


def prior(sim, texts_json, out_dir, names):
    run = sim.inkling2_dflash2_run
    by_name = {t["name"]: t for t in json.load(open(texts_json))}
    texts = [run.load_text(by_name, out_dir, n) for n in names]
    cal = run.calibrate(texts)
    anchors = sum(len(t["rows"]) for t in texts)
    print(f"// {anchors} anchors of {len(texts)} texts; per depth, per bin: (n, hits)")
    for d in range(run.DEPTHS):
        print("[" + ", ".join(f"({cal.n[d][b]}, {cal.hits[d][b]})" for b in range(len(cal.edges) - 1)) + "],")


class Sim:
    def __init__(self, directory):
        sys.path.insert(0, str(directory))
        import inkling2_dflash2_run
        import prompt_lookup_sim

        self.inkling2_dflash2_run = inkling2_dflash2_run
        self.prompt_lookup_sim = prompt_lookup_sim


def main():
    ap = argparse.ArgumentParser(description="Write the fixture of the K choice of the drafting loop.")
    ap.add_argument("--sim", default=str(TOOLS), help="the directory of inkling2_dflash2_run.py")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--prior", nargs="+", metavar="ARG", help="TEXTS_JSON OUT_DIR NAME...: print the prior counts")
    args = ap.parse_args()
    sim = Sim(args.sim)
    if args.prior:
        if len(args.prior) < 3:
            sys.exit("drafts_fixture: --prior takes TEXTS_JSON OUT_DIR and at least one NAME")
        prior(sim, args.prior[0], args.prior[1], args.prior[2:])
        return
    fixture = make(sim)
    Path(args.out).write_text(json.dumps(fixture, separators=(",", ":")) + "\n")
    print(f"wrote {args.out}: {len(fixture['adds'])} adds, {len(fixture['cases'])} cases, "
          f"K counts {[sum(c['k'] == k for c in fixture['cases']) for k in range(8)]}")


if __name__ == "__main__":
    main()
