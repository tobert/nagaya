#!/usr/bin/env python3
"""Demo 1: the life of a cartridge on Inkling 2, through the nagaya's HTTP routes only.

1. Compile: a header context and the same context with a source file after it, both held. The lab route
   `cartridges` exports the content of the file's message as a cartridge object.
2. Inspect: the object, the snapshots that made it, and the bytes of each.
3. Use: a question about the file with the file mounted, against the same question with the file as text.
4. Reuse: the same context again (the held head), and the cartridge in a new context (a second mount).
5. Another card: the same cartridge on the engine of the second card, which has the same identity.
6. Refusals: a stale source digest, a missing object, a span that is too short.
7. Keeps: hold the cartridge for an owner, list the keep, and drop it.

Run against a demo nagaya: `NAGAYA_URL=http://127.0.0.1:8191 python3 tools/demos/demo_cartridges.py`.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

from nagaya_client import Client, Refused, cartridge, context, text, user

ROOT = pathlib.Path(__file__).resolve().parents[2]
SOURCE = "crates/nagaya-store/src/cartridge.rs"
QUESTIONS = [
    "What are the eight magic bytes at the start of a cartridge file? Answer with the bytes only.",
    "Which hash names a published cartridge file, and over which bytes? Answer in one sentence.",
]
# The header and the end marker of a message of one text part (docs/lab.md, "drop_start and drop_end").
DROP = {"drop_start": 2, "drop_end": 1}


def timed(fn, *args, **kwargs):
    started = time.monotonic()
    value = fn(*args, **kwargs)
    return value, time.monotonic() - started


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="inkling2-mini")
    parser.add_argument("--other", default="inkling2-mini-b", help="a model on the other card, or '' to skip")
    parser.add_argument("--out", default="demo-out")
    parser.add_argument("--max-tokens", type=int, default=600)
    args = parser.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    c = Client()
    m = args.model
    log: dict = {"model": m, "source": SOURCE, "steps": []}

    def step(name: str, **facts) -> None:
        log["steps"].append({"step": name, **facts})
        print(f"\n## {name}")
        for key, value in facts.items():
            print(f"- {key}: {value}")

    source = (ROOT / SOURCE).read_text()
    header = user(f"The file {SOURCE} of the nagaya repository follows.", snap=True)
    body = user(source, snap=True)

    # 1. Compile.
    parent, t_parent = timed(c.build, m, context([header]))
    child, t_child = timed(c.build, m, context([header, body]))
    exported, t_export = timed(c.post, "/v1/nagaya/lab/cartridges",
                               {"model": m, "snapshot": child["head"], "after": parent["head"], **DROP})
    step("1. compile", parent_positions=parent["usage"]["prompt"], child_positions=child["usage"]["prompt"],
         prefill_s=round(t_parent + t_child, 2), export_s=round(t_export, 2), cartridge=exported["id"],
         span=f"{exported['from']}..{exported['to']} ({exported['tokens']} tokens)", bytes=exported["bytes"],
         mib_per_token=round(exported["bytes"] / exported["tokens"] / 2**20, 3))

    # 2. Inspect.
    snap = c.snapshot(child["head"])
    step("2. inspect", object_status=c.object_head(exported["id"]), child_snapshot_tokens=snap["tokens"],
         child_snapshot_tier=snap["tier"], child_snapshot_bytes=snap.get("bytes"))

    # 3. Use: the file mounted, against the file as text.
    results = []
    for i, question in enumerate(QUESTIONS):
        mounted = context([user([text(f"The file {SOURCE}:\n"), cartridge(exported), text("\n" + question)])])
        raw = context([user([text(f"The file {SOURCE}:\n" + source + "\n" + question)])])
        built, t_mount = timed(c.build, m, mounted)
        reply, t_reply = timed(c.generate, m, mounted, args.max_tokens)
        raw_built, t_raw = timed(c.build, m, raw)
        raw_reply, _ = timed(c.generate, m, raw, args.max_tokens)
        results.append({"question": question, "mounted": reply["content"], "raw": raw_reply["content"]})
        step(f"3.{i + 1} use", question=question, mount_build_s=round(t_mount, 2),
             mounted=built.get("cartridge"), raw_prefill_s=round(t_raw, 2), raw_positions=raw_built["usage"]["prompt"],
             answer_with_cartridge=reply["content"].strip()[:300], answer_with_text=raw_reply["content"].strip()[:300],
             reply_s=round(t_reply, 2))

    # 4. Reuse: the same context is a held head; a new context mounts the cartridge again.
    again, t_again = timed(c.build, m, context([user([text(f"The file {SOURCE}:\n"), cartridge(exported),
                                                      text("\n" + QUESTIONS[0])])]))
    other_q = context([user([text("Review this file for a bug:\n"), cartridge(exported), text("\nOne sentence.")])])
    fresh, t_fresh = timed(c.build, m, other_q)
    step("4. reuse", same_context_kept=again["usage"]["kept"], same_context_mounted=again["cartridge"]["mounted"],
         same_context_s=round(t_again, 2), new_context_mounted=fresh["cartridge"]["mounted"],
         new_context_s=round(t_fresh, 2))

    # 5. The other card: the identity holds no PCI address, so the cartridge mounts there too.
    if args.other:
        try:
            other_ctx = context([user([text(f"The file {SOURCE}:\n"), cartridge(exported), text("\n" + QUESTIONS[0])])])
            reply, t = timed(c.generate, args.other, other_ctx, args.max_tokens)
            step("5. other card", model=args.other, answer=reply["content"].strip()[:200], seconds=round(t, 2))
        except Refused as refused:
            step("5. other card", model=args.other, refused=str(refused))

    # 6. Refusals, each before any slot write.
    stale = dict(exported, source_digest="blake3:" + "0" * 64)
    missing = dict(exported, id="blake3:" + "1" * 64)
    refusals = {}
    for label, part in [("stale source digest", stale), ("missing object", missing)]:
        try:
            c.build(m, context([user([text("x"), cartridge(part)])]))
            refusals[label] = "accepted (unexpected)"
        except Refused as refused:
            refusals[label] = f"{refused.status}: {refused.body.get('error', {}).get('message', '')[:160]}"
    try:
        c.post("/v1/nagaya/lab/cartridges",
               {"model": m, "snapshot": child["head"], "after": parent["head"],
                # Two positions are left: one fewer than the state of a convolution needs.
                "drop_start": child["usage"]["prompt"] - parent["usage"]["prompt"] - 2})
        refusals["span too short"] = "accepted (unexpected)"
    except Refused as refused:
        refusals["span too short"] = f"{refused.status}: {refused.body.get('error', {}).get('message', '')[:160]}"
    try:
        c.post("/v1/nagaya/lab/cartridges", {"model": m, "snapshot": parent["head"], "after": child["head"]})
        refusals["child before parent"] = "accepted (unexpected)"
    except Refused as refused:
        refusals["child before parent"] = f"{refused.status}: {refused.body.get('error', {}).get('message', '')[:160]}"
    step("6. refusals", **refusals)

    # 7. Keeps.
    owner = "demo-cartridges"
    kept = c.keep(owner, [exported["id"]], expires_in_s=600)
    listed = c.keeps(owner)
    c.drop_keep(owner)
    try:
        after = c.keeps(owner)
    except Refused as refused:
        after = f"{refused.status} (no keep)"
    step("7. keeps", put=kept, listed=listed, after_drop=after)

    log["answers"] = results
    log["calls"] = [{"route": call.route, "s": round(call.seconds, 3)} for call in c.calls]
    (out / "demo_cartridges.json").write_text(json.dumps(log, indent=1))
    print(f"\nwrote {out / 'demo_cartridges.json'}")


if __name__ == "__main__":
    main()
