#!/usr/bin/env python3
"""Demo 2: a swarm of two Inkling 2 members, merged by their K and V rows (milestone 29 step 5).

Each member reads the shared problem, one private observation and a focus, and writes a short note. The members run
at once, one on each card. The nagaya holds each member's context with its note as the reply, and the lab route
`cartridges` exports the content of the note. A summarizer then reads the problem and the two notes as cartridges: its
context attends to the rows that the members wrote, and it never reads their notes as text.

The controls: the same summarizer with the notes as text (the text swarm of `tools/swarm`), and with no notes. The
check: does the answer use both private observations? Each one names a cause that the other member cannot see.

Run against a demo nagaya with two Inkling 2 engines: `python3 tools/demos/demo_swarm.py`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import time

from nagaya_client import Client, cartridge, context, member_note, text, user

PROBLEM = (
    "Incident: after Tuesday's deploy, the p99 latency of the checkout service rose from 40 ms to 95 ms. Traffic did "
    "not change. Find the causes and propose fixes."
)
MEMBERS = [
    {
        "name": "A",
        "observation": "The JVM dashboard: after the deploy, the heap limit went from 8 GB to 2 GB, and GC pauses grew "
        "from 5 ms to 40 ms at p99.",
        "focus": "You look at memory and the runtime.",
        "keywords": ["heap", "gc pause", "gc p99", "garbage collect"],
    },
    {
        "name": "B",
        "observation": "The request traces: since the deploy, each checkout writes an audit record synchronously to a "
        "remote disk, and that write takes 12 to 15 ms.",
        "focus": "You look at the request path and I/O.",
        "keywords": ["audit"],
    },
]
NOTE_RULES = (
    "Write a note of at most 60 words for the lead engineer: what you found and what it means. Your note is all the "
    "lead will see of your work."
)
SUMMARY = (
    "You are the lead engineer. Two teammates wrote notes above. Using everything in their notes, list the causes of "
    "the regression and one fix for each, in at most 80 words."
)


def member_messages(member: dict) -> list[dict]:
    return [user(f"{PROBLEM}\n\n{member['focus']} Your observation: {member['observation']}\n\n{NOTE_RULES}")]


def hits(answer: str) -> dict:
    lowered = answer.lower()
    return {m["name"]: any(word in lowered for word in m["keywords"]) for m in MEMBERS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default="inkling2-mini,inkling2-mini-b", help="one model for each member")
    parser.add_argument("--summarizer", default="inkling2-mini")
    parser.add_argument("--max-tokens", type=int, default=900)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default="demo-out")
    args = parser.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    models = args.models.split(",")
    c = Client()

    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(len(MEMBERS)) as pool:
        futures = [
            pool.submit(member_note, Client(), models[i % len(models)], member_messages(member), args.max_tokens,
                        args.temperature, args.seed + i)
            for i, member in enumerate(MEMBERS)
        ]
        members = [future.result() for future in futures]
    swarm_s = time.monotonic() - started
    print(f"## members ({swarm_s:.1f} s, at once)")
    for member, (note, exported, seconds) in zip(MEMBERS, members):
        print(f"- {member['name']} ({exported['tokens']} positions, {exported['bytes'] / 2**20:.1f} MiB): {note}")
        print(f"  {seconds}")

    def summarize(parts: list[dict]) -> tuple[dict, dict, float]:
        ctx = context([user(parts)])
        t0 = time.monotonic()
        built = c.build(args.summarizer, ctx)
        build_s = time.monotonic() - t0
        reply = c.generate(args.summarizer, ctx, args.max_tokens)
        return built, reply, build_s

    head = [text(f"{PROBLEM}\n\n")]
    merged_parts = list(head)
    text_parts = list(head)
    for member, (note, exported, _) in zip(MEMBERS, members):
        merged_parts += [text(f"Note of teammate {member['name']}:\n"), cartridge(exported), text("\n\n")]
        text_parts += [text(f"Note of teammate {member['name']}:\n{note}\n\n")]
    merged_parts.append(text(SUMMARY))
    text_parts.append(text(SUMMARY))

    results = {}
    for label, parts in [("merged", merged_parts), ("text", text_parts), ("no notes", head + [text(SUMMARY)])]:
        built, reply, build_s = summarize(parts)
        answer = reply["content"].strip()
        results[label] = {
            "answer": answer,
            "uses": hits(answer),
            "build_s": round(build_s, 2),
            "prompt_positions": built["usage"]["prompt"],
            "fed": built["usage"]["fed"],
            "cartridge": built.get("cartridge"),
        }
        print(f"\n## summarizer, {label}")
        print(f"- build {build_s:.2f} s, {built['usage']['prompt']} positions, fed {built['usage']['fed']}, "
              f"mounted {built.get('cartridge')}")
        print(f"- uses the observation of A: {results[label]['uses']['A']}, of B: {results[label]['uses']['B']}")
        print(f"- {answer}")

    report = {
        "problem": PROBLEM,
        "members": [
            {"name": m["name"], "model": models[i % len(models)], "note": note, "export": exported, "seconds": seconds}
            for i, (m, (note, exported, seconds)) in enumerate(zip(MEMBERS, members))
        ],
        "swarm_s": round(swarm_s, 2),
        "summaries": results,
    }
    (out / "demo_swarm.json").write_text(json.dumps(report, indent=1))
    print(f"\nwrote {out / 'demo_swarm.json'}")


if __name__ == "__main__":
    main()
