#!/usr/bin/env python3
"""Demo 3: a swarm of two Inkling 2 members that each read other cartridges, then a merge of their notes.

1. Two source files of this repository are compiled as cartridges, one on each card: the cartridge format of the store,
   and the checks and the mount of the engine.
2. Each member mounts one file, reads the cross-file question, and writes a note on what its file checks. The members
   run at once, one on each card.
3. The notes are exported as cartridges and merged into a summarizer, which answers the question from the two notes.

The controls: the summarizer with the notes as text, and one context that mounts both files and answers alone (no
swarm). The check: how many of the facts of each file reach the answer.

Run against a demo nagaya with two Inkling 2 engines: `python3 tools/demos/demo_swarm_cartridges.py`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import time

from nagaya_client import Client, cartridge, compile_text, context, member_note, text, user

ROOT = pathlib.Path(__file__).resolve().parents[2]
QUESTION = (
    "Before the rows of a cartridge reach a slot of the engine, what does the nagaya check, from the bytes on disk to "
    "the state of the engine? List each check."
)


def excerpt(path: str, start: str, end: str) -> str:
    """The lines of `path` from the first line that starts with `start` to the first later line that starts with
    `end`, excluded."""
    lines = (ROOT / path).read_text().splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith(start))
    last = next(i for i in range(first + 1, len(lines)) if lines[i].startswith(end))
    return "\n".join(lines[first:last]) + "\n"


FILES = [
    {
        "name": "A",
        "path": "crates/nagaya-store/src/cartridge.rs",
        "body": lambda: (ROOT / "crates/nagaya-store/src/cartridge.rs").read_text(),
        # Facts of the store's file: the magic, the hash of the whole file, the manifest bound.
        "facts": {"the magic bytes": ["nagacar1", "magic"], "BLAKE3 content id": ["blake3", "content id", "content-id"],
                  "a digest of the whole file on open": ["digest mismatch", "digest the whole file", "digest file",
                                                         "full-byte digest", "re-hash", "rehash"],
                  "manifest size limit": ["4096", "4 kib", "manifest length", "manifest-length", "manifest size"]},
    },
    {
        "name": "B",
        "path": "crates/nagaya-mk-inkling2-bmg/src/cartridge.rs",
        "body": lambda: excerpt("crates/nagaya-mk-inkling2-bmg/src/cartridge.rs",
                                "/// Validate an artifact", "#[cfg(test)]"),
        # Facts of the engine's checks: the source digest, the producer and policy, the payload length, finite values.
        "facts": {"source digest": ["source digest", "source_digest", "digest matches revision"], "producer identity": ["producer", "identity"],
                  "payload length": ["payload length", "length"], "finite values": ["finite", "nan"],
                  "empty destination slot": ["empty", "destination"]},
    },
]
NOTE_RULES = (
    "Write a note of at most 80 words for a lead who must answer the question: list what this file checks. Your note "
    "is all the lead will see of the file."
)


def score(answer: str, facts: dict) -> dict:
    lowered = answer.lower()
    return {fact: any(word in lowered for word in words) for fact, words in facts.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default="inkling2-mini,inkling2-mini-b")
    parser.add_argument("--summarizer", default="inkling2-mini")
    parser.add_argument("--max-tokens", type=int, default=3000)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--out", default="demo-out")
    args = parser.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    models = args.models.split(",")
    c = Client()

    # 1. Compile each file on its member's card, at once.
    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(len(FILES)) as pool:
        compiled = list(pool.map(
            lambda pair: compile_text(Client(), models[pair[0] % len(models)],
                                      f"The file {pair[1]['path']} of the nagaya repository follows.", pair[1]["body"]()),
            enumerate(FILES)))
    compile_s = time.monotonic() - started
    print(f"## compile ({compile_s:.1f} s, at once)")
    for f, (exported, seconds) in zip(FILES, compiled):
        print(f"- {f['name']} {f['path']}: {exported['tokens']} positions, {exported['bytes'] / 2**20:.0f} MiB, {seconds}")

    # 2. The members, each with its file mounted.
    def member(i: int):
        f, (exported, _) = FILES[i], compiled[i]
        messages = [user([text(f"The file {f['path']}:\n"), cartridge(exported),
                          text(f"\n\nThe question: {QUESTION}\n\n{NOTE_RULES}")])]
        return member_note(Client(), models[i % len(models)], messages, args.max_tokens, args.temperature,
                           args.seed + i)

    started = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(len(FILES)) as pool:
        members = list(pool.map(member, range(len(FILES))))
    swarm_s = time.monotonic() - started
    print(f"\n## members ({swarm_s:.1f} s, at once)")
    for f, (note, exported, seconds) in zip(FILES, members):
        print(f"- {f['name']} ({exported['tokens']} positions): {note}\n  {seconds}")

    # 3. The summarizer, and its controls.
    def answer(parts: list[dict]) -> tuple[dict, dict, float]:
        ctx = context([user(parts)])
        t0 = time.monotonic()
        built = c.build(args.summarizer, ctx)
        build_s = time.monotonic() - t0
        return built, c.generate(args.summarizer, ctx, args.max_tokens), build_s

    ask = text(f"The question: {QUESTION}\nAnswer from the material above, in at most 120 words.")
    merged = [text("Two teammates each read one file and wrote a note.\n\n")]
    as_text = list(merged)
    for f, (note, exported, _) in zip(FILES, members):
        merged += [text(f"Note on {f['path']}:\n"), cartridge(exported), text("\n\n")]
        as_text += [text(f"Note on {f['path']}:\n{note}\n\n")]
    direct = []
    for f, (exported, _) in zip(FILES, compiled):
        direct += [text(f"The file {f['path']}:\n"), cartridge(exported), text("\n\n")]

    results = {}
    for label, parts in [("merged notes", merged + [ask]), ("notes as text", as_text + [ask]),
                         ("both files, no swarm", direct + [ask])]:
        built, reply, build_s = answer(parts)
        reply_text = reply["content"].strip()
        scores = {f["name"]: score(reply_text, f["facts"]) for f in FILES}
        results[label] = {"answer": reply_text, "facts": scores, "build_s": round(build_s, 2),
                          "prompt_positions": built["usage"]["prompt"], "cartridge": built.get("cartridge")}
        counts = ", ".join(f"{name}: {sum(s.values())}/{len(s)}" for name, s in scores.items())
        print(f"\n## summarizer, {label}\n- build {build_s:.2f} s, {built['usage']['prompt']} positions, "
              f"mounted {built.get('cartridge')}\n- facts of each file: {counts}\n- {reply_text}")

    report = {
        "question": QUESTION,
        "compile_s": round(compile_s, 2),
        "files": [{"name": f["name"], "path": f["path"], "export": e, "seconds": s}
                  for f, (e, s) in zip(FILES, compiled)],
        "members": [{"name": f["name"], "note": n, "export": e, "seconds": s}
                    for f, (n, e, s) in zip(FILES, members)],
        "swarm_s": round(swarm_s, 2),
        "summaries": results,
    }
    (out / "demo_swarm_cartridges.json").write_text(json.dumps(report, indent=1))
    print(f"\nwrote {out / 'demo_swarm_cartridges.json'}")


if __name__ == "__main__":
    main()
