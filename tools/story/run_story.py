#!/usr/bin/env python3
"""Run the scenes of the cartridge story demo on a nagaya that serves Inkling 2 (milestone 29 steps 5 and 6).

Each sheet of `sheets/` becomes a cartridge once (cached by the hash of the sheet). A scene is a context of a setting
cartridge and character cartridges, then a direction; Inkling 2 writes the scene as a visual-novel script. The scene is
held, and each choice of its end continues from it as a branch. Everything the renderer needs is written to one JSON
record: the parts of each prompt, the raw replies, the parsed lines, the timings, the usage, and which line used a fact
that only one cartridge holds.

    python3 tools/story/run_story.py --scenes tools/story/scenes.json --out story-out
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "demos"))

from nagaya_client import Client, Refused, assistant, cartridge, compile_text, context, text, user  # noqa: E402

MOODS = ["neutral", "happy", "amused", "sad", "angry", "surprised", "worried", "thoughtful", "smug", "embarrassed"]
SCRIPT_RULES = (
    "Write the scene as a visual novel script. Output ONLY script lines, one per line, in exactly this form:\n"
    "SPEAKER|mood|text\n"
    "SPEAKER is one of: {speakers}, or NARRATOR for description. mood is one of: {moods}. text is one line of dialogue "
    "or narration with no line breaks and no '|' character. Write {lines} lines. Use what the setting and the character "
    "sheets above say: each character's voice, history and habits. A character may hint at a secret but never states "
    "it outright. After the last line, write exactly three choices for the reader, each as:\n"
    "CHOICE|a short action the reader's companion could take next\n"
    "No other text before or after the script."
)


class ScriptError(ValueError):
    """A reply that is not a script in the required form."""


def parse_script(reply: str, speakers: list[str]) -> tuple[list[dict], list[str]]:
    """The lines and the choices of a script reply. A line in another form, an unknown speaker or mood, or a count of
    choices other than three is refused: the renderer shows only what the model wrote, in a form it can show."""
    allowed = {s.upper(): s for s in speakers} | {"NARRATOR": "NARRATOR"}
    lines, choices = [], []
    for raw in reply.strip().splitlines():
        row = raw.strip()
        if not row:
            continue
        parts = [p.strip() for p in row.split("|")]
        if parts[0].upper() == "CHOICE" and len(parts) == 2 and parts[1]:
            choices.append(parts[1])
            continue
        if choices:
            raise ScriptError(f"a line after the choices: {row!r}")
        if len(parts) != 3 or not parts[2]:
            raise ScriptError(f"not SPEAKER|mood|text: {row!r}")
        speaker = allowed.get(parts[0].upper())
        if speaker is None:
            raise ScriptError(f"unknown speaker {parts[0]!r} in {row!r}")
        mood = parts[1].lower()
        if mood not in MOODS:
            raise ScriptError(f"unknown mood {parts[1]!r} in {row!r}")
        lines.append({"speaker": speaker, "mood": mood, "text": parts[2]})
    if not lines:
        raise ScriptError("no script lines")
    if len(choices) != 3:
        raise ScriptError(f"{len(choices)} choices, not 3")
    return lines, choices


def facts(lines: list[dict], checks: dict[str, list[str]]) -> list[dict]:
    """Each use of a fact that only one cartridge holds: the line, the cartridge and the matched words."""
    found = []
    for i, line in enumerate(lines):
        lowered = line["text"].lower()
        for cart, words in checks.items():
            for word in words:
                if re.search(r"(?<![\w])" + re.escape(word.lower()) + r"(?![\w])", lowered):
                    found.append({"line": i, "cartridge": cart, "words": word})
                    break
    return found


class Story:
    def __init__(self, client: Client, model: str, cache_path: pathlib.Path, cast: dict):
        self.c, self.model, self.cache_path = client, model, cache_path
        self.cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
        self.items = {x["id"]: x for x in cast["characters"] + cast["settings"]}
        self.compiled: dict[str, dict] = {}

    def cartridge(self, item_id: str) -> dict:
        """The export of the sheet of `item_id`, compiled now or taken from the cache."""
        if item_id in self.compiled:
            return self.compiled[item_id]
        body = (HERE / "sheets" / f"{item_id}.md").read_text()
        key = f"{self.model}:{hashlib.sha256(body.encode()).hexdigest()}"
        item = self.items[item_id]
        kind = "character sheet" if "age" in item else "setting sheet"
        header = f"The {kind} of {item['name']} follows."
        cached = self.cache.get(key)
        record = None
        if cached:
            # A held object of the served identity passes a dry run; anything else is compiled again.
            try:
                self.c.build(self.model, context([user([text("x"), cartridge(cached["export"])])]), dry_run=True)
                record = dict(cached, reused=True)
            except Refused:
                record = None
        if record is None:
            exported, seconds = compile_text(self.c, self.model, header, body)
            record = {"id": item_id, "name": item["name"], "header": header, "export": exported, "compile": seconds,
                      "reused": False}
            self.cache[key] = record
            self.cache_path.write_text(json.dumps(self.cache, indent=1))
        self.compiled[item_id] = record
        return record

    def chain(self, ids: list[str]) -> list[dict]:
        """The cartridges of `ids` compiled as one chain: each sheet is read after every sheet before it, in one context,
        and exported as its own span. Measured 2026-11-29: two character sheets compiled alone read as one blended
        sheet when mounted together ("Odile Varga - 46" for both); compiled as a chain, each read as itself. A chain
        mounted in its own order is the bits of the chain's context, up to the labels between the spans."""
        sheets = [(HERE / "sheets" / f"{i}.md").read_text() for i in ids]
        key = f"{self.model}:chain:" + ":".join(f"{i}={hashlib.sha256(b.encode()).hexdigest()[:16]}" for i, b in zip(ids, sheets))
        cached = self.cache.get(key)
        if cached:
            try:
                parts = [p for r in cached["records"] for p in (text("x"), cartridge(r["export"]))]
                self.c.build(self.model, context([user(parts)]), dry_run=True)
                for r in cached["records"]:
                    self.compiled[r["id"]] = dict(r, reused=True)
                return cached["records"]
            except Refused:
                pass
        messages: list[dict] = []
        records = []
        started = time.monotonic()
        for item_id, body in zip(ids, sheets):
            item = self.items[item_id]
            kind = "character sheet" if "age" in item else "setting sheet"
            header = f"The {kind} of {item['name']} follows."
            messages = messages + [user(header, snap=True)]
            parent = self.c.build(self.model, context(messages))
            messages = messages + [user(body, snap=True)]
            t0 = time.monotonic()
            child = self.c.build(self.model, context(messages))
            prefill = time.monotonic() - t0
            t0 = time.monotonic()
            exported = self.c.post("/nagaya/v1/lab/cartridges", {"model": self.model, "snapshot": child["head"],
                                                                  "after": parent["head"], "drop_start": 2, "drop_end": 1})
            records.append({"id": item_id, "name": item["name"], "header": header, "export": exported,
                            "compile": {"prefill_s": round(prefill, 2), "export_s": round(time.monotonic() - t0, 2),
                                        "positions": child["usage"]["prompt"]},
                            "chain": ids, "reused": False})
        for r in records:
            self.compiled[r["id"]] = r
        self.cache[key] = {"records": records, "seconds": round(time.monotonic() - started, 2)}
        self.cache_path.write_text(json.dumps(self.cache, indent=1))
        return records

    def scene_parts(self, scene: dict) -> list[dict]:
        records = {r["id"]: r for r in self.chain([scene["setting"], *scene["cast"]])}
        parts = [text("The setting:\n"), cartridge(records[scene["setting"]]["export"]), text("\n\n")]
        for cid in scene["cast"]:
            name = self.items[cid]["name"]
            parts += [text(f"The character {name}:\n"), cartridge(records[cid]["export"]), text("\n\n")]
        return parts

    def write(self, ctx_messages: list[dict], speakers: list[str], lines: int, max_tokens: int, seed: int,
              tries: int = 2) -> dict:
        """Generate a script after `ctx_messages`; a malformed reply is retried with the next seed, each try logged."""
        attempts = []
        for attempt in range(tries):
            started = time.monotonic()
            reply = self.c.generate(self.model, context(ctx_messages), max_tokens, temperature=0.8, seed=seed + attempt)
            seconds = time.monotonic() - started
            entry = {"seed": seed + attempt, "seconds": round(seconds, 2), "finish": reply.get("finish"),
                     "usage": reply.get("usage"), "content": reply.get("content", ""),
                     "reasoning_tokens": reply.get("usage", {}).get("reasoning", 0)}
            try:
                parsed, choices = parse_script(entry["content"], speakers)
                entry.update(lines=parsed, choices=choices, ok=True)
                attempts.append(entry)
                return {"attempts": attempts, **entry}
            except ScriptError as error:
                entry.update(ok=False, error=str(error))
                attempts.append(entry)
                print(f"  try {attempt + 1}: {error}", file=sys.stderr)
        raise ScriptError(f"no script in the required form after {tries} tries: {attempts[-1]['error']} "
                          f"(finish {attempts[-1]['finish']}, reasoning {attempts[-1]['reasoning_tokens']} tokens)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenes", default=str(HERE / "scenes.json"))
    parser.add_argument("--model", default="inkling2-mini")
    parser.add_argument("--out", default="story-out")
    parser.add_argument("--max-tokens", type=int, default=4000)
    parser.add_argument("--only", help="run one scene id")
    args = parser.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cast = json.loads((HERE / "cast.json").read_text())
    scenes = json.loads(pathlib.Path(args.scenes).read_text())
    story = Story(Client(), args.model, out / "cartridges.json", cast)
    checks = {x["id"]: x["check"] for x in cast["characters"] + cast["settings"]}

    for scene in scenes["scenes"]:
        if args.only and scene["id"] != args.only:
            continue
        print(f"## {scene['id']}: {scene['direction']}")
        # The name each character speaks under in the script, as the scene names it (e.g. ODILE).
        speakers = [scene["speakers"][c] for c in scene["cast"]]
        rules = SCRIPT_RULES.format(speakers=", ".join(speakers), moods=", ".join(MOODS), lines=scene.get("lines", 10))
        parts = story.scene_parts(scene) + [text(f"The scene: {scene['direction']}\n\n{rules}")]
        first = [user(parts)]
        t0 = time.monotonic()
        built = story.c.build(args.model, context(first))
        build_s = time.monotonic() - t0
        main_script = story.write(first, speakers, scene.get("lines", 10), args.max_tokens, scene.get("seed", 1))
        record = {
            "id": scene["id"], "setting": scene["setting"], "background": scene.get("background", scene["setting"]),
            "cast": scene["cast"], "speakers": dict(zip(scene["cast"], speakers)), "direction": scene["direction"],
            "prompt_parts": [p if p["type"] == "text" else {"type": "cartridge", "id": p["id"]} for p in parts],
            "cartridges": [story.compiled[i] for i in [scene["setting"], *scene["cast"]]],
            "build": {"seconds": round(build_s, 2), "usage": built["usage"], "cartridge": built.get("cartridge")},
            "script": main_script, "facts": facts(main_script["lines"], {k: checks[k] for k in [scene["setting"], *scene["cast"]]}),
            "branches": [],
        }
        print(f"  build {build_s:.2f} s, {built['usage']['prompt']} positions, mounted {built.get('cartridge')}")
        for line in main_script["lines"]:
            print(f"  {line['speaker']} ({line['mood']}): {line['text']}")
        print(f"  choices: {main_script['choices']}  facts: {record['facts']}")
        # Each choice continues from the held scene: the scene and its script are a held prefix of every branch.
        held = first + [assistant(main_script["content"].strip())]
        for k, choice in enumerate(main_script["choices"][: scene.get("branches", 2)]):
            follow = held + [user(f"The reader chooses: {choice}\n\nContinue the story with the next scene. {rules}")]
            t0 = time.monotonic()
            built = story.c.build(args.model, context(follow))
            build_s = time.monotonic() - t0
            branch = story.write(follow, speakers, scene.get("lines", 10), args.max_tokens, scene.get("seed", 1) + 100 * (k + 1))
            record["branches"].append({
                "choice": choice, "build": {"seconds": round(build_s, 2), "usage": built["usage"]},
                "script": branch, "facts": facts(branch["lines"], {k2: checks[k2] for k2 in [scene["setting"], *scene["cast"]]}),
            })
            print(f"  branch {k + 1} ({choice}): kept {built['usage']['kept']}, fed {built['usage']['fed']}, "
                  f"{len(branch['lines'])} lines, facts {record['branches'][-1]['facts']}")
        (out / f"scene-{scene['id']}.json").write_text(json.dumps(record, indent=1, ensure_ascii=False))
        print(f"  wrote {out / ('scene-' + scene['id'] + '.json')}")


if __name__ == "__main__":
    main()
