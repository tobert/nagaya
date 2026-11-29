#!/usr/bin/env python3
"""Run a story scene turn by turn on a nagaya that serves Inkling 2 (milestone 29 steps 5 and 6).

1. The cast: one chain from a role-play preamble. The setting's sheet, then for each character its sheet and its own
   introduction in first person; the introduction alone is exported as the character's cartridge. Measured
   2026-11-29: introductions compiled as siblings of one preamble blended two characters into one, as a chain each
   read as itself (tools/story/README.md).
2. The scene: one closed message of the preamble, the cartridges, the direction and the line format.
3. Each turn continues an open assistant message that holds the script so far. A continuation of Inkling 2 writes no
   reasoning, so a line takes seconds, and the held scene prefix is kept; only the script is fed.
4. The choices continue the script after `CHOICE|`; a branch closes the script, adds the reader's choice, and
   continues a new script from the held scene.

The record has the shape of run_story.py's, so render.py draws it, plus the timing and usage of every turn.

    python3 tools/story/run_turns.py --scenes tools/story/scenes.json --out story-out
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
sys.path.insert(0, str(HERE))

from nagaya_client import Client, Refused, assistant, cartridge, context, text, user  # noqa: E402
from run_story import MOODS, ScriptError, facts  # noqa: E402

PREAMBLE = (
    "We are role-playing a visual novel set in the Meridian, a river delta of rail lines, canals, salt flats and fog, "
    "around 1900. You will step into characters one at a time and speak as them, in their own voice."
)
INTRO = (
    "Step into this character now. In first person and in their own voice, introduce yourself in about 120 words: your "
    "name, your age, what you do, and what you want tonight. Do not reveal your secret."
)
FORMAT = (
    "We write this scene of the visual novel one line at a time. Each line has the form SPEAKER|mood|text. SPEAKER is "
    "one of {speakers}, or NARRATOR for what the reader sees and hears. mood is one of: {moods}. text is one or two "
    "sentences with no line break. Keep each character in the voice of their introduction above; a character may hint "
    "at a secret but never states it. When the scene reaches a turning point, the reader chooses what happens next."
)


CHOICES = (
    "The scene has reached a turning point. Offer the reader three different things that could happen next, one per "
    "line, each a short action in the present tense by someone in the scene, in the form CHOICE|<who> <does what>."
)


def parse_line(raw: str, speakers: list[str]) -> dict:
    """One script line. An unknown speaker is refused; a mood outside the list is kept as written and drawn as the
    nearest listed mood (a word of the list inside it), else neutral."""
    parts = [p.strip() for p in raw.strip().split("|")]
    if len(parts) < 3 or not parts[2]:
        raise ScriptError(f"not SPEAKER|mood|text: {raw!r}")
    allowed = {s.upper(): s for s in speakers} | {"NARRATOR": "NARRATOR"}
    speaker = allowed.get(parts[0].upper())
    if speaker is None:
        raise ScriptError(f"unknown speaker {parts[0]!r} in {raw!r}")
    written = parts[1].lower()
    mood = written if written in MOODS else next((m for m in MOODS if m in written), "neutral")
    return {"speaker": speaker, "mood": mood, "mood_written": parts[1], "text": "|".join(parts[2:]).strip()}


class Cast:
    def __init__(self, client: Client, model: str, cache: pathlib.Path, cast: dict):
        self.c, self.model, self.cache_path = client, model, cache
        self.cache = json.loads(cache.read_text()) if cache.exists() else {}
        self.items = {x["id"]: x for x in cast["characters"] + cast["settings"]}

    def _continue(self, messages: list[dict], prefix: str, max_tokens: int, seed: int) -> tuple[str, dict, float]:
        t0 = time.monotonic()
        g = self.c.generate(self.model, {"thinking": False, "messages": messages + [
            {"role": "assistant", "content": prefix, "continue": True}]}, max_tokens, temperature=0.8, seed=seed)
        # The reply of a continuation holds the prefilled words, then the continued ones.
        return g.get("content", ""), g, time.monotonic() - t0

    def _export(self, parent: list[dict], child: list[dict]) -> dict:
        p = self.c.build(self.model, context(parent))
        ch = self.c.build(self.model, context(child))
        return self.c.post("/nagaya/v1/lab/cartridges", {"model": self.model, "snapshot": ch["head"],
                                                          "after": p["head"], "drop_start": 2, "drop_end": 1})

    def chain(self, setting: str, characters: list[str]) -> list[dict]:
        """The cartridges of a scene's setting and characters, in order, compiled as one chain."""
        ids = [setting, *characters]
        bodies = [(HERE / "sheets" / f"{i}.md").read_text() for i in ids]
        key = f"{self.model}:intro-chain:" + ":".join(
            f"{i}={hashlib.sha256(b.encode()).hexdigest()[:16]}" for i, b in zip(ids, bodies))
        cached = self.cache.get(key)
        if cached:
            try:
                parts = [p for r in cached for p in (text("x"), cartridge(r["export"]))]
                self.c.build(self.model, context([user(parts)]), dry_run=True)
                return [dict(r, reused=True) for r in cached]
            except Refused:
                pass
        messages = [user(PREAMBLE, snap=True)]
        records = []
        for item_id, body in zip(ids, bodies):
            item = self.items[item_id]
            t0 = time.monotonic()
            if item_id == setting:
                head = messages + [user(f"The setting sheet of {item['name']} follows.", snap=True)]
                done = head + [user(body, snap=True)]
                exported = self._export(head, done)
                record = {"id": item_id, "name": item["name"], "kind": "setting", "export": exported}
            else:
                head = messages + [user(f"The character sheet of {item['name']}:\n\n{body}\n\n{INTRO}", snap=True)]
                words, g, seconds = self._continue(head, f"I am {item['name']}.", 320, seed=5)
                words = words.strip()
                done = head + [assistant(words, snap=True)]
                exported = self._export(head, done)
                record = {"id": item_id, "name": item["name"], "kind": "character", "export": exported,
                          "introduction": words, "introduction_s": round(seconds, 2),
                          "introduction_reasoning": g["usage"].get("reasoning", 0)}
            record["compile_s"] = round(time.monotonic() - t0, 2)
            records.append(record)
            messages = done
            print(f"  cartridge {item_id}: {exported['tokens']} positions, {record['compile_s']} s", flush=True)
        self.cache[key] = records
        self.cache_path.write_text(json.dumps(self.cache, indent=1, ensure_ascii=False))
        return [dict(r, reused=False) for r in records]


def run_script(cast: Cast, messages: list[dict], speakers: list[str], lines: int, seed: int, first: str) -> dict:
    """Continue a script line by line after `messages`, then its three choices."""
    script, turns, parsed = "", [], []
    for i in range(lines):
        prefix = script + (first if i == 0 else "")
        for attempt in range(3):
            words, g, seconds = cast._continue(messages, prefix, 90, seed + 7 * i + attempt)
            new = words[len(script):] if words.startswith(script) else words
            line = new.strip().splitlines()[0] if new.strip() else ""
            try:
                row = parse_line(line, speakers)
                break
            except ScriptError as error:
                print(f"    turn {i + 1} try {attempt + 1}: {error}", file=sys.stderr)
        else:
            raise ScriptError(f"turn {i + 1}: no line in the form after 3 tries")
        parsed.append(row)
        script += f"{row['speaker']}|{row['mood_written']}|{row['text']}\n"
        turns.append({"seconds": round(seconds, 2), "usage": g["usage"], "seed": seed + 7 * i + attempt})
        print(f"    {row['speaker']} ({row['mood']}): {row['text']}", flush=True)
    # The choices are their own request after the closed script: one line each, continued after `CHOICE|` and cut at
    # its end. A choice is an action, not a question; a list marker such as "a)" is dropped.
    ask = messages + [assistant(script.strip()), user(CHOICES)]
    choices: list[str] = []
    for k in range(3):
        prefix = "".join(f"CHOICE|{c}\n" for c in choices) + "CHOICE|"
        for attempt in range(3):
            words, g, seconds = cast._continue(ask, prefix, 50, seed + 999 + 7 * k + attempt)
            new = words[len(prefix):] if words.startswith(prefix) else words
            choice = new.strip().splitlines()[0].strip(" |") if new.strip() else ""
            choice = re.sub(r"^[a-cA-C1-3][).:]\s*", "", choice).strip()
            if (choice and choice not in choices and not choice.endswith("?") and "|" not in choice
                    and not choice.upper().startswith(("CHOICE", "NARRATOR"))):
                break
        else:
            raise ScriptError(f"choice {k + 1}: no new choice after 3 tries: {new!r}")
        choices.append(choice)
        turns.append({"seconds": round(seconds, 2), "usage": g["usage"], "choice": k + 1})
    return {"lines": parsed, "choices": choices, "content": script, "turns": turns, "seed": seed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenes", default=str(HERE / "scenes.json"))
    parser.add_argument("--model", default="inkling2-mini")
    parser.add_argument("--out", default="story-out")
    parser.add_argument("--only")
    args = parser.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads((HERE / "cast.json").read_text())
    cast = Cast(Client(), args.model, out / "cartridges-intro.json", data)
    checks = {x["id"]: x["check"] for x in data["characters"] + data["settings"]}
    for scene in json.loads(pathlib.Path(args.scenes).read_text())["scenes"]:
        if args.only and scene["id"] != args.only:
            continue
        print(f"## {scene['id']}: {scene['direction']}", flush=True)
        speakers = [scene["speakers"][c] for c in scene["cast"]]
        carts = cast.chain(scene["setting"], scene["cast"])
        parts = [text(PREAMBLE + "\n\nThe setting:\n"), cartridge(carts[0]["export"]), text("\n\nThe characters:\n")]
        for r in carts[1:]:
            parts += [text(f"\n{r['name']}:\n"), cartridge(r["export"])]
        rules = FORMAT.format(speakers=", ".join(speakers), moods=", ".join(MOODS))
        parts += [text(f"\n\n{rules}\n\nThe scene: {scene['direction']}")]
        messages = [user(parts)]
        t0 = time.monotonic()
        built = cast.c.build(args.model, context(messages))
        build_s = time.monotonic() - t0
        print(f"  build {build_s:.2f} s, {built['usage']['prompt']} positions, mounted {built.get('cartridge')}")
        n = scene.get("lines", 10)
        main_script = run_script(cast, messages, speakers, n, scene.get("seed", 1), "NARRATOR|")
        for_facts = {k: checks[k] for k in [scene["setting"], *scene["cast"]]}
        record = {
            "id": scene["id"], "setting": scene["setting"], "background": scene.get("background", scene["setting"]),
            "cast": scene["cast"], "speakers": dict(zip(scene["cast"], speakers)), "direction": scene["direction"],
            "method": "turns", "preamble": PREAMBLE,
            "prompt_parts": [p if p["type"] == "text" else {"type": "cartridge", "id": p["id"]} for p in parts],
            "cartridges": carts,
            "build": {"seconds": round(build_s, 2), "usage": built["usage"], "cartridge": built.get("cartridge")},
            "script": main_script, "facts": facts(main_script["lines"], for_facts), "branches": [],
        }
        print(f"  choices: {main_script['choices']}")
        held = messages + [assistant(main_script["content"].strip())]
        for k, choice in enumerate(main_script["choices"][: scene.get("branches", 2)]):
            follow = held + [user(f"The reader chooses: {choice}\nContinue the scene from there.")]
            t0 = time.monotonic()
            built = cast.c.build(args.model, context(follow))
            build_s = time.monotonic() - t0
            print(f"  branch {k + 1}: {choice} (kept {built['usage']['kept']}, fed {built['usage']['fed']})")
            branch = run_script(cast, follow, speakers, scene.get("branch_lines", 6),
                                scene.get("seed", 1) + 100 * (k + 1), "")
            record["branches"].append({"choice": choice, "build": {"seconds": round(build_s, 2), "usage": built["usage"]},
                                       "script": branch, "facts": facts(branch["lines"], for_facts)})
        path = out / f"turns-{scene['id']}.json"
        path.write_text(json.dumps(record, indent=1, ensure_ascii=False))
        print(f"  wrote {path}")


if __name__ == "__main__":
    main()
