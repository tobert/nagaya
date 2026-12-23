#!/usr/bin/env python3
"""One character through several short scenes (milestone 29 steps 5 and 6): the cartridge that stays, the cartridges that
change, and a memory that travels as a cartridge.

- Every scene's cast is one chain that starts with the protagonist: the preamble, the protagonist's sheet and
  introduction, then the scene's setting and other characters. The protagonist's cartridge is the same object in each
  scene, because its chain prefix is the same.
- After a scene, the protagonist recalls it in first person, and that recollection is exported as a cartridge ("what
  the protagonist remembers") and mounted into the next.
- A control writes the first lines of the first scene with names only, no cartridges.

    python3 tools/story/run_journey.py --out story-out
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "demos"))
sys.path.insert(0, str(HERE))

from nagaya_client import Client, Refused, assistant, cartridge, context, text, user  # noqa: E402
from run_story import MOODS, ScriptError, facts  # noqa: E402
from run_turns import INTRO, PREAMBLE, Cast  # noqa: E402

STYLE = (
    "Write like a good visual novel: natural speech, each line answering or pushing against the one before, concrete "
    "details from the sheets above, subtext instead of announcements, varied sentence lengths. Narration only for an "
    "action or a sight that matters, at most every third line. No line repeats the shape of the one before. A character "
    "hints at a secret but never states it."
)
SCRIPT = (
    "Write the whole scene, about {lines} lines, as a script: '{names}: ...' for a line of dialogue, optionally with a "
    "one-word mood in parentheses after the name ('Quill (dry): ...'), or '(...)' for a short action or sight. End on a "
    "beat that leaves the reader wanting the next scene."
)
SPEAKER = {"odile": "ODILE", "bix": "BIX", "mireille": "MIREILLE", "tobiah": "TOBIAH", "quill": "QUILL",
           "haruto": "HARUTO", "gritt": "GRITT", "absalom": "ABSALOM"}


def parse_script_text(reply: str, cast_ids: list[str], names: dict[str, str]) -> list[dict]:
    """The lines of a scene written as a script: 'Name: text', 'Name (mood): text', or '(text)' for narration. A line
    names a speaker by the first word of the character's name. A line in another form, or a speaker not in the scene,
    is refused: the renderer shows only what the model wrote."""
    titles = {"lord", "dr.", "sister", "of", "the"}
    first = {w: c for c in cast_ids for w in names[c].replace('"', "").lower().split() if w not in titles}
    lines = []
    for raw in reply.strip().splitlines():
        row = raw.strip().strip("*").strip()
        if not row or row.startswith("#"):
            continue
        if row.startswith("("):
            body = row[1:].lstrip("…. ")
            body = body[:-1] if body.endswith(")") else body.replace(")", "", 1)
            body = body.strip().lstrip("…").strip()
            if body:
                lines.append({"speaker": "NARRATOR", "mood": "neutral", "mood_written": "", "text": body})
            continue
        head, sep, body = row.partition(":")
        if not sep or not body.strip():
            raise ScriptError(f"not a script line: {raw!r}")
        mood = ""
        if "(" in head:
            head, _, mood = head.partition("(")
            mood = mood.rstrip(") ").lower()
        who = [w for w in head.replace('"', "").lower().split() if w not in ("lord", "dr.", "sister")]
        cid = next((first[w] for w in who if w in first), None)
        if cid is None:
            raise ScriptError(f"unknown speaker {head.strip()!r} in {raw!r}")
        text_ = body.strip().lstrip("*").strip().strip('"').strip("“”").strip()
        # A mood written inside the line ("Gritt: (dry) Everybody's ...") moves to the mood.
        if text_.startswith("(") and ")" in text_[:24] and not mood:
            mood, _, text_ = text_[1:].partition(")")
            mood, text_ = mood.strip().lower(), text_.strip().strip('"').strip("“”").strip()
        shown = mood if mood in MOODS else next((m for m in MOODS if m in mood), "neutral")
        lines.append({"speaker": SPEAKER[cid], "mood": shown, "mood_written": mood, "text": text_})
    if not lines:
        raise ScriptError("no script lines")
    return lines


def write_scene(j: Cast, messages: list[dict], cast_ids: list[str], seed: int, tries: int = 2) -> dict:
    """One call writes the whole scene, with the model's reasoning. A reply that is not a script is retried once."""
    names = {c: j.items[c]["name"] for c in cast_ids}
    for attempt in range(tries):
        t0 = time.monotonic()
        g = j.c.generate(j.model, {"thinking": False, "messages": messages}, 6000, temperature=0.7, seed=seed + attempt)
        seconds = time.monotonic() - t0
        try:
            lines = parse_script_text(g.get("content", ""), cast_ids, names)
            return {"mode": "whole", "lines": lines, "choices": [], "content": g["content"].strip(),
                    "seconds": round(seconds, 2), "usage": g["usage"], "seed": seed + attempt, "turns": []}
        except ScriptError as error:
            print(f"  try {attempt + 1}: {error} (finish {g.get('finish')})", file=sys.stderr)
    raise ScriptError("no scene in script form")


class Journey(Cast):
    def chain_from(self, protagonist: str, setting: str, others: list[str]) -> list[dict]:
        """The chain of a scene: the protagonist first, then the setting and the other characters. Each step reuses the
        held prefix of the steps before it, and an introduction is generated with a fixed seed, so the protagonist's
        introduction and cartridge are the same in every scene."""
        order = [protagonist, setting, *others]
        messages = [user(PREAMBLE, snap=True)]
        records = []
        for item_id in order:
            item = self.items[item_id]
            body = (HERE / "sheets" / f"{item_id}.md").read_text()
            t0 = time.monotonic()
            if item_id == setting:
                head = messages + [user(f"The setting sheet of {item['name']} follows.", snap=True)]
                done = head + [user(body, snap=True)]
                record = {"id": item_id, "name": item["name"], "kind": "setting", "export": self._export(head, done)}
            else:
                head = messages + [user(f"The character sheet of {item['name']}:\n\n{body}\n\n{INTRO}", snap=True)]
                words, g, seconds = self._continue(head, f"I am {item['name']}.", 320, seed=5)
                done = head + [assistant(words.strip(), snap=True)]
                record = {"id": item_id, "name": item["name"], "kind": "character", "export": self._export(head, done),
                          "introduction": words.strip(), "introduction_reasoning": g["usage"].get("reasoning", 0)}
            record["compile_s"] = round(time.monotonic() - t0, 2)
            records.append(record)
            messages = done
        return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenes", default=str(HERE / "scenes-journey.json"))
    parser.add_argument("--model", default="inkling2-mini")
    parser.add_argument("--out", default="story-out")
    args = parser.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = json.loads((HERE / "cast.json").read_text())
    plan = json.loads(pathlib.Path(args.scenes).read_text())
    hero = plan["protagonist"]
    j = Journey(Client(), args.model, out / "cartridges-journey.json", data)
    checks = {x["id"]: x["check"] for x in data["characters"] + data["settings"]}
    record = {"protagonist": hero, "method": "journey", "preamble": PREAMBLE, "scenes": [], "control": None}
    memory = None
    for n, scene in enumerate(plan["scenes"]):
        print(f"## {scene['id']}: {scene['direction']}", flush=True)
        t0 = time.monotonic()
        carts = j.chain_from(hero, scene["setting"], scene["cast"])
        chain_s = time.monotonic() - t0
        cast_ids = [hero, *scene["cast"]]
        speakers = [SPEAKER[c] for c in cast_ids]
        by_id = {r["id"]: r for r in carts}
        parts = [text(PREAMBLE + "\n")]
        if memory:
            parts += [text(f"\nWhat {by_id[hero]['name']} remembers of the scene before:\n"), cartridge(memory["export"])]
        parts += [text(f"\n\n{by_id[hero]['name']}:\n"), cartridge(by_id[hero]["export"]),
                  text("\n\nThe setting:\n"), cartridge(by_id[scene["setting"]]["export"])]
        for c in scene["cast"]:
            parts += [text(f"\n\n{by_id[c]['name']}:\n"), cartridge(by_id[c]["export"])]
        first_names = ", ".join(j.items[c]["name"].replace('"', "").split()[0] if c != "absalom" else "Absalom"
                                for c in cast_ids)
        rules = STYLE + "\n\n" + SCRIPT.format(lines=plan.get("lines", 8), names=first_names.split(", ")[0])
        parts += [text(f"\n\nThe characters in this scene: {first_names}.\n\nThe scene: {scene['direction']}\n\n{rules}")]
        messages = [user(parts)]
        t0 = time.monotonic()
        built = j.c.build(args.model, context(messages))
        build_s = time.monotonic() - t0
        print(f"  chain {chain_s:.1f} s; build {build_s:.2f} s, {built['usage']['prompt']} positions, "
              f"mounted {built.get('cartridge')}; {hero} cartridge {by_id[hero]['export']['id'][:19]}", flush=True)
        script = write_scene(j, messages, cast_ids, scene.get("seed", 1))
        print(f"  scene: {script['seconds']} s, {script['usage'].get('reasoning', 0)} reasoning tokens", flush=True)
        for line in script["lines"]:
            print(f"    {line['speaker']}: {line['text']}", flush=True)
        # The memory of the next scene: the protagonist recalls this one in first person, and that recollection alone is
        # exported. Measured 2026-11-29: the raw script as memory put one character's line verbatim into another's mouth
        # in the next scene.
        name = by_id[hero]["name"]
        ask = messages + [assistant(script["content"].strip(), snap=True),
                          user(f"In first person, as {name}, in two or three sentences: what do you remember of that "
                               f"scene, and what do you carry away from it?", snap=True)]
        words, g, recall_s = j._continue(ask, "I remember", 120, seed=scene.get("seed", 1) + 500)
        recollection = words.strip()
        p = j.c.build(args.model, context(ask))
        ch = j.c.build(args.model, context(ask + [assistant(recollection, snap=True)]))
        memory_export = j.c.post("/v1/nagaya/lab/cartridges", {"model": args.model, "snapshot": ch["head"],
                                                               "after": p["head"], "drop_start": 2, "drop_end": 1})
        print(f"  memory: {recollection}", flush=True)
        mounted_carts = ([{"id": "memory", "name": f"Memory of scene {n}", "kind": "memory", "export": memory["export"]}]
                         if memory else []) + [by_id[hero], by_id[scene["setting"]], *[by_id[c] for c in scene["cast"]]]
        record["scenes"].append({
            "id": scene["id"], "setting": scene["setting"], "background": scene["background"], "cast": cast_ids,
            "speakers": dict(zip(cast_ids, speakers)), "direction": scene["direction"],
            "cartridges": mounted_carts,
            "build": {"seconds": round(build_s, 2), "usage": built["usage"], "cartridge": built.get("cartridge")},
            "chain_s": round(chain_s, 2), "script": script,
            "facts": facts(script["lines"], {k: checks[k] for k in [scene["setting"], *cast_ids]}),
            "memory_out": memory_export, "recollection": recollection,
            "recollection_reasoning": g["usage"].get("reasoning", 0),
        })
        memory = {"export": memory_export}
        print(f"  choices: {script['choices']}", flush=True)

    # The control: the first scene's first lines with names only, no cartridges.
    first = plan["scenes"][0]
    cast_ids = [hero, *first["cast"]]
    speakers = [SPEAKER[c] for c in cast_ids]
    names = ", ".join(j.items[c]["name"] for c in cast_ids)
    rules = STYLE + "\n\n" + SCRIPT.format(lines=plan.get("lines", 8), names="Quill")
    bare = [user(f"{PREAMBLE}\n\nThe characters: {names}. The setting: {j.items[first['setting']]['name']}.\n\n{rules}"
                 f"\n\nThe scene: {first['direction']}")]
    control = write_scene(j, bare, cast_ids, first.get("seed", 1))
    record["control"] = {"scene": first["id"], "prompt": bare[0]["content"], "script": control}
    path = out / "journey.json"
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
