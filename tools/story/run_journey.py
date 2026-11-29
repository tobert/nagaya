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
from run_story import MOODS, facts  # noqa: E402
from run_turns import FORMAT, INTRO, PREAMBLE, Cast, run_script  # noqa: E402

SPEAKER = {"odile": "ODILE", "bix": "BIX", "mireille": "MIREILLE", "tobiah": "TOBIAH", "quill": "QUILL",
           "haruto": "HARUTO", "gritt": "GRITT", "absalom": "ABSALOM"}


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
        rules = FORMAT.format(speakers=", ".join(speakers), moods=", ".join(MOODS))
        parts += [text(f"\n\n{rules}\n\nThe scene: {scene['direction']}")]
        messages = [user(parts)]
        t0 = time.monotonic()
        built = j.c.build(args.model, context(messages))
        build_s = time.monotonic() - t0
        print(f"  chain {chain_s:.1f} s; build {build_s:.2f} s, {built['usage']['prompt']} positions, "
              f"mounted {built.get('cartridge')}; {hero} cartridge {by_id[hero]['export']['id'][:19]}", flush=True)
        script = run_script(j, messages, speakers, plan.get("lines", 6), scene.get("seed", 1), "NARRATOR|")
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
        memory_export = j.c.post("/nagaya/v1/lab/cartridges", {"model": args.model, "snapshot": ch["head"],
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
    rules = FORMAT.format(speakers=", ".join(speakers), moods=", ".join(MOODS))
    bare = [user(f"{PREAMBLE}\n\nThe characters: {names}. The setting: {j.items[first['setting']]['name']}.\n\n{rules}"
                 f"\n\nThe scene: {first['direction']}")]
    control = run_script(j, bare, speakers, 4, first.get("seed", 1), "NARRATOR|")
    record["control"] = {"scene": first["id"], "prompt": bare[0]["content"], "script": control}
    path = out / "journey.json"
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
