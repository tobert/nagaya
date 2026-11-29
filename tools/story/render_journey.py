#!/usr/bin/env python3
"""Render a journey record of run_journey.py: one character through several scenes, with diagrams of the cartridge
runtime between them. Every spoken word is taken from the record; every number in a diagram is a measure of the run.

    ~/.venvs/nagaya-story/bin/python tools/story/render_journey.py --journey story-out/journey.json \
        --art ~/.local/share/nagaya-story/art --out journey.mp4
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess

from PIL import Image, ImageDraw

import render as r
from render import FPS, GOLD, H, INK, PAPER, TEAL, W, ease, wrap

GREY = (120, 124, 132)
MEMORY = (176, 132, 200)


def scene_record(journey: dict, scene: dict) -> dict:
    """A scene of the journey in the shape of a run_story record, so render.Stage draws it."""
    return dict(scene, method="journey")


class JourneyStage(r.Stage):
    def __init__(self, record: dict, art: pathlib.Path, hero: str, first: bool):
        super().__init__(record, art)
        self.hero, self.first = hero, first
        if "memory" in [c["id"] for c in self.carts]:
            self.thumbs["memory"] = self.thumbs[hero]

    def rack(self, d, frame, shown, glow=None, x0=W - 430, y0=30):
        h = 70 + 58 * len(self.carts)
        d.rounded_rectangle((x0, y0, x0 + 400, y0 + h), 16, fill=(*INK, 215), outline=(*GOLD, 255), width=2)
        d.text((x0 + 20, y0 + 16), "CARTRIDGES", font=self.f["rack_b"], fill=GOLD)
        for i, c in enumerate(self.carts[:shown]):
            y = y0 + 60 + 58 * i
            lit = glow == c["id"]
            color = MEMORY if c["kind"] == "memory" else (GOLD if lit else TEAL)
            d.rounded_rectangle((x0 + 18, y, x0 + 382, y + 48), 8, fill=(*color, 255 if lit else 70),
                                outline=(*color, 255), width=2)
            tx = x0 + 30
            if c["id"] in self.thumbs:
                t = self.thumbs[c["id"]].resize((40, 40))
                frame.paste(t, (x0 + 26, y + 4), t)
                tx = x0 + 76
            label = {"memory": "Quill's memory", "setting": c["name"].replace("The ", "").replace(" Night Express", "")}
            d.text((tx, y + 4), label.get(c["kind"], c["name"]), font=self.f["rack"], fill=INK if lit else PAPER)
            if c["kind"] == "memory":
                sub = f"{c['export']['tokens']} tok · recalled by Inkling 2"
            elif c["kind"] == "character":
                sub = f"{c['export']['tokens']} tok · intro" + (" · same object" if c["id"] == self.hero and not self.first
                                                                 else f" · {self.writer.get(c['id'], '?')} sheet")
            else:
                sub = f"{c['export']['tokens']:,} tok · sheet by {self.writer.get(c['id'], '?')}"
            d.text((tx, y + 26), sub, font=self.f["tag"], fill=INK if lit else (200, 205, 200))

    def textbox(self, d, speaker, words, shown, facts):
        super().textbox(d, speaker, words, shown, facts)
        d.rectangle((126, H - 86, W - 90, H - 56), fill=(*INK, 255))
        names = " ".join("▣ " + {"memory": "Quill's memory"}.get(c["kind"], c["name"].replace("The ", ""))
                         for c in self.carts)
        how = "written line by line" if self.r["script"].get("mode") != "whole" else "written"
        d.text((130, H - 82), f"{how} by Inkling 2 Mini on nagaya, from: {names}", font=self.f["tag"], fill=GOLD)

    def card(self, title: str, sub: str, seconds: float = 2.6):
        for i in range(int(seconds * FPS)):
            t = i / FPS
            frame = self.bg_dim.copy()
            d = ImageDraw.Draw(frame, "RGBA")
            a = int(255 * ease(t / 0.5))
            d.text((W // 2 - 220, H // 2 - 40), title, font=self.f["title"], fill=(*PAPER, a), anchor="mm")
            d.text((W // 2 - 220, H // 2 + 40), sub, font=self.f["sub"], fill=(*GOLD, a), anchor="mm")
            self.rack(d, frame, min(len(self.carts), 1 + int(t / 0.35)))
            yield frame


def box(d, xy, fill, outline, label, sub, f_label, f_sub, a=255):
    d.rounded_rectangle(xy, 14, fill=(*fill, a), outline=(*outline, a), width=3)
    cx = (xy[0] + xy[2]) // 2
    d.text((cx, xy[1] + 34), label, font=f_label, fill=(*PAPER, a), anchor="mm")
    if sub:
        d.text((cx, xy[1] + 70), sub, font=f_sub, fill=(*GOLD, a), anchor="mm")


def arrow(d, x0, y0, x1, y1, a=255):
    d.line((x0, y0, x1, y1), fill=(*PAPER, a), width=4)
    dx, dy = x1 - x0, y1 - y0
    n = max((dx * dx + dy * dy) ** 0.5, 1)
    ux, uy = dx / n, dy / n
    d.polygon([(x1, y1), (x1 - 18 * ux + 9 * uy, y1 - 18 * uy - 9 * ux), (x1 - 18 * ux - 9 * uy, y1 - 18 * uy + 9 * ux)],
              fill=(*PAPER, a))


class Diagrams:
    def __init__(self, stage: JourneyStage, journey: dict):
        self.s, self.j = stage, journey
        self.f = stage.f
        self.bg = Image.new("RGB", (W, H), (18, 22, 30))

    def frame(self, title: str):
        frame = self.bg.copy()
        d = ImageDraw.Draw(frame, "RGBA")
        d.text((W // 2, 90), title, font=self.f["big"], fill=PAPER, anchor="mm")
        return frame, d

    def strip(self, scene: dict, seconds: float = 7.0):
        """How a scene is built: the context as positions, mounted spans coloured, then the script line by line."""
        usage = scene["build"]["usage"]
        total = usage["prompt"]
        carts = scene["cartridges"]
        mounted = sum(c["export"]["tokens"] for c in carts)
        live = max(total - mounted, 0)
        parts = [("live text", live // 2, GREY)]
        for c in carts:
            color = MEMORY if c["kind"] == "memory" else (GOLD if c["id"] == self.j["protagonist"] else TEAL)
            name = {"memory": "memory"}.get(c["kind"], c["name"].split(" ")[0] if c["kind"] == "character"
                                            else c["name"].replace("The ", "").split(" ")[0])
            parts.append((name, c["export"]["tokens"], color))
        parts.append(("live text", live - live // 2, GREY))
        turns = scene["script"]["turns"]
        whole = scene["script"].get("mode") == "whole"
        if whole:
            usage_w = scene["script"]["usage"]
            script_tokens = usage_w["completion"] - usage_w.get("reasoning", 0)
        else:
            script_tokens = turns[len(scene["script"]["lines"]) - 1]["usage"]["fed"] if turns else 0
        x0, x1, y = 120, W - 120, 420
        scale = (x1 - x0) / (total + script_tokens)
        for i in range(int(seconds * FPS)):
            t = i / FPS
            frame, d = self.frame("How a scene is built: the context, position by position")
            x = x0
            for k, (name, n, color) in enumerate(parts):
                w = n * scale
                a = int(255 * ease((t - 0.3 * k) / 0.4))
                if a > 0:
                    d.rectangle((x, y, x + w, y + 90), fill=(*color, a))
                    if w > 70 and name != "live text":
                        d.text((x + w / 2, y + 45), name, font=self.f["small"], fill=(*INK, a), anchor="mm")
                        d.text((x + w / 2, y + 120), f"{n:,}", font=self.f["tag"], fill=(*PAPER, a), anchor="mm")
                x += w
            grow = ease((t - 0.3 * len(parts) - 0.3) / 2.5)
            if grow > 0:
                d.rectangle((x, y, x + script_tokens * scale * grow, y + 90), fill=(*PAPER, 230))
                d.text((x + 8, y - 30), "the scene" if whole else "the script, one line at a time", font=self.f["tag"],
                       fill=PAPER)
            if t > 2.0:
                done = scene["build"].get("cartridge") or {}
                how = (f"{done['mounted']:,} positions mounted from cartridges in {scene['build']['seconds']:.2f} s"
                       if done.get("mounted") else
                       f"restored from a held context in {scene['build']['seconds']:.2f} s: no mount needed")
                d.text((W // 2, 640), f"{how} · {live:,} positions of live text", font=self.f["small"], fill=GOLD,
                       anchor="mm")
            if t > 4.0 and whole:
                d.text((W // 2, 700), f"one call writes the scene: {scene['script']['usage'].get('reasoning', 0):,} "
                                      f"reasoning tokens, then {script_tokens:,} tokens of script, "
                                      f"{scene['script']['seconds']:.0f} s", font=self.f["small"], fill=PAPER,
                       anchor="mm")
            elif t > 4.0:
                secs = [x["seconds"] for x in turns[: len(scene["script"]["lines"])]]
                reasoning = sum(x["usage"].get("reasoning", 0) for x in turns)
                d.text((W // 2, 700), f"each line continues the script: {len(secs)} lines, {reasoning} reasoning tokens, "
                                      f"{sum(secs) / len(secs):.1f} s a line, the scene prefix kept every turn",
                       font=self.f["small"], fill=PAPER, anchor="mm")
            yield frame

    def memory(self, scene: dict, nxt: dict, seconds: float = 8.0):
        """How the protagonist remembers: the scene, a recollection in first person, a cartridge, the next scene."""
        rec = scene["recollection"]
        tokens = scene["memory_out"]["tokens"]
        steps = [
            ((140, 300, 500, 420), INK, TEAL, "the scene", f"{len(scene['script']['lines'])} lines, held"),
            ((620, 300, 1060, 420), INK, MEMORY, "Quill recalls it", "first person, 0 reasoning tokens"),
            ((1180, 300, 1500, 420), INK, MEMORY, "a cartridge", f"{tokens} positions"),
            ((1580, 300, 1860, 420), INK, TEAL, "the next scene", nxt["id"].split("-", 1)[1].replace("-", " ")),
        ]
        lines = wrap(ImageDraw.Draw(self.bg), f"“{rec}”", self.f["narr"], 1500)
        for i in range(int(seconds * FPS)):
            t = i / FPS
            frame, d = self.frame("How Quill remembers")
            for k, (xy, fill, outline, label, sub) in enumerate(steps):
                a = int(255 * ease((t - 0.6 * k) / 0.4))
                if a > 0:
                    box(d, xy, fill, outline, label, sub, self.f["small"], self.f["tag"], a)
                    if k:
                        arrow(d, steps[k - 1][0][2] + 8, 360, xy[0] - 8, 360, a)
            if t > 2.8:
                a = int(255 * ease((t - 2.8) / 0.6))
                for k, line in enumerate(lines[:5]):
                    d.text((W // 2, 520 + 46 * k), line, font=self.f["narr"], fill=(*PAPER, a), anchor="mm")
                d.text((W // 2, 520 + 46 * min(len(lines), 5) + 30), "the recollection, as Inkling 2 wrote it in Quill's "
                       "voice; the next scene reads its rows, not this text", font=self.f["tag"], fill=(*GOLD, a),
                       anchor="mm")
            yield frame

    def chain(self, scenes: list[dict], seconds: float = 8.0):
        """Why the protagonist is the same everywhere: one chain prefix, one cartridge, many scenes."""
        hero = next(c for c in scenes[0]["cartridges"] if c["id"] == self.j["protagonist"])
        n = len(scenes)
        for i in range(int(seconds * FPS)):
            t = i / FPS
            frame, d = self.frame("Why Quill is the same in every scene")
            a0 = int(255 * ease(t / 0.4))
            box(d, (110, 430, 400, 550), INK, GREY, "role-play preamble", "shared", self.f["small"], self.f["tag"], a0)
            a1 = int(255 * ease((t - 0.6) / 0.4))
            if a1 > 0:
                arrow(d, 408, 490, 492, 490, a1)
                box(d, (500, 410, 900, 570), INK, GOLD, "Quill: sheet, then intro",
                    f"one object: {hero['export']['id'][7:19]}", self.f["small"], self.f["tag"], a1)
            for k, sc in enumerate(scenes):
                a = int(255 * ease((t - 1.4 - 0.5 * k) / 0.4))
                if a <= 0:
                    continue
                y = 200 + k * (560 // max(n - 1, 1))
                setting = next(c for c in sc["cartridges"] if c["kind"] == "setting")
                other = [c for c in sc["cartridges"] if c["kind"] == "character" and c["id"] != hero["id"]]
                arrow(d, 908, 490, 1040, y + 50, a)
                sub = f"{setting['name'].replace('The ', '')} + {', '.join(c['name'].split(' ')[0] for c in other)}"
                same = next(c for c in sc["cartridges"] if c["id"] == hero["id"])["export"]["id"] == hero["export"]["id"]
                box(d, (1048, y, 1800, y + 100), INK, TEAL, f"scene {k + 1}: {sub}",
                    "Quill's cartridge: same id" if same else "Quill's cartridge differs", self.f["small"],
                    self.f["tag"], a)
            if t > 4.0:
                d.text((W // 2, 900), "the chain starts with Quill, so every scene's chain shares her prefix; cartridges "
                                      "read in a chain stay apart, siblings blend", font=self.f["tag"], fill=GOLD,
                       anchor="mm")
            yield frame

    def control(self, scene: dict, control: dict, seconds: float = 9.0):
        """The same opening with names only, beside the opening with cartridges."""
        left = [f"{x['speaker'].title()}: {x['text']}" for x in scene["script"]["lines"][:4]]
        right = [f"{x['speaker'].title()}: {x['text']}" for x in control["script"]["lines"][:4]]
        for i in range(int(seconds * FPS)):
            t = i / FPS
            frame, d = self.frame("The same opening, with and without cartridges")
            for col, (title, rows, color) in enumerate([("with cartridges", left, GOLD),
                                                        ("names only, no cartridges", right, GREY)]):
                x = 100 + col * 880
                a = int(255 * ease((t - 0.5 * col) / 0.5))
                d.text((x, 170), title, font=self.f["small"], fill=(*color, a))
                y = 230
                for row in rows:
                    for ln in wrap(d, row, self.f["tag"], 800):
                        d.text((x, y), ln, font=self.f["tag"], fill=(*PAPER, a))
                        y += 30
                    y += 18
            yield frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--journey", required=True)
    parser.add_argument("--art", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    journey = json.loads(pathlib.Path(args.journey).read_text())
    art = pathlib.Path(args.art).expanduser()
    hero = journey["protagonist"]
    scenes = journey["scenes"]
    stages = [JourneyStage(scene_record(journey, s), art, hero, k == 0) for k, s in enumerate(scenes)]
    diagrams = Diagrams(stages[0], journey)
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
         "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", args.out],
        stdin=subprocess.PIPE,
    )
    titles = ["The dining car", "The Lanternmarket", "The Hollow Observatory", "The Frost Fair"]
    sequence = [stages[0].card("Quill's night", "one character, four scenes, written by Inkling 2 from cartridges",
                               3.5)]
    for k, (stage, scene) in enumerate(zip(stages, scenes)):
        sequence.append(stage.card(titles[k] if k < len(titles) else scene["id"], scene["direction"][:80] + "…"))
        sequence.append(stage.scene(scene["script"]["lines"], scene["facts"]))
        if k == 0 and k + 1 < len(scenes):
            sequence.append(diagrams.memory(scene, scenes[k + 1]))
        elif k == 1:
            sequence.append(diagrams.strip(scene))
        elif k == 2:
            sequence.append(diagrams.chain(scenes))
    if journey.get("control"):
        sequence.append(diagrams.control(scenes[0], journey["control"]))
    sequence.append(stages[-1].credits(journey=True))
    count = 0
    for part in sequence:
        for frame in part:
            ff.stdin.write(frame.convert("RGB").tobytes())
            count += 1
    ff.stdin.close()
    ff.wait()
    print(f"wrote {args.out}: {count} frames, {count / FPS:.1f} s")


if __name__ == "__main__":
    main()
