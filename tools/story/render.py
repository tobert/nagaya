#!/usr/bin/env python3
"""Render a scene record of run_story.py as a visual-novel video: frames drawn with Pillow, piped into ffmpeg.

Every word on screen that a character or the narrator says is taken from the record, as Inkling 2 wrote it. The
frames say which text the model wrote, from which cartridges, and which models made the sheets and the pictures.

    ~/.venvs/nagaya-story/bin/python tools/story/render.py --scene story-out/scene-dining-car.json \
        --art ~/.local/share/nagaya-story/art --out story.mp4
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import subprocess

from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = pathlib.Path(__file__).resolve().parent
W, H, FPS = 1920, 1080, 30
FONT = "/usr/share/fonts/TTF/DejaVuSerif.ttf"
FONT_B = "/usr/share/fonts/TTF/DejaVuSerif-Bold.ttf"
FONT_I = "/usr/share/fonts/TTF/DejaVuSerif-Italic.ttf"
SANS = "/usr/share/fonts/TTF/DejaVuSans.ttf"
GOLD, INK, PAPER, TEAL = (214, 178, 96), (24, 28, 36), (240, 236, 224), (110, 170, 160)
WRITERS = {"anthropic": "Claude", "gemini": "Gemini", "gpt": "GPT", "deepseek": "DeepSeek", "qwen": "Qwen"}
# Pacing: dialogue types at 55 characters a second and narration at 75; a line holds for 0.9 s plus 0.25 s for each
# 10 words, so a long line can be read and a short one does not linger.
TYPE_CPS, NARRATION_CPS = 55, 75


def hold(words: str) -> float:
    return 0.9 + 0.25 * len(words.split()) / 10


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def wrap(draw: ImageDraw.ImageDraw, words: str, f: ImageFont.FreeTypeFont, width: int) -> list[str]:
    lines, line = [], ""
    for word in words.split():
        trial = f"{line} {word}".strip()
        if draw.textlength(trial, font=f) <= width:
            line = trial
        else:
            lines.append(line)
            line = word
    return lines + [line] if line else lines


def ease(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


class Stage:
    def __init__(self, record: dict, art: pathlib.Path):
        self.r = record
        bg = Image.open(art / f"bg-{record['background']}.png").convert("RGB").resize((W, H))
        self.bg = bg
        self.bg_dim = Image.blend(bg.filter(ImageFilter.GaussianBlur(8)), Image.new("RGB", (W, H), INK), 0.55)
        self.cast = record["cast"]
        self.sprites, self.dim = {}, {}
        for cid in self.cast:
            im = Image.open(art / f"{cid}.cut.png").convert("RGBA")
            box = im.getbbox() or (0, 0, im.width, im.height)
            im = im.crop(box)
            scale = 860 / im.height
            im = im.resize((int(im.width * scale), 860))
            self.sprites[cid] = im
            r, g, b, a = im.split()
            dark = Image.merge("RGB", (r, g, b))
            dark = Image.blend(dark, Image.new("RGB", dark.size, (30, 34, 44)), 0.6)
            self.dim[cid] = Image.merge("RGBA", (*dark.split(), a))
        n = len(self.cast)
        self.slots = {cid: int(W * (i + 1) / (n + 1)) for i, cid in enumerate(self.cast)}
        self.speaker_of = {v: k for k, v in record["speakers"].items()}
        manifest = json.loads((HERE / "sheets" / "manifest.json").read_text())
        self.writer = {m["id"]: WRITERS.get(m["writer_cast"], m["writer_cast"]) for m in manifest}
        self.thumbs = {cid: self.sprites[cid].crop((0, 0, self.sprites[cid].width, self.sprites[cid].width))
                       .resize((64, 64)) for cid in self.cast}
        self.f = {k: font(p, s) for k, (p, s) in {
            "name": (FONT_B, 38), "line": (FONT, 34), "narr": (FONT_I, 34), "tag": (SANS, 21), "rack": (SANS, 22),
            "rack_b": (SANS, 24), "title": (FONT_B, 72), "sub": (FONT_I, 34), "small": (SANS, 26), "big": (FONT_B, 44),
            "choice": (FONT, 32)}.items()}
        self.carts = record["cartridges"]

    # ---- parts of a frame

    def rack(self, d: ImageDraw.ImageDraw, frame: Image.Image, shown: int, glow: str | None = None, x0: int = W - 430,
             y0: int = 30) -> None:
        h = 70 + 58 * len(self.carts)
        d.rounded_rectangle((x0, y0, x0 + 400, y0 + h), 16, fill=(*INK, 215), outline=(*GOLD, 255), width=2)
        d.text((x0 + 20, y0 + 16), "CARTRIDGES", font=self.f["rack_b"], fill=GOLD)
        for i, c in enumerate(self.carts[:shown]):
            y = y0 + 60 + 58 * i
            lit = glow == c["id"]
            d.rounded_rectangle((x0 + 18, y, x0 + 382, y + 48), 8, fill=(*(GOLD if lit else TEAL), 255 if lit else 70),
                                outline=(*TEAL, 255), width=2)
            if c["id"] in self.thumbs:
                frame.paste(self.thumbs[c["id"]].resize((40, 40)), (x0 + 26, y + 4), self.thumbs[c["id"]].resize((40, 40)))
                tx = x0 + 76
            else:
                tx = x0 + 30
            d.text((tx, y + 4), c["name"].replace("The ", "").replace(" Night Express", ""), font=self.f["rack"],
                   fill=INK if lit else PAPER)
            d.text((tx, y + 26), f"{c['export']['tokens']:,} tok · sheet by {self.writer.get(c['id'], '?')}",
                   font=self.f["tag"], fill=INK if lit else (200, 205, 200))

    def actors(self, frame: Image.Image, speaking: str | None, mood: str, t: float) -> None:
        for cid in self.cast:
            sp = speaking == cid
            im = self.sprites[cid] if sp else self.dim[cid]
            dx, dy = 0, 0
            if sp:
                k = min(t / 0.45, 1.0)
                if mood == "surprised":
                    dy = -int(34 * math.sin(math.pi * k))
                elif mood == "angry":
                    dx = int(12 * math.sin(k * 6 * math.pi) * (1 - k))
                elif mood in ("happy", "amused", "smug"):
                    dy = -int(14 * math.sin(math.pi * k))
                elif mood in ("worried", "sad", "embarrassed"):
                    dy = int(10 * ease(k))
                else:
                    dy = -int(6 * math.sin(math.pi * k))
            x = self.slots[cid] - im.width // 2 + dx
            y = H - im.height + 40 + dy + (0 if sp else 30)
            frame.paste(im, (x, y), im)

    def textbox(self, d: ImageDraw.ImageDraw, speaker: str, words: str, shown: int, facts: list[str]) -> None:
        d.rounded_rectangle((70, H - 300, W - 70, H - 40), 22, fill=(*INK, 228), outline=(*GOLD, 255), width=3)
        narrator = speaker == "NARRATOR"
        if not narrator:
            name = speaker.title()
            wname = int(d.textlength(name, font=self.f["name"])) + 60
            d.rounded_rectangle((110, H - 330, 110 + wname, H - 272), 14, fill=GOLD)
            d.text((140, H - 326), name, font=self.f["name"], fill=INK)
        f = self.f["narr"] if narrator else self.f["line"]
        rows = wrap(d, words, f, W - 260)
        left = shown
        y = H - 262
        for row in rows:
            part = row[:max(0, left)]
            left -= len(row) + 1
            x = 130
            # A fact that only one cartridge holds is drawn in gold.
            for token in part.split(" "):
                bare = token.strip(".,;:!?\"'()")
                color = GOLD if bare and any(bare.lower() == fw.lower() for fw in facts) else PAPER
                d.text((x, y), token, font=f, fill=color)
                x += d.textlength(token + " ", font=f)
            y += 48
        names = " ".join("▣ " + c["name"].replace("The ", "").replace(" Night Express", "") for c in self.carts)
        d.text((130, H - 82), f"written by Inkling 2 Mini on nagaya, from cartridges: {names}", font=self.f["tag"],
               fill=GOLD)

    # ---- the sequence

    def title(self, n: int):
        for i in range(n):
            t = i / FPS
            frame = self.bg_dim.copy()
            d = ImageDraw.Draw(frame, "RGBA")
            a = int(255 * ease(t / 0.8))
            d.text((W // 2, H // 2 - 70), "The Saltline, second night", font=self.f["title"], fill=(*PAPER, a), anchor="mm")
            d.text((W // 2, H // 2 + 20), "a visual novel scene written by Inkling 2 Mini, from cartridges",
                   font=self.f["sub"], fill=(*GOLD, a), anchor="mm")
            d.text((W // 2, H // 2 + 80), "nagaya · two Intel Arc Pro B70", font=self.f["small"], fill=(*PAPER, a),
                   anchor="mm")
            yield frame

    def plug(self, seconds: float):
        build = self.r["build"]
        each = 0.6
        n = int(seconds * FPS)
        for i in range(n):
            t = i / FPS
            frame = self.bg_dim.copy()
            d = ImageDraw.Draw(frame, "RGBA")
            shown = min(len(self.carts), int(t / each) + 1)
            self.rack(d, frame, shown, x0=W // 2 - 200, y0=180)
            d.text((W // 2, 120), "Plug in a setting and a cast", font=self.f["big"], fill=PAPER, anchor="mm")
            if shown == len(self.carts) and t > each * len(self.carts):
                mounted = build["cartridge"]["mounted"]
                d.text((W // 2, 180 + 70 + 58 * len(self.carts) + 50),
                       f"{len(self.carts)} cartridges · {mounted:,} positions mounted in {build['seconds']:.2f} s",
                       font=self.f["small"], fill=GOLD, anchor="mm")
                how = ("each character's cartridge is its own introduction, written by Inkling 2 after reading its sheet"
                       if self.r.get("method") == "turns" else
                       "compiled once, as one chain, from sheets written by four model families")
                d.text((W // 2, 180 + 70 + 58 * len(self.carts) + 95), how, font=self.f["tag"], fill=PAPER,
                       anchor="mm")
                if self.r.get("method") == "turns":
                    d.text((W // 2, 180 + 70 + 58 * len(self.carts) + 135),
                           "then the scene is written one line at a time", font=self.f["tag"], fill=PAPER, anchor="mm")
            yield frame

    def scene(self, lines: list[dict], facts: list[dict]):
        fact_words = {f["line"]: [f["words"]] for f in facts}
        fact_cart = {f["line"]: f["cartridge"] for f in facts}
        for li, line in enumerate(lines):
            words = line["text"]
            cps = NARRATION_CPS if line["speaker"] == "NARRATOR" else TYPE_CPS
            type_s = len(words) / cps
            n = int((type_s + hold(words)) * FPS)
            cid = self.speaker_of.get(line["speaker"])
            for i in range(n):
                t = i / FPS
                frame = self.bg.copy()
                self.actors(frame, cid, line["mood"], t)
                d = ImageDraw.Draw(frame, "RGBA")
                shown = int(t * cps)
                glow = fact_cart.get(li) if shown >= len(words) else None
                self.rack(d, frame, len(self.carts), glow=glow)
                self.textbox(d, line["speaker"], words, shown, fact_words.get(li, []))
                if glow:
                    gname = next(c["name"] for c in self.carts if c["id"] == glow).replace("The ", "")
                    d.text((W - 430, 40 + 70 + 58 * len(self.carts)), f"gold: a fact found only in ▣ {gname}",
                           font=self.f["tag"], fill=GOLD)
                yield frame

    def choices(self, options: list[str], pick: int, usage: dict, seconds: float = 4.5):
        for i in range(int(seconds * FPS)):
            t = i / FPS
            frame = self.bg.filter(ImageFilter.GaussianBlur(4))
            d = ImageDraw.Draw(frame, "RGBA")
            d.rectangle((0, 0, W, H), fill=(*INK, 120))
            for k, opt in enumerate(options):
                y = 300 + 130 * k
                chosen = k == pick and t > 1.6
                d.rounded_rectangle((360, y, W - 360, y + 96), 18, fill=(*(GOLD if chosen else INK), 235),
                                    outline=(*GOLD, 255), width=3)
                d.text((W // 2, y + 48), opt, font=self.f["choice"], fill=INK if chosen else PAPER, anchor="mm")
            d.text((W // 2, 220), "Choices written by the model", font=self.f["small"], fill=GOLD, anchor="mm")
            if t > 2.2:
                d.text((W // 2, 760), f"the branch continues from the held scene: {usage['kept']:,} positions kept, "
                                      f"{usage['fed']:,} fed", font=self.f["small"], fill=PAPER, anchor="mm")
            self.rack(d, frame, len(self.carts))
            yield frame

    def credits(self, seconds: float = 7.0, journey: bool = False):
        inputs = ("cartridges of each character's own introduction, each setting's sheet, and Quill's recollection of "
                  "the scene before" if journey else "four cartridges compiled from the sheets, and a one-line direction")
        lines = [
            ("Dialogue, narration, introductions and memories" if journey else "Dialogue, narration and choices",
             "Inkling 2 Mini on nagaya (engine mk-inkling2-bmg, Intel Arc Pro B70)"),
            ("Its inputs", inputs),
            ("Character and setting sheets", "Claude, Gemini, GPT, DeepSeek and Qwen, through kaibo"),
            ("Pictures", "Wan 2.7 (portraits and backgrounds), cut-outs by Stability"),
            ("Frames", "drawn in Python from the run's record; code in tools/story"),
        ]
        seed = self.r["script"]["seed"]
        for i in range(int(seconds * FPS)):
            frame = self.bg_dim.copy()
            d = ImageDraw.Draw(frame, "RGBA")
            for k, (a, b) in enumerate(lines):
                y = 250 + 110 * k
                d.text((W // 2, y), a, font=self.f["small"], fill=GOLD, anchor="mm")
                d.text((W // 2, y + 40), b, font=self.f["choice"], fill=PAPER, anchor="mm")
            ids = "  ".join(c["export"]["id"][7:19] for c in self.carts)
            d.text((W // 2, 860), f"seed {seed} · cartridges {ids}", font=self.f["tag"], fill=(200, 205, 200),
                   anchor="mm")
            yield frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scene", required=True)
    parser.add_argument("--art", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--branch", type=int, default=0, help="which branch follows the choice")
    parser.add_argument("--branch-lines", type=int, default=6)
    parser.add_argument("--still", help="write one PNG of the first scene line at this path, and no video")
    args = parser.parse_args()
    record = json.loads(pathlib.Path(args.scene).read_text())
    stage = Stage(record, pathlib.Path(args.art).expanduser())
    main_lines = record["script"]["lines"]
    branch = record["branches"][args.branch]
    if args.still:
        last = None
        for last in stage.scene(main_lines[:3], record["facts"]):
            pass
        last.save(args.still)
        return
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
         "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", args.out],
        stdin=subprocess.PIPE,
    )
    count = 0
    sequence = [
        stage.title(int(3.5 * FPS)),
        stage.plug(4.5),
        stage.scene(main_lines, record["facts"]),
        stage.choices(record["script"]["choices"], args.branch, branch["build"]["usage"]),
        stage.scene(branch["script"]["lines"][: args.branch_lines], branch["facts"]),
        stage.credits(),
    ]
    for part in sequence:
        for frame in part:
            ff.stdin.write(frame.convert("RGB").tobytes())
            count += 1
    ff.stdin.close()
    ff.wait()
    print(f"wrote {args.out}: {count} frames, {count / FPS:.1f} s")


if __name__ == "__main__":
    main()
