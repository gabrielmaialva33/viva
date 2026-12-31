#!/usr/bin/env -S uv run --script
# /// script
# dependencies = ["fonttools[woff]==4.61.1"]
# ///
"""Draw the pictures of the README and the reports, in every language.

Usage: site/art.py [picture...]     (a name from PICTURES, icons or social; all by default)

The sprites come from site/assets/sprites.js and the words from site/art-text.json. Letters become shapes, because
GitHub loads no font for an image. Needs Node, rsvg-convert, and Noto Sans CJK for the Chinese small print. Fusion Pixel is
downloaded once to ~/.cache/viva/.
"""
import csv
import io
import json
import subprocess
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

SITE = Path(__file__).resolve().parent
ROOT = SITE.parent
FUSION = "https://github.com/TakWolf/fusion-pixel-font/releases/download/2026.11.10/fusion-pixel-font-12px-proportional-otf.woff2-v2026.11.10.zip"
NOTO = "/usr/share/fonts/noto-cjk/NotoSansCJK-Medium.ttc"

art = json.loads(
    subprocess.run(
        ["node", "--input-type=module", "-e", "const m = await import(process.argv[1]); console.log(JSON.stringify(m))", SITE / "assets/sprites.js"],
        check=True, capture_output=True, text=True,
    ).stdout
)
SEED, SMALL, SCENERY = art["SEED"], art["SMALL"], art["SCENERY"]
INK, SKY, SOIL, SOIL_DARK = art["INK"], art["SKY"], art["SOIL"], art["SOIL_DARK"]
TINT, SOFT, RED, GREEN = "#ffe6fb", "#75406b", "#a81c3a", "#1f8f4d"


def fusion():
    path = Path.home() / ".cache/viva/fusion-pixel-12px-zh_hans.otf.woff2"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(FUSION).read())) as pack:
            name = next(n for n in pack.namelist() if n.endswith("zh_hans.otf.woff2"))
            path.write_bytes(pack.read(name))
    return TTFont(path)


def fonts(lang):
    if lang == "zh-cn":
        return fusion(), TTFont(NOTO, fontNumber=2)
    text = instantiateVariableFont(TTFont(SITE / "assets/fonts/bricolage-grotesque.woff2"), {"wght": 600})
    return TTFont(SITE / "assets/fonts/pixelify-sans.woff2"), text


class Picture:
    """An SVG under construction, in one language."""

    def __init__(self, words, faces, width, height, label):
        self.say, (self.title, self.text) = words, faces
        self.width, self.height, self.label = width, height, label
        self.body, self.css = [], []

    def add(self, svg):
        self.body.append(svg)

    def box(self, x, y, w, h, fill):
        self.add(f'<path d="M{x} {y}h{w}v{h}h-{w}z" fill="{fill}"/>')

    def sprite(self, rows, x, y, size):
        self.add(sprite(rows, x, y, size))

    def name(self, x, y, size):
        letters = {"V": ["k...k", "k...k", "k...k", ".k.k.", "..k.."], "I": ["k"] * 5, "A": ["..k..", ".k.k.", "k...k", "k...k", "k...k"]}
        for letter in "VIVA":
            self.sprite(letters[letter], x, y, size)
            x += (len(letters[letter][0]) + 1) * size

    def write(self, words, x, y, size, anchor="start", face=None, fill=INK):
        """Write `words` (already in the right language) with its baseline at y."""
        font = face or self.title
        if font["name"].getDebugName(1).startswith("Fusion"):
            size = 12 * round(size / 12)  # A pixel font only looks right at multiples of its grid.
        scale = size / font["head"].unitsPerEm
        shapes, names = font.getGlyphSet(), font.getBestCmap()
        advance = sum(shapes[names[ord(c)]].width for c in words) * scale
        x -= {"start": 0, "middle": advance / 2, "end": advance}[anchor]
        pen = SVGPathPen(shapes, ntos=lambda v: f"{v:.1f}")
        for c in words:
            glyph = shapes[names[ord(c)]]
            glyph.draw(TransformPen(pen, (scale, 0, 0, -scale, x, y)))
            x += glyph.width * scale
        self.add(f'<path d="{pen.getCommands()}" fill="{fill}"/>')

    def small(self, words, x, y, size=18.5, anchor="start", fill=INK):
        self.write(words, x, y, size, anchor, self.text, fill)

    def save(self, path):
        style = f"<style>{''.join(self.css)}</style>" if self.css else ""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" width="{self.width}" height="{self.height}" '
            f'role="img" aria-label="{self.label}">{style}<clipPath id="c"><rect width="{self.width}" height="{self.height}" rx="20"/></clipPath>'
            f'<g clip-path="url(#c)" shape-rendering="crispEdges">{"".join(self.body)}</g></svg>\n'
        )


def sprite(rows, x, y, size):
    by_color = defaultdict(str)
    for j, row in enumerate(rows):
        i = 0
        while i < len(row):
            end = i
            while end < len(row) and row[end] == row[i]:
                end += 1
            if row[i] != ".":
                w = (end - i) * size
                by_color[row[i]] += f"M{x + i * size} {y + j * size}h{w}v{size}h-{w}z"
            i = end
    return "".join(f'<path d="{d}" fill="{art["COLORS"][c]}"/>' for c, d in by_color.items())


def header(new):
    p = new(1280, 400, "header_alt")
    p.box(0, 0, 1280, 400, SKY)
    p.box(0, 332, 1280, 68, SOIL)
    p.name(64, 74, 26)
    p.write(p.say["tagline"], 64, 272, 36)

    # One life, in a loop.
    plan = [("egg", "EGG", 2.0), ("crack", "CRACK", .7), ("awake", "AWAKE", 1.6), ("blink", "BLINK", .2), ("awake2", "AWAKE", 1.2),
            ("eat", "EAT", .5), ("chew", "CHEW", .4), ("eat2", "EAT", .4), ("chew2", "CHEW", .6), ("awake3", "AWAKE", 1.2),
            ("hurt", "HURT", 2.6), ("healed", "HEALED", 2.4), ("ghost", "GHOST", 3.2), ("egg2", "EGG", 1.0)]
    total, at, size = sum(step[2] for step in plan), 0, 15
    for name, rows, seconds in plan:
        start, end = 100 * at / total, 100 * (at + seconds) / total
        steps = ("0%{visibility:hidden}" if start else "") + f"{start:.2f}%{{visibility:visible}}"
        if end < 99.99:
            steps += f"{end:.2f}%,100%{{visibility:hidden}}"
        p.css.append(f"@keyframes {name}{{{steps}}}.{name}{{visibility:hidden;animation:{name} {total:.1f}s step-end infinite}}")
        drop = -20 if name == "ghost" else size if rows in ("EGG", "CRACK") else 0
        p.add(f'<g class="{name}"><g class="m{" float" if name == "ghost" else ""}">{sprite(SEED[rows], 900, 122 + drop, size)}</g></g>')
        if name == "eat":
            apple = 100 * (at - 1.2) / total, 100 * (at + .5) / total
        if name == "ghost":
            ghost = start, end
        at += seconds
    p.add(f'<g class="apple">{sprite(SMALL["bigApple"], 795, 122 + 14 * size - 77, 11)}</g>')
    p.css.append(f"@keyframes apple{{0%{{visibility:hidden}}{apple[0]:.2f}%{{visibility:visible}}{apple[1]:.2f}%,100%{{visibility:hidden}}}}"
                 f".apple{{visibility:hidden;animation:apple {total:.1f}s step-end infinite}}"
                 "@keyframes bob{50%{transform:translateY(-15px)}}.awake .m,.awake2 .m,.awake3 .m,.healed .m{animation:bob .8s steps(1) infinite}"
                 f"@keyframes float{{0%,{ghost[0]:.2f}%{{transform:none}}{ghost[1]:.2f}%,100%{{transform:translateY(-330px)}}}}"
                 f".float{{animation:float {total:.1f}s cubic-bezier(.6,0,.9,.6) infinite}}"
                 "@media(prefers-reduced-motion:reduce){g{animation:none!important}.awake{visibility:visible}}")
    return p


def life(new):
    p = new(1280, 232, "life_alt")
    p.box(0, 0, 1280, 232, SKY)
    p.box(0, 176, 1280, 56, SOIL)
    for i, (face, word) in enumerate(zip(("EGG", "AWAKE", "EAT", "HURT", "HEALED", "GHOST", "EGG"), p.say["life"], strict=True)):
        x, y = 36 + i * 176, 36 + (10 if face == "EGG" else 0) - (18 if face == "GHOST" else 0)
        p.sprite(SEED[face], x + 6, y, 10)
        p.write(word, x + 76, 212, 26, "middle")
    return p


def ground(p, y, unit):
    """Grass and pebbles, always the same ones."""
    across, down = p.width // unit, (p.height - y) // unit - 6
    for i in range(across * down // 130):
        x, roll = (i * 389) % across * unit, (i * 7919) % 97
        if roll < 50:
            p.box(x, y - unit, unit, unit, art["COLORS"]["g"])
        else:
            p.box(x, y + 3 * unit + (i * 613) % down * unit, unit, unit, SOIL_DARK)


def roads(p, unit):
    def road(points, color=INK, dash=False, head=True, width=1):
        """Squares along horizontal and vertical stretches, ending in an arrow head."""
        squares = []
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            steps = max(abs(x2 - x1), abs(y2 - y1)) // unit
            dx, dy = ((x2 > x1) - (x2 < x1)) * unit, ((y2 > y1) - (y2 < y1)) * unit
            squares += [(x1 + dx * i, y1 + dy * i) for i in range(steps + 1)]
        for i, (x, y) in enumerate(dict.fromkeys(squares)):
            if not dash or i % 4 < 2:
                p.box(x - (width - 1) * unit // 2, y - (width - 1) * unit // 2, unit * width, unit * width, color)
        if head:
            for i in range(1, 4):
                bx, by = x - dx * i, y - dy * i
                for side in (-i, i):
                    p.box(bx + (side * unit if dy else 0), by + (side * unit if dx else 0), unit, unit, color)

    return road


def plates(p, unit):
    def plate(cx, y, title, note, w, h=84, sizes=(26, 18)):
        """A stone in the ground with a name on it."""
        x = round((cx - w / 2) / unit) * unit
        w = round(w / unit) * unit
        p.box(x + unit, y, w - 2 * unit, h, INK)
        p.box(x, y + unit, w, h - 2 * unit, INK)
        p.box(x + unit, y + unit, w - 2 * unit, h - 2 * unit, art["COLORS"]["b"])
        p.write(title, cx, y + h * .45, sizes[0], "middle")
        p.small(note, cx, y + h * .77, sizes[1], "middle", SOFT)

    return plate


def snore(p, letters, unit):
    for x, y, w in letters:
        p.sprite(["k" * w] + ["." * (w - 1 - i) + "k" + "." * i for i in range(1, w - 1)] + ["k" * w], x, y, unit)


def how(new):
    """What moves her mood. Above the ground, what happens to her; below it, what pulls her back."""
    say = (p := new(960, 660, "how_alt")).say["how"]
    grass, unit = 268, 6
    p.box(0, 0, 960, 660, SKY)
    p.box(0, grass, 960, 392, SOIL)
    ground(p, grass, unit)
    road, plate = roads(p, unit), plates(p, unit)

    # Above: she, the storm that hits her and the calm that follows.
    p.sprite(SCENERY["cloud"], 36, 40, 5)
    p.sprite(SCENERY["storm"], 246, 28, 5)
    p.sprite(SMALL["bolt"], 318, 122, 6)
    p.sprite(SMALL["bigApple"], 372, 150, 6)
    p.write(say["events"], 448, 78, 26)
    p.sprite(SEED["AWAKE"], 560, grass - 112, 8)
    p.write(say["mood"], 616, 140, 30, "middle")
    p.write(say["calm"], 106, 142, 26, "middle")
    p.small(say["calm_note"], 106, 168, 18, "middle", SOFT)
    p.write(say["body"], 822, 140, 26, "middle")
    p.sprite(SMALL["bigApple"], 768, 168, 6)
    snore(p, [(840, 180, 5), (876, 156, 3)], unit)

    # Roots.
    road([(432, 204), (540, 204)])
    p.small(say["push"], 478, 184, 18, "middle")
    road([(330, 192), (330, 396)])
    p.small(say["store"][0], 350, 322)
    p.small(say["store"][1], 350, 345)
    road([(102, 192), (102, 396)], dash=True)
    p.small(say["weaken"][0], 122, 322)
    p.small(say["weaken"][1], 122, 345)
    road([(822, 234), (822, 588), (750, 588)])
    p.small(say["move"], 804, 526, anchor="end")
    road([(222, 492), (222, 588), (480, 588)])
    p.small(say["move"], 244, 572)
    road([(612, 540), (612, 288)], RED, width=2)
    p.small(say["pull"][0], 646, 408)
    p.small(say["pull"][1], 646, 431)
    plate(222, 408, say["memories"], say["memories_note"], 348)
    plate(615, 546, say["rest"], say["rest_note"], 246)
    return p


def how_narrow(new):
    """The same picture for a phone: 352 pixels wide, drawn at its real size."""
    say = (p := new(352, 704, "how_alt")).say["how"]
    grass, unit = 336, 4
    p.box(0, 0, 352, 704, SKY)
    p.box(0, grass, 352, 368, SOIL)
    ground(p, grass, unit)
    road, plate = roads(p, unit), plates(p, unit)

    p.write(say["calm"], 16, 30, 20)
    p.small(say["calm_note"], 16, 50, 16, fill=SOFT)
    p.sprite(SCENERY["cloud"], 16, 60, 3)
    p.write(say["body"], 336, 30, 20, "end")
    p.sprite(SMALL["bigApple"], 264, 52, 4)
    snore(p, [(296, 60, 5), (320, 44, 3)], unit)
    p.write(say["events"], 48, 186, 20)
    p.sprite(SCENERY["storm"], 48, 196, 3)
    p.sprite(SMALL["bolt"], 80, 254, 4)
    p.sprite(SMALL["bigApple"], 108, 280, 4)
    p.sprite(SEED["AWAKE"], 218, grass - 70, 5)
    p.write(say["mood"], 253, grass - 80, 20, "middle")

    road([(144, 300), (208, 300)])
    p.small(say["push"], 174, 284, 16, "middle")
    road([(32, 108), (32, 448)], dash=True)
    p.small(say["weaken"][0], 48, 124, 16)
    p.small(say["weaken"][1], 48, 144, 16)
    road([(88, 292), (88, 448)])
    p.small(say["store"][0], 104, 386, 16)
    p.small(say["store"][1], 104, 406, 16)
    road([(336, 88), (336, 600)])
    p.small(say["move"], 330, 584, 16, "end")
    road([(60, 532), (60, 644), (136, 644)])
    p.small(say["move"], 72, 624, 16)
    road([(252, 604), (252, 352)], RED, width=2)
    p.small(say["pull"][0], 238, 564, 16, "end")
    p.small(say["pull"][1], 238, 584, 16, "end")
    plate(124, 460, say.get("memories_short", say["memories"]), say["memories_note"], 232, 72, (18, 16))
    plate(248, 612, say["rest"], say["rest_note"], 200, 72, (20, 16))
    return p


def life_narrow(new):
    p = new(352, 260, "life_alt")
    p.box(0, 0, 352, 260, SKY)
    faces = ("EGG", "AWAKE", "EAT", "HURT", "HEALED", "GHOST", "EGG")
    for i, (face, word) in enumerate(zip(faces, p.say["life"], strict=True)):
        row, column = divmod(i, 4)
        cx, top = 44 + column * 88 + row * 44, row * 130
        if column == 0:
            p.box(0, top + 78, 352, 52 if row else 32, SOIL)
        p.sprite(SEED[face], cx - 28, top + 22 + (4 if face == "EGG" else 0) - (6 if face == "GHOST" else 0), 4)
        p.write(word, cx, top + 101, 18, "middle")
    return p


def plot(p, left, right, top, tall, dot):
    """Both lines of docs/assets/healing-trace.csv on a grid of `dot` pixels. Returns the two scales."""
    with open(ROOT / "docs/assets/healing-trace.csv", newline="") as file:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(file)]
    end, wide = rows[-1]["seconds"], right - left
    x = lambda seconds: left + seconds / end * wide
    y = lambda gap: top - gap * tall
    p.box(round(x(1200)), top - 8 * dot, round(x(1500) - x(1200)), round(.31 * tall) + 8 * dot, "#fbcff3")
    for gap in (0, -.1, -.2, -.3):
        if gap:
            p.add(f'<path d="M{left} {y(gap):.0f}h{wide}" stroke="#f0c3e8"/>')
        else:
            p.add(f'<path d="M{left} {y(gap) + dot / 2:.0f}h{wide}" stroke="{INK}" stroke-width="{dot}" stroke-dasharray="{dot} {2 * dot}"/>')
        p.small(p.say["number"](gap), left - 12 if wide > 400 else left - 6, y(gap) + 6, 17 if wide > 400 else 14, "end", SOFT)
    for name, color in (("without_healing", RED), ("with_healing", GREEN)):
        drawn, before, i = "", None, 0
        for column in range(wide // dot):
            seconds = column * dot / wide * end
            while i + 1 < len(rows) and rows[i + 1]["seconds"] <= seconds:
                i += 1
            a, b = rows[i], rows[min(i + 1, len(rows) - 1)]
            part = (seconds - a["seconds"]) / ((b["seconds"] - a["seconds"]) or 1)
            level = round(y(a[name] + (b[name] - a[name]) * part) / dot) * dot
            near = before is None or abs(before - level) <= dot
            step = 0 if near else dot if level > before else -dot
            high = level if near else min(level, before + step)
            low = level if near else max(level, before + step)
            drawn += f"M{left + column * dot} {high}h{dot}v{low - high + dot}h-{dot}z"
            before = level
        p.add(f'<path d="{drawn}" fill="{color}"/>')
    return x, y


def healing_narrow(new):
    p = new(352, 300, "healing_alt")
    say = p.say["healing"]
    p.box(0, 0, 352, 300, TINT)
    x, y = plot(p, 36, 336, 60, 640, 2)
    for minute in (0, 20, 25):
        p.small(f"{minute} {p.say['minutes']}" if minute == 25 else str(minute), x(minute * 60), 286, 15, "middle", SOFT)
    for i, (key, color) in enumerate((("with", GREEN), ("without", RED))):
        p.box(36 + i * 146, 16, 12, 12, color)
        p.small(say[key], 54 + i * 146, 28, 15)
    p.small(say["short"][0], x(170), y(-.27), 15)
    p.small(say["short"][1], x(1350), y(-.29), 15, "middle")
    p.small(say["short"][2], x(1490), y(-.17), 15, "end")
    return p


def healing(new):
    p = new(1280, 440, "healing_alt")
    say = p.say["healing"]
    p.box(0, 0, 1280, 440, TINT)
    p.write(say["title"], 40, 56, 34)
    p.small(say["note"], 40, 88, fill=SOFT)
    x, y = plot(p, 96, 1216, 148, 760, 4)
    for minute in range(0, 26, 5):
        p.small(f"{minute} {p.say['minutes']}", x(minute * 60), 414, 17, "middle", SOFT)
    p.sprite(SEED["HURT"], round(x(62)), round(y(-.285)) - 56, 5)
    p.small(say["blows"], x(62) + 84, y(-.25) + 4, 19)
    p.sprite(SEED["HEALED"], round(x(735)), round(y(0)) - 56, 4)
    p.box(round(x(520)) - 6, 120, 12, 12, GREEN)
    p.small(say["with"], x(520) + 14, 132, 19)
    p.box(round(x(560)) - 6, round(y(-.1)) - 6, 12, 12, RED)
    p.small(say["without"], x(560) + 14, y(-.1) + 6, 19)
    p.small(say["away"], x(1350), 178, 19, "middle")
    p.sprite(SEED["HURT"], round(x(1560)) - 70, round(y(-.17)) + 6, 5)
    p.small(say["back"], x(1560) - 84, y(-.2) + 34, 19, "end")
    return p


def icons():
    flower = SCENERY["flowers"]
    rows = {"feels": ("AWAKE", "The creature, awake"), "remembers": (None, "Two flowers"), "heals": ("HEALED", "The creature with a bandage"),
            "eats": ("EAT", "The creature eating"), "dies": ("GHOST", "A ghost"), "recovers": ("CRACK", "An egg about to hatch")}
    for name, (face, label) in rows.items():
        drawing = SEED[face] if face else ["." * 14] + [row[:14] for row in flower]
        (ROOT / f"docs/assets/icon-{name}.svg").write_text(
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 72 72" width="72" height="72" role="img" aria-label="{label}">'
            f'<rect width="72" height="72" rx="8" fill="{SKY}"/><g shape-rendering="crispEdges">{sprite(drawing, 8, 8, 4)}</g></svg>\n'
        )


def social(new):
    """The picture other sites show for a link. They want a PNG of 1200 by 630."""
    p = new(1200, 630, "header_alt")
    p.box(0, 0, 1200, 630, SKY)
    p.box(0, 500, 1200, 130, SOIL)
    p.sprite(SCENERY["cloud"], 760, 50, 7)
    p.name(80, 130, 28)
    p.write(p.say["tagline"], 80, 350, 38)
    p.sprite(SCENERY["flowers"], 80, 500 - 13 * 8, 8)
    p.sprite(SEED["AWAKE"], 850, 500 - 14 * 18, 18)
    path = SITE / "assets/social.svg"
    p.save(path)
    path.write_text(path.read_text().replace(' rx="20"', ""))
    subprocess.run(["rsvg-convert", path, "-o", path.with_suffix(".png")], check=True)
    path.unlink()


PICTURES = {
    "header": header, "life": life, "how": how, "healing": healing,
    "life-narrow": life_narrow, "how-narrow": how_narrow, "healing-narrow": healing_narrow,
}


def main(wanted):
    for lang, words in json.loads((SITE / "art-text.json").read_text()).items():
        folder = ROOT / ("docs/assets" if lang == "en" else f"docs/i18n/{lang}/assets")
        faces = fonts(lang)
        words["number"] = lambda v, comma=lang == "pt-br": f"{v:.1f}".rstrip("0").rstrip(".").replace(".", "," if comma else ".") if v else "0"
        for name in wanted:
            if name in PICTURES:
                PICTURES[name](lambda w, h, alt: Picture(words, faces, w, h, words[alt])).save(folder / f"{name}.svg")
        if lang == "en" and "social" in wanted:
            social(lambda w, h, alt: Picture(words, faces, w, h, words[alt]))
    if "icons" in wanted:
        icons()


main(sys.argv[1:] or [*PICTURES, "icons", "social"])
