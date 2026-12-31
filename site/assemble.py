#!/usr/bin/env python3
"""Write the home pages and the docs index into the output folder.

Usage: site/assemble.py <output folder>. Standard library only.
"""
import csv
import json
import re
import sys
from pathlib import Path

SITE = Path(__file__).resolve().parent
ROOT = SITE.parent
OUT = Path(sys.argv[1])
BASE = "https://gabrielmaialva33.github.io/viva/"
REPO = "https://github.com/gabrielmaialva33/viva/blob/master/"
LANGUAGES = {"en": ("en", "English"), "pt-br": ("pt-BR", "Português"), "zh-cn": ("zh-CN", "中文")}
QUICK_START = {"en": "quick-start", "pt-br": "como-rodar", "zh-cn": "快速开始"}

LETTERS = {
    "V": ["#...#", "#...#", "#...#", ".#.#.", "..#.."],
    "I": ["#"] * 5,
    "A": ["..#..", ".#.#.", "#...#", "#...#", "#...#"],
}
INK, SHELL = "#4a1241", "#fff4e2"
PAINT = {"o": INK, "k": INK, "b": SHELL, "y": "#ffd35c", "s": "#e9c9e6", "#": INK}


def pixels(rows, x=0):
    return "".join(
        f'<path fill="{PAINT[c]}" d="M{x + i} {j}h1v1h-1z"/>'
        for j, row in enumerate(rows)
        for i, c in enumerate(row)
        if c != "."
    )


def svg(width, height, body):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'shape-rendering="crispEdges" aria-hidden="true">{body}</svg>'
    )


def wordmark():
    x, body = 0, ""
    for letter in "VIVA":
        body += pixels(LETTERS[letter], x)
        x += len(LETTERS[letter][0]) + 1
    return svg(x - 1, 5, body)


def sprite(name):
    """Take a sprite from world.js, so the art has one source."""
    source = (SITE / "assets/world.js").read_text()
    rows = re.search(rf"const {name} = grid\(`(.*?)`\)", source, re.S)[1].split()
    return svg(14, 14, pixels(rows))


def narrow_chart(text):
    """The healing chart for phones, inline so that it can use the page fonts."""
    with open(ROOT / "docs/assets/healing-trace.csv", newline="") as file:
        rows = list(csv.DictReader(file))
    end = float(rows[-1]["seconds"])
    x = lambda seconds: 34 + float(seconds) / end * 316
    y = lambda value: 34 - float(value) * 620
    line = lambda name, color: (
        f'<polyline fill="none" stroke="{color}" stroke-width="2.5" stroke-linejoin="round" points="'
        + " ".join(f'{x(r["seconds"]):.1f},{y(r[name]):.1f}' for r in rows)
        + '"/>'
    )
    word = lambda px, py, words, anchor="start": f'<text x="{px:.0f}" y="{py:.0f}" text-anchor="{anchor}">{words}</text>'
    parts = [f'<path fill="#fbcff3" d="M{x(1200):.0f} 20H{x(1500):.0f}V220H{x(1200):.0f}z"/>']
    for value in (0, -0.1, -0.2, -0.3):
        parts.append(f'<path stroke="{INK if value == 0 else "#f0c3e8"}" d="M34 {y(value):.0f}H350"/>')
        parts.append(word(28, y(value) + 4, "0" if value == 0 else f"−{-value}", "end"))
    for minute in (0, 20, 25):
        parts.append(word(x(minute * 60), 238, f"{minute} {text['c_min']}", "start" if minute == 0 else "middle"))
    parts += [
        line("without_healing", "#a81c3a"),
        line("with_healing", "#2f9a5e"),
        word(x(560), y(0) - 8, text["c_with"], "middle"),
        word(x(760), y(-0.075), text["c_without"], "middle"),
        word(x(150), y(-0.255), text["c_blows"]),
        word(x(1350), y(-0.24), text["c_away"], "middle"),
        word(352, y(-0.19), text["c_back"], "end"),
    ]
    return f'<svg viewBox="0 0 360 248" role="img" aria-label="{text["heal_alt"]}">{"".join(parts)}</svg>'


def fill(template, values):
    # Twice: a text may use {{repo}} or {{root}} itself.
    for _ in range(2):
        template = re.sub(r"\{\{(\w+)\}\}", lambda m: values[m[1]], template)
    return template


def home(lang):
    tag, _ = LANGUAGES[lang]
    root = "" if lang == "en" else "../"
    text = json.loads((SITE / f"text/{lang}.json").read_text())
    docs = "docs/" if lang == "en" else f"docs/i18n/{lang}/"
    address = lambda code: "" if code == "en" else f"{code}/"
    current = lambda code: ' aria-current="page"' if code == lang else ""
    values = {
        **{k: v for k, v in text.items() if isinstance(v, str)},
        "live": json.dumps(text["live"], ensure_ascii=False).replace("<", "\\u003c"),
        "lang_tag": tag,
        "root": root,
        "repo": REPO,
        "home": "./",
        "mark": wordmark(),
        "lang_query": "" if lang == "en" else f"&amp;lang={lang}",
        "chart_narrow": narrow_chart(text),
        "docs_home": f"{docs}README.md",
        "quick_start": QUICK_START[lang],
        "chart": "docs/assets/healing.svg" if lang == "en" else f"{docs}assets/healing.svg",
        "life": "docs/assets/life.svg" if lang == "en" else f"{docs}assets/life.svg",
        "languages": " ".join(
            f'<a href="{root}{address(code) or "./"}" lang="{t}" hreflang="{t}"{current(code)}>{name}</a>'
            for code, (t, name) in LANGUAGES.items()
        ),
        "alternates": "\n".join(
            f'  <link rel="alternate" hreflang="{t}" href="{BASE}{address(code)}">'
            for code, (t, _) in LANGUAGES.items()
        ),
    }
    page = OUT / address(lang) / "index.html"
    page.parent.mkdir(parents=True, exist_ok=True)
    page.write_text(fill((SITE / "home.html").read_text(), values))


def outline(path):
    """Title and section names of a note, without looking inside code blocks."""
    title, headings, fenced = None, [], False
    for line in (ROOT / path).read_text().splitlines():
        if line.lstrip().startswith("```"):
            fenced = not fenced
        found = None if fenced else re.match(r"(#{1,3})\s+(.+)", line)
        if found:
            name = re.sub(r"[*`]|\[([^]]*)\]\([^)]*\)", lambda m: m[1] or "", found[2]).strip()
            if len(found[1]) == 1 and title is None:
                title = name
            else:
                headings.append(name)
    return {"title": title, "headings": headings}


def notes():
    shelves = json.loads((SITE / "shelves.json").read_text())
    shelved = [path for paths in shelves.values() for path in paths]
    with open(ROOT / "docs/i18n/revisions.csv", newline="") as file:
        status = {row["translation"]: row["status"] for row in csv.DictReader(file)}
    originals = {path for path, state in status.items() if state == "no-english-original"} | {
        str(p.relative_to(ROOT))
        for folder in ("docs", "experiments")
        for p in (ROOT / folder).rglob("*.md")
        if "i18n" not in p.relative_to(ROOT).parts and p.name != "SUMMARY.md"
    }
    if len(shelved) != len(set(shelved)) or set(shelved) != originals:
        lost = sorted(set(shelved) ^ originals)
        sys.exit(f"site/shelves.json: every note goes on exactly one shelf, check {lost}")

    index = []
    for shelf, paths in shelves.items():
        for path in paths:
            only = re.match(r"docs/i18n/([^/]+)/", path)
            versions = {only[1] if only else "en": {"path": path, **outline(path)}}
            for lang in ("pt-br", "zh-cn"):
                translated = path.replace("docs/", f"docs/i18n/{lang}/", 1)
                if not only and path.startswith("docs/") and (ROOT / translated).exists():
                    versions[lang] = {
                        "path": translated,
                        **outline(translated),
                        "outdated": status.get(translated) == "outdated",
                    }
            index.append({"shelf": shelf, "versions": versions})
    index[0]["versions"] = {k: {**v, "title": "README"} for k, v in index[0]["versions"].items()}
    (OUT / "assets/notes.json").write_text(json.dumps(index, ensure_ascii=False, separators=(",", ":")))


for language in LANGUAGES:
    home(language)
for name in ("EGG", "GHOST"):
    (OUT / f"assets/{name.lower()}.svg").write_text(sprite(name))
notes()
(OUT / "reader.html").write_text(
    fill((SITE / "reader.html").read_text(), {"mark": wordmark()})
)
