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
    """Take a sprite from sprites.js, so the art has one source."""
    source = (SITE / "assets/sprites.js").read_text()
    rows = re.search(rf"const {name} = grid\(`(.*?)`\)", source, re.S)[1].split()
    return svg(14, 14, pixels(rows))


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
        "base": BASE,
        "address": BASE + address(lang),
        "home": "./",
        "mark": wordmark(),
        "lang_query": "" if lang == "en" else f"&amp;lang={lang}",
        "docs_home": f"{docs}README.md",
        "quick_start": QUICK_START[lang],
        "art": f"{docs}assets/",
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
    originals = {
        str(p.relative_to(ROOT))
        for folder in ("docs", "experiments")
        for p in (ROOT / folder).rglob("*.md")
        if "i18n" not in p.relative_to(ROOT).parts and p.name != "SUMMARY.md"
    }
    if len(shelved) != len(set(shelved)) or set(shelved) != originals:
        sys.exit(f"site/shelves.json: every note goes on exactly one shelf, check {sorted(set(shelved) ^ originals)}")

    # docs/x.md is translated in docs/i18n/<lang>/x.md, and experiments/x.md in docs/i18n/<lang>/experiments/x.md.
    translation = lambda path, lang: path if lang == "en" else f"docs/i18n/{lang}/{path.removeprefix('docs/')}"
    missing = [t for path in shelved for lang in LANGUAGES if not (ROOT / (t := translation(path, lang))).exists()]
    if missing:
        sys.exit(f"Every page exists in every language. Not translated yet: {missing}")

    index = [
        {
            "shelf": shelf,
            "versions": {
                lang: {"path": (t := translation(path, lang)), **outline(t), "outdated": status.get(t) == "outdated"}
                for lang in LANGUAGES
            },
        }
        for shelf, paths in shelves.items()
        for path in paths
    ]
    index[0]["versions"] = {k: {**v, "title": "README"} for k, v in index[0]["versions"].items()}
    (OUT / "assets/notes.json").write_text(json.dumps(index, ensure_ascii=False, separators=(",", ":")))


def sitemap():
    pages = [f"{code}/" if code != "en" else "" for code in LANGUAGES]
    index = json.loads((OUT / "assets/notes.json").read_text())
    pages += [f"reader.html?doc={version['path']}" for note in index for version in note["versions"].values()]
    lines = "\n".join(f"  <url><loc>{BASE}{page}</loc></url>" for page in pages)
    (OUT / "sitemap.xml").write_text(
        f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n{lines}\n</urlset>\n'
    )


for language in LANGUAGES:
    home(language)
for name in ("EGG", "GHOST"):
    (OUT / f"assets/{name.lower()}.svg").write_text(sprite(name))
notes()
sitemap()
(OUT / "reader.html").write_text(
    fill((SITE / "reader.html").read_text(), {"mark": wordmark()})
)
