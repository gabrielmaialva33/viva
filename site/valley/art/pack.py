# /// script
# dependencies = ["numpy==2.3.*", "pillow==12.*"]
# ///
"""Reduce the model passes to matching colour and relief sheets. See build.sh."""
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

SCALE = 4
DENSITY = int(os.environ.get("VALLEY_DENSITY", 1))
INK = (0x4A, 0x12, 0x41)
# From dark to light, in the order of MATERIALS in models.py.
RAMPS = {
    "leaf": "#244263 #186057 #218951 #49b95b #8ed957 #c8ef74",
    "pine": "#2c3159 #1c505b #167265 #249c79 #57c783 #a6e581",
    "trunk": "#552044 #753249 #994643 #bd6547 #e18b55 #ffbf71",
    "bramble": "#44215e #5e307d #7a44a0 #995abb #c684df #f1aaf0",
    "berry": "#80113f #ae1747 #d82540 #fa424f #ff7b6e #ffdb9e",
    "thorn": "#411135 #602042 #803052 #a44a5b #cd695e #ffae74",
    "stone": "#574065 #755989 #997bac #bf9ec9 #e3c7dc #fff0e4",
    "wall": "#a46385 #c98696 #eba9a1 #ffcfb2 #ffe6bf #fff8db",
    "red": "#791444 #9d1d45 #c42b45 #e84648 #ff6955 #ffab70",
    "straw": "#93374d #b6583e #db803c #f5a641 #ffd35b #fff095",
    "wood": "#702747 #974046 #bd6041 #de884e #ffb367 #ffdb90",
    "window": "#ff9238 #ffb83c #ffd551 #ffe77e #fff5a3 #fffbdc",
    "dark": "#351134 #48183e #5c1e49 #742c54 #8c4060 #a45464",
    "gold": "#a73938 #d66129 #f98e22 #ffbd30 #ffe464 #fff7ac",
    "cloud": "#9d79c6 #bd98de #dcb9ec #f1d9f8 #fff2fc #fffef4",
    "rain": "#594392 #7160ad #8e82cb #a69cde #c1b9ec #e6ddff",
    "storm": "#392661 #473478 #584597 #7060b6 #9181ce #b7a7e9",
    "flower": "#ac1b59 #d12365 #ed4177 #ff7291 #ffacb3 #ffe3be",
    "white": "#b36f9e #d785ab #f7aac2 #fed9d9 #fff6e1 #ffffff",
    "soil": "#542041 #742945 #913e40 #b85947 #d87946 #ffa55a",
    "moss": "#295454 #3e8556 #6db846 #94d54d #c2ec67 #f8fa92",
    "plum": "#4c245e #673785 #8047ae #a369d5 #c893ef #f4bbfa",
    "paint": "#30325d #1e505f #13736b #239b7c #54c781 #a7e483",
    "flame": "#d3264a #fa3d37 #ff7524 #ffb226 #ffe241 #fff69e",
    "glow": "#7432cc #9b4ae9 #c266ff #e692ff #ffaaf8 #ffe0ff",
    "water": "#31559e #307cc0 #39a9d4 #60d7e5 #b0f6ee #f3fff4",
    "meadow": "#883382 #a44ba1 #c35ebb #da74ca #ee90d9 #ffaee6",
    "cliff": "#421a50 #5c2869 #7d3580 #a44a90 #c970ab #f29ebf",
    "linen": "#905379 #b5768e #dea596 #f8cc9f #ffe6bb #fffae2",
    "iron": "#352147 #493265 #62447a #8b6d93 #bda3bd #f5d5d5",
    "ash": "#170f25 #251733 #362042 #4a2c5c #694185 #a670ad",
    "ember": "#902246 #b52842 #e2373f #ff5143 #ff7952 #ffb474",
}
FOLIAGE = ("leaf", "pine", "moss")
LEAVES = [colour for name in FOLIAGE for colour in RAMPS[name].split()]
assert not set(LEAVES).intersection(c for m in RAMPS if m not in FOLIAGE for c in RAMPS[m].split())
NAMES = list(RAMPS)
COLOURS = np.array([[[int(c[i : i + 2], 16) for i in (1, 3, 5)] for c in RAMPS[n].split()] for n in NAMES], np.uint8)
CLOUDS = ("cloud", "rain", "storm")
LIT = [NAMES.index(name) for name in ("window", "flame", "glow", "ember")]


def blocks(path, channel=None):
    image = Image.open(path).convert("RGBA")
    pixels = np.asarray(image.getchannel(channel) if channel else image, np.float32)
    h, w = (n // SCALE for n in pixels.shape[:2])
    extra = pixels.shape[2:]
    return pixels.reshape(h, SCALE, w, SCALE, *extra).swapaxes(1, 2).reshape(h, w, SCALE * SCALE, *extra)


def neighbours(a):
    return np.stack([np.roll(a, step, axis) for axis in (0, 1) for step in (1, -1)])


def colour(index, light):
    tones = np.zeros_like(index)
    for kind, material in enumerate(NAMES):
        mask = index == kind
        if not mask.any():
            continue
        # Meter each material separately. Don't stretch noise across a whole
        # ramp on a flat surface, or let little highlights set the exposure.
        values = light[mask]
        low, high = np.percentile(values, (3, 97))
        middle = (low + high) / 2
        span = max(46, high - low)
        unit = (values - middle) / span + 0.5
        tones[mask] = np.searchsorted((0.09, 0.28, 0.51, 0.72, 0.91), unit)
    # Merge speckles into an adjacent cluster without blurring material seams.
    same = neighbours(index) == index
    edges = neighbours(tones)
    isolated = (index >= 0) & (same.sum(0) >= 2) & ~((edges == tones) & same).any(0)
    for y, x in zip(*np.nonzero(isolated)):
        around = edges[:, y, x][same[:, y, x]]
        counts = np.bincount(around)
        if counts.max() >= 2:
            tones[y, x] = counts.argmax()
    return tones


def relief(path, ids, index, picture):
    solid = index >= 0
    samples = blocks(path)[solid, :, :3]
    keep = ids[solid] == index[solid, None]
    # Choose a real sample on the dominant surface. Cap the cost of outliers
    # so a different face across a crease can't drag its normal into the mix.
    delta = samples[:, :, None] - samples[:, None, :]
    cost = np.minimum((delta * delta).sum(3), 48 ** 2)
    score = (cost * keep[:, None, :]).sum(2)
    score[~keep] = np.inf
    chosen = samples[np.arange(len(samples)), score.argmin(1)]
    normals = np.zeros_like(picture)
    normals[solid, :2] = chosen[:, :2]
    normals[np.isin(index, LIT), 2] = 255
    normals[..., 3] = picture[..., 3]
    # Outlines are a single pixel wide. Copy only RG, never the light mask.
    rim = (picture[..., 3] > 0) & ~solid
    for axis in (0, 1):
        for step in (-1, 1):
            edge = rim & np.roll(solid, step, axis)
            normals[edge, :2] = np.roll(normals, step, axis)[edge, :2]
            rim[edge] = False
    return normals


def sprite(folder, name, ground):
    ids = np.rint(blocks(folder / f"{name}.id.png", "R") * (32 / 255)).astype(int) - 1
    light = blocks(folder / f"{name}.light.png", "R")
    if name == "ship1":
        # Only the leaves move. Keep their bounce light from flickering over the ship.
        waving = np.isin(ids, [NAMES.index("leaf"), NAMES.index("moss")])
        light = np.where(waving, light, blocks(folder / "ship0.light.png", "R"))
    solid = (ids >= 0).sum(2) >= (5 if name.startswith(("reed", "grass", "flower")) else 7)
    index = np.full(solid.shape, -1)
    for y, x in zip(*np.nonzero(solid)):
        here = ids[y, x]
        index[y, x] = np.bincount(here[here >= 0]).argmax()
    values = np.mean(light[solid], axis=1, where=ids[solid] == index[solid, None])
    exposure = np.zeros(solid.shape)
    exposure[solid] = values
    tones = colour(index, exposure)
    touches = neighbours(solid)
    # Keep the lit edge bright; turn down only the underside of each shape.
    if name not in CLOUDS:
        lower = ~touches[1] | ~touches[3]
        tones[lower] = np.maximum(0, tones[lower] - 1)
    if name.startswith("bramble") and DENSITY == 1:
        # Preserve the glint on a two-pixel fruit even in deep shade.
        berries = index == NAMES.index("berry")
        above, below, left, right = neighbours(berries)
        tones[berries] = 3
        tones[berries & right & below] = 5
        tones[berries & left & above] = 1
    if name == "nest":
        # Light catches the near wall of each concave bed, not its far wall.
        soil = index == NAMES.index("soil")
        above, below, left, right = neighbours(soil)
        tones[soil] = np.maximum(0, tones[soil] - 2)
        tones[soil & ~above] = 0
        tones[soil & above & ~below] = 3
    if name == "compost":
        # Wet earth, and not one more fruit.
        earth = index == NAMES.index("trunk")
        tones[earth] = np.maximum(0, tones[earth] - 2)
    if name in ("larder", "shrine"):
        # What is empty is dark from far away too.
        tones[index == NAMES.index("dark")] = 0
    if name == "husk":
        tones[index == NAMES.index("dark")] = 0
    if name in ("pantry", "ship0", "ship1"):
        berries = index == NAMES.index("berry")
        tones[berries] = np.minimum(3 if name == "pantry" else 4, tones[berries])
    if name in ("dew", "boatOld", "shrineFull"):
        water = index == NAMES.index("water")
        tones[water] = np.minimum(3, tones[water])
    if name == "jetty":
        stone = index == NAMES.index("stone")
        # Let the joints separate the four flat stepping stones.
        top = stone & (tones == 5)
        tones[stone & ~top] = np.maximum(0, tones[stone & ~top] - 2)
    if name.startswith(("house", "mill")) or name == "sunstone":
        tones[index == NAMES.index("window")] = 4
    if name.startswith("crow"):
        tones[index == NAMES.index("berry")] = 3
        tones[index == NAMES.index("gold")] = 4
        wing = index == NAMES.index("storm")
        tones[wing] //= 2
        feathers = index == NAMES.index("ash")
        tones[feathers] = np.minimum(4, tones[feathers])
        tones[index == NAMES.index("white")] = 5
    if name.startswith("serpent"):
        tones[index == NAMES.index("ash")] = 0
        tones[index == NAMES.index("window")] = 4
    if name == "fruit":
        tones[index == NAMES.index("window")] = 5
    if name.startswith(("flame", "spark")):
        # Hold the three bands of fire steady as the tongues move through the light.
        tones[solid] = 3
        tones[index == NAMES.index("window")] = 4
    picture = np.zeros((*solid.shape, 4), np.uint8)
    picture[solid, :3] = COLOURS[index[solid], tones[solid]]
    picture[solid, 3] = 255
    if not name.startswith(("flower", "grass", "reed")):
        rim = touches.any(0) & ~solid
        picture[rim] = (*INK, 255)
        if name in CLOUDS:
            picture[rim, :3] = COLOURS[NAMES.index(name), 0]
    normals = relief(folder / f"{name}.normal.png", ids, index, picture)
    return crop(picture, ground, normals)


def shadow(path, ground):
    coverage = blocks(path, "A").mean(2) / 255
    soft = coverage * 0.58 + np.mean(neighbours(coverage), axis=0) * 0.42
    picture = np.zeros((*coverage.shape, 4), np.uint8)
    picture[soft >= 0.15] = (*INK, 41)
    picture[soft >= 0.65, 3] = 77
    return crop(picture, ground)


def crop(picture, ground, normals=None):
    rows, columns = np.nonzero(picture[..., 3])
    top, left = rows.min(), columns.min()
    cut = np.s_[top : rows.max() + 1, left : columns.max() + 1]
    return picture[cut], int(picture.shape[1] // 2 - left), int(ground - top), None if normals is None else normals[cut]


def publish(sheet, table, full, normals, source):
    relief_sheet = sheet.with_name("relief.png")
    assert np.array_equal(normals[..., 3] == 255, full[..., 3] == 255)
    # Save and check all three files before replacing any of the live ones.
    with TemporaryDirectory(dir=sheet.parent) as temp:
        stage = Path(temp)
        # Index exact RGBA tuples in the colour sheet only, with no quantization.
        colours, indices = np.unique(full.reshape(-1, 4), axis=0, return_inverse=True)
        assert len(colours) <= 256
        indexed = Image.fromarray(indices.astype(np.uint8).reshape(full.shape[:2]))
        indexed.putpalette(colours[:, :3].tobytes())
        indexed.save(stage / sheet.name, transparency=colours[:, 3].tobytes(), optimize=True)
        Image.fromarray(normals).save(stage / relief_sheet.name, optimize=True)
        assert np.array_equal(Image.open(stage / sheet.name).convert("RGBA"), full)
        (stage / table.name).write_text(source)
        size = sum((stage / p.name).stat().st_size for p in (sheet, relief_sheet))
        if size >= 180000 * DENSITY ** 2:
            raise ValueError(f"Sheets too large: {size} bytes")
        for path in (relief_sheet, sheet, table):
            (stage / path.name).replace(path)
    return size


def main():
    folder, sheet, table = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    made, parts = {}, {}
    matches = {
        "millOld": "mill", "bladesOld": "blades0", "boatOld": "boat", "ship1": "ship0",
        "larderFull": "larder", "shrineFull": "shrine",
        "flame1": "flame0", "flame2": "flame0", "flame3": "flame0", "spark1": "spark0",
        "crow1": "crow0", "crow2": "crow0", "crow3": "crow0", "crowDive": "crow0", "serpent1": "serpent0",
    }
    for line in (folder / "layout").read_text().splitlines():
        part, name = line.split()
        parts[name] = part
        _, _, ground, casts = map(int, (folder / f"{name}.txt").read_text().split())
        made["ART", name] = sprite(folder, name, ground)
        if casts:
            made["SHADE", name] = shadow(folder / f"{name}.shade.png", ground)
    # A tip can stick out on any frame. Use their union for drawing and hit testing.
    for base in sorted(set(matches.values())):
        names = [base] + [name for name, ref in matches.items() if ref == base]
        frames = [made["ART", name] for name in names]
        bounds = [(x, y, len(c[0]) - x, len(c) - y) for c, x, y, _ in frames]
        ax, ay, right, bottom = map(max, zip(*bounds))
        for name, (c, x, y, n) in zip(names, frames):
            pad = ((ay - y, bottom + y - len(c)), (ax - x, right + x - len(c[0])), (0, 0))
            made["ART", name] = np.pad(c, pad), ax, ay, np.pad(n, pad)
    wide, x, y, row = 320 * DENSITY, 0, 0, 0
    places = {"ART": {}, "SHADE": {}}
    def order(key):
        group, name = key
        return parts[name], group, -made[key][0].shape[0], name

    part = "0"
    for group, name in sorted(made, key=order):
        cut, ax, ay, _ = made[group, name]
        h, w = cut.shape[:2]
        if x + w > wide or parts[name] != part:
            x, y, row = 0, y + row + 1, 0
            part = parts[name]
        places[group][name] = (x, y, w, h, ax, ay)
        x, row = x + w + 1, max(row, h)
    full = np.zeros((y + row, wide, 4), np.uint8)
    normals = np.zeros_like(full)
    exports = []
    for group, entries in places.items():
        for name, (x, y, w, h, _, _) in entries.items():
            full[y : y + h, x : x + w] = made[group, name][0]
            if group == "ART":
                normals[y : y + h, x : x + w] = made[group, name][3]
        lines = "".join(f"  {name}: {json.dumps(entries[name])},\n" for name in sorted(entries))
        exports.append(f"export const {group} = {{\n{lines}}};\n")
    source = (
        "// Made by site/valley/art/build.sh. Each one: x, y, width and height in art.png, and the point that stands on a tile.\n"
        + "".join(exports)
        + f"export const LEAVES = {json.dumps(LEAVES)};\n"
    )
    size = publish(sheet, table, full, normals, source)
    print(f"{len(places['ART'])} things, {len(places['SHADE'])} shadows, {wide}x{full.shape[0]}, {size} bytes total")


main()
