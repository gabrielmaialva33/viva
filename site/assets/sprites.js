// Every drawing of the site, the README and the reports, as rows of letters. One letter is one pixel.
// No DOM in here: site/art.py reads this file through Node to draw the pictures in docs/assets/.

export const INK = "#4a1241";
export const COLORS = {
  o: INK,
  k: INK,
  b: "#fff4e2",
  g: "#1f8f4d",
  l: "#58b56b",
  p: "#ff8f8a",
  r: "#d8364a",
  w: "#ffffff",
  s: "#e9c9e6",
  y: "#ffd35c",
  t: "#f0b98a",
  d: "#8a4f86",
  c: "#c97fc0",
  n: "#a5553f",
};
export const SKY = "#ffaff3";
export const SOIL = "#e98bdc";
export const SOIL_DARK = "#d873ca";

const grid = (text) => text.trim().split(/\s+/);
const edit = (rows, changes) => rows.map((row, i) => changes[i] ?? row);

const AWAKE = grid(`
......gg...... ..gg.gg....... ...gggg....... .....g........ ...oooooooo... ..obbbbbbbbo.. .obbbbbbbbbbo.
.obbbbbbbbbbo. .obbkbbbbkbbo. .obbkbbbbkbbo. .obpbbkkbbpbo. .obbbbbbbbbbo. ..obbbbbbbbo.. ...ooo..ooo...`);
const BLINK = edit(AWAKE, { 8: ".obbbbbbbbbbo." });
const EAT = edit(AWAKE, { 9: ".obbbbbbbbbbo.", 10: ".obpbkkkkbpbo.", 11: ".obbbkrrkbbbo." });
const CHEW = edit(AWAKE, { 9: ".obbbbbbbbbbo.", 10: ".obpbbbbbbpbo.", 11: ".obbbbkkbbbbo." });
const HURT = edit(AWAKE, {
  0: "..............",
  1: "..............",
  2: "..gg..........",
  3: "...ggg........",
  5: "..obbbbbrrbo..",
  6: ".obbbbbbrrbbo.",
  7: ".obkbbbbbbkbo.",
  9: ".obkbbbbbbkbo.",
  10: ".obbbbkkbbbbo.",
  11: ".obbbkbbkbbbo.",
});
const SAD = edit(AWAKE, { 10: ".obbbbkkbbbbo.", 11: ".obbbkbbkbbbo." });
const HEALED = edit(AWAKE, { 5: "..obbbbnttno..", 6: ".obbbbbnttnbo." });
const EGG = grid(`
.............. .............. ......oo...... .....obbo..... ....obbbbo.... ...obbybbbo... ...obbbbbbo...
..obbbbbybbo.. ..obybbbbbbo.. ..obbbbbbbbo.. ..obbbbbybbo.. ...obbbbbbo... ....oooooo.... ..............`);
const CRACK = edit(EGG, { 6: "...obbkbbbo...", 7: "..obbkbkbkbo..", 8: "..okkbbbkbko.." });
const GHOST = grid(`
...oooooooo... ..osssssssso.. .osssssssssso. .osskssssksso. .osskssssksso. .osssssssssso. .osssskksssso.
.osssssssssso. .osssssssssso. .osssssssssso. .osssssssssso. .osso.oo.osso. .oo..o..o..oo. ..............`);
const APPLE = grid(".gg.. oooo. orwro orrro .ooo.");
const BIG_APPLE = grid("....g. ...g.. .oooo. orrwro orrrro orrrro .oooo.");
const HEART = grid(".rr.rr. rrrrrrr rrrrrrr .rrrrr. ..rrr.. ...r...");
const FLOWERS = grid(`
....pp.................... ..pp..pp........yy........ ..ppyypp......yy..yy...... ....yy........yyrryy......
..ppyypp..rr....rr........ ..pp..pprr..rryy..yy...... ....pp..rryyrr..yy...pp... ....g.....yy....g..pp..pp.
.g..g...rryyrr..g..ppyypp. .gg.g...rr..rr..g....yy... ..ggg.....rr....g..ppyypp. ....g......g...gg....pp...
....g......g....g....g....`);
const BOLT = grid("...yy ..yy. .yy.. yyyy. ..yy. .yy.. yy... y....");

// Round things (trees, bushes, clouds) are circles rasterised with an outline.
function blob(width, height, circles, body, shade, extras = []) {
  const inside = (x, y) => circles.some(([cx, cy, r]) => (x - cx) ** 2 + (y - cy) ** 2 <= (r + 0.4) ** 2);
  const rows = [];
  for (let y = 0; y < height; y++) {
    let row = "";
    for (let x = 0; x < width; x++) {
      if (inside(x, y)) {
        const edge = !inside(x - 1, y) || !inside(x + 1, y) || !inside(x, y - 1) || !inside(x, y + 1);
        const low = !inside(x + 2, y + 3);
        row += edge ? "o" : low ? shade : body;
      } else row += ".";
    }
    rows.push([...row]);
  }
  for (const [x, y, art] of extras)
    art.forEach((line, j) =>
      [...line].forEach((c, i) => {
        if (c !== "." && rows[y + j]?.[x + i] !== undefined) rows[y + j][x + i] = c;
      }),
    );
  return rows.map((row) => row.join(""));
}

const FRUIT = grid("rr rr");
const TRUNK = Array(13).fill("onnno");
const THORN = grid(`
......o....... ......oo...... ..o...oo...o.. ..oo..oo..oo.. ...oo.oo.oo... ....oooooo.... .o....ooo....o
.oo...oo....oo ..ooo.oo..oo.. ....ooooooo... ......ooo..... ......oo...... ......oo...... .....oooo.....`);

export const SCENERY = {
  tree: blob(
    34,
    40,
    [
      [10, 14, 9],
      [23, 13, 9],
      [17, 9, 8],
      [16, 19, 8],
    ],
    "l",
    "g",
    [
      [15, 26, TRUNK],
      [8, 13, FRUIT],
      [20, 8, FRUIT],
      [25, 15, FRUIT],
      [15, 20, FRUIT],
    ],
  ),
  flowers: FLOWERS,
  bramble: blob(
    36,
    18,
    [
      [9, 11, 8],
      [19, 8, 8],
      [28, 12, 7],
      [18, 14, 9],
    ],
    "c",
    "d",
    [
      [8, 9, FRUIT],
      [18, 5, FRUIT],
      [27, 11, FRUIT],
      [15, 13, FRUIT],
      [1, 3, grid("o. oo")],
      [32, 4, grid(".o oo")],
    ],
  ),
  thorn: THORN,
  storm: blob(
    38,
    19,
    [
      [9, 10, 6],
      [19, 8, 8],
      [29, 10, 6],
      [19, 11, 5],
    ],
    "c",
    "d",
  ),
  cloud: blob(
    28,
    13,
    [
      [7, 7, 4],
      [14, 6, 5],
      [21, 7, 4],
    ],
    "w",
    "s",
  ).map((row) => row.replaceAll("o", "s")),
};
export const SEED = { AWAKE, BLINK, EAT, CHEW, HURT, SAD, HEALED, EGG, CRACK, GHOST };
export const SMALL = { apple: APPLE, bigApple: BIG_APPLE, heart: HEART, bolt: BOLT };
