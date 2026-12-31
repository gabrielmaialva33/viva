// The drawing. Everything here is on one grid: one canvas pixel is one art
// pixel, and CSS scales the canvas by a whole number.

const INK = "#4a1241";
const COLORS = {
  o: INK, k: INK, b: "#fff4e2", g: "#1f8f4d", l: "#58b56b", p: "#ff8f8a", r: "#d8364a",
  w: "#ffffff", s: "#e9c9e6", y: "#ffd35c", t: "#f0b98a", d: "#8a4f86", c: "#c97fc0", n: "#a5553f",
};
const SOIL = "#e98bdc";
const SOIL_DARK = "#d873ca";

const grid = (text) => text.trim().split(/\s+/);
const edit = (rows, changes) => rows.map((row, i) => changes[i] ?? row);

const AWAKE = grid(`
......gg...... ..gg.gg....... ...gggg....... .....g........ ...oooooooo... ..obbbbbbbbo.. .obbbbbbbbbbo.
.obbbbbbbbbbo. .obbkbbbbkbbo. .obbkbbbbkbbo. .obpbbkkbbpbo. .obbbbbbbbbbo. ..obbbbbbbbo.. ...ooo..ooo...`);
const BLINK = edit(AWAKE, { 8: ".obbbbbbbbbbo." });
const EAT = edit(AWAKE, { 9: ".obbbbbbbbbbo.", 10: ".obpbkkkkbpbo.", 11: ".obbbkrrkbbbo." });
const CHEW = edit(AWAKE, { 9: ".obbbbbbbbbbo.", 10: ".obpbbbbbbpbo.", 11: ".obbbbkkbbbbo." });
const HURT = edit(AWAKE, {
  0: "..............", 1: "..............", 2: "..gg..........", 3: "...ggg........", 5: "..obbbbbrrbo..",
  6: ".obbbbbbrrbbo.", 7: ".obkbbbbbbkbo.", 9: ".obkbbbbbbkbo.", 10: ".obbbbkkbbbbo.", 11: ".obbbkbbkbbbo.",
});
const SAD = edit(AWAKE, { 10: ".obbbbkkbbbbo.", 11: ".obbbkbbkbbbo." });
const HEALED = edit(AWAKE, { 5: "..obbbbbttbo..", 6: ".obbbbbbttbbo." });
const EGG = grid(`
.............. .............. ......oo...... .....obbo..... ....obbbbo.... ...obbybbbo... ...obbbbbbo...
..obbbbbybbo.. ..obybbbbbbo.. ..obbbbbbbbo.. ..obbbbbybbo.. ...obbbbbbo... ....oooooo.... ..............`);
const CRACK = edit(EGG, { 6: "...obbkbbbo...", 7: "..obbkbkbkbo..", 8: "..okkbbbkbko.." });
const GHOST = grid(`
...oooooooo... ..osssssssso.. .osssssssssso. .osskssssksso. .osskssssksso. .osssssssssso. .osssskksssso.
.osssssssssso. .osssssssssso. .osssssssssso. .osssssssssso. .osso.oo.osso. .oo..o..o..oo. ..............`);
const APPLE = grid(".gg.. oooo. orwro orrro .ooo.");
const HEART = grid(".rr.rr. rrrrrrr rrrrrrr .rrrrr. ..rrr.. ...r...");
const FLOWERS = grid(`
....pp.................... ..pp..pp........yy........ ..ppyypp......yy..yy...... ....yy........yyrryy......
..ppyypp..rr....rr........ ..pp..pprr..rryy..yy...... ....pp..rryyrr..yy...pp... ....g.....yy....g..pp..pp.
.g..g...rryyrr..g..ppyypp. .gg.g...rr..rr..g....yy... ..ggg.....rr....g..ppyypp. ....g......g...gg....pp...
....g......g....g....g....`);
const BOLT = grid("...yy ..yy. .yy.. yyyy. ..yy. .yy.. yy... y....");

export const SPRITES = { awake: AWAKE, blink: BLINK, sad: SAD, hurt: HURT, healed: HEALED, egg: EGG, ghost: GHOST };

function stamp(rows) {
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(...rows.map((row) => row.length));
  canvas.height = rows.length;
  const pen = canvas.getContext("2d");
  rows.forEach((row, y) =>
    [...row].forEach((letter, x) => {
      if (letter === ".") return;
      pen.fillStyle = COLORS[letter];
      pen.fillRect(x, y, 1, 1);
    }),
  );
  return canvas;
}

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
    art.forEach((line, j) => [...line].forEach((c, i) => {
      if (c !== "." && rows[y + j]?.[x + i] !== undefined) rows[y + j][x + i] = c;
    }));
  return rows.map((row) => row.join(""));
}

const FRUIT = grid("rr rr");
const TRUNK = Array(13).fill("onnno");
const THORN = grid(`
......o....... ......oo...... ..o...oo...o.. ..oo..oo..oo.. ...oo.oo.oo... ....oooooo.... .o....ooo....o
.oo...oo....oo ..ooo.oo..oo.. ....ooooooo... ......ooo..... ......oo...... ......oo...... .....oooo.....`);

const SCENERY = {
  tree: stamp(blob(34, 40, [[10, 14, 9], [23, 13, 9], [17, 9, 8], [16, 19, 8]], "l", "g",
    [[15, 26, TRUNK], [8, 13, FRUIT], [20, 8, FRUIT], [25, 15, FRUIT], [15, 20, FRUIT]])),
  flowers: stamp(FLOWERS),
  bramble: stamp(blob(36, 18, [[9, 11, 8], [19, 8, 8], [28, 12, 7], [18, 14, 9]], "c", "d",
    [[8, 9, FRUIT], [18, 5, FRUIT], [27, 11, FRUIT], [15, 13, FRUIT], [1, 3, grid("o. oo")], [32, 4, grid(".o oo")]])),
  thorn: stamp(THORN),
  storm: stamp(blob(38, 19, [[9, 10, 6], [19, 8, 8], [29, 10, 6], [19, 11, 5]], "c", "d")),
  cloud: stamp(blob(28, 13, [[7, 7, 4], [14, 6, 5], [21, 7, 4]], "w", "s").map((row) => row.replaceAll("o", "s"))),
};
const SEED = Object.fromEntries(
  Object.entries({ AWAKE, BLINK, EAT, CHEW, HURT, SAD, HEALED, EGG, CRACK, GHOST }).map(([k, v]) => [k, stamp(v)]),
);
const SMALL = { apple: stamp(APPLE), heart: stamp(HEART), bolt: stamp(BOLT) };

/** Where she stands in each place, by its number in the experiment. */
export const PLACE_X = { 1: 38, 0: 88, 3: 142, 2: 208 };
export const WORLD_WIDTH = 240;
export const SKY = 54;
export const HEIGHT = 92;
const ZERO = SKY + 23;
const SWING = 10;

/**
 * Draw one frame.
 * `her`: {x, face, lift, flip}. `trace`: [{v, hurt, moved}], oldest first.
 */
export function draw(canvas, { camera, her, trace, traceLength, calm, bolt, heart, apple, sleep, beat }) {
  const pen = canvas.getContext("2d");
  const width = canvas.width;
  pen.clearRect(0, 0, width, HEIGHT);
  const put = (art, x, y) => pen.drawImage(art, Math.round(x - camera), Math.round(y));

  put(SCENERY.cloud, -58, 6);
  put(SCENERY.cloud, 66, 3);
  put(SCENERY.cloud, 268, 14);

  pen.fillStyle = SOIL;
  pen.fillRect(0, SKY, width, HEIGHT - SKY);
  pen.fillStyle = COLORS.g;
  for (let x = -130; x < WORLD_WIDTH + 130; x += 1) {
    const roll = Math.abs(Math.sin(x * 12.9898) * 43758.5453) % 1;
    if (roll < 0.09) {
      pen.fillRect(x - camera, SKY - 1, 1, 1);
      if (roll < 0.04) pen.fillRect(x + 1 - camera, SKY - 2, 1, 2);
    }
  }

  put(SCENERY.tree, 3, SKY - 39);
  put(SCENERY.flowers, 96, SKY - 13);
  put(SCENERY.flowers, -52, SKY - 13);
  put(SCENERY.bramble, 152, SKY - 18);
  put(SCENERY.thorn, 219, SKY - 14);
  put(SCENERY.thorn, 192, SKY - 14);
  put(SCENERY.thorn, 262, SKY - 14);
  if (!calm) {
    put(SCENERY.storm, 136, 4);
    put(SCENERY.storm, 191, 6);
  }
  if (bolt) put(SMALL.bolt, her.x - 2, SKY - 29);

  // Her pleasure, growing under the ground like a root.
  pen.fillStyle = SOIL_DARK;
  for (let x = 0; x < width; x += 4) pen.fillRect(x, ZERO, 2, 1);
  const count = trace.length;
  let before = null;
  for (let x = 0; x < width; x++) {
    const from = Math.floor((x / width) * traceLength);
    const to = Math.max(from + 1, Math.floor(((x + 1) / width) * traceLength));
    if (from >= count) break;
    const slice = trace.slice(from, to);
    const y = ZERO - Math.round((slice.reduce((sum, s) => sum + s.v, 0) / slice.length) * SWING);
    pen.fillStyle = INK;
    const top = before === null ? y : Math.min(y, before + Math.sign(y - before));
    const bottom = before === null ? y : Math.max(y, before + Math.sign(y - before));
    pen.fillRect(x, top, 1, bottom - top + 1);
    before = y;
  }

  pen.fillStyle = "#a81c3a";
  trace.forEach((second, i) => {
    if (!second.hurt) return;
    const x = Math.floor((i / traceLength) * width);
    for (const [dx, dy] of [[-1, 0], [1, 0], [0, 1], [-1, 2], [1, 2]]) pen.fillRect(x + dx, HEIGHT - 4 + dy, 1, 1);
  });

  const art = SEED[her.face];
  const feet = her.face === "EGG" || her.face === "CRACK" ? SKY - 13 : SKY - 14;
  const left = Math.round(her.x - 7 - camera);
  if (her.flip) {
    pen.save();
    pen.translate(left + 14, 0);
    pen.scale(-1, 1);
    pen.drawImage(art, 0, feet - her.lift);
    pen.restore();
  } else pen.drawImage(art, left, feet - her.lift);

  if (apple !== null) put(SMALL.apple, her.x + 9, SKY - 5 - apple);
  if (heart !== null) put(SMALL.heart, her.x - 3, SKY - 23 - heart);
  if (sleep) {
    pen.fillStyle = INK;
    const z = (x, y, size) => {
      pen.fillRect(x, y, size, 1);
      for (let i = 1; i < size - 1; i++) pen.fillRect(x + size - 1 - i, y + i, 1, 1);
      pen.fillRect(x, y + size - 1, size, 1);
    };
    const x = Math.round(her.x - camera) + 8;
    z(x, SKY - 15 - (beat % 2), 3);
    if (beat % 4 > 1) z(x + 5, SKY - 21, 4);
  }
}
