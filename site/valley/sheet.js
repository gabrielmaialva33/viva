// The pictures of the valley, ready to be stamped: the sheet of each season, its relief (see light.js), the people, the
// roads, and where the smoke of each house comes out.
import * as art from "../assets/sprites.js";
import * as original from "./art.js";
import { dyed } from "./ground.js";
import { picture } from "./icons.js";
import { GLOWS, PLAIN, pencil, UNLIT } from "./light.js";

const load = async (name) => {
  const image = Object.assign(new Image(), { src: new URL(name, import.meta.url).href });
  await image.decode();
  const canvas = Object.assign(document.createElement("canvas"), { width: image.width, height: image.height });
  const pen = canvas.getContext("2d", { willReadFrequently: true });
  pen.drawImage(image, 0, 0);
  return pen.getImageData(0, 0, image.width, image.height);
};
export const asCanvas = (data) => {
  const canvas = Object.assign(document.createElement("canvas"), { width: data.width, height: data.height });
  pencil(canvas).putImageData(data, 0, 0);
  return canvas;
};
const copy = (data) => new ImageData(new Uint8ClampedArray(data.data), data.width, data.height);

/** The sheet in each season. Leaves change their colour, and in winter there is snow on everything that looks at the sky. */
const SNOW = [
  [176, 160, 214],
  [214, 204, 238],
  [240, 234, 252],
  [255, 255, 255],
];
function tint(colours, heights, palette, season, dry = []) {
  if (!season) return asCanvas(colours);
  const leaves = new Map(
    palette.map((c) => {
      const own = [1, 3, 5].map((i) => Number.parseInt(c.slice(i, i + 2), 16));
      return [(own[0] << 16) | (own[1] << 8) | own[2], dyed(own, season === 3 ? 0 : season)];
    }),
  );
  const made = copy(colours);
  const { data } = made;
  for (let i = 0; i < data.length; i += 4) {
    if (data[i + 3] < 255) continue;
    const leaf = leaves.get((data[i] << 16) | (data[i + 1] << 8) | data[i + 2]);
    if (leaf) {
      data[i] = leaf[0];
      data[i + 1] = leaf[1];
      data[i + 2] = leaf[2];
    }
    if (season !== 3 || heights.data[i + 2] > 200) continue;
    const [px, py] = [(i / 4) % made.width, Math.floor(i / 4 / made.width)];
    if (dry.some(([x, y, w, h]) => px >= x && px < x + w && py >= y && py < y + h)) continue;
    const [right, up] = [heights.data[i] / 127.5 - 1, heights.data[i + 1] / 127.5 - 1];
    const sky = up * 0.866 + Math.sqrt(Math.max(0, 1 - right * right - up * up)) * 0.5;
    const light = (data[i] * 0.3 + data[i + 1] * 0.55 + data[i + 2] * 0.15) / 255;
    if (sky > 0.62 && light > 0.2) {
      const snow = SNOW[Math.min(3, Math.floor(light * 2.6 + (sky - 0.62) * 3))];
      data[i] = snow[0];
      data[i + 1] = snow[1];
      data[i + 2] = snow[2];
    }
  }
  return asCanvas(made);
}

/** What a small drawing of the site looks like in relief: a round thing, or something that no light touches. */
function relief(drawing, kind) {
  const [w, h] = [drawing.width, drawing.height];
  const data = drawing.getContext("2d").getImageData(0, 0, w, h);
  for (let i = 0; i < data.data.length; i += 4) {
    if (!data.data[i + 3]) continue;
    const [x, y] = [(i / 4) % w, Math.floor(i / 4 / w)];
    const [right, up] = kind === PLAIN ? [(x + 0.5) / w - 0.5, 0.6 - (y + 0.5) / h] : [0, 0];
    data.data.set([right * 180 + 128, up * 180 + 128, kind, 255], i);
  }
  return asCanvas(data);
}
const all = (group, paint) => Object.fromEntries(Object.entries(group).map(([k, rows]) => [k, picture(rows, paint)]));
export const YOUNG = all(art.SEED);
export const OLD = all(art.SEED, { g: "#a79bb0" });
export const GROUND_UP = `rgb(128 238 ${PLAIN})`;
export const FLAT = `rgb(128 128 ${UNLIT})`;
export const LIT = `rgb(128 200 ${GLOWS})`;

/** A fixed number for each thing, from 0 to 1. */
export const scatter = (i) => Math.abs(Math.sin(i * 12.9898 + 4.1) * 43758.5453) % 1;
export const NEXT = [
  [1, 0],
  [0, 1],
  [-1, 0],
  [0, -1],
];

/** A road tile, with an arm for each side in `arms` (a bit for each one of NEXT). */
function road(arms, density) {
  const HALF = 16 * density,
    LOW = 8 * density;
  const sand = new ImageData(HALF * 2, LOW * 2);
  const relief = new ImageData(sand.width, sand.height);
  const up = [128, 238, PLAIN, 255];
  const edge = [215, 159, 116, 255],
    dark = [233, 193, 147, 255],
    light = [255, 244, 220, 255],
    middle = [251, 224, 184, 255];
  const has = (i) => (arms >> i) & 1;
  for (let y = 0; y < LOW * 2; y++)
    for (let x = 0; x < HALF * 2; x++) {
      const [a, b] = [(x + 0.5 - HALF) / HALF, (y + 0.5 - LOW) / LOW];
      const [u, v] = [(a + b) / 2, (b - a) / 2];
      if (Math.abs(u) > 0.5 || Math.abs(v) > 0.5) continue;
      const depth = (wide) => {
        if (Math.hypot(u, v) < wide + 0.05) return true;
        return (
          (has(0) && u > 0 && Math.abs(v) < wide) ||
          (has(1) && v > 0 && Math.abs(u) < wide) ||
          (has(2) && u < 0 && Math.abs(v) < wide) ||
          (has(3) && v < 0 && Math.abs(u) < wide)
        );
      };
      if (!depth(0.34)) continue;
      const grain = scatter(x * 7 + y * 131 + arms);
      let tone = grain < 0.12 ? dark : grain > 0.93 ? light : middle;
      if (!depth(0.26)) tone = density > 1 && depth(0.31) && grain > 0.21 ? dark : edge;
      const i = (x + y * sand.width) * 4;
      sand.data.set(tone, i);
      relief.data.set(up, i);
    }
  return [asCanvas(sand), asCanvas(relief)];
}

const bowl = ([x, y, , , ax], density) => [x + ax - 8 * density, y, 16 * density, 8 * density];
export const HOUSES = Object.keys(original.ART).filter((name) => name.startsWith("house")).length;

export async function sheet(density, first) {
  const path = density === 1 ? "./" : `./${density}x/`;
  const [{ ART, SHADE, LEAVES }, colours, heights, drawings] = await Promise.all([
    density === 1 ? original : import(`${path}art.js`),
    load(`${path}art.png`),
    load(`${path}relief.png`),
    density === 1 ? null : import("./seeds.js").then(({ drawings }) => drawings(density)),
  ]);
  const rest = () => new Promise((done) => setTimeout(done));
  if (density > 1) await rest();
  const dark = copy(heights);
  for (let i = 2; i < dark.data.length; i += 4) dark.data[i] = PLAIN;
  const bumps = [asCanvas(heights), asCanvas(dark)];
  if (density > 1) await rest();
  const young = drawings ? all(drawings.faces) : YOUNG;
  const old = drawings ? all(drawings.faces, { g: "#a79bb0", l: "#d4c8da" }) : OLD;
  const round = Object.fromEntries(Object.entries(young).map(([k, drawing]) => [k, relief(drawing, PLAIN)]));
  const signs = all(drawings?.signs ?? { heart: art.SMALL.heart }, { u: "#8b4fb0", a: "#e0724a" });
  const flat = Object.fromEntries(Object.entries(signs).map(([k, drawing]) => [k, relief(drawing, UNLIT)]));
  const roads = Array.from({ length: 16 }, (_, arms) => road(arms, density));
  if (density > 1) await rest();
  const sheets = [];
  const season = (i) =>
    (sheets[i] ??= tint(colours, heights, LEAVES, i, [
      ...["nest", "dew", "sunstone", "floorBack", "stoneBack", "pantry", "compost"].map((n) => ART[n]),
      // On the altar there is snow, but not in its bowl.
      ...["shrine", "shrineFull"].map((n) => bowl(ART[n], density)),
    ]));
  season(first);
  return {
    ART,
    SHADE,
    bumps,
    young,
    old,
    round,
    roads,
    signs,
    flat,
    sheets,
    season,
  };
}
