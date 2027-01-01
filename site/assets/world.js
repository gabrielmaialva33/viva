// The moving picture on the home page. One canvas pixel is one art pixel, and CSS scales the canvas by a whole number.
import { APPLE_TREE, BRAMBLES, FLOWERS, THORNS } from "./places.js";
import * as art from "./sprites.js";

const { COLORS, INK, SOIL, SOIL_DARK } = art;

export function stamp(rows) {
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

const stampAll = (group) => Object.fromEntries(Object.entries(group).map(([name, rows]) => [name, stamp(rows)]));
const SCENERY = stampAll(art.SCENERY);
const SEED = stampAll(art.SEED);
const SMALL = stampAll(art.SMALL);

/** Where she stands in each place. */
export const PLACE_X = { [APPLE_TREE]: 38, [FLOWERS]: 88, [BRAMBLES]: 142, [THORNS]: 208 };
export const WORLD_WIDTH = 240;
export const SKY = 54;
export const HEIGHT = 92;
/** Rows of the picture when the graph is put away or drawn apart: in game mode on a large screen, and on a small one. */
export const HORIZON = { wide: 62, small: 58 };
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
    for (const [dx, dy] of [
      [-1, 0],
      [1, 0],
      [0, 1],
      [-1, 2],
      [1, 2],
    ])
      pen.fillRect(x + dx, HEIGHT - 4 + dy, 1, 1);
  });

  // Each time she went somewhere else, a short line on the row of the blows.
  pen.fillStyle = INK;
  trace.forEach((second, i) => second.moved && pen.fillRect(Math.floor((i / traceLength) * width), HEIGHT - 5, 1, 5));

  const face = SEED[her.face];
  const feet = her.face === "EGG" || her.face === "CRACK" ? SKY - 13 : SKY - 14;
  const left = Math.round(her.x - 7 - camera);
  if (her.flip) {
    pen.save();
    pen.translate(left + 14, 0);
    pen.scale(-1, 1);
    pen.drawImage(face, 0, feet - her.lift);
    pen.restore();
  } else pen.drawImage(face, left, feet - her.lift);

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
