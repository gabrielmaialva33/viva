// What an age brings. The pantry: a round basket on two feet, under a cap of leaves, with a window where the dew is seen. It is made here, a
// pixel at a time, in any density, because how full it is has to be seen from far away.
import { INK } from "../assets/sprites.js";

const CLAY = ["#7c3553", "#a5553f", "#cf8258", "#f0b98a", "#fbdcb0"];
const LEAF = ["#14603f", "#1f8f4d", "#58b56b", "#9fdc7a"];
const DEW = ["#2b6fa8", "#4fb8d8", "#8fe0ec", "#e9fbff"];
const WOOD = ["#5b2440", "#8a4a3c"];
const DARK = "#3a1136";

/** Half of its width, its height over the foot, and what is under the foot, in pixels of the picture. */
export const BOX = { half: 15, high: 34, low: 2 };
const round = (x, y, cx, cy, rx, ry) => ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2;
const step = (ramp, v) => ramp[Math.max(0, Math.min(ramp.length - 1, Math.floor(v * ramp.length)))];

/** The colour at a point over the foot (y goes up), or null. `full`: from 0 to 1. */
function colour(x, y, full) {
  // The drop on the top says whose dew it is.
  if (round(x, y, 0, 31, 2.1, 2.3) < 1 || (Math.abs(x) < 0.6 && y > 31 && y < 34))
    return x < -0.4 && y > 31 ? DEW[3] : DEW[1];
  const cap = round(x, y, 0, 19, 14.5, 9.5);
  const edge = 19.5 + Math.abs(((x + 42) % 6) - 3) * 0.55;
  if (cap < 1 && y > edge) {
    const scale = (y - 19) % 3.2 < 0.9 ? 0.2 : 0;
    return step(LEAF, 0.72 - cap * 0.35 - x * 0.022 + (y - 24) * 0.02 - scale);
  }
  if (round(x, y, 0, 12, 7, 6.2) < 1) {
    const top = 6 + full * 11.5;
    if (full <= 0 || y > top) return DARK;
    if (y > top - 1.1) return DEW[3];
    return round(x, y, -3, 9, 1.4, 1.4) < 1 || round(x, y, 2, 11.5, 1.1, 1.1) < 1
      ? DEW[2]
      : step(DEW.slice(0, 2), (y - 5) / 9);
  }
  if (round(x, y, 0, 12, 8.3, 7.5) < 1) return WOOD[y > 12 ? 1 : 0];
  const body = round(x, y, 0, 12, 12.5, 10.5);
  if (body < 1) {
    // Woven: each row goes over and under the next one.
    const row = Math.floor(y / 2.6);
    const weave = y % 2.6 < 0.7 ? 0.16 : (Math.floor((x + 30) / 3) + row) % 2 ? 0.07 : 0;
    return step(CLAY, 0.86 - body * 0.42 - x * 0.03 + (y - 12) * 0.022 - weave);
  }
  return y < 5 && y >= -1 && Math.abs(Math.abs(x) - 7.5) < 1.8 ? WOOD[x > 0 ? 0 : 1] : null;
}

const made = new Map();
/** The altar: a low stone that the years have rounded, with moss, and a bowl where the dew is left. `full`: 0 or more. */
export const SLAB = { half: 15, high: 24, low: 3 };
const STONE = ["#3f2a55", "#6b5488", "#9a84b0", "#cbbcd2", "#f4ece6"];
function slab(x, y, full) {
  const grain = (Math.abs(Math.sin(Math.floor(x) * 12.9 + Math.floor(y) * 78.2)) % 0.2) - 0.1;
  const side = 0.62 - x * 0.032 + grain;
  // The bowl, with a bright rim, and the dew over it.
  if (full > 0 && round(x, y, 0, 20.4, 5.6, 2.3) < 1)
    return round(x, y, -2, 21.1, 1.6, 0.9) < 1 ? DEW[3] : y > 20.4 ? DEW[2] : DEW[1];
  if (round(x, y, 0, 19.4, 7.4, 3) < 1) return round(x, y, 0, 20, 5.8, 2.1) < 1 ? DARK : step(CLAY, 0.8 - x * 0.06);
  // The table: what is flat takes the light, and the edge does not. Moss hangs from it.
  const moss = 13.2 + ((Math.floor(x + 40) * 7) % 5) * 0.55;
  if (round(x, y, 0, 17.4, 14, 3.6) < 1 && y > 16.2) return step(STONE, 0.9 - x * 0.018 + grain * 0.6);
  if (Math.abs(x) < 14 && y <= 17.4 && y > 12.6 + (x / 14) ** 2 * 2) {
    if ((x < -4 || x > 8) && y > moss) return step(LEAF, 0.72 - x * 0.02 - (17 - y) * 0.06);
    return step(STONE, side - 0.1);
  }
  // The foot, with a drop cut in it that holds a little light.
  if (Math.abs(x) < 6.4 + Math.max(0, 7 - y) * 0.5 && y > 4 && y <= 15) {
    if (round(x, y, 0, 8.2, 1.9, 2) < 1 || (Math.abs(x) < 0.9 && y > 8 && y < 11.6))
      return full > 0 ? DEW[2] : STONE[0];
    return step(STONE, side - (y > 11 ? 0.28 : 0.04));
  }
  // The step on the ground.
  if (round(x, y, 0, 4.6, 12.5, 2.6) < 1 && y > 3.6) return step(STONE, 0.84 - x * 0.02 + grain);
  if (Math.abs(x) < 12.5 && y <= 4.6 && y > 0.4 + (x / 12.5) ** 2 * 1.8) return step(STONE, side - 0.22);
  return null;
}

/** Its picture for a density: { canvas, shape }. `shape` is the same in one colour, for what is light and what is not. */
function drawn(paint, box, full, density, ground) {
  const key = `${box.high} ${full} ${density} ${ground}`;
  if (made.has(key)) return made.get(key);
  const size = { width: 2 * box.half * density, height: (box.high + box.low) * density };
  const [canvas, shape] = [0, 1].map(() => Object.assign(document.createElement("canvas"), size));
  const [pen, flat] = [canvas, shape].map((c) => c.getContext("2d"));
  const at = (i, j) => paint((i + 0.5) / density - box.half, box.high - (j + 0.5) / density, full);
  flat.fillStyle = ground;
  for (let j = 0; j < size.height; j++)
    for (let i = 0; i < size.width; i++) {
      const is = at(i, j);
      // A line of ink goes around it.
      const rim = !is && (at(i - 1, j) || at(i + 1, j) || at(i, j - 1) || at(i, j + 1));
      if (!is && !rim) continue;
      pen.fillStyle = is ?? INK;
      pen.fillRect(i, j, 1, 1);
      flat.fillRect(i, j, 1, 1);
    }
  made.set(key, { canvas, shape });
  return made.get(key);
}

/** Empty, low, half and full. */
export const pantry = (full, ...more) =>
  drawn(colour, BOX, full <= 0 ? 0 : full < 0.5 ? 0.3 : full < 1 ? 0.6 : 1, ...more);
export const shrine = (full, ...more) => drawn(slab, SLAB, full > 0 ? 1 : 0, ...more);
