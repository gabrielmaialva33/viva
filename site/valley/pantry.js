// The pantry: a round basket on two feet, under a cap of leaves, with a window where the dew is seen. It is made here, a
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
/** Its picture for a density: { canvas, shape }. `shape` is the same in one colour, for what is light and what is not. */
export function pantry(full, density, ground) {
  const part = full <= 0 ? 0 : full < 0.5 ? 1 : full < 1 ? 2 : 3; // empty, low, half and full
  const key = `${part} ${density} ${ground}`;
  if (made.has(key)) return made.get(key);
  const size = { width: 2 * BOX.half * density, height: (BOX.high + BOX.low) * density };
  const [canvas, shape] = [0, 1].map(() => Object.assign(document.createElement("canvas"), size));
  const [pen, flat] = [canvas, shape].map((c) => c.getContext("2d"));
  const at = (i, j) => colour((i + 0.5) / density - BOX.half, BOX.high - (j + 0.5) / density, [0, 0.3, 0.6, 1][part]);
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
