// Small things that move and change nothing: smoke, leaves, snow, butterflies, fireflies, birds, ducks, mist. None of them is a
// person, and none of them says anything about one. At the end, what people leave in the world when they know that someone
// is there: turned earth where they hide, eyes in the dark of a door, and dew for who takes care of them.
import { pencil } from "./light.js";

const scatter = (i) => Math.abs(Math.sin(i * 12.9898 + 4.1) * 43758.5453) % 1;
const between = (i, a, b) => a + scatter(i) * (b - a);

/** Round puffs of each size, up to 9 original pixels. */
export const puffs = (density) =>
  Array.from({ length: 9 * density }, (_, n) => {
    const r = n + 1;
    const canvas = Object.assign(document.createElement("canvas"), { width: r * 2, height: r * 2 });
    const pen = pencil(canvas);
    for (let y = 0; y < r * 2; y++)
      for (let x = 0; x < r * 2; x++) {
        const far = Math.hypot(x + 0.5 - r, y + 0.5 - r);
        if (far > r) continue;
        pen.fillStyle = x + y < r * 1.5 ? "#ffffff" : "#efdcf2";
        if (density > 1 && far > r - 1 && y > r) pen.fillStyle = "#dcb9ec";
        pen.fillRect(x, y, 1, 1);
      }
    return canvas;
  });

export function create({ water, falls, bounds, scenery, project, density, motion }) {
  const middle = { x: (bounds.left + bounds.right) / 2, y: (bounds.top + bounds.bottom) / 2 };
  const wide = bounds.right - bounds.left;
  const deep = water.filter((w) => w.calm);
  const flowers = scenery.filter((s) => /flower|bloom/.test(s.name)).map((s) => project(s.x, s.y));
  const wild = scenery.filter((s) => /oak|pine|bramble|reed|glow/.test(s.name)).map((s) => project(s.x, s.y));
  const feet = falls.filter((_, i) => i % (7 * density) === 0);
  motion.ducks ??= Array.from({ length: Math.min(4, Math.floor(deep.length / 6)) }, (_, i) => {
    const at = deep[Math.floor(scatter(i * 31) * deep.length)];
    return { at, to: at, since: 0, long: 1, n: i };
  });

  return {
    /**
     * `brush`: { pen, puff(x, y, size, alpha), dot(colour, x, y, w, h, kind), stamp, put(depth, draw) }.
     * `homes`: the tops of the chimneys that smoke. `season` from 0, and `night` from 0 to 1.
     */
    draw(brush, { time, season, night, homes, wind }) {
      const { dot, stamp, put, puff } = brush;
      for (const d of motion.ducks) {
        if (time - d.since > d.long) {
          const near = deep.filter((w) => w !== d.to && Math.hypot(w.tx - d.to.tx, w.ty - d.to.ty) < 2.3);
          const next = near[Math.floor(scatter(time * 3 + d.n * 77) * near.length)] ?? d.to;
          const rests = scatter(time + d.n) < 0.35;
          Object.assign(d, { at: d.to, to: rests ? d.to : next, since: time, long: between(time + d.n * 9, 3, 6) });
        }
        const k = (time - d.since) / d.long;
        const [x, y] = [d.at.x + (d.to.x - d.at.x) * k, d.at.y + (d.to.y - d.at.y) * k];
        const swims = d.at !== d.to;
        put(d.at.tx + d.at.ty + 0.4, () => {
          if (swims) dot("#e9fbf8", Math.round(x) - 6, Math.round(y) + 1, 12, 1);
          stamp(`duck${Math.floor(time * 2 + d.n) % 2}`, x, y, { flip: d.to.x < d.at.x });
        });
      }
      // A fish, now and then.
      if (deep.length) {
        const turn = Math.floor(time / 5);
        const t = (time - turn * 5) / 0.9;
        const at = deep[Math.floor(scatter(turn * 17) * deep.length)];
        if (t < 1) {
          const [x, y] = [Math.round(at.x - 6 + t * 12), Math.round(at.y - Math.sin(t * Math.PI) * 11)];
          put(at.tx + at.ty + 0.3, () => {
            dot("#f0803c", x - 2, y, 4, 2);
            dot("#ffd35c", x - 1, y, 2, 1);
            dot("#c94a3a", x - 3, y + (t < 0.5 ? 1 : -1), 1, 2);
            if (density > 1) dot("#4a1241", x + 1, y + 0.5, 0.5, 0.5);
          });
        } else if (t < 1.9) {
          const r = Math.round((t - 1) * 9) + 2;
          for (const s of [-1, 1]) {
            dot("#e9fbf8", at.x + 6 + s * r - 1, at.y, 2, 1);
            dot("#aee8ee", at.x + 6 - (r >> 1), at.y + s * (r >> 1), r, 1);
          }
        }
      }
      for (const [i, f] of feet.entries()) {
        const t = (time * 0.35 + scatter(i)) % 1;
        const size = 3 + Math.round(t * 5);
        puff(f.x + Math.sin(i + time) * 3, f.y + f.deep + 4 - t * 16, size, 0.5 * (1 - t));
      }
      for (const [i, h] of homes.entries())
        for (let n = 0; n < 5; n++) {
          const t = (time * 0.16 + n / 5 + scatter(i + 7)) % 1;
          puff(
            h.x + t * t * 16 * wind + Math.sin(t * 9 + i) * 1.5,
            h.y - t * 26,
            1 + Math.round(t * 4),
            0.75 * (1 - t),
          );
        }
      if (season < 2 && night < 0.5)
        for (let i = 0; i < Math.min(14, flowers.length); i++) {
          const f = flowers[Math.floor(scatter(i * 5) * flowers.length)];
          const x = f.x + Math.sin(time * 0.7 + i * 3) * 15 + Math.sin(time * 1.9 + i) * 5;
          const y = f.y - 9 + Math.sin(time * 1.1 + i * 7) * 6;
          const open = Math.floor(time * 9 + i) % 2;
          const colour = ["#ffffff", "#ffd35c", "#8fe0ff", "#ff8fb0"][i % 4];
          dot("#4a1241", x, y, 1, 2);
          dot(colour, x - 1 - open, y - (open ? 0 : 1), 1 + open, 2);
          dot(colour, x + 1, y - (open ? 0 : 1), 1 + open, 2);
          if (density > 1 && open) {
            dot("#fff4e2", x - 2, y - 0.5, 1, 0.5);
            dot("#fff4e2", x + 2, y - 0.5, 1, 0.5);
          }
        }
      if (season !== 3 && night > 0.4)
        for (let i = 0; i < Math.min(70, wild.length * 2); i++) {
          const f = wild[Math.floor(scatter(i * 3) * wild.length)];
          const on = Math.sin(time * 1.3 + i * 2.7);
          if (on < 0.1) continue;
          const x = f.x + Math.sin(time * 0.5 + i * 2) * 17;
          const y = f.y - 8 + Math.sin(time * 0.8 + i * 5) * 9;
          dot(on > 0.6 ? "#f4ffae" : "#b9e85a", x, y, on > 0.8 ? 2 : 1, 1, "glows");
          if (density > 1 && on > 0.9) dot("#ffffdc", x + 0.75, y - 0.5, 0.5, 2, "glows");
        }
      // Petals in spring, leaves in autumn and snow in winter, over the whole island.
      const many = [60, 0, 120, 420][season];
      for (let i = 0; i < many; i++) {
        const speed = between(i + 9, 0.5, 1) * (season === 3 ? 16 : 12);
        const high = bounds.bottom - bounds.top + 120;
        const t = (scatter(i) * high + time * speed) % high;
        const x = bounds.left + ((scatter(i + 400) * wide + t * 0.35 * wind + Math.sin(time * 1.4 + i) * 6) % wide);
        const y = bounds.top - 60 + t;
        const colour =
          season === 3
            ? "#ffffff"
            : season === 0
              ? ["#ffd2e6", "#ffffff", "#ff9fc6"][i % 3]
              : ["#e8743a", "#f0b23c", "#c9443c", "#f6d06a"][i % 4];
        const turns = Math.sin(time * 4 + i) > 0;
        if (density > 1 && season === 3 && i % 7 === 0) {
          dot(colour, x + 0.5, y - 0.5, 1, 3);
          dot(colour, x - 0.5, y + 0.5, 3, 1);
          continue;
        }
        dot(
          colour,
          x,
          y,
          season === 3 ? 1 + (i % 7 === 0) : turns ? 2 : 1,
          season === 3 ? 1 + (i % 7 === 0) : turns ? 1 : 2,
        );
      }
    },
    /** Birds, over everything else. Their shade goes over the land. */
    birds({ pen, dot }, { time, night }) {
      if (night > 0.5) return;
      const turn = Math.floor(time / 23);
      const t = (time - turn * 23) / 13;
      if (t > 1) return;
      const left = scatter(turn) < 0.5;
      const y = middle.y - 90 + scatter(turn + 50) * 200;
      for (let n = 0; n < 7; n++) {
        const row = Math.ceil(n / 2);
        const k = left ? t : 1 - t;
        const x = bounds.left - 120 + k * (wide + 240) - (left ? row : -row) * 11;
        const at = y + (n % 2 ? row : -row) * 7 + t * 40;
        const up = Math.floor(time * 7 + n * 1.3) % 3;
        pen.fillStyle = "#4a124133";
        pen.fillRect(Math.round(x + 20), Math.round(at + 70), 5, 1);
        dot("#fff4e2", x, at, 3, 1);
        dot("#fff4e2", x - 2, at - [2, 0, -1][up], 2, 1);
        dot("#fff4e2", x + 3, at - [2, 0, -1][up], 2, 1);
        dot("#4a1241", x + 1, at + 1, 2, 1);
        if (density > 1) {
          dot("#ffad59", x + 2, at + 0.5, 1.5, 0.5);
          dot("#fff4e2", x - 1, at - [1, 0, -0.5][up], 0.5, 1.5);
          dot("#fff4e2", x + 3, at - [1, 0, -0.5][up], 0.5, 1.5);
        }
      }
    },
  };
}

const EARTH = ["#4a1241", "#7a3a4a", "#b8674f", "#e09a6c", "#ffcd94"];
const DARK = "#2b1234";
/** A hole in the ground, in original pixels: half of its width and of its height, and the part of it that is open. */
const HOLE = { wide: 11, high: 5.5, gap: 0.62 };
/** Where each pair of eyes is when more than one hides behind the same door. */
const PAIRS = [
  [-3, 2],
  [3, 1],
  [0, -2],
];
/** The rays of the sun in a prayer. */
const SPOKES = [
  [0, -4],
  [0, 4],
  [-4, 0],
  [4, 0],
  [-3, -3],
  [3, -3],
  [-3, 3],
  [3, 3],
];
const CLODS = 11;
/** How long the earth of a hole stays after someone leaves it. */
export const FILLS = 5;
/** How long the pieces of a shell fly. */
export const SHATTERS = 0.8;

const ROSE = ["#9c2b66", "#ea5c94", "#ff9fc0", "#ffe3ee"];
const GOLD = ["#b8641c", "#f5a623", "#ffd35c", "#fff6c4"];
const LEAF = ["#136b48", "#3fa35a", "#a6e06a"];
/** The flower of the apple tree: how many steps it has, and its size in original pixels. The last step is open. */
export const STEPS = 6;
const FLOWER = { wide: 30, high: 26 };
/** The colours and the shade of the flower at a point, from the middle of its foot. Null is outside. */
function petal(step, x, y) {
  const tone = (colours, light) => colours[Math.max(0, Math.min(colours.length - 1, Math.floor(light)))];
  for (const side of step > 1 ? [-1, 1] : []) {
    const [u, v] = [(x * side - 4 - step * 0.4) / (3 + step * 0.35), (y - 2 - (x * side) / 5) / 1.9];
    if (u * u + v * v < 1) return tone(LEAF, 1.4 + v);
  }
  if (step < 4) {
    // A bud: green at first, and then the petals come out of it.
    const [rx, ry] = [1.7 + step, 2 + step * 1.7];
    const [u, v] = [x / rx, (y - ry) / ry];
    if (u * u + v * v > 1) return null;
    const open = [1, 0.25, -0.25][step - 1] + 0.28 * Math.abs(((x + 20) % 3) - 1.5);
    return v > open ? tone(ROSE, 1.8 - u + v * 0.8) : tone(LEAF, 1.2 - u + v * 0.5);
  }
  if (step < STEPS) {
    // A cup, that opens more in each step.
    const [top, wide] = [step === 4 ? 14 : 15, step === 4 ? 6 : 9.5];
    const half = 3 + (wide - 3) * Math.sqrt(Math.max(0, y) / top);
    const edge = top - 3.2 * Math.abs(Math.sin((x / wide) * Math.PI * 1.5));
    if (y < 0.5 || Math.abs(x) > half) return null;
    if (y > edge)
      return y < edge + (step === 4 ? 1 : 2.4) && Math.abs(x) < half - 2 ? tone(GOLD, 2 + (edge - y) * 0.3) : null;
    return y < 3
      ? tone(LEAF, 1.6 - x / 4)
      : tone(ROSE, 1.7 - x / wide + (y / top - 0.5) * 1.6 - (Math.abs(x % 4) < 0.6 ? 0.8 : 0));
  }
  // Open: two rings of golden petals around a white heart.
  const [u, v] = [x, (y - 12) * 1.12];
  const [far, turn] = [Math.hypot(u, v), Math.atan2(v, u)];
  if (far < 2.6) return tone(ROSE, 2.6 - u * 0.4 + v * 0.3);
  const inner = 7.6 * (0.66 + 0.34 * Math.abs(Math.cos(turn * 3)));
  if (far < inner) return tone(GOLD, 3.6 - (far / inner) * 1.1 - u * 0.05 + v * 0.05);
  const outer = 13 * (0.64 + 0.36 * Math.abs(Math.sin(turn * 3)));
  return far < outer ? tone(GOLD, 2.5 - (far > outer - 1.6 ? 0.9 : 0) - u * 0.06 + v * 0.06) : null;
}

/** What the marks of people look like. `up` is the colour of a thing that looks at the sky, for the light. */
export function traces(density, up, lit) {
  const pixel = 1 / density;
  const snap = (v) => Math.round(v * density) / density;
  const size = { width: HOLE.wide * 2 * density, height: HOLE.high * 2 * density };
  const picture = () => [0, 1].map(() => Object.assign(document.createElement("canvas"), size));
  const put = (made, i, j, colour, looks = up) => {
    for (const [k, tint] of [colour, looks].entries()) {
      const pen = pencil(made[k]);
      pen.fillStyle = tint;
      pen.fillRect(i, j, 1, 1);
    }
  };
  // Turned earth, in three ways: the half of a hole behind the body, the half in front of it, and the heap over who is deep.
  const heaps = Array.from({ length: 3 }, (_, n) => {
    const [behind, front, over] = [picture(), picture(), picture()];
    for (let j = 0; j < size.height; j++)
      for (let i = 0; i < size.width; i++) {
        const [x, y] = [(i + 0.5) / density / HOLE.wide - 1, (j + 0.5) / density / HOLE.high - 1];
        const lump = Math.floor((Math.atan2(y, x) / Math.PI + 1) * 7 + n * 0.4);
        const edge = 0.84 + scatter(lump + n * 20) * 0.16;
        const far = Math.hypot(x, y);
        const grain = scatter(Math.floor(i / density) * 7 + Math.floor(j / density) * 31 + n) - 0.5;
        // The light comes from above at the left.
        const tone = (light) => EARTH[Math.max(1, Math.min(4, Math.round(light)))];
        if (far < edge) {
          const k = (far - HOLE.gap) / (edge - HOLE.gap);
          const colour = k < 0 ? DARK : k > 0.8 && y > 0 ? EARTH[0] : tone(2.4 - k * 1.3 - (x + y) * 0.9 + grain * 1.3);
          put(y > 0.05 && k >= 0 ? front : behind, i, j, colour);
        }
        if (far < edge * 0.9) {
          const low = far > edge * 0.76 && y > 0.1;
          put(over, i, j, low ? EARTH[0] : tone(2.7 - x * 1.1 - y * 1.9 - (far > 0.6 ? 0.5 : 0) + grain * 1.6));
        }
      }
    return { behind, front, over };
  });
  const flowers = [];
  const bloom = (step) => {
    if (flowers[step]) return flowers[step];
    const own = { width: FLOWER.wide * density, height: FLOWER.high * density };
    const made = [0, 1].map(() => Object.assign(document.createElement("canvas"), own));
    const at = (i, j) => petal(step, (i + 0.5) / density - FLOWER.wide / 2, FLOWER.high - 1 - (j + 0.5) / density);
    for (let j = 0; j < own.height; j++)
      for (let i = 0; i < own.width; i++) {
        const colour = at(i, j);
        const line = !colour && [at(i - 1, j), at(i + 1, j), at(i, j - 1), at(i, j + 1)].some(Boolean);
        if (colour || line) put(made, i, j, colour ?? "#4a1241", step === STEPS && colour ? lit : up);
      }
    flowers[step] = made;
    return made;
  };
  return {
    /** The flower of the apple tree at one of its steps, with its foot at x, y. */
    flower({ pen, deep }, step, x, y) {
      const [drawing, relief] = bloom(step);
      const at = [snap(x) - FLOWER.wide / 2, snap(y) - FLOWER.high + 1, FLOWER.wide, FLOWER.high];
      pen.drawImage(drawing, ...at);
      deep.drawImage(relief, ...at);
    },
    /** The light of the golden season, as dust and petals in the air. `view` is the part of the picture on the screen. */
    plenty(dot, view, time, gold) {
      const many = Math.round(Math.min(110, (view.w * view.h) / 1300) * gold);
      const wrap = (v, size) => ((v % size) + size) % size;
      for (let i = 0; i < many; i++) {
        const [a, b] = [scatter(i + 60), scatter(i + 170)];
        const falls = i % 4 === 0;
        const x = view.x + wrap(a * 977 + time * (4 + b * 6) + Math.sin(time * 0.8 + i) * 7 - view.x, view.w);
        const y = view.y + wrap(b * 863 + time * (falls ? 11 : -5) + Math.sin(time + i * 2) * 3 - view.y, view.h);
        if (falls) {
          const flat = Math.sin(time * 3 + i) > 0;
          dot(i % 8 ? "#ffd35c" : "#ffb3cc", x, y, flat ? 3 : 1, flat ? 1 : 2);
        } else if (Math.sin(time * 1.7 + i * 2.4) > -0.3) dot(i % 3 ? "#ffe08a" : "#fff6c4", x, y, 1, 1, "glows");
      }
    },
    /** A prayer: a golden bubble with what is asked. `up` is how far it floats over its place, on a line of small drops. */
    prayer(mark, what, x, y, [dx, dy], hides) {
      const [left, top] = [x - 6 + dx, y - 28 + dy];
      const r = pixel;
      const disc = (colour, cx, cy, size, flat = 1) => {
        for (let v = -size; v < size; v += r) {
          const half = Math.round(Math.sqrt(Math.max(0, size * size - (v + r / 2) ** 2)) * flat * density) / density;
          if (half > 0) mark(colour, cx - half, cy + v, half * 2, r);
        }
      };
      for (const [colour, inset] of [
        ["#4a1241", 0],
        ["#f5a623", 1],
        ["#fff6d8", 2],
      ]) {
        mark(colour, left + 1 + inset, top + inset, 11 - inset * 2, 13 - inset * 2);
        mark(colour, left + inset, top + 1 + inset, 13 - inset * 2, 11 - inset * 2);
      }
      const far = Math.hypot(dx, dy);
      for (let i = 1; i <= 2 + Math.floor(far / 6); i++) {
        const k = i / (3 + Math.floor(far / 6));
        const [cx, cy] = [x + dx * (1 - k), y + dy * (1 - k) - 15 + k * 3];
        if (hides(cx, cy)) continue;
        mark("#4a1241", cx - 1, cy - 1, 3, 3);
        mark("#ffd35c", cx, cy, 1, 1);
      }
      const [cx, cy] = [left + 6.5, top + 6.5];
      if (what === "sun") {
        for (const [u, v] of SPOKES) mark("#b8481c", cx + u - 0.5, cy + v - 0.5, 1, 1);
        disc("#b8481c", cx, cy, 2.5);
        disc("#ffb52e", cx, cy, 1.5);
      } else if (what === "rain") {
        mark("#26609d", cx - 0.5, cy - 4, 1, 1);
        mark("#26609d", cx - 1.5, cy - 3, 3, 2);
        disc("#26609d", cx, cy + 1, 3);
        disc("#4fc3e8", cx, cy + 1, 2);
        mark("#effcf9", cx - 1.5, cy, 1, 1);
      } else if (what === "apple") {
        disc("#a81c3a", cx, cy + 1, 3);
        disc("#df4a58", cx, cy + 0.5, 2.5);
        mark("#ffd0d0", cx - 1.5, cy - 0.5, 1, 1);
        mark("#1f8f4d", cx - 0.5, cy - 4, 1, 2);
        mark("#1f8f4d", cx + 0.5, cy - 4, 2, 1);
      } else {
        const colour = what === "purple" ? "#8b4fb0" : "#e0724a";
        for (let i = 0; i < 4; i++) mark(colour, cx - 0.5 - i, cy - 4 + i, i * 2 + 1, 1);
        mark("#4a1241", cx - 3.5, cy, 7, 1);
        mark(colour, cx - 2.5, cy + 1, 1, 3);
        mark(colour, cx + 1.5, cy + 1, 1, 3);
      }
    },
    /** Turned earth around someone: `part` is behind, front or over. */
    heap({ pen, deep }, n, part, x, y, alpha = 1) {
      const [drawing, relief] = heaps[n % 3][part];
      const at = [snap(x) - HOLE.wide, snap(y) - HOLE.high, HOLE.wide * 2, HOLE.high * 2];
      pen.globalAlpha = alpha;
      pen.drawImage(drawing, ...at);
      pen.globalAlpha = 1;
      if (alpha > 0.5) deep.drawImage(relief, ...at);
    },
    /** A shell in pieces, `t` seconds after the blow. Nothing else comes out: its owner lives. */
    chips(dot, n, x, y, t) {
      const k = t / SHATTERS;
      if (k < 0) return;
      for (let i = 0; i < 12; i++) {
        const turn = ((i + scatter(i + n)) * Math.PI) / 6;
        const far = (1 - (1 - k) ** 2) * (10 + scatter(i * 3 + n) * 12);
        const cx = x + Math.cos(turn) * far;
        const cy = y + Math.sin(turn) * far * 0.45 - 4 * k * (1 - k) * (8 + scatter(i * 7 + n) * 10) + 9 * k * k;
        const w = 1 + (i % 3 ? 1 : 2 * (k < 0.7));
        dot("#4a1241", cx, cy + 1, w, 1);
        dot(["#a3522f", "#d1813f", "#f6cd83"][i % 3], cx, cy, w, 1 + (i % 2));
      }
    },
    /** Earth that flies from the feet, `t` seconds after the first push. */
    clods(dot, n, x, y, t, long) {
      for (let i = 0; i < CLODS; i++) {
        const k = (t - (i / CLODS) * long * 0.7) / 0.42;
        if (k < 0 || k > 1) continue;
        const side = i % 2 ? 1 : -1;
        const far = 7 + scatter(i + n * 11) * 11;
        const high = 8 + scatter(i * 3 + n) * 12;
        const [cx, cy] = [x + side * (3 + far * k), y + (scatter(i * 5 + n) - 0.3) * 6 * k - 4 * k * (1 - k) * high];
        const w = 1 + (i % 3 ? 1 : 0);
        dot(EARTH[1], cx, cy + 1, w + 1, w);
        dot(EARTH[i % 3 ? 3 : 4], cx, cy, w, w);
      }
    },
    /** Two eyes in the dark of a door, one pair for each one who is inside. */
    eyes(dot, n, place, many, x, y, time) {
      const t = (time / 3.9 + scatter(n * 7)) % 1;
      if (t < 0.05 || (t > 0.1 && t < 0.13) || t > 0.86) return;
      const [dx, dy] = many === 1 ? [0, 0] : PAIRS[place % PAIRS.length];
      const look = t < 0.35 ? 0 : t < 0.55 ? -1 : t < 0.75 ? 1 : 0;
      for (const side of [-2, 1]) dot("#fff4c8", x + dx + side + look, y + dy, 1, 2, "glows");
    },
    /** A drop of dew goes up to who is thanked. `k` from 0 to 1. */
    offering({ dot, stamp }, n, x, from, to, k) {
      const grows = k < 0.12;
      const t = grows ? 0 : (k - 0.12) / 0.88;
      const y = from + (to - from) * t * t;
      const left = x + Math.sin(t * 9 + n) * 3 * t;
      for (let i = 1; i < 5 && !grows; i++) {
        const back = y + i * 6 + ((i * 3 + n) % 4);
        if (back < from) dot(i % 2 ? "#effcf9" : "#8fe0ff", left + ((i + n) % 3) - 1, back, 1, i < 3 ? 2 : 1, "glows");
      }
      if (grows && k < 0.06) return dot("#8fe0ff", left - 1, y - 2, 2, 2, "glows");
      stamp("drop", left, y);
      return y;
    },
    /** Light that turns around the drop of the altar. */
    halo(dot, x, y, time) {
      for (let i = 0; i < 4; i++) {
        const turn = time * 0.9 + (i * Math.PI) / 2;
        const far = 8 + Math.sin(time * 1.7 + i) * 1.5;
        const bright = Math.sin(time * 2.3 + i * 2) > 0;
        dot(bright ? "#fff4c8" : "#ffc93c", x + Math.cos(turn) * far, y + Math.sin(turn) * far * 0.5, 1, 1, "glows");
        if (density > 1 && bright)
          dot("#ffffff", x + Math.cos(turn) * far, y + Math.sin(turn) * far * 0.5, pixel, pixel, "glows");
      }
    },
  };
}
