// Paints an island, pixel by pixel: the grass, the shores, the cliffs and the rock under it. It knows nothing of the page,
// so it can also be run by Node. Borders follow the smooth fields of the map, not its tiles, so nothing looks like a grid.
import { BRAMBLES, THORNS } from "../assets/places.js";
import { at, inside, island, noise, SIZE } from "../assets/valley/map.js";
import { luck } from "../assets/village/luck.js";
import { PLAIN, WATER } from "./light.js";

/** A tile is 32 pixels wide and 16 high, and a level of the ground is 12 more. */
export const HALF = 16;
export const LOW = 8;
export const LEVEL = 12;
const TALL = 5 * LEVEL; // room above the highest tile
const UNDER = 140; // and below the lowest one
export const WIDTH = SIZE * 2 * HALF;
export const HEIGHT = TALL + SIZE * 2 * LOW + UNDER;
/** Where the middle of a tile is in the picture of the ground. */
export const spotOf = (x, y, high) => ({ x: (x - y) * HALF + WIDTH / 2, y: TALL + (x + y) * LOW + LOW - high * LEVEL });

// Every colour has a number. A picture is a list of numbers, so a season only changes what some of them mean.
const colours = [[0, 0, 0]];
const ramp = (text) => {
  const from = colours.length;
  for (const hex of text.split(" ")) colours.push([1, 3, 5].map((i) => Number.parseInt(hex.slice(i, i + 2), 16)));
  return { from, count: colours.length - from };
};
// Each ramp goes from the shade to the light, and its shade is colder than its light.
const grassFrom = colours.length;
const GRASS = {
  [BRAMBLES]: ramp("#7d4bab #9461c1 #a978d4 #bd90e2 #cfa8ee #e3c6f8"),
  [THORNS]: ramp("#96476a #b75d6a #d07a72 #e39684 #f0b098 #fcd3b8"),
  null: ramp("#a2479f #c160b8 #d97ccd #e996db #f4b0e8 #fdd2f4"),
};
const MOSS = ramp("#0f5148 #1b7559 #2f9a62 #6cc274 #a9e088");
const grassTo = colours.length;
const SAND = ramp("#b97f66 #d9a27e #eec398 #fbe0b8 #fff3da");
const SEA = ramp("#2f6ea6 #3f86b8 #57a9d0 #7cc9e0 #aee8ee #effcf9");
/** The bottom of a ford, seen through a little water, and the stones that stand in it. */
const SHOAL = ramp("#57b4cf #7fd0d4 #ade3cf #d8efc9 #effcf9");
const SLATE = ramp("#4f4468 #756a8c #978dab #b9b0c6 #dad3e2");
const ROCK = {
  left: ramp("#5e2a66 #7b3a7c #994d91 #b668a6 #d08dbb #e8b6d2"),
  right: ramp("#3a1748 #4d2059 #632c6c #7a3b7f #945093 #ad6ba7"),
};
/** The air between the eye and the far bottom of the island. */
const HAZE = ramp("#8a4f9a #b06cb4 #cf8bcb");
const INK = ramp("#4a1241").from;
const SEASON_DYE = [null, ["#8fd18a", 0.2], ["#f0a04a", 0.42], ["#ffffff", 0.62]];
/** The season does not hide whose land it is: under the same snow each of the two that hurt keeps some of its own colour. */
const LAND_DYE = [
  [GRASS[BRAMBLES], [null, ["#8fb4d8", 0.2], ["#c07a94", 0.34], ["#e9e4ff", 0.62]]],
  [GRASS[THORNS], [null, null, ["#f0a04a", 0.5], ["#ffeedd", 0.58]]],
];

/** One of the tones of a ramp. Between two of them `grain`, from 0 to 1, chooses, so the border is made of small groups. */
const tone = ({ from, count }, value, grain) => {
  const v = Math.min(count - 1.001, Math.max(0, value));
  return from + Math.floor(v) + (v - Math.floor(v) > 0.25 + grain * 0.5 ? 1 : 0);
};
/** A fixed number from 0 to 1 for each pair of whole numbers. */
const hash = (x, y) => {
  let h = Math.imul(x, 374761393) ^ Math.imul(y, 668265263);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
};
/** Tufts of grass: l is the light on a blade and d the dark at its foot. */
const TUFTS = ["..l.. l.l.l .dld. ..d..", "l...l .l.l. .ddd.", ".l. l.l ddd", "....l l..l. .l.l. .ddd."].map((t) =>
  t.split(" "),
);
const BLADES = [
  "...l... l..l..l .ll.l.l ..dldl. ..ddd..",
  ".....ll l..ll.. .ll.l.l ..ddll. ...ddd.",
  ".l... l.l.l .lldl ..dd.",
  "..l..l.. ...l.l.l ll.l.ll. ..llld.. ...ddd..",
].map((t) => t.split(" "));
/** Stones side by side: how far a point is from the border of its stone, where it is inside it, and which one it is. */
function stones(x, y) {
  const [i, j] = [Math.floor(x), Math.floor(y)];
  let [near, next, sx, sy, id] = [9, 9, 0, 0, 0];
  for (let b = j - 1; b <= j + 1; b++)
    for (let a = i - 1; a <= i + 1; a++) {
      const [dx, dy] = [x - a - 0.15 - hash(a, b) * 0.7, y - b - 0.15 - hash(a + 71, b) * 0.7];
      const far = Math.max(Math.abs(dx), Math.abs(dy)) * 0.6 + Math.hypot(dx, dy) * 0.4;
      if (far < near) [next, near, sx, sy, id] = [near, far, dx, dy, hash(a, b + 37)];
      else if (far < next) next = far;
    }
  return { edge: next - near, sx, sy, id };
}

/** The picture of an island as numbers of colours, and each column of water that falls off it. */
export function paint(map, scale = 1) {
  const HALF = 16 * scale,
    LOW = 8 * scale,
    LEVEL = 12 * scale;
  const WIDTH = SIZE * 2 * HALF,
    HEIGHT = (TALL + UNDER) * scale + SIZE * 2 * LOW;
  const index = new Uint8Array(WIDTH * HEIGHT);
  const relief = new Uint8ClampedArray(WIDTH * HEIGHT * 4);
  const falls = [];
  const roll = luck(map.seed, "paint");
  const [patch, rough, fine] = [noise(roll, 4, 2), noise(roll, 2.2, 2), noise(roll, 0.7, 1)];
  const { level, land, wet } = map;
  /** `right` and `up` are where the pixel looks at, on the screen. */
  const put = (x, y, colour, right = 0, up = 0.866, kind = PLAIN) => {
    if (x < 0 || y < 0 || x >= WIDTH || y >= HEIGHT) return;
    const i = y * WIDTH + x;
    index[i] = colour;
    relief[i * 4] = right * 127 + 128;
    relief[i * 4 + 1] = up * 127 + 128;
    relief[i * 4 + 2] = kind;
    relief[i * 4 + 3] = 255;
  };
  /** Is there water near enough to a tile for its shore to reach it? With 1, only a ford counts. */
  const near = (x, y, kind = 0) => {
    for (let b = y - 2; b <= y + 2; b++)
      for (let a = x - 2; a <= x + 2; a++) if (inside(a, b) && wet[at(a, b)] > kind) return true;
    return false;
  };
  /** How much water is around a point, from 0 to 1, as if the tiles were soft. Only what is not under `low` counts. */
  const flood = (wx, wy, low = 0) => {
    const [i, j] = [Math.floor(wx), Math.floor(wy)];
    const [u, v] = [wx - i, wy - j];
    const w = (x, y) => {
      if (!inside(x, y)) return 0;
      // Over the edge of the island the river goes on, so that it falls with its whole width.
      if (!land[at(x, y)]) return wet[at(Math.max(0, x - 1), y)] || wet[at(x, Math.max(0, y - 1))] ? 1 : 0;
      return wet[at(x, y)] && level[at(x, y)] >= low ? 1 : 0;
    };
    return (w(i, j) * (1 - u) + w(i + 1, j) * u) * (1 - v) + (w(i, j + 1) * (1 - u) + w(i + 1, j + 1) * u) * v;
  };
  const kind = (wx, wy) => {
    // The border between two lands is made of tufts.
    const s = map.lean(wx, wy) + (hash(Math.floor(wx * 9), Math.floor(wy * 9)) - 0.5) * 0.3;
    const near = Math.hypot(wx - map.home.x, wy - map.home.y) < 3.2;
    return near || Math.abs(s) < 1 ? null : s < 0 ? BRAMBLES : THORNS;
  };
  /** How shallow the water is at a point, from 0 to 1: a ford begins and ends little by little. */
  const shallow = (wx, wy, own) => {
    const [i, j] = [Math.floor(wx), Math.floor(wy)];
    const [u, v] = [wx - i, wy - j];
    const w = (x, y) => (inside(x, y) && wet[at(x, y)] ? (wet[at(x, y)] === 2 ? 1 : 0) : own);
    return (w(i, j) * (1 - u) + w(i + 1, j) * u) * (1 - v) + (w(i, j + 1) * (1 - u) + w(i + 1, j + 1) * u) * v;
  };
  /** The stones of a ford, two or three in a tile: the colour and the relief of one at a point, or null. They are flat
   * enough to step on, and stand a little out of the water. */
  const stepping = (wx, wy, dark) => {
    const [i, j] = [Math.floor(wx * 2 + 1), Math.floor(wy * 2 + 1)];
    const id = hash(i + 5, j + 3);
    if (id < 0.3) return null;
    const [du, dv] = [(wx * 2 + 1 - i - 0.5) / 2, (wy * 2 + 1 - j - 0.5) / 2];
    const [sx, sy] = [(du - dv) * 16 - (hash(i, j) - 0.5) * 6, (du + dv) * 8 - (hash(j, i) - 0.5) * 3];
    const wide = 2.4 + id * 1.9;
    const on = Math.hypot(sx / wide, (sy + 0.9) / (wide * 0.56));
    if (on < 1) return [tone(SLATE, 2.9 - sx * 0.25 - sy * 0.4 - (dark ? 1.2 : 0), 0.5), sx * 0.08, 0.84];
    if (Math.hypot(sx / wide, (sy - 0.7) / (wide * 0.56)) < 1) return [SLATE.from + (dark ? 0 : 1), sx * 0.1, 0.2];
    if (Math.hypot(sx / (wide + 1.1), (sy - 0.7) / (wide * 0.56 + 0.8)) < 1)
      return [SEA.from + (dark ? 4 : 5), 0, 0.866];
    return null;
  };
  const highOf = (x, y) => (inside(x, y) && land[at(x, y)] ? level[at(x, y)] : null);
  /** The sun is on the left. What stands higher on that side throws its shade here. */
  const shaded = (wx, wy, here) => {
    for (let s = 0.08; s < 0.95; s += 0.11) {
      const high = highOf(Math.round(wx - 0.35 * s), Math.round(wy + s));
      if (high !== null && high > here + s * 2.6) return true;
    }
    return false;
  };

  /** One pixel of rock. `along` and `down` are on the wall, and `deep` is from 0 at the top to 1 at the end. */
  let bulge = [0, 0];
  function rock(right, px, py, down, deep, outer) {
    const grain = hash(px >> 1, py);
    px /= scale;
    py /= scale;
    down /= scale;
    const size = (outer ? 15 : 9) * (scale > 1 ? 0.85 : 1);
    const along = px / size;
    const s = stones(along + (rough(px / 20, py / 20) - 0.5) * 0.7, (py + (right ? px : -px) / 2) / (size * 0.62));
    const joint = scale > 1 ? 0.055 : 0.09;
    bulge = s.edge < joint ? [0, 0] : [s.sx * 0.9, -s.sy * 0.9];
    if (s.edge < joint) return tone(right ? ROCK.right : ROCK.left, 0.3, grain);
    // Each stone is a little round: light comes from the left and from above.
    let light = 2.5 + (s.id - 0.5) * 1.7 - s.sx * 1.5 - s.sy * 2.1;
    if (scale > 1 && s.edge < 0.154) light += s.sy + s.sx * 0.5 < 0 ? 1.1 : -0.8;
    if (down < 7) light -= (7 - down) * 0.28;
    if (outer) light += (rough(px / 26, 4) - 0.5) * 2.6 - Math.max(0, deep - 0.35) * 2.2;
    // Far down, stone after stone is lost in the air.
    if (outer && deep > 0.6 + s.id * 0.3) return tone(HAZE, 0.9 - s.sy * 1.6 - s.sx + (right ? -0.5 : 0.3), 0.5);
    return tone(right ? ROCK.right : ROCK.left, light, grain);
  }

  for (let sum = 0; sum < SIZE * 2 - 1; sum++)
    for (let x = Math.max(0, sum - SIZE + 1); x <= Math.min(SIZE - 1, sum); x++) {
      const y = sum - x;
      const here = highOf(x, y);
      if (here === null) continue;
      const river = wet[at(x, y)];
      const c = spotOf(x, y, here);
      c.x *= scale;
      c.y *= scale;
      const [backX, backY] = [highOf(x - 1, y), highOf(x, y - 1)];
      const [frontX, frontY] = [highOf(x + 1, y), highOf(x, y + 1)];
      // The two walls in front of the tile, down to the next one or to the rock under the island.
      for (let col = -HALF; col < HALF; col++) {
        const right = col >= 0;
        const next = right ? frontX : frontY;
        if (next !== null && next >= here) continue;
        const outer = next === null;
        const top = c.y + LOW - Math.floor(Math.abs(col + 0.5) / 2);
        const px = c.x + col;
        let deep = outer ? 0 : (here - next) * LEVEL;
        const across = px / scale;
        const edge = 1 - ((px - WIDTH / 2) / (WIDTH * 0.47)) ** 2;
        if (outer)
          deep =
            scale *
            (here * 12 +
              14 +
              Math.sqrt(Math.max(0, edge)) * 50 +
              (rough(across / 17, 3) - 0.5) * 74 +
              (fine(across / 6, 9) - 0.5) * 18);
        const pours = river && (outer || wet[right ? at(x + 1, y) : at(x, y + 1)]);
        if (pours && outer) falls.push({ x: across, y: top / scale, deep: Math.floor(deep * 0.9) / scale });
        const side = kind(x + (right ? 0.5 : col / HALF / 2 + 0.25), y + (right ? 0.25 - col / HALF / 2 : 0.5));
        const lip =
          2 * scale + Math.floor(hash(px, here * 7 + 2) * 2.6 * scale) + (fine(across / 4, here) > 0.6 ? 2 * scale : 0);
        const vine =
          outer && side !== THORNS && fine(across / 3.1, 21) > 0.69 ? (10 + hash(across >> 1, 5) * 26) * scale : 0;
        for (let d = 0; d < deep; d++) {
          const py = top + d;
          const wall = (colour, [a, b] = [0, 0]) =>
            put(px, py, colour, (right ? 0.68 : -0.68) + a * 0.6, -0.3 + b * 0.8);
          if (pours) {
            const streak =
              fine(across / 2.2, d / (26 * scale) + here) * 4 + (d < 2 * scale ? 2.4 : 0) + 0.6 + (right ? -0.5 : 0.3);
            wall(
              outer && d > deep * 0.8 && hash(px, d) < (d / deep - 0.8) * 4
                ? HAZE.from + 2
                : tone(SEA, streak, hash(px, d >> 2)),
            );
          } else if (d < lip)
            wall(tone(GRASS[side], (right ? 1.1 : 2.5) + (d === 0 ? 1.6 : 0) - (d === lip - 1 ? 1.2 : 0), 0.5));
          else if (d < vine)
            wall(
              tone(
                MOSS,
                (right ? 0.6 : 1.9) + Math.sin((d * 1.1) / scale + across) * 0.9 - (d > vine - 2 ? 1 : 0),
                0.5,
              ),
            );
          else if (d === lip || d === lip + 1) wall((right ? ROCK.right : ROCK.left).from);
          else {
            const colour = rock(right, px, py, d - lip, d / deep, outer);
            wall(colour, bulge);
          }
        }
      }
      // The top. What goes down behind it cannot be seen, so a line says where it ends.
      const drops = [backX !== null && backX < here, backY !== null && backY < here];
      const soaked = near(x, y);
      const forded = river && near(x, y, 1);
      for (let row = -LOW; row < LOW; row++) {
        const half = row < 0 ? 2 * (row + LOW + 1) : 2 * (LOW - row);
        for (let col = -half; col < half; col++) {
          const [a, b] = [(col + 0.5) / HALF, (row + 0.5) / LOW];
          const [u, v] = [(a + b) / 2, (b - a) / 2]; // from -0.5 to 0.5 inside the tile
          const [wx, wy] = [x + u, y + v];
          const [px, py] = [c.x + col, c.y + row];
          const grain = hash(px >> 1, py);
          const dark = shaded(wx, wy, here);
          // A wall at the back keeps the light away from its foot.
          const corner = Math.max(
            backX !== null && backX > here ? 1 - (u + 0.5) * 3.4 : 0,
            backY !== null && backY > here ? 1 - (v + 0.5) * 3.4 : 0,
            0,
          );
          const rim = row < 0 ? Math.min(drops[0] ? col + half : 99, drops[1] ? half - 1 - col : 99) >> 1 : 99;
          if (rim < scale) {
            put(px, py, river ? SEA.from + 4 : ROCK.right.from + 1, 0, 0.6, river ? WATER : PLAIN);
            continue;
          }
          const curl = soaked ? (fine(wx * 1.6, wy * 1.6) - 0.5) * 0.28 : 0;
          // A beach is as high as its water. On a bank that stands over it there is only greener grass.
          const shore = soaked ? flood(wx, wy, river ? 0 : here) + curl : 0;
          if (river && shore > 0.5) {
            const wave = stones(wx * 2.1 + fine(wx, wy) * 0.8, wy * 2.1 + fine(wy, wx) * 0.8);
            const depth = Math.min(1, (shore - 0.5) * 2.3);
            const ford = forded ? shallow(wx, wy, river - 1) : 0;
            const shoal = ford && ford + (curl + (patch(wx * 2.4, wy * 2.4) - 0.5) * 0.7) * Math.min(1, ford * 2);
            if (shoal > 0.5) {
              const stone = river === 2 && shore > 0.56 ? stepping(wx, wy, dark) : null;
              if (stone) put(px, py, ...stone);
              else {
                const sand = 2.2 - depth * 0.5 + (patch(wx * 2, wy * 2) - 0.5) * 1.6 + (wave.edge < 0.07 ? 1.2 : 0);
                put(
                  px,
                  py,
                  tone(SHOAL, (shore < 0.55 ? 4 : sand) - (dark ? 1.1 : 0) - corner * 0.8, grain),
                  0,
                  0.866,
                  WATER,
                );
              }
              continue;
            }
            let light = 2.3 - depth * 1.5 + ford * 1.6 + (patch(wx * 1.5, wy * 1.5) - 0.5) * 1.2;
            if (shore < 0.55) light = 4.6;
            else if (shore > 0.58 && shore < 0.61 && grain > 0.3) light = 3.9;
            else if (wave.edge < 0.07) light += 0.9;
            const ripple = scale > 1 ? fine(px / (6 * scale), py / (1.8 * scale)) - 0.5 : 0;
            if (ripple > 0.32) light += 0.82;
            put(
              px,
              py,
              tone(SEA, light - (dark ? 1.1 : 0) - corner * 0.8, grain),
              ripple * 0.26,
              0.866 - ripple * 0.19,
              WATER,
            );
            continue;
          }
          if (river || shore > 0.3) {
            const damp = river && shore > 0.43;
            if (scale > 1) {
              const pebble = stones(px / (4 * scale), py / (2.6 * scale));
              if (pebble.id > 0.68 && Math.hypot(pebble.sx, pebble.sy) < 0.25) {
                put(px, py, tone(SAND, 2.2 - pebble.sy * 7 - pebble.sx * 5, grain), pebble.sx, 0.72 - pebble.sy);
                continue;
              }
            }
            put(
              px,
              py,
              tone(SAND, (damp ? 0.6 : 2.7) + (patch(wx * 2, wy * 2) - 0.5) * 2 - (dark ? 1.3 : 0) - corner, grain),
            );
            continue;
          }
          const lush = soaked && flood(wx, wy) + curl > 0.34 + grain * 0.1;
          const tones = lush ? MOSS : GRASS[kind(wx, wy)];
          // The ground is not flat: it has low waves, and the side that looks at the sun is lighter.
          const wave = (patch(wx, wy) - patch(wx - 0.18, wy + 0.5)) * 7;
          let light = 2.75 + wave + (patch(wx * 0.5 + 9, wy * 0.5) - 0.5) * 1.7;
          // Tufts of grass, each of a few pixels: light on the blades and a dark foot.
          const gap = scale === 1 ? 10 : 7 + 4 * scale,
            high = scale === 1 ? 7 : 5 + 3 * scale;
          const [ti, tj] = [Math.floor(px / gap), Math.floor(py / high)];
          const seed = hash(ti + 31, tj);
          if (seed < 0.12 + patch(wx + 20, wy) * 0.75) {
            const [tx, ty] = [
              px - ti * gap - Math.floor(hash(ti, tj) * 6),
              py - tj * high - Math.floor(hash(tj, ti) * 4),
            ];
            const tuft = scale === 1 || seed < 0.18 ? TUFTS : BLADES;
            const blade = tuft[Math.floor(hash(ti, tj + 9) * tuft.length)][ty]?.[tx];
            if (blade === "l") light += 1.3;
            else if (blade === "d") light -= 1.2;
          }
          if (scale > 1) light += (fine(wx * 4, wy * 4) - 0.5) * 0.66;
          light -= corner * 1.7 + (dark ? 1.5 : 0);
          // The edges: the left one takes the light, the right one turns away from it.
          const ends = (next, k) => (next === null || next < here ? k : -1);
          if (ends(frontY, v) > 0.43) light = Math.max(light + 1.2, 4.3);
          else if (ends(frontX, u) > 0.44) light += 0.9;
          else if (ends(frontX, u) > 0.34 || ends(frontY, v) > 0.34) light += 0.25;
          if (rim < 2 * scale) light += 1.3;
          const slope = ends(frontY, v) > 0.4 ? -0.4 : ends(frontX, u) > 0.4 ? 0.4 : wave * -0.16 + (grain - 0.5) * 0.1;
          put(px, py, tone(tones, light, grain), slope, 0.84 - Math.abs(slope) * 0.3);
        }
      }
    }
  // A line of ink around the whole island.
  const line = [];
  for (let i = WIDTH; i < index.length - WIDTH; i++)
    if (!index[i] && (index[i - 1] || index[i + 1] || index[i - WIDTH] || index[i + WIDTH])) line.push(i);
  for (const i of line) index[i] = INK;
  return { index, relief, falls };
}

const mix = (colour, [hex, part]) =>
  colour.map((v, i) => v + (Number.parseInt(hex.slice(1 + i * 2, 3 + i * 2), 16) - v) * part);
/** A colour of a leaf or of the grass in a season. */
export const dyed = (colour, season) => (SEASON_DYE[season] ? mix(colour, SEASON_DYE[season]).map(Math.round) : colour);
/** The pixels of a picture in one of the four seasons. */
export function pixels({ index }, season) {
  const own = colours.map((c, i) => {
    if (i < grassFrom || i >= grassTo) return c;
    const dye = LAND_DYE.find(([{ from, count }]) => i >= from && i < from + count)?.[1][season];
    return dye ? mix(c, dye).map(Math.round) : dyed(c, season);
  });
  // In memory a pixel is alpha, blue, green and red.
  const words = Uint32Array.from(own, ([r, g, b], i) => (i ? (255 << 24) | (b << 16) | (g << 8) | r : 0));
  const out = new Uint32Array(index.length);
  for (let i = 0; i < index.length; i++) out[i] = words[index[i]];
  return new Uint8ClampedArray(out.buffer);
}

// A seed, unlike a map with its noise functions, can travel to a worker.
if (typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope) {
  self.onmessage = ({ data: { seed, density } }) => {
    const { index, relief, falls } = paint(island(seed), density);
    // The season may have turned while the cliffs were being painted.
    self.onmessage = async ({ data: season }) => {
      const image = (data) => createImageBitmap(new ImageData(data, WIDTH * density, HEIGHT * density));
      try {
        const [land, first] = await Promise.all([image(relief), image(pixels({ index }, season))]);
        self.postMessage({ index, falls, land, first, season }, [index.buffer, land, first]);
      } catch {
        self.postMessage({ index, falls, relief }, [index.buffer, relief.buffer]);
      }
    };
    self.postMessage(null);
  };
}

const originals = new WeakMap();
export function terrain(map, density, season) {
  if (density === 1) {
    if (!originals.has(map)) originals.set(map, paint(map));
    return originals.get(map);
  }
  return new Promise((resolve, reject) => {
    const worker = new Worker(import.meta.url, { type: "module" });
    worker.onmessage = ({ data }) => {
      if (!data) return worker.postMessage(season());
      worker.terminate();
      resolve(data);
    };
    worker.onerror = (event) => {
      worker.terminate();
      reject(new Error(event.message || "Terrain worker failed"));
    };
    worker.postMessage({ seed: map.seed, density });
  });
}

/** The sand between four roads that touch, so that a wide road is a square and not a ladder: its pixels and its relief, for
 * a place half as large as a tile. The tones are those of a road (see sheet.js). */
export function plaza(density) {
  const [wide, high] = [HALF * density, LOW * density];
  const made = [new ImageData(wide, high), new ImageData(wide, high)];
  for (let y = 0; y < high; y++)
    for (let x = 0; x < wide; x++) {
      const [a, b] = [Math.abs(x + 0.5 - wide / 2) / (wide / 2), Math.abs(y + 0.5 - high / 2) / (high / 2)];
      if (a + b > 1) continue;
      const grain = hash(x + 3, y + 11);
      const sand = grain < 0.12 ? [233, 193, 147, 255] : grain > 0.93 ? [255, 244, 220, 255] : [251, 224, 184, 255];
      made[0].data.set(sand, (x + y * wide) * 4);
      made[1].data.set([128, 238, PLAIN, 255], (x + y * wide) * 4);
    }
  return made;
}

/** What is on the island from the start, and is only there to be seen: { name, x, y, tile }, where x and y are not always the
 * middle of a tile. What people build takes its place. */
export function dress(map) {
  const roll = luck(map.seed, "dress");
  const clump = noise(roll, 4, 2);
  const found = [];
  const used = new Set();
  const clear = [...map.stones, map.gate, map.mill, map.boat, map.landing];
  const key = (x, y) => `${x} ${y}`;
  const far = (x, y) => Math.hypot(x - map.home.x, y - map.home.y);
  const free = (x, y) =>
    map.ground(x, y) && !used.has(key(x, y)) && clear.every((p) => Math.abs(p.x - x) + Math.abs(p.y - y) > 1);
  const put = (name, x, y, dx = 0, dy = 0) => {
    used.add(key(x, y));
    found.push({ name, x: x + dx, y: y + dy, tile: key(x, y) });
  };
  const tiles = Array.from({ length: SIZE * SIZE }, (_, i) => ({ x: i % SIZE, y: Math.floor(i / SIZE), dice: roll() }));
  const shuffled = tiles.toSorted((a, b) => a.dice - b.dice);
  /** Some of a thing, where `fits` says, and never two of them together. */
  const some = (name, many, apart, fits) => {
    const own = [];
    for (const { x, y } of shuffled) {
      if (own.length === many) break;
      if (!free(x, y) || !fits(x, y) || own.some((p) => Math.hypot(p.x - x, p.y - y) < apart)) continue;
      own.push({ x, y });
      put(typeof name === "string" ? name : name(own.length - 1), x, y);
    }
  };
  const dry = (x, y) => !map.water(x, y) && !map.moist(x, y);
  const middle = (x, y) => dry(x, y) && map.side(x, y) === null;
  const open = (x, y) => [-1, 0, 1].every((a) => [-1, 0, 1].every((b) => map.water(x + a, y + b) === 1));
  // The home of everyone: a small square under the apple tree. The lanterns stand where they hide nobody.
  for (const [name, dx, dy] of [
    ["lantern", -3, 1],
    ["lantern", 3, -2],
    ["lantern", 0, 4],
    ["nest", 2, 2],
    ["dew", -2, 3],
    ["sunstone", 3, 1],
    ["bloom0", -2, -1],
    ["bloom1", 1, -2],
  ])
    if (free(map.home.x + dx, map.home.y + dy) && !map.water(map.home.x + dx, map.home.y + dy))
      put(name, map.home.x + dx, map.home.y + dy);
  // The pantry stands where the crown of the tree does not hide it: beside the sunstone, or else on the left.
  const level = map.high(map.home.x, map.home.y);
  const larder = [4, -3, -4].find((dx) => {
    const x = map.home.x + dx;
    return free(x, map.home.y) && !map.water(x, map.home.y) && map.high(x, map.home.y) === level;
  });
  if (larder) put("pantry", map.home.x + larder, map.home.y);
  // Nothing grows beside what is used, nor in front of the door of the mill.
  const inUse = [map.mill, ...found.filter((s) => /nest|dew|sunstone|pantry/.test(s.name))];
  const crowded = (x, y) => inUse.some((p) => Math.max(Math.abs(x - p.x), Math.abs(y - p.y)) <= 1);
  // Nor does a tree stand between the eye and the gate or the boat.
  const before = (places, x, y) => places.some((p) => x > p.x && y > p.y && x - p.x + y - p.y < 4);
  const hides = (x, y) => before([map.gate, map.boat], x, y);
  some("cairn", 1, 1, (x, y) => middle(x, y) && Math.hypot(x - map.gate.x, y - map.gate.y) < 3.5);
  some("leaves", 4, 1.5, (x, y) => middle(x, y) && Math.hypot(map.mill.x - x, map.mill.y - y) < 3.3);
  // The other lanterns light what the first three do not, and none of them stands over the pool.
  const lit = found.filter((s) => s.name === "lantern");
  const unlit = (x, y) =>
    lit.every((p) => Math.hypot(p.x - x, p.y - y) >= 4.5) &&
    !crowded(x, y) &&
    !before([map.gate, map.boat, ...map.stones], x, y);
  some("lantern", 4, 5, (x, y) => middle(x, y) && far(x, y) > 4 && far(x, y) < 10 && unlit(x, y));
  some(
    (i) => `ruin${i % 3}`,
    6,
    6,
    (x, y) => dry(x, y) && map.side(x, y) !== null && far(x, y) > 7,
  );
  some(
    (i) => `glow${i % 2}`,
    9,
    4,
    (x, y) => dry(x, y) && map.side(x, y) === BRAMBLES && far(x, y) > 5,
  );
  some(
    (i) => `mushroom${i % 2}`,
    7,
    4,
    (x, y) => dry(x, y) && map.side(x, y) !== THORNS && far(x, y) > 5,
  );
  some(
    (i) => ["stump", "log"][i % 2],
    6,
    5,
    (x, y) => dry(x, y) && map.side(x, y) !== BRAMBLES && far(x, y) > 5,
  );
  some(
    (i) => `lily${i % 2}`,
    7,
    1.5,
    (x, y) => map.water(x, y) === 1 && !open(x, y),
  );
  for (const { x, y } of tiles) {
    const [dice, which, dx, dy] = [roll(), roll(), (roll() - 0.5) * 0.5, (roll() - 0.5) * 0.5];
    if (!free(x, y) || map.water(x, y) || far(x, y) < 3 || crowded(x, y)) continue;
    const any = (name, n) => name + Math.floor(which * n);
    const [thick, side, high] = [clump(x, y), map.side(x, y), map.high(x, y)];
    let name = null;
    if (map.moist(x, y))
      name = dice < 0.3 ? any("reed", 2) : dice < 0.42 ? any("rock", 3) : dice < 0.55 ? any("grass", 2) : null;
    else if (side === BRAMBLES) {
      if (high > 2 && dice < 0.3) name = any("pine", 3);
      else
        name =
          dice < (thick > 0.5 ? 0.5 : 0.1)
            ? any("bramble", 3)
            : dice > 0.9
              ? "flower2"
              : dice > 0.78
                ? any("grass", 2)
                : null;
    } else if (side === THORNS)
      name = dice < (thick > 0.5 ? 0.36 : 0.08) ? any("thorn", 3) : dice > 0.93 ? any("rock", 3) : null;
    else if (thick > 0.56 && far(x, y) > 5) name = dice > 0.55 ? null : high > 2 ? any("pine", 3) : any("oak", 4);
    else name = dice < 0.16 ? any("flower", 3) : dice < 0.38 ? any("grass", 2) : null;
    if (name && !(/oak|pine|bramble|thorn/.test(name) && hides(x, y))) put(name, x, y, dx, dy);
  }
  return found;
}
