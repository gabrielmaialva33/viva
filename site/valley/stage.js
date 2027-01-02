// The isometric picture. It reads the state and keeps only what the eye needs: where each one stands and what floats.
// Everything is drawn twice, in colours and in relief, and light.js turns both into what is seen.
import { BRAMBLES, THORNS } from "../assets/places.js";
import * as art from "../assets/sprites.js";
import { inside, SIZE } from "../assets/valley/map.js";
import { COST, DIVE, LEAVES, PANTRY, REACH, SAIL, SEASON, SEASONS, SEEN } from "../assets/valley/rules.js";
import { lightOf } from "../assets/valley/sign.js"; // trials
import { belief, isLit, isOld } from "../assets/valley/valley.js";
import { ART } from "./art.js";
import { wardrobe, dress as wear } from "./coat.js";
import { create as drama } from "./drama.js"; // society
import { attempt, create as effects } from "./effects.js";
import { create as faces, stand as poise } from "./face.js";
import { dress, HALF, HEIGHT, LEVEL, LOW, pixels, plaza, spotOf, terrain, WIDTH } from "./ground.js";
import { FILLS, create as life, puffs, SHATTERS, STEPS, traces } from "./life.js";
import { hour, LAMPS, create as lighting, pencil } from "./light.js";
import { BOWS, DIG, pose, RISE, STARTLE } from "./pose.js";
import { asCanvas, FLAT, GROUND_UP, HOUSES, LIT, NEXT, scatter, sheet } from "./sheet.js";

const { COLORS: C, INK } = art;
export const CLOUD = 62; // how high a cloud floats
const FLOOR = 16;
/** How long the boat is seen in the sky on each way. */
const FLIGHT = 80;
/** Where people stand in front of the apple tree and of a house, in tiles from its middle. */
const AROUND = Array.from({ length: 12 }, (_, i) => {
  const turn = Math.PI / 4 + ((i - 5.5) / 5.5) * 2;
  const far = i % 2 ? 2.15 : 1.4;
  return [Math.cos(turn) * far, Math.sin(turn) * far];
});
const DOOR = [
  [0.62, 0.02],
  [0.02, 0.62],
  [0.56, 0.56],
];

const SWAYS = /oak|pine|bramble|flower|grass|reed|bloom/;
/** Where the far islands are, in sizes of this one from its middle, and how much they stay behind. */
const ISLES = [
  [-0.62, -0.3, 0.55],
  [0.58, -0.42, 0.62],
  [0.66, 0.34, 0.4],
  [-0.7, 0.42, 0.45],
  [0.12, -0.72, 0.68],
  [-0.2, 0.78, 0.35],
];
/** The middle of the blades of the mill, from its foot. */
const HUB = [-5, 44];
/** The door of each house, and the small hole at the top where the warm air leaves. */
const DOORS = [
  [-1, 0],
  [1, -1],
  [0, -1],
  [-1, -1],
  [-2, 0],
];
const VENTS = [
  [-3, -38],
  [2, -36],
  [0, -30],
  [2, -39],
  [7, -42],
];
/** The round glass of the pantry: its middle over the foot, and half of its size. */
const GLASS = [7, 6];
/** Where someone stands or sits to use a thing, from its foot, in pixels, and when. */
const USES = {
  nest: [
    [-7, -3],
    [7, -3],
    [0, 3],
  ],
  dew: [[-13, 3, "day"]],
  pantry: [[12, 4, "day"]],
  sunstone: [
    [-14, 1, "night"],
    [14, 2, "night"],
    [0, 8, "night"],
  ],
};
/** How fast someone goes to a thing nearby, in pixels each second. */
const AMBLE = 24;
const WARM = [1, 0.72, 0.36];
const BLAZE = [1, 0.5, 0.2];
/** How near the hand has to be, in pixels, for who hates or worships the player to answer it. Fire and stones are seen from
 * farther. */
const NEAR = 60;
const FAR = 84;
/** How fast someone runs for their life, in pixels each second. */
const RUN = 150;
/** The ground under each one in the layer of faith. */
const FAITHS = { worships: "#ffb52e", trusts: "#ffe9a6", doubts: "#dc8490", hates: "#8a1230" };
/** How long the dew of a prayer takes to go up, and when it leaves. */
const RISES = 2.1;
const SPILLS = 0.9;
/** How many have to worship before they pile stones for the one that they worship. */
const FLOCK = 3;
const DEW = [0.5, 0.9, 1];
/** The face of who is drawn before any soul was read, in the film: eyes open, or not yet. */
const quiet = {
  left: "open",
  right: "open",
  brows: ["", ""],
  mouth: "line",
  blush: 1,
  tear: 0,
  sweat: 0,
  gx: 0,
  gy: 0,
};
const PLAIN_FACE = { AWAKE: quiet, BLINK: { ...quiet, left: "shut", right: "shut" } };
/** The mouth of each vowel in a song. */
const SUNG = { a: "gasp", e: "beam", i: "beam", o: "o", u: "o", m: "shy" };
/** Where a sign can stand, from its place over a head, so that it covers nobody: the first free one. */
const ROOMS = [
  [0, 0],
  [0, -8],
  [-10, -4],
  [10, -4],
  [0, -17],
  [-11, -14],
  [11, -14],
];
/** The flower of the golden season, from the foot of the apple tree, and the light of that season. */
const CROWN = [-3, -33];
const PLENTY = {
  all: [0.69, 0.7, 0.6],
  sun: [0.5, 0.49, 0.2],
  top: [1, 0.8, 0.56],
  low: [1, 0.9, 0.64],
  cloud: [1, 0.96, 0.82],
};
const GOLDEN = [1, 0.8, 0.35];
/** Other places for a hole inside its tile, in pixels, when something already stands in the middle of it. */
const HOLLOWS = [
  [0, 0],
  [0, 4],
  [-7, 2],
  [7, 2],
  [-8, -1],
  [8, -1],
  [0, -4],
  [0, 8],
  [-13, 4],
  [13, 4],
];
/** The rows of a small star: from where, how wide, and how far down. */
const STAR = [
  [3, 1, 0],
  [3, 1, 1],
  [0, 7, 2],
  [1, 5, 3],
  [1, 5, 4],
  [1, 2, 5],
  [4, 2, 5],
  [1, 1, 6],
  [5, 1, 6],
];
/** How long a rock takes to come down, and how long the eye follows someone who died. */
const DROP = 0.32;
const LEAVING = 2;
/** How long blood stays on the ground, in seconds of the valley. */
const STAYS = 1500;
/** Where the golden fruit and the serpent hang, from the foot of the apple tree. */
const FRUIT = [-12, -31];
const SERPENT = [17, -27];
const VIOLET = [0.66, 0.4, 1];
/** The two steps of a body that goes through a door. */
const SLIPS = [
  { tall: 1, wide: -2 },
  { tall: -1, wide: -4, sunk: 2 },
];

/** A rock lies where it fell for a moment, and then it breaks: the end of it, in the same measure as `t` of a rock. */
const LIES = 1 + 0.2 / DROP;
/** Seconds: an apple falls from the hand to a head, and is eaten there. A thing that was built comes out of the ground. */
const FALLS = 0.3;
const EATEN = 1.35;
const SPROUTS = 0.3;
/** Seconds that a rain or a cloud needs to begin and to go, and a soul before it leaves a body. */
const GATHERS = 0.9;
const FAINTS = 0.8;
const SOUL = { crushed: 0.5, burned: 0.45 };
/** The light of now. Each season has one long day, and the first one starts in the morning. */
export const light = (state) => hour((state.now / SEASON + 0.08) % 1);
/** The same light in the golden season: a low sun all day long, and a warmer night. */
function gild(now, gold) {
  if (!gold) return now;
  const k = gold * (1 - now.night * 0.8);
  const mix = (a, b) => a.map((v, i) => v + (b[i] - v) * k);
  const low = mix(now.from, [Math.sign(now.from[0] || 1) * 0.84, 0.3, 0.45]);
  const long = Math.hypot(...low);
  return {
    ...now,
    ...Object.fromEntries(Object.entries(PLENTY).map(([key, colour]) => [key, mix(now[key], colour)])),
    from: now.moon ? now.from : low.map((v) => v / long),
  };
}

// A change of density keeps the motion of the island, not its canvases.
const playing = new WeakMap();

export async function create(canvas, map, density = 1) {
  if (![1, 2, 3].includes(density)) throw new RangeError("Invalid density");
  const previous = playing.get(canvas);
  const motion =
    previous?.map === map
      ? previous.motion
      : {
          feet: new Map(),
          clouds: [],
          floats: [],
          rocks: [],
          gone: [],
          stains: [],
          falls: [],
          crows: new Map(),
          holes: new Map(),
          gift: null,
          altar: undefined,
          ship: null,
          season: 0,
        };
  const { feet } = motion;
  const [painted, pictures] = await Promise.all([
    terrain(map, density, () => motion.season),
    sheet(density, motion.season),
  ]);
  const { ART: sprites, SHADE, bumps, signs, flat, young, old, round, roads, sheets, season: foliage } = pictures;
  const coat = wardrobe({ young, old, round, density });
  const calmly = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const fx = effects({ density, still: calmly });
  const trace = traces(density, GROUND_UP, LIT);
  const spirits = faces({ calm: matchMedia("(prefers-reduced-motion: reduce)").matches });
  const smoke = puffs(density);
  const raster = (v) => Math.round(v * density);
  const snap = (v) => raster(v) / density;
  const pixel = 1 / density;
  const lightingPass = lighting(canvas, density);
  const shine = lightingPass?.shine;
  // Two pictures of the graphics card, or two canvases: see `PENS` in light.js.
  const [scene, bump] = lightingPass?.surfaces ?? [0, 1].map(() => document.createElement("canvas"));
  const [pen, deep] = [pencil(scene), pencil(bump)];
  const [spots, tints] = [new Float32Array(LAMPS * 4), new Float32Array(LAMPS * 3)];

  const { falls, index } = painted;
  const image = (data) => asCanvas(new ImageData(data, WIDTH * density, HEIGHT * density));
  const land = painted.land ?? image(painted.relief);
  const grounds = [];
  const ground = (i) => (grounds[i] ??= image(pixels({ index }, i)));
  if (painted.first) grounds[painted.season] = painted.first;
  ground(motion.season);
  let leaves = foliage(motion.season);
  const plain = shine ? null : canvas.getContext("2d");
  if (!shine) Object.assign(bump, { width: 1, height: 1 });
  const current = { map, motion };
  playing.set(canvas, current);
  const water = [];
  const bounds = { left: WIDTH, right: 0, top: HEIGHT, bottom: 0 };
  for (let y = 0; y < SIZE; y++)
    for (let x = 0; x < SIZE; x++) {
      if (!map.ground(x, y)) continue;
      const p = spotOf(x, y, map.high(x, y));
      bounds.left = Math.min(bounds.left, p.x - HALF);
      bounds.right = Math.max(bounds.right, p.x + HALF);
      bounds.top = Math.min(bounds.top, p.y - LOW);
      bounds.bottom = Math.max(bounds.bottom, p.y + LOW);
      if (!map.water(x, y)) continue;
      const calm = [-1, 0, 1].every((a) => [-1, 0, 1].every((b) => map.water(x + a, y + b) === 1));
      water.push({ ...p, tx: x, ty: y, id: water.length, calm });
    }

  /** The level of the ground at any point: between two tiles it changes little by little. */
  function level(x, y) {
    const [i, j] = [Math.floor(x), Math.floor(y)];
    const [u, v] = [x - i, y - j];
    if (!u && !v) return map.high(i, j);
    const near = map.high(Math.round(x), Math.round(y));
    const h = (a, b) => (map.ground(a, b) ? map.high(a, b) : near);
    const top = h(i, j) * (1 - u) + h(i + 1, j) * u;
    return top * (1 - v) + (h(i, j + 1) * (1 - u) + h(i + 1, j + 1) * u) * v;
  }
  /** From tiles to picture. The point is the middle of the tile. */
  const project = (x, y) => spotOf(x, y, level(x, y));
  /** The tile under a point of the picture, or null. What is high hides what is behind it. */
  function tileAt(p) {
    for (let high = 4; high >= 0; high--) {
      const zero = spotOf(0, 0, high);
      const [a, b] = [(p.x - zero.x) / HALF, (p.y - zero.y + LOW) / LOW];
      const [x, y] = [Math.floor((a + b) / 2), Math.floor((b - a) / 2)];
      if (map.ground(x, y) && map.high(x, y) === high) return { x, y };
    }
    return null;
  }
  /** A point on the face of a step, where no tile is: the ground at its foot, or null at the edge of the island, where there
   * is only air under the face. */
  function footOf(p) {
    const tall = 4 * LEVEL + LOW;
    const to = (way) => {
      for (let y = 1; y <= tall; y++) {
        const t = tileAt({ x: p.x, y: p.y + way * y });
        if (t) return t;
      }
      return null;
    };
    return to(-1) && to(1);
  }
  /** society: how far in front a point of the ground is, or null over the water. */
  function depthAt(x, y) {
    const t = tileAt({ x, y });
    return t && !map.water(t.x, t.y) ? t.x + t.y + (y - project(t.x, t.y).y) / LOW : null;
  }
  const scenery = dress(map)
    .filter((s) => ART[s.name])
    .map((s) => ({
      ...s,
      p: project(s.x, s.y),
      sways: SWAYS.test(s.name),
      tall: /oak|pine|bramble|dead|thorn|bush|reed|rock/.test(s.name),
    }));
  const alive = life({ water, falls, bounds, scenery, project, density, motion });

  /** The part of the picture that the canvas shows. An order for what is outside shows nothing and costs the same. */
  let [west, north, east, south] = [0, 0, 0, 0];
  const outside = (x, y, w, h) => x >= east || y >= south || x + w <= west || y + h <= north;

  /** One thing of the sheet. `bend` moves its top, `dark` puts its lights out, and `flip` turns it to the other side. */
  const stamp = (name, x, y, { bend = 0, dark = false, flip = false, size = null, under = 0 } = {}) => {
    if (!sprites[name]) return;
    const [sx, sy, w, high, ax, ay] = sprites[name];
    // `under`: the part of it that is still in the ground, from 0 to 1.
    const h = under ? Math.max(1, Math.round(high * (1 - under))) : high;
    if (under) y += (high - h) / density;
    const [left, top] = [raster(x) - (flip ? w - ax : ax), raster(y) - ay];
    const room = Math.abs(bend) + 1;
    if (!size && outside(left / density - room, top / density, w / density + 2 * room, h / density)) return;
    for (const [to, sheet] of [
      [pen, leaves],
      [deep, bumps[dark ? 1 : 0]],
    ]) {
      if (size) {
        // While something grows it has its own width and height, and its foot stays.
        const [wide, high] = [w * size[0], h * size[1]];
        const [x0, y0] = [raster(x) - ax * size[0], raster(y) - ay * size[1]];
        to.drawImage(sheet, sx, sy, w, h, x0 / density, y0 / density, wide / density, high / density);
      } else if (flip) {
        to.save();
        to.translate((left + w) / density, top / density);
        to.scale(-1, 1);
        to.drawImage(sheet, sx, sy, w, h, 0, 0, w / density, h / density);
        to.restore();
      } else if (bend && h > 8 * density) {
        // Three parts: the foot stays, and the wind moves the top twice as much as the middle.
        const [a, b] = [Math.round(h * 0.3), Math.round(h * 0.65)];
        const strip = (y, height, dx) =>
          to.drawImage(
            sheet,
            sx,
            sy + y,
            w,
            height,
            (left + raster(dx)) / density,
            (top + y) / density,
            w / density,
            height / density,
          );
        // Parts that the wind has not moved apart are one.
        const [middle, tip] = [raster(bend / 2), raster(bend)];
        const foot = middle ? b : tip ? a : 0;
        strip(foot, h - foot, 0);
        if (middle && middle === tip) strip(0, b, bend);
        else {
          if (middle) strip(a, b - a, bend / 2);
          if (tip) strip(0, a, bend);
        }
      } else to.drawImage(sheet, sx, sy, w, h, left / density, top / density, w / density, h / density);
    }
  };
  const shadow = (name, x, y) => {
    if (!SHADE[name]) return;
    const [sx, sy, w, h, ax, ay] = SHADE[name];
    if (outside((raster(x) - ax) / density, (raster(y) - ay) / density, w / density, h / density)) return;
    pen.drawImage(
      leaves,
      sx,
      sy,
      w,
      h,
      (raster(x) - ax) / density,
      (raster(y) - ay) / density,
      w / density,
      h / density,
    );
  };
  /** A small rectangle: lit like the rest, or with its own light, or always as it is. */
  const dot = (colour, x, y, w = 1, h = 1, kind = "plain") => {
    // There are thousands of these in each frame, so nothing is made here.
    const left = snap(x);
    const top = snap(y);
    if (density > 1) {
      w = snap(w);
      h = snap(h);
    }
    if (outside(left, top, w, h)) return;
    pen.fillStyle = colour;
    pen.fillRect(left, top, w, h);
    deep.fillStyle = kind === "glows" ? LIT : kind === "flat" ? FLAT : GROUND_UP;
    deep.fillRect(left, top, w, h);
  };
  const mark = (colour, x, y, w, h) => dot(colour, x, y, w, h, "flat");
  const sign = (name, x, y) => {
    const icon = signs[name];
    const w = icon.width / density,
      h = icon.height / density;
    pen.drawImage(icon, snap(x), snap(y), w, h);
    deep.drawImage(flat[name], snap(x), snap(y), w, h);
  };
  const signWide = (name) => signs[name].width / density;
  /** trials: the pantry and the altar, with the dew that is in them. */
  const AGED = { pantry: "larder", altar: "shrine" };
  function aged(t, x, y) {
    const name = AGED[t.kind];
    stamp(name, x, y);
    const some = t.kind === "altar" ? t.gift && PANTRY : t.stock;
    if (!some) return;
    // Low, half and full: these are told apart from far away.
    const full = some * 4 < PANTRY ? 0.35 : some * 2 < PANTRY ? 0.65 : 1;
    // The full one is the same picture with dew in it: only its rows up to where the dew is.
    const [sx, sy, w, h, ax, ay] = sprites[`${name}Full`];
    const dew = GLASS[0] - GLASS[1] + 2 * GLASS[1] * full;
    const from = t.kind === "altar" ? 0 : ay - raster(dew);
    const [left, top] = [(raster(x) - ax) / density, (raster(y) - ay + from) / density];
    for (const [to, sheet] of [
      [pen, leaves],
      [deep, bumps[0]],
    ])
      to.drawImage(sheet, sx, sy + from, w, h - from, left, top, w / density, (h - from) / density);
    if (t.kind === "altar" || full === 1) return;
    const half = Math.floor(Math.sqrt(GLASS[1] ** 2 - (dew - GLASS[0]) ** 2));
    dot("#e9fbff", x - half, y - dew, 2 * half, 1);
  }
  const puff = (x, y, size, alpha) => {
    const drawing = smoke[Math.min(smoke.length, Math.max(1, raster(size))) - 1];
    pen.globalAlpha = Math.max(0, alpha);
    const wide = drawing.width / density;
    pen.drawImage(drawing, snap(x) - wide / 2, snap(y) - wide / 2, wide, wide);
    pen.globalAlpha = 1;
  };
  let lamps = [];
  const lamp = (x, y, radius, colour, strength = 1, high = 14) => lamps.push({ x, y, radius, colour, strength, high });
  function diamond(cx, cy, colour, to = pen) {
    if (to === pen && outside(cx - HALF, cy - LOW, 2 * HALF, 2 * LOW)) return;
    to.fillStyle = colour;
    for (let row = 0; row < LOW * 2 * density; row++) {
      const half = (2 * Math.min(row + 1, LOW * 2 * density - row)) / density;
      to.fillRect(cx - half, cy - LOW + row / density, half * 2, pixel);
    }
  }
  function shadeBelow(x, y, wide, high) {
    const rows = raster(high);
    for (let i = 0; i < rows; i++) {
      const half = snap(wide * Math.sqrt(1 - ((2 * i + 1) / rows - 1) ** 2));
      pen.fillRect(snap(x) - half, snap(y) + i / density, 2 * half, pixel);
    }
  }

  /** The first one of a family tree: their skin is the same. */
  const clan = ({ dwellers }, d) => {
    while (d.parent !== undefined) d = dwellers[d.parent];
    return d.family;
  };
  /** Things near the apple tree that the people there use now and then, and where they stand to do it. */
  const useful = scenery
    .filter((s) => USES[s.name] && Math.hypot(s.x - map.home.x, s.y - map.home.y) < 5)
    .flatMap((s) => USES[s.name].map(([dx, dy, when]) => ({ name: s.name, x: s.x, y: s.y, dx, dy, when })));
  /** Where someone who rests by the tree goes meanwhile. It changes nothing: they are still at home. */
  function stroll(m, d, time, night) {
    if (d.home !== null || d.state !== "home" || d.fears || isLit(d) || !useful.length) return null;
    // Nobody goes out of the rain's reach, or into it, only for the picture.
    if (
      m.state.clouds.some(
        (c) =>
          c.from <= m.state.now && m.state.now < c.to && Math.hypot(c.x - map.home.x, c.y - map.home.y) < c.wide + 4,
      )
    )
      return null;
    if (m.state.crows?.some((c) => c.prey === d.family && c.gone === null)) return null;
    const turn = Math.floor(time / 13 + scatter(d.family + 9));
    const open = useful.filter((u) => !m.at(u.x, u.y) && ((u.when === "night") === night > 0.5 || !u.when));
    if (!open.length || scatter(turn * 3.1 + d.family * 7.7) > 0.5) return null;
    const mine = Math.floor(scatter(turn * 5.3) * open.length + d.family) % open.length;
    const u = open[mine];
    // Only the first one who thinks of it goes.
    const rival = m.state.dwellers.find(
      (o) => o.family < d.family && o.home === null && o.state === "home" && (o.family - d.family) % open.length === 0,
    );
    if (rival) return null;
    const p = project(u.x, u.y);
    return { x: p.x + u.dx, y: p.y + u.dy, depth: u.x + u.y + (u.dy >= 0 ? 0.2 : 0.05), use: u.name };
  }

  /** A body of `who` ({ mood, old, genes, knows, clan, flip }) in a pose, with its feet at x, y. */
  function figure(who, body, x, y, alpha = 1) {
    const { drawing, relief, legs } = coat(who.mood, who.old, who.genes, who.knows, who.clan);
    const how = { flip: Boolean(who.flip), density, small: who.young };
    pen.globalAlpha = alpha;
    wear(pen, drawing, legs, body, x, y, {
      ...how,
      face: who.mood === "GHOST" ? null : (who.face ?? PLAIN_FACE[who.mood] ?? PLAIN_FACE.AWAKE),
      knows: who.knows,
    });
    pen.globalAlpha = 1;
    wear(deep, relief, legs, body, x, y, how);
  }

  function resting(m, d) {
    if (d.home === null) {
      // A family that arrived by boat can lose its house too.
      const [dx, dy] = AROUND[d.family % AROUND.length];
      return { x: map.home.x + dx, y: map.home.y + dy };
    }
    const house = m.state.things.find((t) => t.id === d.home);
    const place = m.state.dwellers.filter((o) => o.home === d.home && o.state !== "dead").indexOf(d);
    const [x, y] = DOOR[Math.max(0, place) % DOOR.length];
    return { x: house.x + x, y: house.y + y, on: house };
  }
  /** Does the picture of something, with its foot at p, cover a point? */
  const covers = (name, p, x, y) => {
    if (!ART[name]) return false;
    const [, , w, h, ax, ay] = ART[name];
    return x > p.x - ax - 3 && x < p.x - ax + w + 3 && y > p.y - ay && y < p.y - ay + h;
  };
  /** Where the hole of someone is: inside their tile, on top of nothing, and behind as little as possible. */
  function hollow(m, { x, y }) {
    const key = y * SIZE + x;
    if (motion.holes.has(key)) return motion.holes.get(key);
    const middle = project(x, y);
    const round = scenery.filter((s) => Math.abs(s.x - x) < 3.5 && Math.abs(s.y - y) < 3.5);
    const built = m.state.things.filter(
      (t) => t.kind !== "road" && Math.abs(t.x - x) < 3 && Math.abs(t.y - y) < 3 && t.x + t.y > x + y,
    );
    let best = null;
    for (const [i, [dx, dy]] of HOLLOWS.entries()) {
      const at = { x: middle.x + dx, y: middle.y + dy, depth: x + y + dy / LOW + 0.1 };
      let bad = i * 0.1;
      for (const s of round) {
        if (Math.hypot(s.p.x - at.x, (s.p.y - at.y) * 2) < 12) bad += 1;
        if (s.x + s.y > at.depth && covers(s.name, s.p, at.x, at.y - 5)) bad += 3;
      }
      for (const t of built) if (covers(looks(t), project(t.x, t.y), at.x, at.y - 5)) bad += 3;
      if (!best || bad < best.bad) best = { ...at, bad };
    }
    motion.holes.set(key, best);
    return best;
  }
  /** In the ground or behind a door, also while they look before they come out. */
  const sheltered = (m, d) =>
    !isLit(d) && (m.buried(d) || (d.state === "hiding" && !d.path.length && Boolean(d.peeks)));
  /** Nobody stands in the rain before their own door. It is only the picture: for the rules they are at home. */
  const dry = (m, d) => {
    if (d.state !== "home" || d.home === null || d.path.length || isLit(d)) return false;
    const house = m.state.things.find((t) => t.id === d.home);
    return Boolean(house) && m.wet(house);
  };
  /** Where someone hides: in the ground, or behind the door of their own house. */
  function refuge(m, d) {
    const house = d.home === null ? null : m.state.things.find((t) => t.id === d.home);
    if (!house) return hollow(m, d.lair);
    const p = project(house.x, house.y);
    const [dx, dy] = DOORS[house.id % HOUSES];
    return { x: p.x + dx, y: p.y + dy + 2, depth: house.x + house.y + 0.1, door: true };
  }
  const standing = (m, d, held) => {
    if (held?.family === d.family) return { x: held.px, y: held.py, under: true, held: true };
    // society: two who went in. Their house may be gone before they come out of the scene.
    const inside = acts.within(d) && m.state.things.some((t) => t.id === d.home);
    if (sheltered(m, d) || dry(m, d) || inside) return refuge(m, d);
    if (d.state === "inside") {
      const roof = m.spot(d);
      const floor = m.state.dwellers
        .filter((o) => o.roof === d.roof && o.state === "inside")
        .findIndex((o) => o.family === d.family);
      const p = project(roof.x, roof.y);
      return { x: p.x, y: p.y + 2 - floor * FLOOR, under: true };
    }
    const at = m.spot(d) ?? resting(m, d);
    if (at.on) return spotOf(at.x, at.y, map.high(at.on.x, at.on.y));
    const p = project(at.x, at.y);
    const bridge = map.water(Math.round(at.x), Math.round(at.y)) && m.at(Math.round(at.x), Math.round(at.y));
    return bridge ? { x: p.x, y: p.y - 4 } : p;
  };

  /** The name of the picture of a thing, or of its lowest part. */
  const looks = (t) => {
    if (t.kind === "house") return `house${t.id % HOUSES}`;
    if (t.kind === "tree") return t.grown ? "orchard" : "sprout";
    if (t.kind === "mill") return t.fixed ? "mill" : "millOld";
    if (t.kind === "boat") return t.fixed ? "" : "boatOld";
    if (t.kind in AGED) return AGED[t.kind];
    return t.kind === "road" ? "" : t.stone ? "stoneBack" : t.rooms ? "floorBack" : "sprout";
  };
  const wooded = new Set(scenery.filter((s) => /oak|pine|bramble|dead|thorn|bush/.test(s.name)).map((s) => s.tile));
  /** The name of the picture of what a fire or a rock left. */
  const ruined = (k) =>
    k.broke
      ? k.kind === "burnt"
        ? "charred"
        : "leaves"
      : k.kind === "rock"
        ? "boulder"
        : wooded.has(`${k.x} ${k.y}`)
          ? "charred"
          : "";
  function floors(t, x, y) {
    if (t.stone) stamp("stoneBack", x, y);
    else for (let i = 0; i < t.rooms; i++) stamp("floorBack", x, y - i * FLOOR);
  }
  function front(t, x, y) {
    if (t.stone) return stamp("stoneFront", x, y);
    for (let i = 0; i < t.rooms; i++) stamp("floorFront", x, y - i * FLOOR);
    stamp("cap", x, y - t.rooms * FLOOR);
  }
  const square = plaza(density).map(asCanvas);
  let paved = {};
  /** ground: four roads that touch, on one level, leave no hole between them. */
  function squares(things) {
    if (paved.things !== things) {
      const own = new Map();
      for (const { kind, x, y } of things)
        if (kind === "road" && !map.water(x, y)) own.set(y * SIZE + x, map.high(x, y));
      const whole = [...own].filter(([i, high]) => [1, SIZE, SIZE + 1].every((k) => own.get(i + k) === high));
      paved = { things, at: whole.map(([i]) => project(i % SIZE, Math.floor(i / SIZE))) };
    }
    for (const p of paved.at) {
      pen.drawImage(square[0], p.x - HALF / 2, p.y + LOW / 2, HALF, LOW);
      deep.drawImage(square[1], p.x - HALF / 2, p.y + LOW / 2, HALF, LOW);
    }
  }
  function road(t, m) {
    const p = project(t.x, t.y);
    const leads = NEXT.map(([dx, dy]) => {
      const other = m.at(t.x + dx, t.y + dy);
      const home = Math.abs(t.x + dx - map.home.x) <= 1 && Math.abs(t.y + dy - map.home.y) <= 1;
      return !!other || home;
    });
    if (map.water(t.x, t.y)) {
      const dry = (dx, dy) => (map.water(t.x + dx, t.y + dy) ? 0 : 1) + (map.water(t.x - dx, t.y - dy) ? 0 : 1);
      const [x, y] = [dry(1, 0) * 2 + leads[0] + leads[2], dry(0, 1) * 2 + leads[1] + leads[3]];
      return stamp(x >= y ? "bridgeX" : "bridgeY", p.x, p.y);
    }
    const arms = leads.reduce((sum, on, i) => sum + (on ? 1 << i : 0), 0);
    const [sand, up] = roads[arms];
    pen.drawImage(sand, p.x - HALF, p.y - LOW, HALF * 2, LOW * 2);
    deep.drawImage(up, p.x - HALF, p.y - LOW, HALF * 2, LOW * 2);
    // Stairs, where the road goes down.
    for (const i of [0, 1]) {
      const [x, y] = [t.x + NEXT[i][0], t.y + NEXT[i][1]];
      const down = leads[i] && map.ground(x, y) ? (map.high(t.x, t.y) - map.high(x, y)) * LEVEL : 0;
      for (let d = 0; d < down * density; d++) {
        const step = d % (3 * density);
        for (let col = 3 * density; col < 13 * density; col++)
          dot(
            step >= 2 * density ? "#b9805e" : density > 1 && !step ? "#fff4dc" : "#f0cb9c",
            p.x + (i ? -col - 1 : col) / density,
            p.y + LOW + (d - Math.floor((col + 0.5) / 2)) / density,
            pixel,
            pixel,
          );
      }
    }
  }

  /** Where the altar can stand, near the apple tree: the best place first. It hides nobody, and nothing hides it. */
  const shrines = [];
  // society: what they do to each other, and who hears it.
  let ear = null;
  const acts = drama({
    density,
    still: matchMedia("(prefers-reduced-motion: reduce)").matches,
    middle: project(map.home.x, map.home.y),
    gate: project(map.gate.x, map.gate.y),
    place: (t) => project(t.x, t.y),
    lost: (body, time) => motion.gone.push({ ...body, time, told: false }),
    dust: (x, y, time) => fx.emit("step", { x, y, depth: depthAt(x, y) ?? undefined }, time),
    hear: (what, at) => ear?.(what, at),
    glow: (x, y, time) => fx.emit("pollen", { x, y }, time),
    paint(to, up, who, body, x, y) {
      const { drawing, relief, legs } = coat(who.mood, who.old, who.genes, who.knows, who.clan);
      wear(to, drawing, legs, body, x, y, {
        flip: who.flip,
        density,
        face: who.face,
        knows: who.knows,
        small: who.young,
      });
      wear(up, relief, legs, body, x, y, { flip: who.flip, density, small: who.young });
    },
    bare(m, x, y) {
      const depth = depthAt(x, y);
      if (depth === null) return false;
      const front = (t, name, p) =>
        t.x + t.y > depth && Math.abs(p.x - x) < 60 && [-7, 0, 7].some((i) => covers(name, p, x + i, y - 5));
      return !(
        front(map.home, "apple", project(map.home.x, map.home.y)) ||
        m.state.things.some((t) => t.kind !== "road" && front(t, looks(t), project(t.x, t.y))) ||
        scenery.some((s) => front(s, s.name, s.p))
      );
    },
    /** What `bare` does not know: the clouds, who sails, the gate, and how high the roofs are. */
    under(m, x, y) {
      const [depth, high] = [depthAt(x, y), y - 8];
      if (motion.clouds.some((c) => x > c.left && x < c.left + c.w && high > c.top && high < c.top + c.h)) return true;
      if (motion.ship && covers("ship0", motion.ship, x, high)) return true;
      const gate = project(map.gate.x, map.gate.y);
      if (map.gate.x + map.gate.y > depth && covers("gate", gate, x, high)) return true;
      return m.state.things.some((t) => {
        if (t.kind !== "roof" || t.x + t.y <= depth) return false;
        const p = project(t.x, t.y);
        return Math.abs(p.x - x) < 24 && y > p.y - 40 - (t.rooms ?? 0) * FLOOR && y < p.y + 10;
      });
    },
  });
  {
    const tree = project(map.home.x, map.home.y);
    const spots = [
      ...AROUND.map(([dx, dy]) => project(map.home.x + dx, map.home.y + dy)),
      ...useful.map((u) => {
        const p = project(u.x, u.y);
        return { x: p.x + u.dx, y: p.y + u.dy };
      }),
    ];
    /** The part of box a that is under box b. */
    const under = (a, b) => {
      const wide = Math.min(a[2], b[2]) - Math.max(a[0], b[0]);
      const high = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
      return wide > 0 && high > 0 ? (wide * high) / ((a[2] - a[0]) * (a[3] - a[1])) : 0;
    };
    const boxOf = (name, p, room = 0) => {
      const [, , w, h, ax, ay] = ART[name];
      return [p.x - ax - room, p.y - ay - room, p.x - ax + w + room, p.y - ay + h + room];
    };
    const near = scenery.filter((s) => Math.hypot(s.x - map.home.x, s.y - map.home.y) < 9);
    const used = new Set(scenery.map((s) => s.tile));
    const others = [
      ["jetty", project(map.landing.x, map.landing.y)],
      ["gate", project(map.gate.x, map.gate.y)],
    ];
    for (let y = map.home.y - 4; y <= map.home.y + 5; y += 0.5)
      for (let x = map.home.x - 4; x <= map.home.x + 5; x += 0.5) {
        const [i, j] = [Math.round(x), Math.round(y)];
        if (!map.ground(i, j) || map.water(i, j) || used.has(`${i} ${j}`)) continue;
        if (Math.hypot(x - map.home.x, y - map.home.y) < 1.4) continue;
        const p = project(x, y);
        const box = [p.x - 10, p.y - 35, p.x + 10, p.y + 4];
        let bad = Math.hypot(p.x - tree.x, (p.y - tree.y) * 2) / 40;
        for (const s of spots) {
          const body = [s.x - 7, s.y - 15, s.x + 7, s.y];
          bad += s.y < p.y ? under(body, box) * 9 : under(box, body) * 6;
        }
        for (const q of water) if (Math.abs(q.x - p.x) < 20 && Math.abs(q.y - p.y) < 10) bad += 1;
        for (const [name, at] of others) bad += under(box, boxOf(name, at, 10)) * 20;
        for (const s of near) bad += under(box, boxOf(s.name, s.p)) * 12;
        bad += under(box, boxOf("apple", tree)) * (p.y > tree.y ? 4 : 30);
        shrines.push({ x, y, p, bad });
      }
    shrines.sort((a, b) => a.bad - b.bad);
  }

  const tilesAround = (c, wide) => {
    const found = [];
    for (let y = Math.ceil(c.y - wide); y <= c.y + wide; y++)
      for (let x = Math.ceil(c.x - wide); x <= c.x + wide; x++)
        if (map.ground(x, y) && Math.hypot(x - c.x, y - c.y) <= wide) found.push({ x, y });
    return found;
  };
  const shade = (c, wide, colour, to) => {
    for (const t of tilesAround(c, wide)) {
      const p = project(t.x, t.y);
      diamond(p.x, p.y, colour, to);
    }
  };
  /** Only the line around the tiles that a cloud will cover. */
  const outline = (c, wide, colour, draw = mark) => {
    const around = tilesAround(c, wide);
    const tiles = new Set(around.map((t) => t.y * SIZE + t.x));
    for (const { x, y } of around) {
      const p = project(x, y);
      const line = (dx, dy, sx, sy) => {
        if (inside(x + dx, y + dy) && tiles.has((y + dy) * SIZE + x + dx)) return;
        const thick = density === 2 ? pixel : density === 3 ? 2 * pixel : 1;
        for (let i = 0; i < LOW * density; i++)
          draw(
            colour,
            p.x + (sx * (i * 2 + 1) - 1) / density,
            p.y + sy * (LOW - (0.5 + i) / density) - thick / 2,
            2 * pixel,
            thick,
          );
      };
      line(1, 0, 1, 1);
      line(-1, 0, -1, -1);
      line(0, 1, -1, 1);
      line(0, -1, 1, -1);
    }
  };
  /** The shade of a cloud and the line around it are thousands of small orders, and they stay the same for a long time. So
   * from the second frame on they are two pictures, in colours and in relief. */
  const shades = new Map();
  function cover(c, wide, fill, colour) {
    const key = `${c.x} ${c.y} ${wide} ${fill} ${colour}`;
    const old = shades.get(key);
    if (!old) {
      shades.set(key, { used: true });
      if (fill) shade(c, wide, fill);
      return outline(c, wide, colour);
    }
    old.used = true;
    old.made ??= coverOf(c, wide, fill, colour);
    if (!old.made) return;
    const { x, y, w, h, drawing, relief } = old.made;
    if (outside(x, y, w, h)) return;
    pen.drawImage(drawing, x, y, w, h);
    deep.drawImage(relief, x, y, w, h);
  }
  function coverOf(c, wide, fill, colour) {
    const spots = tilesAround(c, wide).map((t) => project(t.x, t.y));
    if (!spots.length) return null;
    const [xs, ys] = [spots.map((p) => p.x), spots.map((p) => p.y)];
    const [x, y] = [Math.min(...xs) - HALF - 2, Math.min(...ys) - LOW - 2];
    const [w, h] = [Math.max(...xs) + HALF + 2 - x, Math.max(...ys) + LOW + 2 - y];
    const [drawing, relief] = [0, 1].map(() =>
      Object.assign(document.createElement("canvas"), { width: w * density, height: h * density }),
    );
    const [on, under] = [drawing, relief].map(pencil);
    for (const to of [on, under]) to.setTransform(density, 0, 0, density, -x * density, -y * density);
    if (fill) shade(c, wide, fill, on);
    on.fillStyle = colour;
    under.fillStyle = FLAT;
    outline(c, wide, colour, (_, left, top, wide, high) => {
      for (const to of [on, under]) to.fillRect(snap(left), snap(top), snap(wide), snap(high));
    });
    return { x, y, w, h, drawing, relief };
  }

  /** How much of a cloud is there, and how much of its rain: both grow in the seconds of the screen. */
  function gathers(c, time, still) {
    const old = motion.skies.get(c.id) ?? { seen: motion.began && !still ? time : -99, rains: null };
    if (c.from > motion.now) old.rains = null;
    else old.rains ??= motion.began && !still ? time : -99;
    motion.skies.set(c.id, old);
    const grows = (from) => (from === null ? 0 : Math.min(1, (time - from) / GATHERS));
    return { there: grows(old.seen), falls: grows(old.rains) };
  }
  /**
   * `view`: {x, y} of the picture at the corner of the canvas. `held`: {id, x, y, px, py} while a cloud is in the hand.
   * `hover`: the tile under the pointer. `tool` and `refusal` for what would be built there.
   */
  /** The tiles that are taken, and the plants on the others. They stay the same until something is built or falls. */
  let wilds = {};
  function growing(things, marks) {
    if (wilds.things === things && wilds.marks === marks) return wilds;
    const taken = new Set([...things, ...marks].map((t) => `${t.x} ${t.y}`));
    // Who builds clears the ground in front of the door.
    const doors = new Set();
    for (const { kind, x, y } of things)
      if (kind === "roof" || kind === "house")
        for (const [i, j] of [
          [1, 1],
          [1, 0],
          [0, 1],
        ])
          doors.add(`${x + i} ${y + j}`);
    const plants = scenery.filter((s) => !taken.has(s.tile) && !(s.tall && doors.has(s.tile)));
    wilds = { things, marks, taken, plants };
    return wilds;
  }

  function draw(
    m,
    {
      view,
      size,
      zoom,
      face,
      feels,
      look,
      sings = () => null,
      hears = null,
      time,
      chosen,
      held,
      hover,
      tool,
      power,
      aim,
      refusal,
      layer,
      still,
      blows,
      focus,
      gore = true,
      hints = [],
      lead = null,
      hand = null,
      film = null,
      bonds = null, // society
      follows = null, // follow.js: (family, life) => does the player go along with this one?
    },
  ) {
    const { state } = m;
    const { rocks, gone } = motion;
    const passed = Math.min(0.1, Math.max(0, time - (motion.last ?? time)));
    motion.last = time;
    motion.now = state.now;
    motion.thin ??= [];
    motion.skies ??= new Map();
    ear = hears; // society
    // In the valley without the player there is nobody to hide from, to thank, or to look at.
    motion.twin = layer === "alone";
    if (motion.twin || held) hand = null;
    for (const r of rocks) r.t = (time - r.time) / DROP;
    // The ground shakes a little when a rock lands.
    const hit = still ? null : rocks.findLast((r) => r.t >= 1 && r.t < 2);
    if (hit) view = { x: view.x, y: view.y + Math.round(Math.sin(hit.t * 25) * 3 * (2 - hit.t)) };
    // Without the light nobody reads the relief, so it stays as small as it can be.
    const width = size.w * density,
      height = size.h * density;
    for (const c of shine ? [scene, bump] : [scene])
      if (c.width !== width || c.height !== height) Object.assign(c, { width, height });
    const corner = { x: Math.floor(view.x), y: Math.floor(view.y) };
    [west, north, east, south] = [corner.x, corner.y, corner.x + size.w, corner.y + size.h];
    for (const to of [pen, deep]) {
      to.setTransform(1, 0, 0, 1, 0, 0);
      to.clearRect(0, 0, width, height);
      to.setTransform(density, 0, 0, density, -corner.x * density, -corner.y * density);
      to.imageSmoothingEnabled = density === 1;
    }
    lamps = [];
    const season = Math.floor(state.now / SEASON) % SEASONS;
    // Peace fills the flower of the apple tree, and when it opens the whole valley is golden.
    const plenty = (state.golden ?? 0) > state.now;
    const gold = plenty ? 1 : 0;
    motion.gold =
      still || motion.gold === undefined
        ? gold
        : motion.gold + Math.sign(gold - motion.gold) * Math.min(Math.abs(gold - motion.gold), passed * 0.5);
    const now = film ? film.sky(light(state)) : gild(light(state), motion.gold);
    /** In the film a thing may still be growing: [width, height], 0 when it is not there, or null when it is done. */
    const grown = (name, at) => (film ? film.grown(name, at) : null);
    const part = (size) => (size ? Math.min(1, size[1]) : 1);
    const wild = m.sky.some((c) => c.storm && c.from <= state.now);
    const wind = still ? 0 : wild ? 2.2 : 1;
    motion.season = season;
    leaves = foliage(season);

    // Far islands. They move less than this one, so they look far.
    const eye = { x: corner.x + size.w / 2, y: corner.y + size.h / 2 };
    const isle = (i) => {
      const [dx, dy, far] = ISLES[i];
      const middle = { x: (bounds.left + bounds.right) / 2, y: (bounds.top + bounds.bottom) / 2 };
      return {
        x: middle.x + dx * (bounds.right - bounds.left) + (eye.x - middle.x) * far,
        y:
          middle.y +
          dy * (bounds.bottom - bounds.top) +
          (eye.y - middle.y) * far +
          (still ? 0 : Math.sin(time * 0.5 + i * 2) * 2),
      };
    };
    for (const i of ISLES.keys()) {
      const p = isle(i);
      stamp(`isle${i % 3}`, p.x, p.y);
    }
    pen.drawImage(ground(season), 0, 0, WIDTH, HEIGHT);
    deep.drawImage(land, 0, 0, WIDTH, HEIGHT);
    if (!still)
      for (const [i, f] of falls.entries()) {
        const t = (time * 0.9 + scatter(i)) % 1;
        pen.fillStyle = i % 3 ? "#effcf9" : "#57a9d0";
        pen.fillRect(f.x, snap(f.y + t * (f.deep - 6)), pixel, 5);
      }

    if (layer === "blows")
      for (const [key, count] of blows) {
        const [x, y] = key.split(" ").map(Number);
        const p = project(x, y);
        diamond(p.x, p.y, ["#f27d7d", "#df4a58", "#a81c3a"][Math.min(2, count - 1)]);
      }
    for (const t of state.things) if (t.kind === "road") road(t, m);
    squares(state.things); // ground

    // The shade of what stands, all under everything else.
    const earth = { pen, deep };
    const falling = (k) => rocks.some((r) => r.t < 1 && r.x === k.x && r.y === k.y);
    const marks = rocks.length ? state.marks.filter((k) => !falling(k)) : state.marks;
    const { taken, plants } = growing(state.things, marks);
    for (const k of marks) {
      const p = project(k.x, k.y);
      if (k.kind === "burnt") {
        diamond(p.x, p.y, "#2b123470");
        for (let i = 0; i < 9; i++) {
          const [u, v] = [scatter(k.x * 7 + i) - 0.5, scatter(k.y * 5 + i * 3) - 0.5];
          dot(i % 3 ? "#3a1f45" : "#8a6b91", p.x + (u - v) * HALF, p.y + (u + v) * LOW, 2, 1);
          if (density > 1) dot("#bb7b79", p.x + (u - v) * HALF + 1, p.y + (u + v) * LOW - pixel, pixel, pixel);
        }
      }
      shadow(ruined(k), p.x, p.y);
    }
    for (const s of plants) if (grown(s.name, s) === null) shadow(s.name, s.p.x, s.p.y);
    for (const [name, at] of [["apple", map.home], ["gate", map.gate], ...state.things.map((t) => [looks(t), t])]) {
      const p = project(at.x, at.y);
      if (grown(name, at) === null) shadow(name, p.x, p.y);
    }

    const clouds = m.sky.map((c) => {
      const mine = held?.id === c.id ? held : null;
      const at = mine ?? c;
      const p = project(c.x, c.y);
      const name = c.storm ? "storm" : c.from <= state.now ? "rain" : "cloud";
      const [, , w, h, ax, ay] = ART[name];
      const [px, py] = mine ? [mine.px, mine.py] : [p.x, p.y - CLOUD];
      return {
        ...c,
        x: at.x,
        y: at.y,
        px,
        py,
        name,
        left: px - ax,
        top: py - ay,
        w,
        h,
        rain: c.from <= state.now,
        near: 1 - Math.max(0, c.from - state.now) / SEEN,
        mine: !!mine,
        ...gathers(c, time, still),
      };
    });
    // A cloud that has given all its rain gets thin and goes up.
    for (const c of motion.clouds)
      if (!still && !c.mine && motion.began && !clouds.some((o) => o.id === c.id)) motion.thin.push({ ...c, time });
    motion.thin = motion.thin.filter((c) => time - c.time < GATHERS);
    motion.clouds = clouds;
    for (const c of clouds) {
      const fill = c.rain ? "#5f5aa355" : c.mine ? "#5f5aa33a" : null;
      if (!c.rain || c.falls < 1) cover(c, c.wide, c.rain ? null : fill, fill && !c.rain ? "#3d3889" : "#6f62b8");
      if (!c.rain) continue;
      pen.globalAlpha = c.falls;
      cover(c, c.wide, fill, "#3d3889");
      pen.globalAlpha = 1;
    }
    for (const c of motion.thin) {
      pen.globalAlpha = 1 - (time - c.time) / GATHERS;
      cover(c, c.wide, c.rain ? "#5f5aa355" : null, "#3d3889");
      pen.globalAlpha = 1;
    }
    for (const [key, one] of shades)
      if (one.used) one.used = false;
      else shades.delete(key);

    if (hover && tool !== "hand") {
      const p = project(hover.x, hover.y);
      if (tool === "tree") outline(hover, REACH, "#136b48");
      if (!power) diamond(p.x, p.y, refusal ? "#a81c3a99" : "#1f8f4d88");
      else if (aim === null)
        outline(hover, 0, refusal ? "#8a6b91" : ({ fire: "#f0803c", rock: "#a81c3a" }[tool] ?? INK));
    } else if (held?.family !== undefined) {
      const bad = ["fell", "drowned"].includes(held.what);
      if (map.ground(held.x, held.y)) outline(held, 0, bad ? "#a81c3a" : held.what ? "#1f8f4d" : "#8a6b91");
    } else if (hover && !held) outline(hover, 0, INK);

    for (const h of hints) outline(h, 0, h.colour);

    // Everything that stands, from the back to the front.
    const stand = [];
    const put = (depth, draw) => stand.push({ depth, draw });
    const brush = { pen, deep, dot, puff, stamp, put, sheets: !lightingPass?.surfaces };
    const shines = (x, y, radius, colour, power) => lamp(x, y, radius, colour, power, 12);
    const seen = (p, room = 40) =>
      p.x > corner.x - room &&
      p.x < corner.x + size.w + room &&
      p.y > corner.y - room &&
      p.y < corner.y + size.h + room + 30;
    const gust = (p, i) =>
      wind ? Math.sin(time * 1.5 + p.x * 0.021 + p.y * 0.033) * 0.9 * wind + Math.sin(time * 3.7 + i) * 0.35 * wind : 0;
    for (const [i, { name, x, y, p, sways }] of plants.entries()) {
      if (!seen(p)) continue;
      const size = grown(name, { x, y });
      if (size === 0) continue;
      const k = part(size);
      put(x + y, () => stamp(name, p.x, p.y, { bend: sways ? gust(p, i) : 0, size }));
      if (name === "lantern") lamp(p.x + 4, p.y - 16, 78, WARM, k);
      if (name === "sunstone")
        lamp(p.x, p.y - 6, 84 + (still ? 0 : Math.sin(time * 1.3) * 4), [1, 0.66, 0.26], 1.1 * k, 10);
      if (name.startsWith("glow"))
        lamp(p.x, p.y - 10, 52, VIOLET, (0.9 + (still ? 0 : Math.sin(time * 0.9 + i) * 0.12)) * k, 10);
    }
    for (const [name, at] of [
      ["apple", map.home],
      ["gate", map.gate],
    ]) {
      const p = project(at.x, at.y);
      const size = grown(name, at);
      if (size === 0) continue;
      put(at.x + at.y, () => stamp(name, p.x, p.y, { bend: name === "apple" ? gust(p, 1) * 0.7 : 0, size }));
      if (name === "gate") lamp(p.x, p.y - 24, 60, WARM, 0.9);
    }
    for (const k of marks) {
      const p = project(k.x, k.y);
      put(k.x + k.y - 0.05, () => stamp(ruined(k), p.x, p.y));
    }
    if (state.deeds?.length) acts.grows({ dot, diamond, stamp, put, project, seen }, state, time); // society
    for (const f of state.fires) {
      const p = project(f.x, f.y);
      if (!seen(p)) continue;
      fx.emit("burn", { ...p, y: p.y + 2, id: f.x * 64 + f.y, depth: f.x + f.y + 0.12, wet: m.wet(f) }, time);
    }
    const homes = [];
    /** How much of what was built a moment ago is still in the ground. */
    const sprouts = (t) => {
      const { built } = motion;
      if (still || !built || built.x !== t.x || built.y !== t.y) return 0;
      const k = (time - built.time) / SPROUTS;
      return k < 0 || k >= 1 ? 0 : 0.8 * (1 - k) ** 2;
    };
    const shut = (t) =>
      film?.shut?.(t) ??
      state.dwellers.every(
        (d) =>
          d.home !== t.id ||
          d.state === "dead" ||
          ((d.state === "hiding" || acts.within(d)) && feet.get(d.family)?.dug),
      );
    const landing = project(map.landing.x, map.landing.y);
    put(map.landing.x + map.landing.y - 0.3, () => stamp("jetty", landing.x, landing.y));
    for (const t of state.things) {
      if (t.kind === "road") continue;
      const p = project(t.x, t.y);
      const depth = t.x + t.y;
      if (t.kind === "boat") {
        boat(t, p, depth);
        continue;
      }
      if (!seen(p, Math.max(90, (t.rooms ?? 0) * FLOOR + 22))) continue;
      if (t.kind in AGED) {
        const { open } = state.trials ?? {};
        const gift = t.kind === "altar" && open?.what === "altar" ? open.givers.length : 0;
        if (t.stock || gift) lamp(p.x, p.y - 12, 34, [0.55, 0.9, 1], 0.7, 12);
        put(depth, () => aged({ ...t, gift }, p.x, p.y));
        continue;
      }
      if (t.kind === "mill") {
        mill(t, p, depth);
        continue;
      }
      const lived = t.kind === "house" ? m.residents(t) : t.kind === "roof" ? m.guests(t) : 0;
      if (t.kind === "house") {
        if (lived) {
          const [door, vent] = [DOORS[t.id % HOUSES], VENTS[t.id % HOUSES]];
          // Who hides at home puts the light out.
          if (!shut(t)) lamp(p.x + door[0], p.y + door[1], 62, WARM, 0.95, 12);
          homes.push({ x: p.x + vent[0], y: p.y + vent[1] });
        }
        put(depth, () => stamp(looks(t), p.x, p.y, { dark: !lived || shut(t), under: sprouts(t) }));
      } else if (t.kind !== "roof" || !t.rooms) {
        const under = sprouts(t);
        put(depth, () => stamp(looks(t), p.x, p.y, { bend: under ? 0 : gust(p, t.id), under }));
      } else {
        // A light in each tower where someone is.
        if (lived)
          for (let i = 0; i < lived; i++)
            lamp(p.x, p.y - 8 - i * FLOOR, i ? 30 : 56, WARM, t.stone ? 0.5 : i ? 0.6 : 0.85, 12);
        put(depth, () => floors(t, p.x, p.y));
        put(depth + 0.2, () => front(t, p.x, p.y));
        // Who goes there finds nothing to eat. It is seen before somebody does.
        if (!film && layer !== "alone" && m.barren(t))
          put(988, () => bubble("apple", p.x - 6, p.y - 30 - t.rooms * FLOOR));
      }
    }
    // A sick tree is seen from far away.
    if (!film && layer !== "alone")
      for (const t of state.things)
        if (t.sick) put(988, () => bubble("sick", project(t.x, t.y).x - 6, project(t.x, t.y).y - 44));
    // So are the tree that two houses want, and both houses.
    const { open } = state.trials ?? {};
    if (!film && layer !== "alone" && open?.what === "feud" && !open.answer) {
      const homes = [open.who, open.with].map((who) => state.things.find((t) => t.id === state.dwellers[who].home));
      for (const t of [open, ...homes.filter(Boolean)])
        put(988, () => bubble("apple", project(t.x, t.y).x - 6, project(t.x, t.y).y - 52));
    }
    let [flock, foes] = [0, 0];
    const sights = acts.read(m, time, feet, look); // society
    spirits.see(time, [
      ...(hand ? [{ kind: "hand", ...hand }] : []),
      ...clouds.map((c) => ({ kind: "cloud", x: c.px, y: c.py })),
      ...state.fires.map((f) => ({ kind: "fire", ...project(f.x, f.y) })),
      ...rocks.map((r) => ({ kind: "rock", x: r.p.x, y: r.p.y - Math.max(0, 1 - r.t ** 2) * 190 })),
      ...gone.map((g) => ({ kind: "gone", x: g.x, y: g.y })),
      ...[...motion.crows.values()].map((c) => ({ kind: "crow", x: c.x, y: c.y })),
      ...sights, // society
    ]);
    for (const d of state.dwellers) {
      if (d.state === "coming" || d.state === "dead") {
        const at = feet.get(d.family);
        if (at && d.state === "dead" && !acts.takes(d, at, state))
          gone.push({ ...at, family: d.family, cause: d.cause, time });
        feet.delete(d.family);
        continue;
      }
      const mind = belief(d);
      if (mind === "worships") flock += 1;
      else if (mind === "hates") foes += 1;
      const home = standing(m, d, held);
      const hides = home.depth !== undefined;
      let at = feet.get(d.family);
      // society: what they do because of another one comes before a walk.
      const calm = !hides && !isLit(d) && d.state !== "hiding";
      const act = at ? acts.of(d, at, m, time, { feet, held: home.held, calm, asleep: feels(d) === "asleep" }) : null;
      const away = act || still || home.under || d.path.length || home.depth ? null : stroll(m, d, time, now.night);
      const to = act && act.x !== null && !home.under ? { x: act.x, y: act.y } : (away ?? home);
      if (!at) {
        at = { x: to.x, y: to.y };
        // Who was not here a moment ago has just come out of the ground.
        if (motion.began && d.parent !== undefined && state.now - d.comes < 120) at.born = time;
        if (hides) Object.assign(at, { dug: time - 99, door: home.door });
      }
      // A shell that saved its owner flies in pieces, when the stone is down.
      if (d.cracked && at.cracked === false)
        at.cracks = rocks.reduce((last, r) => (r.t < 1 ? Math.max(last, r.time + DROP) : last), time);
      at.cracked = Boolean(d.cracked);
      // Nothing red comes out of a shell that breaks: it has its own picture.
      if (acts.early(d.family)) at.cracks = time; // society: the stone is still in the air
      if (at.wound && !(at.cracks >= time)) fx.emit("gore", { x: at.x, y: at.y, ...at.wound }, time);
      at.wound = undefined;
      if (at.held && !to.held) at.landed = time;
      at.held = Boolean(to.held);
      if (at.dug !== undefined && !hides) {
        // Out of the ground, by themselves or in the hand.
        if (!still && !to.held && !isLit(d)) at.rose = time;
        if (!at.door) at.hole = { x: at.x, y: at.y, depth: at.depth, time };
        at.dug = undefined;
      }
      // Who saw a horror cannot move for a moment, and who has just left the ground shakes the earth off first.
      const saw = time - (at.scared ?? -99);
      const rose = time - (at.rose ?? -99);
      const waits = !still && !to.held && at.dug === undefined && (saw < STARTLE || rose < RISE || act?.stays); // society
      const runs = d.state === "hiding" && at.dug === undefined;
      const minds = hand && !to.held && !to.under && !isLit(d) ? heed(d, mind) : 0;
      const close = minds && Math.hypot(hand.x - at.x, hand.y - at.y + 7) < (hand.harm ? FAR : NEAR);
      const guard = close && minds > 0 ? 1 : 0;
      at.guard = still ? guard : Math.max(0, Math.min(1, (at.guard ?? 0) + (guard ? 7 : -4) * passed));
      if (guard) at.minds = minds;
      const greets = close && minds < 0;
      const [dx, dy] = [to.x - at.x, to.y - at.y];
      const long = Math.hypot(dx, dy);
      const strolls = !to.under && !d.path.length && long > 0.6 && long < 110 && !hides;
      const stays = waits || (strolls && (at.guard > 0 || greets));
      let k = strolls ? Math.min(1, (AMBLE * passed) / long) : 0.3;
      if (act?.x != null)
        k = Math.min(1, (act.speed * passed) / Math.max(1, long)); // society
      else if (at.late > time && !runs)
        k = Math.min(1, (Math.max(60, long * 2) * passed) / Math.max(1, long)); // society
      else if (runs || rose < 3) k = Math.min(1, (Math.max(RUN, long * 4) * passed) / Math.max(1, long));
      if (stays) k = 0;
      else if (still || to.under || (long > 260 && !act?.far && !(at.late > time))) k = 1;
      const moves = long > 0.3 && !stays;
      if (long > 0.03) at.went = time;
      if (moves && Math.abs(dx) > 0.05) at.flip = dx < 0;
      at.x += dx * k;
      at.y += dy * k;
      if (hides && at.dug === undefined && long * (1 - k) < 1.5 && !waits)
        Object.assign(at, { x: to.x, y: to.y, dug: still ? time - 99 : time, door: home.door });
      // They turn to the hand, those who worship and those who hate: nobody takes the eyes off it.
      if (close && !moves && Math.abs(hand.x - at.x) > 2) at.flip = hand.x < at.x;
      if (act && act.flip !== null && (!moves || act.x === null)) at.flip = act.flip; // society
      at.young = d.parent !== undefined && state.now - d.comes < SEASON;
      Object.assign(at, { old: isOld(d, state.now), genes: d.genes, knows: Boolean(d.knows), clan: clan(state, d) });
      feet.set(d.family, at);
      const prays =
        motion.gift !== null && mind === "worships" && d.state === "home" && !to.held && !isLit(d)
          ? time - motion.gift - scatter(d.family * 7) * 0.9
          : Infinity;
      const acted = act?.body && !(act.x !== null && moves && !act.still) ? act.body : null; // society
      const moved =
        acted ??
        pose(
          {
            n: d.family,
            still,
            // When time stands still, so do they, and the hand can still scare them.
            walks: !to.under && at.dug === undefined && (moves || (d.path.length > 0 && time - at.went < 0.4)),
            panics: runs || (at.guard > 0.5 && at.minds >= 2),
            lit: isLit(d),
            feels: feels(d),
            held: to.held,
            swing: dx,
            feet: d.genes.feet,
            landed: time - (at.landed ?? -9),
            born: time - (at.born ?? -9),
            scared: saw,
            dug: at.dug === undefined ? Infinity : time - at.dug,
            rose,
            door: at.door,
            bows: prays,
            guard: at.guard,
            ducks: at.minds >= 2,
            tremor: at.minds >= 1,
            greets,
            harm: hand?.harm,
            peeks: Boolean(d.peeks),
            asks: at.asks,
          },
          time,
        );
      at.face = spirits.of(d.family, {
        view: look(d),
        x: at.x,
        y: at.y,
        creed: mind,
        mirror: Boolean(at.flip) !== moved.turn,
        pain: isLit(d) || face(d) === "HURT",
        busy: Boolean(to.held),
      });
      if (act) at.face = acts.eyes(at.face, at, moved); // society
      // Who sings shows it: the mouth follows the vowel, and the body rises a little with each note.
      const vowel = sings(d.family);
      if (vowel && !to.under) at.face = { ...at.face, mouth: SUNG[vowel] ?? "o" };
      const body =
        acted ??
        poise(moved, vowel && at.face.hold && !still ? { ...at.face.hold, tall: at.face.hold.tall + 1 } : at.face.hold);
      // Who bows or looks at the hand asks for nothing meanwhile.
      at.rests = !d.path.length && !to.under && !to.held && !hides;
      at.busy = Boolean(act) || greets || at.guard > 0 || (prays > 0 && prays < BOWS);
      if (prays > 0 && prays < BOWS) offers(d, at, prays);
      if (greets && !still) {
        // A little gold in the air, now and then, and never from everyone at once.
        const turn = Math.floor(time / 2.6 + scatter(d.family * 5));
        if (turn !== at.turn && scatter(turn * 3.3 + d.family) < 0.4)
          fx.emit("pollen", { x: at.x, y: at.y - 12 }, time);
        at.turn = turn;
      }
      if (!still && body.step !== undefined && at.step !== undefined && body.step !== at.step) {
        const tile = m.spot(d);
        const wet =
          tile &&
          map.water(Math.round(tile.x), Math.round(tile.y)) > 0 &&
          m.at(Math.round(tile.x), Math.round(tile.y))?.kind !== "road";
        // Who runs for their life leaves a line of dust, and not much grass.
        if (!runs || wet || body.step % 3 === 0)
          fx.emit("step", { x: snap(at.x), y: snap(at.y), wet, depth: (at.drawn ?? at.depth ?? 983) + 0.08 }, time);
        if (runs && !wet) at.trail = [...(at.trail ?? []).slice(-5), { x: at.x, y: at.y, time }];
      }
      at.step = body.step;
      if (isLit(d)) {
        at.lit ??= time;
        const [lift, tall] = [snap(body.lift), snap(body.tall)];
        const fire = { x: at.x, y: at.y, id: 9000 + d.family, person: true, since: at.lit, lift, tall };
        fire.age = Math.min(1, (time - at.lit) / 3);
        // A fire behind the body, so that the face is seen, and small flames over everything: nothing may hide who burns.
        fx.emit("burn", { ...fire, part: "behind", depth: to.held ? 996.9 : (at.drawn ?? 989) + 0.09 }, time);
        fx.emit("burn", { ...fire, depth: to.held ? 998 : 989 }, time);
      } else if (at.lit !== undefined) {
        at.lit = undefined;
        const spot = tileAt(at);
        fx.emit("quench", { x: at.x, y: at.y, wet: !spot || map.water(spot.x, spot.y) > 0 || m.wet(spot) }, time);
      }
      if (to.held) {
        put(997, () => someone(d, at, snap(at.x), snap(at.y), body, true));
        continue;
      }
      if (at.hole && (time - at.hole.time > FILLS || still)) at.hole = undefined;
      if (at.hole) {
        const { hole } = at;
        const left = 1 - (time - hole.time) / FILLS;
        put(hole.depth - 0.06, () => {
          for (const part of ["behind", "front"])
            trace.heap(earth, d.family, part, hole.x, hole.y + 1, Math.min(1, left * 2));
        });
        if (time - hole.time < 0.9)
          put(hole.depth + 0.02, () => trace.clods(dot, d.family, hole.x, hole.y, time - hole.time, 0.3));
      }
      if (at.dug !== undefined) {
        at.depth = home.depth;
        const [x, y] = [snap(at.x), snap(at.y)];
        put(at.depth, () => (at.door ? indoors(d, at, x, y) : someone(d, at, x, y, body, true)));
        if (follows?.(d.family, d.life)) put(996, () => star(x, y + 4));
        continue;
      }
      const tile = m.spot(d) ?? resting(m, d);
      at.depth = tile.x + tile.y;
      const [x, y] = [snap(at.x), snap(at.y)];
      // Who walks at night carries a light.
      if (d.path.length) lamp(x, y - 6, 40, WARM, 0.9, 8);
      // Under the apple tree they are in front of the trunk, where they can be seen.
      const near =
        Math.hypot(tile.x - map.home.x, tile.y - map.home.y) < 1.2 && y > project(map.home.x, map.home.y).y - 6;
      // On the way to a thing they are where their feet are, not yet where they go.
      const way = strolls && moves ? map.home.x + map.home.y + (y - project(map.home.x, map.home.y).y) / LOW : null;
      // society: who stands where the rules did not put them is as deep as the ground under their feet.
      const ranked =
        act && (!d.path.length || act.x !== null) ? (depthAt(at.x, at.y) ?? at.depth) + (act.rank ?? 0) : undefined;
      if (ranked !== undefined) at.depth = ranked;
      const depth = ranked ?? Math.max(way ?? away?.depth ?? tile.x + tile.y, near ? map.home.x + map.home.y + 0.1 : 0);
      at.drawn = depth;
      if (act || at.loot > time) acts.prop({ put, pen, deep, stamp, dot }, at, depth + 0.1, body, time); // society
      if (!motion.twin && acts.warns(d)) put(998, () => warning(x, y)); // society
      if (follows?.(d.family, d.life)) put(996, () => star(x, y - body.lift + body.tall, d.asks));
      const sits = away?.use === "nest" && !moves;
      put(depth + 0.1, () => someone(d, at, x, y, sits ? { ...body, sunk: 2 } : body, to.under || sits));
    }
    motion.began = true;
    // society: the dead, who has just left, and the lines between two of them.
    acts.draw({ put, pen, deep, mark, dot, lamp, depthAt, figure, heap, clods, seen }, time, {
      state,
      feet,
      bonds,
      chosen,
    });
    shaft(); // trials
    attempt(signs);
    altar(!motion.twin && flock >= FLOCK && flock > foes);
    for (const r of rocks) {
      if (r.t >= 1) continue;
      const q = r.family === undefined ? r.p : (gone.find((g) => g.family === r.family) ?? feet.get(r.family) ?? r.p);
      if (r.thing && r.thing.kind !== "road") put(r.x + r.y, () => whole(r.thing, r.p));
      const wide = snap(4 + r.t * 9);
      pen.fillStyle = "#4a124166";
      shadeBelow(q.x, q.y - 2, wide, 5);
      put(996, () => stamp("boulder", q.x, q.y - (1 - r.t ** 2) * 190));
    }
    for (const r of rocks)
      if (r.t >= 1 && !r.landed) {
        r.landed = true;
        // Who has a shell may live: then there are only chips of stone here, and the shell breaks (see `cracks`).
        const hitten = gone.some(
          (g) =>
            g.cause === "crushed" && (r.family === undefined ? Math.abs(g.time - r.time) < 0.1 : g.family === r.family),
        );
        const under = tileAt(r.p);
        const depth = under ? under.x + under.y + 0.3 : undefined;
        r.depth = depth;
        // On free ground it stays there, as one of the marks.
        r.stays = state.marks.some((k) => k.x === r.x && k.y === r.y && ruined(k) === "boulder");
        r.broke = r.family !== undefined && !hitten;
        fx.emit("crash", { x: r.p.x, y: r.p.y, person: hitten, power: 1, depth, breaks: !r.stays && !r.broke }, time);
      }
    for (const r of rocks) {
      if (r.t < 1 || r.stays || r.broke) continue;
      // It is heavy: it goes into the ground a little, and lies there for a moment before it breaks.
      if (r.t < LIES) put((r.depth ?? 995) + 0.02, () => stamp("boulder", r.p.x, r.p.y + (r.t < 1.2 ? 3 : 2)));
      else {
        r.broke = true;
        fx.emit("crumble", { x: r.p.x, y: r.p.y, depth: r.depth && r.depth + 0.03 }, time);
      }
    }
    motion.rocks = rocks.filter((r) => r.t < 2);
    motion.gone = gone.filter((g) => time - g.time < LEAVING);
    for (const g of motion.gone) if (!g.told) attempt(() => passing(g));
    if (!film?.clean) attempt(spill);
    for (const c of state.crows ?? []) attempt(() => crow(c));
    for (const id of motion.crows.keys()) if (!state.crows?.some((c) => c.id === id)) motion.crows.delete(id);
    garden();
    motion.falls = motion.falls.filter((f) => time - f.time < 9);
    for (const f of motion.falls) {
      const k = Math.min(1, ((time - f.time) / 0.55) ** 2);
      if (k === 1 && !f.lands) {
        f.lands = true;
        fx.emit("crash", { x: f.x, y: f.to, power: 0.3 }, time);
        const blood = { x: f.x, y: f.to, power: 0.8, dx: 0, dy: 1, cause: "eaten", depth: f.depth + 0.05 };
        fx.emit("gore", blood, time);
        stain({ x: f.x, y: f.to }, 9);
      }
      if (ART.crowDead)
        put(k < 1 ? 995 : f.depth, () => stamp(k < 1 ? "crowDive" : "crowDead", f.x, f.y + (f.to - f.y) * k));
    }
    for (const g of motion.gone) put(g.cause === "fell" && time - g.time < 0.9 ? 995 : 990, () => farewell(g));
    if (hover && !refusal && ["roof", "tree", "house", "road", "pantry", "altar"].includes(tool)) {
      const p = project(hover.x, hover.y);
      put(hover.x + hover.y + 0.05, () => {
        pen.globalAlpha = 0.7;
        if (tool === "tree") stamp("orchard", p.x, p.y);
        else if (tool === "house") stamp(`house${state.things.length % HOUSES}`, p.x, p.y);
        else if (tool === "road") road(hover, m);
        else if (tool in AGED) aged({ kind: tool }, p.x, p.y);
        else {
          floors({ rooms: 1 }, p.x, p.y);
          front({ rooms: 1 }, p.x, p.y);
        }
        pen.globalAlpha = 1;
      });
    }
    // What the hand is about to do hangs over the place.
    if (hover && power && !refusal && !rocks.some((r) => r.t < 1)) {
      const q = (aim !== null && feet.get(aim)) || project(hover.x, hover.y);
      const float = still ? 0 : Math.sin(time * 3) * 2;
      if (tool === "rock") {
        pen.fillStyle = "#4a124155";
        shadeBelow(q.x, q.y - 2, 9, 5);
        put(996, () => stamp("boulder", q.x, q.y - 46 + float));
      } else if (tool === "fire") {
        lamp(q.x, q.y - 20, 46, BLAZE, 1, 20);
        put(996, () => stamp(`spark${still ? 0 : Math.floor(time * 9) % 2}`, q.x, q.y - 22 + float));
      }
    }
    const led = lead !== null && feet.get(lead);
    if (led) arrow(led.x, led.y - 30);
    const airs = { time: still ? 0 : time, season, night: now.night, homes, wind: Math.max(1, wind) };
    attempt(() => alive.draw(brush, airs));
    attempt(() =>
      fx.draw({ ...brush, light: shines }, { time, season, night: now.night, wind: Math.max(1, wind), gore }),
    );
    /** The whole island again, smaller, with its first corner at x, y. */
    const again = (x, y, k) => {
      pen.drawImage(ground(season), x, y, WIDTH * k, HEIGHT * k);
      deep.drawImage(land, x, y, WIDTH * k, HEIGHT * k);
    };
    const lends = { lamp, figure, shadow, place, heap, island: again, emit: (kind, at) => fx.emit(kind, at, time) };
    film?.paint({ ...brush, ...lends, corner, size });
    stand.sort((a, b) => a.depth - b.depth);
    for (const s of stand) attempt(s.draw);
    pen.globalAlpha = deep.globalAlpha = 1;

    /**
     * How the body answers the hand, from the deeds that someone remembers, whatever they feel: over 0 they keep away from
     * it, from a little to a lot, and under 0 they turn to it.
     */
    function heed(d, mind) {
      if (mind === "worships") return feels(d) === "asleep" ? 0 : -1;
      const wary = mind === "hates" ? 2 : mind === "doubts" ? 1 : d.deed?.what === "saw kill" ? 0.5 : 0;
      if (!wary || (feels(d) === "asleep" && d.state !== "hiding")) return 0;
      return wary + (hand.harm ? 1 : 0);
    }
    // society
    function heap(n, part, x, y, alpha) {
      trace.heap(earth, n, part, x, y, alpha);
    }
    function clods(n, x, y, t, long) {
      trace.clods(dot, n, x, y, t, long);
    }
    /** The same mark over who a crow chose, over who strikes and over who was hurt. */
    function warning(x, y) {
      exclaims(x, y - 28 - (still ? 0 : snap(Math.abs(Math.sin(time * 5)) * 2)));
    }
    function exclaims(x, up) {
      if (density > 1) return sign("hurt", x - 1, up);
      mark("#fff4e2", x - 2, up - 2, 5, 11);
      mark("#a81c3a", x - 1, up - 1, 3, 6);
      mark("#a81c3a", x - 1, up + 6, 3, 2);
    }
    /** An apple falls from the hand to a head, jumps once, and is eaten there in three bites. */
    function apple(f, p) {
      const t = time - f.time;
      if (!still && t > FALLS && !f.down) {
        f.down = true;
        if (p.dug === undefined) p.landed = time;
      }
      if (!still && t > EATEN) return;
      const jump = (t - FALLS) / 0.2;
      const high = still ? 8 : t < FALLS ? 46 * (1 - (t / FALLS) ** 2) : jump < 1 ? 16 * jump * (1 - jump) : 0;
      const bites = still ? 0 : Math.max(0, Math.min(2, Math.floor((t - 0.66) / 0.24) + 1));
      const [x, y] = [snap(p.x) - 3, snap(p.y) - 20 - snap(high)];
      if (density > 1) {
        const wide = signWide("apple");
        const left = [wide, wide * 0.62, wide * 0.38][bites];
        for (const to of [pen, deep]) {
          to.save();
          to.beginPath();
          to.rect(x, y - 8, snap(left), 24);
          to.clip();
        }
        sign("apple", x, y - 2);
        for (const to of [pen, deep]) to.restore();
        if (bites) mark("#fff4e2", x + snap(left) - pixel, y + 2, 2 * pixel, 3);
        return crumbs(t, bites, x, y);
      }
      // The side that was eaten is gone, and the white of the apple is seen.
      const wide = [5, 3, 2][bites];
      mark(INK, x + 1, y, wide, 7);
      mark(INK, x, y + 1, wide + 2, 5);
      mark("#df4a58", x + 1, y + 1, wide, 5);
      mark("#ffd0d0", x + 1, y + 1, Math.min(2, wide - 1), 1);
      if (bites) mark("#fff4e2", x + wide, y + 2, 1, 3);
      mark("#1f8f4d", x + 3 - bites, y - 2, 3, 2);
      crumbs(t, bites, x, y);
    }
    function crumbs(t, bites, x, y) {
      const crumb = ((t - 0.66) % 0.24) / 0.24;
      if (bites) for (const side of [-1, 1]) dot("#fff4e2", x + 3 + side * (3 + crumb * 5), y + 5 + crumb * 9, 1, 1);
    }
    /** Over who the player goes along with: beside what they ask for. */
    function star(x, y, asks = false) {
      const [left, up] = [x - (asks ? 17 : 3), y - 29];
      // On a dark plate: the valley is full of yellow flowers.
      mark(INK, left - 2, up - 1, 11, 9);
      mark(INK, left - 1, up - 2, 9, 11);
      for (const [from, wide, down] of STAR) mark(C.y, left + from, up + down, wide, 1);
    }
    /** Where someone at rest is in the picture, for the film. */
    function place(d) {
      const [p, tile] = [standing(m, d), m.spot(d) ?? resting(m, d)];
      const near = p.y > project(map.home.x, map.home.y).y - 6;
      return { x: p.x, y: p.y, depth: Math.max(tile.x + tile.y, near ? map.home.x + map.home.y + 0.1 : 0) + 0.1 };
    }
    /** The dew of who gives thanks leaves the head and goes up, out of the picture. */
    function offers(d, at, since) {
      const k = still ? 0.12 : (since - SPILLS) / RISES;
      if (k < 0 || k >= 1) return;
      const [x, from] = [snap(at.x), snap(at.y) - 18];
      const to = Math.min(from - 60, corner.y - 14);
      const t = Math.max(0, (k - 0.12) / 0.88);
      lamp(x, from + (to - from) * t * t, 34, DEW, 1, 14);
      put(997, () => trace.offering(brush, d.family, x, from, to, k));
    }
    /** When more of them worship than hate, there are stones and a drop that shines for whoever takes care of them. */
    function altar(stands) {
      const free = (s) =>
        ![0, 1].some((a) => [0, 1].some((b) => taken.has(`${Math.round(s.x) + a} ${Math.round(s.y) + b}`)));
      const spot = stands ? (shrines.find(free) ?? null) : null;
      if (spot && spot !== motion.altar && motion.altar !== undefined) fx.emit("build", spot.p, time);
      motion.altar = spot;
      if (!spot) return;
      const { x, y } = spot.p;
      const float = still ? 0 : snap(Math.sin(time * 1.6) * 1.5);
      put(spot.x + spot.y, () => {
        shadow("cairn", x, y);
        stamp("cairn", x, y);
      });
      put(spot.x + spot.y + 0.02, () => {
        stamp("drop", x, y - 23 + float);
        trace.halo(dot, x, y - 27 + float, still ? 1 : time);
      });
      lamp(x, y - 26, 58, GOLDEN, 1.1, 14);
    }
    /** trials: the light of the god, from the sky to the ground, while it lasts. */
    function shaft() {
      const s = lightOf(state);
      if (!s) return;
      const on = feet.get(s.who);
      const { x, y } = on && state.dwellers[s.who]?.life === s.life ? on : project(s.x, s.y);
      if (!seen({ x, y }, 140)) return;
      // It opens in the time of the screen, so also when the one of the valley is stopped, and closes in its last part.
      if (motion.beam?.at !== s.at)
        motion.beam = { at: s.at, time: motion.began && state.now - s.at < 60 ? time : -99 };
      const since = time - motion.beam.time;
      const left = Math.min(1, (s.until - state.now) / 12);
      const depth = on?.drawn ?? depthAt(x, y) ?? 400;
      const lit = { ...brush, light: shines };
      put(depth - 0.04, () => fx.floor(lit, x, y, since, left));
      put(987, () => fx.beam(lit, x, y, since, left, time));
    }
    /** A thing that a rock has not reached yet. */
    function whole(t, p) {
      if (t.kind !== "roof" || !t.rooms) return stamp(looks(t), p.x, p.y);
      floors(t, p.x, p.y);
      front(t, p.x, p.y);
    }
    /** The moment when someone dies: what it does to the body, and what it leaves on the ground. */
    function passing(g) {
      const since = time - g.time;
      if (g.cause === "fell" && g.edge === undefined) {
        // Where the land begins below them, if they fall behind it.
        g.edge = null;
        for (let y = g.y + 2; y < g.y + 60 && g.edge === null; y += 2) if (tileAt({ x: g.x, y })) g.edge = y;
      }
      if (since < ({ crushed: DROP, eaten: 0, fell: 0.1 }[g.cause] ?? 0)) return;
      g.told = true;
      const at = { x: g.x, y: g.y, cause: g.cause };
      if (g.cause === "drowned") {
        fx.emit("splash", at, time);
        fx.emit("drown", at, time);
      } else if (g.cause === "fell") fx.emit("fall", { ...at, behind: g.edge !== null }, time);
      else if (g.cause === "crushed") stain(g, 15);
      else if (g.cause === "murdered") {
        // society
        fx.emit("crash", { ...at, power: 0.35, depth: (g.depth ?? 0) + 0.3 }, time);
        fx.emit("gore", { ...at, power: 0.6, dx: g.side, dy: -0.2 }, time);
        stain({ ...g, x: g.x + g.side * 5 }, 14);
      } else if (g.cause === "eaten") {
        fx.emit("gore", { ...at, power: 1, dx: g.flip ? 1 : -1, dy: -0.5 }, time);
        stain(g, 13);
      } else if (g.cause === "burned") {
        fx.emit("quench", { ...at, wet: false }, time);
        stain(g, 11, "burned");
      } else if (g.cause !== "left") fx.emit("pollen", { ...at, y: g.y - 8 }, time);
    }
    function stain(p, size, kind = "sap") {
      motion.stains = [
        ...motion.stains.slice(-120),
        { x: p.x, y: p.y, depth: p.depth ?? 0, size, kind, seed: Math.round(time * 97) % 997, at: state.now, wash: 0 },
      ];
    }
    /** Blood stays on the ground until it is old, and the rain takes it away. */
    function spill() {
      motion.stains = motion.stains.filter((s) => s.at <= state.now && state.now - s.at < STAYS && s.wash < 1);
      const falls = clouds.filter((c) => c.rain);
      for (const s of motion.stains) {
        if (film?.rains || falls.some((c) => Math.hypot(s.x - c.px, (s.y - c.py - CLOUD) * 2) < c.wide * HALF * 1.3))
          s.wash += passed * 0.22;
        if (!seen(s)) continue;
        fx.stain(s.x, s.y, {
          kind: s.kind,
          seed: s.seed,
          size: s.size * (1 - s.wash),
          age: (state.now - s.at) / STAYS,
        });
        if (s.kind === "burned" && gore) put(s.depth + 0.05, () => stamp("husk", s.x, s.y));
      }
    }
    /** A crow goes round over the village, hangs over who it has chosen, comes down, and flies away. */
    function crow(c) {
      if (!ART.crow0) return;
      const prey = c.prey === null ? null : (feet.get(c.prey) ?? gone.find((g) => g.family === c.prey));
      const middle = project(map.home.x, map.home.y);
      // With less motion it hangs in one place, beside the apple tree, and is not seen leaving.
      const beat = still ? 0 : time;
      if (still && c.gone !== null) return;
      const turn = beat * 0.8 + c.id;
      const round_ = still
        ? { x: middle.x - 56, y: middle.y - 44 - (c.id % 3) * 9, high: 50 }
        : { x: middle.x + Math.cos(turn) * 120, y: middle.y - 96 + Math.sin(turn) * 34, high: 96 };
      let to = round_;
      let dives = false;
      if (c.gone !== null) {
        const k = (state.now - c.gone) / LEAVES;
        const p = motion.crows.get(c.id) ?? round_;
        to = { x: p.x - 9, y: p.y - 5 - k * 3, high: 99 };
      } else if (prey && c.dive !== null) {
        const k = Math.min(1, (state.now - c.dive) / DIVE);
        dives = k > 0.62;
        const high = dives ? 74 * (1 - ((k - 0.62) / 0.38) ** 2) : 74 + Math.sin(beat * 3) * 4;
        to = { x: prey.x + (dives ? 0 : Math.cos(turn) * 16), y: prey.y - 6 - high, high };
        // Its shade gets smaller and darker over who it chose.
        const wide = snap(6 + (1 - k) * 12);
        pen.fillStyle = k > 0.6 ? "#4a124199" : "#4a124155";
        shadeBelow(prey.x, prey.y - 2, wide, 6);
        // When it comes down nobody needs the mark any more, and it would hang over the crow.
        if (!dives) put(998, () => warning(prey.x, prey.y));
      }
      const at = motion.crows.get(c.id) ?? { x: bounds.left - 60, y: bounds.top - 40 };
      const k = still ? 1 : dives ? 0.35 : 0.06;
      const next = { x: at.x + (to.x - at.x) * k, y: at.y + (to.y - at.y) * k };
      const flip = next.x > at.x + 0.05 || (Math.abs(next.x - at.x) <= 0.05 && at.flip);
      motion.crows.set(c.id, { ...next, flip });
      const wing = dives ? 2 : Math.floor(beat * (c.gone !== null ? 11 : 7)) % 4;
      const name = dives && ART.crowDive ? "crowDive" : `crow${wing}`;
      put(996, () => stamp(name, next.x, next.y, { flip }));
    }
    /** What hangs on the apple tree: the golden fruit, and the serpent while there is one. */
    function garden() {
      const p = project(map.home.x, map.home.y);
      const depth = map.home.x + map.home.y + 0.02;
      const step = plenty
        ? STEPS
        : state.bloom > 0.02
          ? Math.min(STEPS - 1, 1 + Math.floor(state.bloom * (STEPS - 1)))
          : 0;
      if (step) {
        const [x, y] = [p.x + CROWN[0] + snap(gust(p, 1) * 0.7), p.y + CROWN[1]];
        put(depth + 0.02, () => trace.flower(earth, step, x, y));
        if (step === STEPS) lamp(x, y - 12, 120, GOLDEN, 1.3, 26);
        if (motion.step < step && !still) {
          const many = step === STEPS ? 5 : 1;
          for (let i = 0; i < many; i++)
            fx.emit("pollen", { x: x + (i - (many - 1) / 2) * 7, y: y - 6, seed: i * 31 }, time);
        }
      }
      motion.step = step;
      if (!state.fruit || !ART.fruit) return;
      const swing = still ? 0 : snap(Math.sin(time * 1.7) * 0.8);
      put(depth, () => stamp("fruit", p.x + FRUIT[0] + swing, p.y + FRUIT[1]));
      lamp(p.x + FRUIT[0], p.y + FRUIT[1], 34, [1, 0.8, 0.3], 0.8 + (still ? 0 : Math.sin(time * 2) * 0.15), 12);
      if (ART.serpent0)
        put(depth + 0.01, () =>
          stamp(`serpent${!still && time % 2.6 < 0.3 ? 1 : 0}`, p.x + SERPENT[0], p.y + SERPENT[1]),
        );
    }
    /** How someone goes: what happened to the body, and then the soul. */
    function farewell(g) {
      /** `high`: how much of the body is over the water. */
      const body = (mood, x, y, high = 14, alpha = 1) =>
        figure(
          { ...g, mood, face: { ...g.face, left: "squeeze", right: "squeeze", mouth: "gasp", brows: ["", ""] } },
          { ...pose({ n: 0 }, 0), sunk: 14 - high || 0 },
          x,
          y + 1,
          alpha,
        );
      const faints = (k) => {
        const low = Math.min(5, Math.floor(k * 8));
        const shape = { ...pose({ n: 0 }, 0), tall: -low, wide: Math.round(low * 0.8), nod: low, sway: low ? 1 : 0 };
        const face = { ...g.face, left: "shut", right: "shut", mouth: "flat", brows: ["", ""] };
        figure({ ...g, mood: "AWAKE", face }, shape, g.x, g.y + 1, k > 0.8 ? (1 - k) * 5 : 1);
      };
      let t = time - g.time;
      const wait =
        { crushed: DROP, drowned: 0.8, fell: 0.9, murdered: 0.9, eaten: 0, burned: 0 }[g.cause] ?? (still ? 0 : FAINTS);
      if (g.cause === "left" || (g.cause === "murdered" && t < wait)) return;
      if (t < wait) {
        if (g.cause === "crushed") return body("HURT", g.x, g.y);
        if (g.cause === "fell") {
          const x = g.x + Math.sin(t * 14) * 2;
          const y = g.y + t * t * 260;
          // Behind the island they go down behind its edge, and not over it.
          return g.edge === null || y < g.edge
            ? body("HURT", x, y)
            : y < g.edge + 14 && body("HURT", x, g.edge, 14 - y + g.edge);
        }
        // Who dies of hunger, of cold or of years gets weak, and falls down first.
        if (g.cause !== "drowned") return faints(t / wait);
        const k = t / wait;
        return body("HURT", g.x, g.y, Math.max(1, Math.round(14 - k * 13)));
      }
      if (g.cause === "fell") return;
      // First one sees what happened, and then the soul goes.
      const stays = SOUL[g.cause] ?? 0;
      if (t < wait + stays) return;
      t = (t - wait - stays) / (LEAVING - wait - stays);
      body("GHOST", g.x + (still ? 0 : Math.sin(t * 7) * 3), g.y - t * 34, 14, 0.9 * (1 - t));
    }
    function mill(t, p, depth) {
      const works = m.grinds();
      put(depth, () => stamp(looks(t), p.x, p.y, { dark: !works }));
      const turn = works ? Math.floor(time * 7 * wind) % 4 : 0;
      put(depth + 0.05, () => stamp(t.fixed ? `blades${turn}` : "bladesOld", p.x + HUB[0], p.y - HUB[1]));
      if (works) {
        lamp(p.x + 6, p.y - 6, 70, WARM, 0.95, 12);
        put(depth + 0.3, () => stamp("compost", p.x + 17, p.y + 5));
        homes.push({ x: p.x + 2, y: p.y - 66 });
      }
      if (!t.fixed) offer(t, p.x, p.y - 76);
    }
    /** The boat rests on the river, or flies to one of the far islands and back. */
    function boat(t, p, depth) {
      const bob = still ? 0 : snap(Math.sin(time * 1.1));
      if (!t.fixed) {
        put(depth, () => stamp("boatOld", p.x, p.y));
        return offer(t, p.x, p.y - 22);
      }
      const gone = t.left === null ? SAIL : state.now - t.left;
      const there = isle(Math.floor(scatter(t.left ?? 0) * ISLES.length));
      const way = gone >= SAIL ? 0 : Math.min(1, gone / FLIGHT, (SAIL - gone) / FLIGHT);
      const soft = way * way * (3 - 2 * way);
      const to = {
        x: p.x + (there.x - p.x) * soft,
        y: p.y + (there.y - 14 - p.y) * soft - Math.sin(way * Math.PI) * 46,
      };
      const ship = motion.ship ?? to;
      const k = still || Math.hypot(to.x - ship.x, to.y - ship.y) > 400 ? 1 : 0.2;
      motion.ship = { x: ship.x + (to.x - ship.x) * k, y: ship.y + (to.y - ship.y) * k };
      const { x, y } = motion.ship;
      put(way ? 999 : depth, () => stamp(`ship${still ? 0 : Math.floor(time * 2.5) % 2}`, x, y + bob));
      lamp(x - 8, y - 6, 54, WARM, 0.95, 10);
    }
    /** A mark over what can be repaired now. */
    function offer(t, x, y) {
      if (layer !== "alone" && state.seeds >= COST[t.kind]) arrow(x, y);
    }
    function arrow(x, y) {
      const top = Math.round(y) - 12 + (still ? 0 : Math.round(Math.abs(Math.sin(time * 3)) * -4));
      if (density > 1) return put(998, () => sign("arrow", x - 7, top));
      put(998, () => {
        for (const [row, half] of [3, 3, 3, 7, 6, 5, 4, 3, 2, 1].entries()) mark(INK, x - half, top + row, half * 2, 1);
        for (const [row, half] of [2, 2, 2, 5, 4, 3, 2, 1].entries()) mark(C.y, x - half, top + 1 + row, half * 2, 1);
      });
    }

    /**
     * What someone lacks, now and then: { icon, prays }, or null. Who trusts or worships asks the player for it, and the
     * others only think of it: a roof in the land that they are afraid of, or something to eat.
     */
    function lacks(d, at) {
      if (!at.rests || at.busy || isLit(d) || at.born > time - 1 || aim === d.family || held || film) return null;
      const feel = feels(d);
      if (feel === "asleep") return null;
      const own = (d.asks?.side ?? d.side) === BRAMBLES ? "purple" : "red";
      if (["trusts", "worships"].includes(belief(d)) && d.asks !== undefined) {
        if (!d.asks || (!still && (time * 0.11 + scatter(d.family * 3)) % 1 > 0.5)) return null;
        return { icon: d.asks.what === "roof" ? own : d.asks.what, prays: true };
      }
      if (!still && (time * 0.16 + scatter(d.family * 3)) % 1 > 0.3) return null;
      if (feel === "hungry") return { icon: "apple" };
      const roof = d.fears && [BRAMBLES, THORNS].includes(d.side) && m.waiting(d.side) > 0;
      return roof ? { icon: own } : null;
    }
    /** The signs over the heads. Each one finds a place where it covers no face and no other sign, or waits for its turn. */
    function signs() {
      const placed = [];
      const faces = (x, y) => {
        for (const q of feet.values()) if (Math.abs(x - q.x) < 9 && y > q.y - 16 && y < q.y) return true;
        return false;
      };
      const tree = project(map.home.x, map.home.y);
      const flower = [tree.x + CROWN[0], tree.y + CROWN[1]];
      const blooms = plenty || state.bloom > 0.02;
      const meets = (x, y) => {
        const [left, top, right, bottom] = [x - 7, y - 28, x + 8, y - 12];
        if (placed.some((s) => s.x - 7 < right && s.x + 8 > left && s.y - 28 < bottom && s.y - 12 > top)) return true;
        if (blooms && left < flower[0] + 13 && right > flower[0] - 13 && top < flower[1] && bottom > flower[1] - 25)
          return true;
        for (const q of feet.values())
          if (q.x - 7 < right && q.x + 7 > left && q.y - 13 < bottom && q.y - 2 > top) return true;
        return false;
      };
      for (const d of state.dwellers) {
        const at = feet.get(d.family);
        if (!at) continue;
        const lack = lacks(d, at);
        // An answer, and not only an end: there is gold in the air.
        if (at.prayed && !d.asks && (d.faith ?? 0) > at.faith && !still)
          fx.emit("pollen", { x: at.x, y: at.y - 14 }, time);
        at.prayed = Boolean(d.asks);
        at.faith = d.faith ?? 0;
        at.asks = Boolean(lack?.prays);
        if (!lack) {
          at.room = undefined;
          continue;
        }
        const [x, y] = [snap(at.x), snap(at.y)];
        if (!seen(at)) continue;
        if (at.room === undefined || (at.room && meets(x + at.room[0], y + at.room[1])))
          at.room = ROOMS.find(([dx, dy]) => !meets(x + dx, y + dy)) ?? null;
        if (!at.room) continue;
        const { room } = at;
        placed.push({ x: x + room[0], y: y + room[1] });
        put(989, () =>
          lack.prays
            ? trace.prayer(mark, lack.icon, x, y, room, (cx, cy) => cy < y - 15 && faces(cx, cy))
            : bubble(lack.icon, x - 6 + room[0], y - 27 + room[1]),
        );
      }
    }
    function bubble(icon, left, top) {
      if (icon === "sick") {
        bubble("apple", left, top);
        // The same apple, gone bad.
        mark("#6f5483", left + 3, top + 5, 7, 5);
        mark(INK, left + 4, top + 6, 2, 2);
        mark(INK, left + 7, top + 7, 2, 2);
        mark("#a8e05f", left + 6, top + 5, 1, 1);
        return;
      }
      if (density > 1) {
        sign("bubble", left, top);
        return sign(icon, left + (icon === "apple" ? 3 : 2), top + 2);
      }
      mark(INK, left + 1, top, 11, 13);
      mark(INK, left, top + 1, 13, 11);
      mark(C.b, left + 1, top + 1, 11, 11);
      mark(INK, left + 5, top + 13, 3, 2);
      mark(C.b, left + 6, top + 12, 1, 2);
      if (icon === "apple") {
        mark("#df4a58", left + 4, top + 5, 5, 5);
        mark("#ffd0d0", left + 4, top + 5, 2, 2);
        mark("#1f8f4d", left + 6, top + 3, 3, 2);
        return;
      }
      const colour = icon === "purple" ? "#8b4fb0" : "#e0724a";
      for (let i = 0; i < 4; i++) mark(colour, left + 6 - i, top + 2 + i, i * 2 + 1, 1);
      mark(INK, left + 3, top + 6, 7, 1);
      mark(colour, left + 4, top + 7, 1, 4);
      mark(colour, left + 8, top + 7, 1, 4);
    }

    /** Gold under who worships, and dark red under who hates. Who never thought of it has nothing. */
    function creed(d, x, y) {
      const colour = layer === "faith" && FAITHS[belief(d)];
      if (!colour) return;
      pen.fillStyle = colour;
      if (density === 1) {
        pen.fillRect(x - 10, y - 1, 20, 5);
        pen.fillRect(x - 8, y - 2, 16, 7);
      } else shadeBelow(x, y - 2, 10, 7);
    }
    /** Behind their own door: they slip in, and then only the eyes are seen. */
    function indoors(d, at, x, y) {
      const t = time - at.dug;
      creed(d, x, y + 3);
      if (t > 0.24 && acts.within(d)) return; // society: the door is closed, and nothing is seen
      if (t < 0.24) return figure({ ...at, mood: face(d) }, { ...pose({ n: 0 }, 0), ...SLIPS[t < 0.12 ? 0 : 1] }, x, y);
      const house = state.things.find((o) => o.id === d.home);
      // Who looks before coming out stands in the door, one at a time, in front of the eyes of the others.
      const family = state.dwellers.filter((o) => o.home === d.home && (o.state === "hiding" || dry(m, o)));
      const first = family.find((o) => o.peeks);
      if (first === d && at.guard < 0.4) {
        const turn = still ? 0 : Math.floor(time * 0.9 + scatter(d.family)) % 3;
        const looks = { look: [-1, 1, 0][turn], up: turn === 2 ? 1 : 0, wide: 0 };
        figure({ ...at, mood: face(d) }, { ...pose({ n: 0 }, 0), sunk: 3, ...looks }, x, y - 1);
      } else if (!first && house && t > 0.9 && at.guard < 0.4)
        trace.eyes(dot, d.family, family.indexOf(d), family.length, x, y - 7, still ? 1 : time);
      if (chosen === d.family) pointed(x, y - 16);
    }
    function pointed(x, up) {
      if (density > 1) return sign("point", x - 4, up - 2);
      mark(INK, x - 4, up - 2, 8, 3);
      mark(INK, x - 2, up + 1, 4, 2);
      mark(C.y, x - 3, up - 1, 6, 1);
    }

    function someone(d, at, x, y, body, under) {
      const sunk = body.sunk ?? 0;
      const hop = snap(body.lift - body.tall - Math.min(9, sunk));
      const inGround = sunk > 2 && body.lift === 0;
      creed(d, x, y);
      if (at.trail && !still) dusty(at);
      // Deep in the ground the earth is closed over them, and only the shoot is out.
      const deepIn = inGround && sunk > 9 + (d.genes.feet ?? 0);
      if (inGround) trace.heap(earth, d.family, deepIn ? "over" : "behind", x, y + 1);
      if (layer === "fear" && d.fears) {
        const p = Math.min(1, d.fears.left / 2400);
        pen.fillStyle = p > 0.66 ? "#a81c3a" : p > 0.33 ? "#e0566a" : "#f5a3ae";
        if (density === 1) {
          pen.fillRect(x - 9, y - 1, 18, 5);
          pen.fillRect(x - 7, y - 2, 14, 7);
        } else shadeBelow(x, y - 2, 9, 7);
      }
      if (!under) {
        // The shade stays on the ground, and gets smaller as they leave it.
        const near = Math.max(3, 6 - body.lift * 0.45);
        pen.fillStyle = "#4a124155";
        shadeBelow(x, y - 1, near, 3);
      }
      figure({ ...at, mood: face(d) }, body, x, y + (deepIn ? 0 : inGround ? 4 : 1));
      if (inGround && !deepIn) trace.heap(earth, d.family, "front", x, y + 1);
      if (at.dug !== undefined && time - at.dug < DIG + 0.4)
        trace.clods(dot, d.family, x, y, time - at.dug - 0.14, DIG);
      if (!still && time - at.cracks < SHATTERS) trace.chips(dot, d.family, x, y - 9, time - at.cracks);
      if (d.state === "bringing") stamp("drop", x, y - 11 - hop);
      if (!d.path.length && !still && feels(d) === "asleep") {
        const t = (time * 0.4 + scatter(d.family)) % 1;
        const [zx, zy] = [x + 6 + Math.round(t * 5), y - 12 - Math.round(t * 9)];
        if (density > 1) sign("sleep", zx, zy);
        else
          for (const [a, b, w] of [
            [0, 0, 3],
            [1, 1, 1],
            [0, 2, 3],
          ])
            mark("#fff4e2", zx + a, zy + b, w, 1);
      }
      if (chosen === d.family || (aim === d.family && !held)) {
        pointed(x, y - 18 - hop);
      }
    }
    /** The dust behind who runs. */
    function dusty(at) {
      for (const [i, p] of at.trail.entries()) {
        const t = (time - p.time) / 0.6;
        if (t < 0 || t >= 1) continue;
        puff(p.x - 2, p.y - 1 - t * 3, 3.4 * (1 - t) + 0.6, 0.9 * (1 - t));
        puff(p.x + 3, p.y - t * 5 - (i % 2), 2.4 * (1 - t) + 0.6, 0.8 * (1 - t));
      }
    }

    attempt(() => alive.birds(brush, { time: still ? 1e6 : time, night: now.night }));
    for (const c of motion.thin) {
      const k = (time - c.time) / GATHERS;
      for (const to of [pen, deep]) to.globalAlpha = (1 - k) * (tool === "hand" ? 1 : 0.55);
      stamp(c.name, c.px, c.py - snap(k * 9));
      for (const to of [pen, deep]) to.globalAlpha = 1;
    }
    for (const c of clouds) {
      if (c.rain) {
        const foot = c.py + CLOUD;
        const many = Math.round((c.storm ? 320 : 150) * c.falls);
        for (let i = 0; i < many; i++) {
          const turn = scatter(i + c.id * 90) * Math.PI * 2;
          const far = Math.sqrt(scatter(i + 300)) * c.wide;
          const [dx, dy] = [Math.cos(turn) * far, Math.sin(turn) * far];
          const at = { x: c.x + dx, y: c.y + dy };
          const tile = { x: Math.round(at.x), y: Math.round(at.y) };
          const x = c.px + (dx - dy) * HALF;
          const end =
            c.mine || !map.ground(tile.x, tile.y)
              ? foot + (dx + dy) * LOW
              : project(tile.x, tile.y).y + (at.x + at.y - tile.x - tile.y) * LOW;
          const from = c.py + 6 + (dx + dy) * LOW * 0.35;
          const fall = (scatter(i + 600) + (still ? 0 : time * 1.8)) % 1;
          // The last part of the fall is the splash, or a ring on the water.
          if (fall > 0.9) {
            const open = fall > 0.95 ? 2 : 1;
            if (map.water(tile.x, tile.y)) {
              dot("#effcf9", x - open - 1, end, 1, 1);
              dot("#effcf9", x + open + 1, end, 1, 1);
              dot("#aee8ee", x - open, end - 1, open * 2 + 1, 1);
              dot("#aee8ee", x - open, end + 1, open * 2 + 1, 1);
            } else {
              dot("#dfe0ff", x - open, end - open, 1, 1);
              dot("#dfe0ff", x + open, end - open, 1, 1);
            }
          } else {
            const y = from + (end - from) * (fall / 0.9);
            dot(i % 3 ? "#5f5cc0" : "#a9a6f0", x, y, density === 1 ? 1 : pixel, c.storm ? 6 : 4);
            if (density > 1) dot("#dfe0ff", x - pixel, y + (c.storm ? 4 : 2), pixel, 2);
          }
        }
      }
      const thick = tool === "hand" ? 1 : 0.55;
      const sway = still ? 0 : snap(Math.sin(time * 1.3 + c.id) * 1.5);
      for (const [name, part] of c.rain && c.falls < 1
        ? [
            ["cloud", 1],
            [c.name, c.falls],
          ]
        : [[c.name, c.there]]) {
        for (const to of [pen, deep]) to.globalAlpha = thick * part;
        stamp(name, c.px, c.py + sway);
      }
      for (const to of [pen, deep]) to.globalAlpha = 1;
      if (!c.rain) {
        const [x, y] = [Math.round(c.px) - 12, Math.round(c.top + c.h) + 2];
        mark(INK, x, y, 24, 4);
        mark(C.b, x + 1, y + 1, 22, 2);
        mark("#5f5aa3", x + 1, y + 1, snap(22 * c.near), 2);
      }
    }
    if (motion.gold) trace.plenty(dot, { ...corner, ...size }, still ? 0 : time, motion.gold);
    // A storm has lightning: one soft light every few seconds, never a fast one.
    const storm = clouds.find((c) => c.storm && c.rain);
    const beat = (time % 6.5) / 0.7;
    const flash = storm && !still && beat < 1 ? (1 - beat) ** 2 : 0;
    if (flash > 0.35) attempt(() => bolt(storm, Math.floor(time / 6.5)));

    function bolt(c, n) {
      const turn = (scatter(n) - 0.25) * Math.PI;
      const [dx, dy] = [Math.cos(turn) * c.wide * 0.6, Math.sin(turn) * c.wide * 0.6];
      const end = c.py + CLOUD + (dx + dy) * LOW;
      let x = Math.round(c.px + (dx - dy) * HALF * 0.5);
      for (let y = Math.round(c.py + 16); y < end; y += 3) {
        const dx = Math.round((scatter(n * 31 + y) - 0.5) * 7);
        if (density > 1) {
          for (let i = 0; i < 3 * density; i++) {
            const at = x + (dx * i) / (3 * density);
            dot("#ffffff", at, y + i * pixel, 1.5, pixel, "glows");
            dot("#cfc6ff", at + 1.5, y + i * pixel, pixel, pixel, "glows");
          }
          x += dx;
          continue;
        }
        x += dx;
        dot("#ffffff", x, y, 2, 4, "glows");
        dot("#cfc6ff", x + 2, y + 1, 1, 3, "glows");
      }
      lamp(x, end - 8, 150, [0.8, 0.8, 1], 2 / Math.max(0.3, now.night), 30);
    }

    motion.floats = motion.floats.filter((f) => time - f.time < 1.6);
    for (const f of motion.floats) {
      const p = feet.get(f.family);
      if (!p) continue;
      // Nobody is afraid of a stone before it lands.
      if (p.scared > f.time) f.time = p.scared;
      if (f.time > time) continue;
      if (f.kind === "apple") attempt(() => apple(f, p));
      else exclaims(p.x, p.y - 26 - (still || time - f.time > 0.16 ? 0 : snap((1 - (time - f.time) / 0.16) * 5)));
    }

    if (!shine) {
      plain.globalCompositeOperation = "source-over";
      plain.fillStyle = art.SKY;
      plain.fillRect(0, 0, canvas.width, canvas.height);
      plain.imageSmoothingEnabled = density > 1 && zoom % density !== 0;
      plain.drawImage(
        scene,
        density === 1 ? 0 : (corner.x - view.x) * zoom,
        density === 1 ? 0 : (corner.y - view.y) * zoom,
        size.w * zoom,
        size.h * zoom,
      );
      if (motion.gold) {
        plain.globalCompositeOperation = "soft-light";
        plain.fillStyle = `rgb(255 176 48 / ${0.55 * motion.gold})`;
        plain.fillRect(0, 0, canvas.width, canvas.height);
      }
      return;
    }
    const near = lamps
      .filter((l) => seen(l, l.radius))
      .sort((a, b) => b.radius * b.strength - a.radius * a.strength)
      .slice(0, LAMPS);
    near.forEach((l, i) => {
      spots.set([l.x - corner.x, l.y - corner.y, l.radius, l.high], i * 4);
      tints.set(
        l.colour.map((v) => v * l.strength * now.night),
        i * 3,
      );
    });
    shine({
      pictures: [scene, bump],
      view: [corner.x, corner.y],
      shift: [view.x - corner.x, view.y - corner.y],
      zoom,
      time: still ? 0 : time % 3600,
      now,
      lamp: spots,
      tint: tints,
      lamps: now.night > 0.02 ? near.length : 0,
      flash: flash * 0.4,
      focus,
      ...(film && { veil: film.veil, ember: film.ember }),
    });
  }

  // The little map shows the same picture, smaller.
  const box = {
    x: bounds.left - 8,
    y: bounds.top - 8,
    w: bounds.right - bounds.left + 16,
    h: bounds.bottom - bounds.top + 40,
  };
  const fitting = (mini) => {
    const k = Math.min(mini.width / box.w, mini.height / box.h);
    return { k, left: (mini.width - box.w * k) / 2, top: (mini.height - box.h * k) / 2 };
  };

  return {
    density,
    card: !!shine,
    /** How it draws, for the tests: with the pens of the card, on two canvases that the card lights, or only on a canvas. */
    way: lightingPass?.surfaces ? "pens" : shine ? "canvases" : "plain",
    free() {
      if (playing.get(canvas) === current) playing.delete(canvas);
      lightingPass?.free();
      for (const surface of [scene, bump, land, ...grounds, ...sheets, ...bumps]) {
        if (surface?.close) surface.close();
        else if (surface) surface.width = 0;
      }
    },
    draw,
    bounds,
    project,
    tileAt,
    footOf,
    /** Someone saw something terrible. A stone that is still in the air has to land first. */
    startle(family, time) {
      const at = feet.get(family);
      if (!at || motion.twin) return;
      const lands = motion.rocks.reduce((last, r) => Math.max(last, r.time + DROP), Math.max(time, acts.lands())); // society
      at.scared = lands + scatter(family * 11) * 0.16;
    },
    /** The camera comes to see something great: who has a part in it comes together. See scenes.js. */
    plays: (e, m, time, look) => acts.plays(e, m, feet, time, look),
    rests: () => acts.rests(),
    /** At dawn, who worships gives thanks. */
    gift(time) {
      if (!motion.twin) motion.gift = time;
    },
    float(family, kind, time) {
      // A cure has a large heart of its own (see effects.js).
      if (kind === "heart") return;
      motion.floats.push({ family, kind, time });
      // What an apple does begins when it arrives.
      const { did } = motion;
      if (kind === "apple" && did?.event && did.kind === "care" && did.family === family && !calmly)
        did.event.time += FALLS;
      motion.did = undefined;
    },
    /** A rock comes down on a tile, on the `thing` that stood there, or on someone. */
    rock({ x, y, family, thing }, time) {
      const p = (family !== undefined && feet.get(family)) || project(x, y);
      motion.rocks.push({ x, y, family, thing, p: { x: p.x, y: p.y }, time, t: 0 });
    },
    /** The face that someone has now, for a window. */
    faceOf: (family) => feet.get(family)?.face ?? null,
    /** Is this one drawn now? */
    someoneIs: (family) => feet.has(family),
    /** Where the feet of someone are in the picture, or null. */
    whereIs: (family) => feet.get(family) ?? null,
    /** Something was built on a tile, or happened there. */
    burst(x, y, time, kind = "build") {
      // In front of what was built, and behind what stands before it.
      fx.emit(kind, { ...project(x, y), depth: x + y + 0.25 }, time);
      if (kind === "build") motion.built = { x, y, time };
    },
    /** Something happened to someone. */
    effect(kind, family, time, more) {
      const p = feet.get(family);
      // A wound waits for the next picture, which knows if it was only the shell that broke.
      if (p && kind === "gore" && more?.cause === "hurt") p.wound = more;
      else if (p) motion.did = { kind, family, event: fx.emit(kind, { x: p.x, y: p.y, ...more }, time) };
    },
    /** The crow at a point of the picture. */
    crowAt(x, y, crows) {
      const near = crows
        .filter((c) => c.gone === null && motion.crows.has(c.id))
        .map((c) => [c.id, Math.hypot(motion.crows.get(c.id).x - x, motion.crows.get(c.id).y - 8 - y)])
        .filter(([, far]) => far < 26);
      return near.sort((a, b) => a[1] - b[1])[0]?.[0] ?? null;
    },
    /** A crow falls from the sky. */
    down(id, time) {
      const p = motion.crows.get(id);
      if (!p) return;
      motion.crows.delete(id);
      const tile = tileAt({ x: p.x, y: p.y + 74 });
      motion.falls.push({ ...p, to: p.y + 74, depth: tile ? tile.x + tile.y + 0.1 : 400, time });
    },
    forget: () => {
      feet.clear();
      spirits.forget();
      acts.forget(); // society
      Object.assign(motion, { floats: [], rocks: [], gone: [], stains: [], falls: [], ship: null, began: false });
      Object.assign(motion, { gift: null, altar: undefined, gold: undefined, step: undefined });
      motion.crows.clear();
      motion.skies?.clear();
      motion.thin = [];
      motion.holes.clear();
      fx.clear();
    },
    /** The cloud at a point of the picture, the nearest to the eye first. */
    cloudAt: (x, y) =>
      motion.clouds.findLast((c) => x >= c.left - 2 && x < c.left + c.w + 2 && y >= c.top - 2 && y < c.top + c.h + 7) ??
      null,
    /** The mill or the boat at a point of the picture: they are larger than their tile. */
    ruinAt(x, y, things) {
      const on = (name, p, dx = 0, dy = 0) => {
        if (!ART[name]) return false;
        const [, , w, h, ax, ay] = ART[name];
        const [left, top] = [p.x + dx - ax, p.y + dy - ay];
        return x >= left && x < left + w && y >= top && y < top + h;
      };
      return (
        things.find((t) => {
          if (t.kind in AGED) {
            const p = project(t.x, t.y);
            const [, , , , ax, ay] = ART[AGED[t.kind]];
            return Math.abs(x - p.x) < ax - 2 && y > p.y - ay + 2 && y < p.y + 2;
          }
          if (t.kind !== "mill" && t.kind !== "boat") return false;
          const p = t.kind === "boat" && t.fixed && motion.ship ? motion.ship : project(t.x, t.y);
          return on(t.kind === "mill" ? "mill" : t.fixed ? "ship0" : "boatOld", p);
        }) ?? null
      );
    },
    /** The house at a point of the picture, the nearest to the eye first: its roof covers the tiles behind it. Its picture
     * has empty corners, so the edge does not count. */
    houseAt(x, y, things) {
      const near = things.filter((t) => t.kind === "house").sort((a, b) => b.x + b.y - a.x - a.y);
      return (
        near.find((t) => {
          const [, , w, h, ax, ay] = ART[looks(t)];
          const p = project(t.x, t.y);
          const [left, top] = [p.x - ax, p.y - ay];
          return x >= left + 4 && x < left + w - 4 && y >= top + 6 && y < top + h;
        }) ?? null
      );
    },
    someoneAt(x, y) {
      const near = [...feet]
        .map(([family, p]) => [family, Math.hypot(p.x - x, p.y - 6 - y)])
        .filter(([, far]) => far < 11);
      return near.sort((a, b) => a[1] - b[1])[0]?.[0] ?? null;
    },
    /** The little map: the ground, what stands on it, the clouds and the part that the screen shows. */
    miniature(mini, m, view, follows = () => false) {
      const pen = mini.getContext("2d");
      const { k, left, top } = fitting(mini);
      const spot = (p) => [Math.round((p.x - box.x) * k + left), Math.round((p.y - box.y) * k + top)];
      const dot = (p, colour, w = 2, h = w) => {
        const [x, y] = spot(p);
        pen.fillStyle = colour;
        pen.fillRect(x - 1, y - 1, w, h);
      };
      pen.clearRect(0, 0, mini.width, mini.height);
      const season = Math.floor(m.state.now / SEASON) % SEASONS;
      pen.drawImage(
        ground(season),
        box.x * density,
        box.y * density,
        box.w * density,
        box.h * density,
        left,
        top,
        box.w * k,
        box.h * k,
      );
      dot(project(map.home.x, map.home.y), "#136b48", 4);
      for (const t of m.state.things)
        dot(
          project(t.x, t.y),
          {
            road: "#fff4dc",
            house: "#b8283f",
            tree: "#136b48",
            mill: "#f0b23c",
            boat: "#f0b23c",
            pantry: "#4fb8d8",
            altar: "#dccbd6",
          }[t.kind] ?? (t.stone ? "#76588a" : "#1f8f4d"),
          t.kind === "road" ? 2 : 3,
        );
      for (const c of m.sky) {
        pen.strokeStyle = "#3d3889";
        pen.beginPath();
        pen.ellipse(...spot(project(c.x, c.y)), c.wide * HALF * 1.41 * k, c.wide * LOW * 1.41 * k, 0, 0, 7);
        pen.stroke();
      }
      const stars = [];
      for (const d of m.state.dwellers) {
        if (d.state === "coming" || d.state === "dead") continue;
        const at = m.spot(d) ?? resting(m, d);
        dot(project(at.x, at.y), d.fears ? "#a81c3a" : "#fff", 2);
        if (follows(d.family, d.life)) stars.push(project(at.x, at.y));
      }
      for (const p of stars) {
        const [x, y] = spot(p);
        for (const [colour, long] of [
          [INK, 3],
          ["#ffd35c", 2],
        ]) {
          pen.fillStyle = colour;
          pen.fillRect(x - long, y - long + 2, 2 * long + 1, 2 * long - 3);
          pen.fillRect(x - long + 2, y - long, 2 * long - 3, 2 * long + 1);
        }
      }
      const [x, y] = spot({ x: view.left, y: view.top }).map((v) => Math.max(0, v));
      const [x2, y2] = spot({ x: view.right, y: view.bottom });
      pen.strokeStyle = INK;
      pen.strokeRect(x + 0.5, y + 0.5, Math.min(mini.width, x2) - x - 1, Math.min(mini.height, y2) - y - 1);
    },
    /** From a point of the little map to the picture. */
    fromMini(mini, x, y) {
      const { k, left, top } = fitting(mini);
      return { x: (x - left) / k + box.x, y: (y - top) / k + box.y };
    },
  };
}
