// The ground of each valley: an island in the sky, made from the seed. It has hills, a river with fords, a lake, and the
// two lands that hurt. Every island is measured before it is used, so that none is unfair, and the same seed gives the
// same one.
import { BRAMBLES, THORNS } from "../places.js";
import { between, luck } from "../village/luck.js";
import { STEP } from "./rules.js";

export const SIZE = 36;
const MIDDLE = (SIZE - 1) / 2;
export const at = (x, y) => y * SIZE + x;
export const inside = (x, y) => x >= 0 && y >= 0 && x < SIZE && y < SIZE;
const far = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const SIDES = [
  [1, 0],
  [0, 1],
  [-1, 0],
  [0, -1],
];
const beside = (x, y) => SIDES.map(([dx, dy]) => [x + dx, y + dy]).filter(([a, b]) => inside(a, b));
const everywhere = (visit) => {
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) visit(x, y, at(x, y));
};

/** Smooth noise from 0 to 1. `wide` is how many tiles its largest shapes take. */
export function noise(roll, wide, octaves = 3) {
  const N = 64;
  const grid = Float32Array.from({ length: N * N }, roll);
  const soft = (t) => t * t * (3 - 2 * t);
  const one = (x, y) => {
    const [i, j] = [Math.floor(x), Math.floor(y)];
    const [u, v] = [soft(x - i), soft(y - j)];
    const g = (a, b) => grid[(b & (N - 1)) * N + (a & (N - 1))];
    const top = g(i, j) + (g(i + 1, j) - g(i, j)) * u;
    return top + (g(i, j + 1) + (g(i + 1, j + 1) - g(i, j + 1)) * u - top) * v;
  };
  return (x, y) => {
    let [sum, most, size, strong] = [0, 0, 1 / wide, 1];
    for (let o = 0; o < octaves; o++) {
      sum += one(x * size + o * 17.3, y * size + o * 9.1) * strong;
      most += strong;
      size *= 2;
      strong /= 2;
    }
    return sum / most;
  };
}

/** The cheapest ways from a tile: { cost, came }. `price(from, to)` is the cost of a step, or Infinity. */
export function spread(start, price) {
  const cost = new Float64Array(SIZE * SIZE).fill(Infinity);
  const came = new Int16Array(SIZE * SIZE).fill(-1);
  const heap = [[0, start]];
  const push = (item) => {
    let i = heap.push(item) - 1;
    while (i && heap[(i - 1) >> 1][0] > heap[i][0]) {
      const up = (i - 1) >> 1;
      [heap[i], heap[up]] = [heap[up], heap[i]];
      i = up;
    }
  };
  const pop = () => {
    const top = heap[0];
    const end = heap.pop();
    if (!heap.length) return top;
    heap[0] = end;
    for (let i = 0; ; ) {
      let least = i;
      for (const k of [2 * i + 1, 2 * i + 2]) if (k < heap.length && heap[k][0] < heap[least][0]) least = k;
      if (least === i) return top;
      [heap[i], heap[least]] = [heap[least], heap[i]];
      i = least;
    }
  };
  cost[start] = 0;
  while (heap.length) {
    const [so, here] = pop();
    if (so > cost[here]) continue;
    for (const [x, y] of beside(here % SIZE, Math.floor(here / SIZE))) {
      const next = at(x, y);
      const total = so + price(here, next);
      if (total >= cost[next]) continue;
      cost[next] = total;
      came[next] = here;
      push([total, next]);
    }
  }
  return { cost, came };
}
/** The tiles from the start of a `spread` to another one, without the first. */
export function trail({ cost, came }, to) {
  if (cost[to] === Infinity) return null;
  const path = [];
  for (let i = to; came[i] >= 0; i = came[i]) path.unshift({ x: i % SIZE, y: Math.floor(i / SIZE) });
  return path;
}

/** Only the largest piece of land stays, and nothing is missing inside it. */
function whole(land) {
  const group = (value) => {
    const seen = new Uint8Array(SIZE * SIZE);
    const groups = [];
    everywhere((_x, _y, i) => {
      if (seen[i] || land[i] !== value) return;
      const found = [i];
      seen[i] = 1;
      for (const k of found)
        for (const [x, y] of beside(k % SIZE, Math.floor(k / SIZE)))
          if (!seen[at(x, y)] && land[at(x, y)] === value) {
            seen[at(x, y)] = 1;
            found.push(at(x, y));
          }
      groups.push(found);
    });
    return groups.sort((a, b) => b.length - a.length);
  };
  for (const piece of group(1).slice(1)) for (const i of piece) land[i] = 0;
  for (const hole of group(0)) {
    const edge = hole.some((i) => i % SIZE === 0 || i % SIZE === SIZE - 1 || i < SIZE || i >= SIZE * (SIZE - 1));
    if (!edge) for (const i of hole) land[i] = 1;
  }
}

function draw(seed, attempt) {
  const roll = luck(seed, "island", attempt);
  const field = (wide, octaves) => noise(roll, wide, octaves);
  const [shore, hills, warp, bends] = [field(9), field(8), field(7), field(5, 2)];
  const home = { x: between([16, 19], roll), y: between([16, 19], roll) };

  const land = new Uint8Array(SIZE * SIZE);
  everywhere((x, y, i) => {
    const edge = Math.min(x, y, SIZE - 1 - x, SIZE - 1 - y);
    land[i] = edge > 0 && Math.hypot(x - MIDDLE, y - MIDDLE) + (shore(x, y) - 0.5) * 15 < 15.6 ? 1 : 0;
  });
  whole(land);

  // The back of the island is high and the front is low, so that the eye sees it all. Around the apple tree it is flat.
  const level = new Int8Array(SIZE * SIZE);
  everywhere((x, y, i) => {
    const back = (2 * MIDDLE - x - y) / (2 * MIDDLE);
    const wild = 1.1 + back * 2.6 + (hills(x, y) - 0.5) * 4.6;
    const flat = Math.min(1, Math.max(0, (far({ x, y }, home) - 3.5) / 4));
    level[i] = Math.min(4, Math.max(0, Math.round(1 + (wild - 1) * flat)));
  });

  // One land that hurts is at each end of a line through the apple tree, and the seed turns the line.
  const turn = -Math.PI / 4 + (roll() - 0.5) * 1.3 + (roll() < 0.5 ? Math.PI : 0);
  const axis = { x: Math.cos(turn), y: Math.sin(turn) };
  /** How far towards the brambles (negative) or the thorns (positive) a point is. The middle is from -1 to 1. */
  const lean = (x, y) => ((x - home.x) * axis.x + (y - home.y) * axis.y + (warp(x, y) - 0.5) * 6.5) / 4.6;

  // The river is born at the back, runs between the apple tree and one of the two lands, and falls off the front.
  const wet = new Int8Array(SIZE * SIZE); // 0 dry, 1 deep, 2 ford
  const bank = roll() < 0.5 ? 1 : -1;
  const pass = { x: home.x + axis.x * bank * 5.2, y: home.y + axis.y * bank * 5.2 };
  const rim = [];
  everywhere((x, y, i) => {
    if (land[i] && beside(x, y).some(([a, b]) => !land[at(a, b)])) rim.push({ x, y, i });
  });
  const along = (p, way) => ((p.x + p.y - 2 * MIDDLE) * way) / 2 - Math.abs(p.x - p.y - (pass.x - pass.y)) * 0.35;
  const spring = rim.toSorted((a, b) => along(b, -1) - along(a, -1))[between([0, 3], roll)];
  const mouth = rim.toSorted((a, b) => along(b, 1) - along(a, 1))[between([0, 3], roll)];
  const middle = at(Math.round(pass.x), Math.round(pass.y));
  const flow = (here, next) => {
    const p = { x: next % SIZE, y: Math.floor(next / SIZE) };
    if (!land[next] || far(p, home) < 3.6) return Infinity;
    const edge = beside(p.x, p.y).some(([a, b]) => !land[at(a, b)]) ? 6 : 0;
    return 0.6 + Math.exp((bends(p.x, p.y) - 0.5) * 11) + Math.max(0, level[next] - level[here]) * 5 + edge;
  };
  const down = trail(spread(spring.i, flow), middle);
  const on = trail(spread(middle, flow), mouth.i);
  if (!down || !on) return null;
  const river = [spring, ...down, ...on];
  let high = level[spring.i];
  const water = (x, y, kind) => {
    if (!inside(x, y) || !land[at(x, y)] || far({ x, y }, home) < 3) return;
    const i = at(x, y);
    if (!wet[i]) wet[i] = kind;
    level[i] = Math.min(level[i], high);
  };
  const lake = Math.floor(river.length * (0.25 + roll() * 0.5));
  river.forEach((p, k) => {
    high = Math.min(high, level[at(p.x, p.y)]);
    water(p.x, p.y, 1);
    if (k > river.length * 0.55) water(p.x + 1, p.y, 1);
    const round = 2.6 - Math.abs(k - lake) * 0.7;
    if (round > 1)
      everywhere((x, y) => {
        if (Math.hypot(x - p.x, y - p.y) < round + (bends(x, y) - 0.5) * 1.6) water(x, y, 1);
      });
  });
  // A bank is never lower than its water, and at most one step higher.
  for (let again = 0; again < 3; again++)
    everywhere((x, y, i) => {
      if (!land[i] || wet[i]) return;
      for (const [a, b] of beside(x, y)) {
        const other = at(a, b);
        if (wet[other]) level[i] = Math.min(level[other] + 1, Math.max(level[other], level[i]));
      }
    });
  // No steps of one tile, and no walls of more than two levels.
  for (let again = 0; again < 2; again++)
    everywhere((x, y, i) => {
      if (!land[i] || wet[i]) return;
      const near = beside(x, y).filter(([a, b]) => land[at(a, b)]);
      const same = near.filter(([a, b]) => level[at(a, b)] === level[i]).length;
      if (same === 0 && near.length) level[i] = level[at(...near[0])];
      for (const [a, b] of near) level[i] = Math.min(level[i], level[at(a, b)] + 2);
    });

  // Two fords, one up and one down the river from the straight way. They are slow: a bridge is worth its price.
  const cross = river.length && down.length;
  for (const k of [cross - between([6, 8], roll), cross + between([6, 9], roll)]) {
    const p = river[Math.min(river.length - 3, Math.max(2, k))];
    for (const [dx, dy] of [
      [0, 0],
      [1, 0],
      [0, 1],
      [1, 1],
      [-1, 0],
      [0, -1],
    ]) {
      const i = inside(p.x + dx, p.y + dy) ? at(p.x + dx, p.y + dy) : -1;
      if (i >= 0 && wet[i] === 1) wet[i] = 2;
    }
  }

  const side = (x, y) => {
    if (!inside(x, y) || !land[at(x, y)] || far({ x, y }, home) < 3.5) return null;
    const s = lean(x, y);
    return s < -1 ? BRAMBLES : s > 1 ? THORNS : null;
  };
  const sides = Array.from({ length: SIZE * SIZE }, (_, i) => side(i % SIZE, Math.floor(i / SIZE)));
  return { seed, attempt, home, land, level, wet, lean, sides, river, rim, roll };
}

/** How long a step takes, with the roads in `paved` (a Set of tiles), or Infinity. */
export const seconds =
  ({ land, level, wet }, paved) =>
  (here, next) => {
    if (!land[next]) return Infinity;
    const climb = Math.abs(level[next] - level[here]);
    const road = paved.has(next);
    if (wet[next] === 1 && !road) return Infinity;
    if (climb > 1) return Infinity;
    return (road ? STEP.road : wet[next] === 2 ? STEP.ford : STEP.grass) + climb * (road ? STEP.road : STEP.climb);
  };

/** What people choose their way by: the time, and the small things that make a path bend. */
const choosing = (map, paved) => {
  const time = seconds(map, paved);
  return (here, next) => time(here, next) + (paved.has(next) ? 0 : map.rough[next]);
};

/** Finds the ways of one island. It remembers them until a road is built. */
export function guide(map) {
  let [key, paved, known] = [null, null, null];
  const learn = (things) => {
    const roads = things.filter((t) => t.kind === "road").map((t) => at(t.x, t.y));
    if (roads.join() === key) return;
    [key, paved, known] = [roads.join(), new Set(roads), new Map()];
  };
  const from = (things, a) => {
    learn(things);
    const start = at(a.x, a.y);
    if (!known.has(start)) known.set(start, spread(start, choosing(map, paved)));
    return known.get(start);
  };
  return {
    /** The tiles between two places without the first one, or null if nobody can walk there. */
    way: (things, a, b) => trail(from(things, a), at(b.x, b.y)),
    cost: (things, a, b) => from(things, a).cost[at(b.x, b.y)],
    pace(things, a, b) {
      learn(things);
      return seconds(map, paved)(at(a.x, a.y), at(b.x, b.y));
    },
  };
}

/** What somebody left here long ago: a mill on a hill, and a boat on the river with its landing on the bank. */
function ruins({ seed, home, land, level, wet, sides }, cost, taken) {
  const roll = luck(seed, "ruins");
  const clear = (x, y) => taken.every((p) => far(p, { x, y }) > 2);
  let [mill, boat] = [null, null];
  everywhere((x, y, i) => {
    const away = far({ x, y }, home);
    const dice = roll();
    if (!land[i] || (cost[i] === Infinity && !wet[i])) return;
    if (!wet[i]) {
      if (sides[i] !== null || away < 4.5 || !clear(x, y)) return;
      const flat = beside(x, y).filter(
        ([a, b]) => land[at(a, b)] && !wet[at(a, b)] && level[at(a, b)] === level[i],
      ).length;
      const good = level[i] * 1.5 + flat - Math.abs(away - 7) - (x + y - home.x - home.y) * 0.25 + dice;
      if (!mill || good > mill.good) mill = { x, y, good };
      return;
    }
    if (wet[i] !== 1) return;
    const bank = beside(x, y)
      .map(([a, b]) => ({ x: a, y: b, i: at(a, b) }))
      .filter((p) => land[p.i] && !wet[p.i] && cost[p.i] < Infinity && level[p.i] - level[i] <= 1 && clear(p.x, p.y))
      .sort((a, b) => (sides[a.i] !== null) - (sides[b.i] !== null) || cost[a.i] - cost[b.i])[0];
    if (!bank) return;
    let open = 0;
    for (const a of [-1, 0, 1])
      for (const b of [-1, 0, 1]) if (inside(x + a, y + b) && wet[at(x + a, y + b)] === 1) open++;
    const good =
      open - Math.abs(away - 6) * 0.8 - (sides[bank.i] !== null ? 6 : 0) - (level[bank.i] - level[i]) * 2 + dice;
    if (!boat || good > boat.good) boat = { x, y, good, bank };
  });
  if (!mill || !boat) return null;
  return {
    mill: { x: mill.x, y: mill.y },
    boat: { x: boat.x, y: boat.y },
    landing: { x: boat.bank.x, y: boat.bank.y },
  };
}

const NEAR = 13;
/** Clouds are born and people gather this near to the apple tree. */
const FIELD = 11;
/** Finish an island, or say what is wrong with it. */
function measure(map) {
  const { home, land, level, wet, sides, rim, roll } = map;
  const size = land.reduce((a, b) => a + b, 0);
  if (size < 620 || size > 900) return "size";
  const walk = spread(at(home.x, home.y), seconds(map, new Set()));
  const count = { [BRAMBLES]: 0, [THORNS]: 0, null: 0 };
  const shut = { [BRAMBLES]: 0, [THORNS]: 0, null: 0 };
  const first = { [BRAMBLES]: Infinity, [THORNS]: Infinity };
  everywhere((x, y, i) => {
    if (!land[i] || wet[i] || far({ x, y }, home) > NEAR) return;
    count[sides[i]]++;
    if (walk.cost[i] === Infinity) shut[sides[i]]++;
    else if (sides[i] !== null) first[sides[i]] = Math.min(first[sides[i]], walk.cost[i]);
  });
  const [b, t] = [count[BRAMBLES], count[THORNS]];
  if (Math.min(b, t) < 90 || Math.max(b, t) / Math.min(b, t) > 1.5) return "lands";
  if (count.null < 110) return "middle";
  if (shut[BRAMBLES] > b * 0.12 || shut[THORNS] > t * 0.12 || shut.null > count.null * 0.12) return "shut";
  if (Math.max(first[BRAMBLES], first[THORNS]) > STEP.grass * 16) return "far";
  const stones = [];
  for (const place of [BRAMBLES, THORNS]) {
    const good = [];
    everywhere((x, y, i) => {
      if (sides[i] !== place || wet[i] || !land[i]) return;
      const so = walk.cost[i] - first[place];
      const flat = beside(x, y).every(([a, c]) => land[at(a, c)] && !wet[at(a, c)] && level[at(a, c)] === level[i]);
      if (flat && so > STEP.grass * 2 && so < STEP.grass * 5) good.push({ x, y });
    });
    if (!good.length) return "stones";
    stones.push(good[between([0, good.length - 1], roll)]);
  }
  const gates = rim
    .filter((p) => sides[p.i] === null && !wet[p.i] && walk.cost[p.i] < STEP.grass * 24)
    .sort((a, c) => c.x + c.y - (a.x + a.y));
  if (!gates.length) return "gate";
  const gate = { x: gates[0].x, y: gates[0].y };
  const fields = { [BRAMBLES]: [], [THORNS]: [] };
  everywhere((x, y, i) => {
    if (sides[i] !== null && !wet[i] && walk.cost[i] < Infinity && far({ x, y }, home) <= FIELD)
      fields[sides[i]].push({ x, y });
  });
  const [few, many] = [fields[BRAMBLES].length, fields[THORNS].length].sort((a, b) => a - b);
  if (few < 60 || many > few * 1.5) return "fields";
  const rough = Float32Array.from({ length: SIZE * SIZE }, () => roll() * 7);
  const old = ruins(map, walk.cost, [...stones, gate]);
  return old ? { stones, gate, fields, rough, ...old } : "ruins";
}

const TRIES = 200;
const known = new Map();
/** The island of a seed. */
export function island(seed) {
  if (known.has(seed)) return known.get(seed);
  for (let attempt = 0; attempt < TRIES; attempt++) {
    const map = draw(seed, attempt);
    const found = map && measure(map);
    if (!found || typeof found === "string") continue;
    const { land, wet, level, sides } = map;
    const ground = (x, y) => inside(x, y) && land[at(x, y)] === 1;
    const made = {
      ...map,
      ...found,
      ground,
      side: (x, y) => (inside(x, y) ? sides[at(x, y)] : null),
      high: (x, y) => (inside(x, y) ? level[at(x, y)] : 0),
      /** 0 for dry land, 1 for deep water and 2 for a ford. */
      water: (x, y) => (inside(x, y) ? wet[at(x, y)] : 0),
      /** Next to the river: what is planted here never goes thirsty. */
      moist: (x, y) => ground(x, y) && !wet[at(x, y)] && beside(x, y).some(([a, b]) => wet[at(a, b)]),
    };
    known.set(seed, made);
    return made;
  }
  throw new Error(`no island for the valley ${seed}`);
}
/** For the lab: why each try of a seed failed. */
export const tries = (seed, n) =>
  Array.from({ length: n }, (_, attempt) => {
    const map = draw(seed, attempt);
    const found = map ? measure(map) : "river";
    return typeof found === "string" ? found : "good";
  });
