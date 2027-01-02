// The day of each one, what they learn of gathering, and the rhythm of the village. With real souls:
// node --test site/test/routine.mjs (after `gleam build` in site/live).
import assert from "node:assert/strict";
import { test } from "node:test";
import { broken } from "../assets/valley/check.js";
import { BEAT } from "../assets/valley/flow.js";
import { guide, island } from "../assets/valley/map.js";
import { abed, dayOf, GATHERS, hourOf, nature, places, wave } from "../assets/valley/routine.js";
import { GENES, SEASON, YEAR } from "../assets/valley/rules.js";
import { begin, first } from "../assets/valley/valley.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";
import { person as lines } from "../valley/words.js";

const SEED = 52;
const map = island(SEED);
const start = first(soul, SEED);
const none = Object.fromEntries(GENES.map((g) => [g, 0]));
const clear = [{ id: 0, x: map.home.x, y: map.home.y, from: 1e7, to: 1e7 + 9, wide: 3, moved: 0 }];
const older = (world, seconds) => {
  for (let i = 0; i < seconds; i++) world = soul.second(world, true, true);
  return world;
};
const souls = Array.from({ length: 6 }, (_, i) => older(soul.new$(700 + i), 60));
const person = (family, more = {}) => ({
  family,
  life: 1,
  genes: none,
  names: [{ line: family, text: `n${family}` }],
  world: souls[family % 6],
  fears: null,
  side: 2,
  state: "home",
  home: null,
  roof: null,
  path: [],
  step: 0,
  wait: 0,
  comes: 0,
  ends: 1e7,
  ...more,
});
const many = (n, more = () => ({})) => Array.from({ length: n }, (_, i) => person(i, more(i)));
const valley = (dwellers, more = {}) =>
  begin(soul, SEED, { start: { ...start, clouds: clear, fires: [], marks: [], dwellers, ...more } });
const pass = (m, seconds, each = () => {}) => {
  for (let i = 0; i < seconds; i++) {
    m.second();
    each(m.state);
  }
  return m;
};
const at = (v) => ({ at: v, went: 0, hungry: null, caught: null, why: null });
/** How many trips each one began. With `seeds` the dew of everyone never changes, as if each drop was spent. */
function trips(m, seconds, seeds) {
  const count = m.state.dwellers.map(() => 0);
  let was = m.state.dwellers.map((d) => d.state);
  pass(m, seconds, (state) => {
    const { dwellers } = state;
    if (seeds !== undefined) state.seeds = seeds;
    for (const d of dwellers) if (d.state === "gathering" && was[d.family] !== "gathering") count[d.family]++;
    was = dwellers.map((d) => d.state);
  });
  return count;
}
const sum = (v) => v.reduce((a, b) => a + b, 0);

test("the same seed gives the same days, and nothing else decides them", () => {
  const random = Math.random;
  Math.random = () => assert.fail("Math.random");
  try {
    const [a, b] = [valley(many(6)), valley(many(6))].map((m) => pass(m, SEASON));
    assert.deepEqual(
      a.state.dwellers.map((d) => [d.day, d.craft]),
      b.state.dwellers.map((d) => [d.day, d.craft]),
    );
    assert.ok(a.state.dwellers.some((d) => d.day));
  } finally {
    Math.random = random;
  }
});

test("the wave is near a sine, and the light begins the day", () => {
  for (let i = -20; i < 20; i++)
    assert.ok(Math.abs(wave(i / 10) - Math.sin((i / 10) * 2 * Math.PI)) < 0.002, String(i));
  assert.ok(Math.abs(hourOf(0) - 0.08) < 1e-9);
  assert.ok(hourOf(0.92 * SEASON) < 1e-9);
});

test("every place they go to is ground, dry, and can be reached", () => {
  for (const seed of [1, 7, 52]) {
    const any = island(seed);
    const found = places(any);
    for (const spot of ["tree", "dew", "nest", "sunstone", "pantry", "shore", "view"])
      assert.ok(
        found.some((p) => p.spot === spot),
        `${seed} ${spot}`,
      );
    assert.ok(found.every((p) => any.ground(p.x, p.y) && !any.water(p.x, p.y)));
  }
});

test("at night they sleep at home, and by day some are out", () => {
  const m = valley(many(12));
  const [day, night] = [[], []];
  pass(m, 3 * SEASON, ({ now, dwellers }) => {
    if (now < SEASON || now % 25) return;
    const hour = hourOf(now);
    const out = dwellers.filter((d) => d.state === "out").length;
    if (hour > 0.25 && hour < 0.6) day.push(out);
    if (hour > 0.88) night.push(out);
  });
  assert.ok(sum(day) / day.length > 0.5, String(sum(day) / day.length));
  assert.ok(sum(night) / night.length < 0.5, String(sum(night) / night.length));
});

test("the page has words for whatever they do out of doors", () => {
  const m = valley(
    many(12, (i) => ({ craft: { ...at(0.5), caught: i % 2 ? 0 : null }, side: 2 + (i % 2) })),
    { seeds: 0, clouds: map.fields[2].slice(0, 3).map((p, id) => ({ ...clear[0], ...p, id, from: 300, to: 900 })) },
  );
  const seen = new Set();
  pass(m, 2 * SEASON, ({ now, dwellers }) => {
    for (const d of now % 20 ? [] : dwellers.filter((d) => d.state === "out")) {
      const [line] = lines(d, now, () => "n");
      assert.ok(!/undefined|Está fora de casa/.test(line), `${d.day.does}: ${line}`);
      seen.add(d.day.does);
    }
  });
  assert.ok(seen.size > 3, [...seen].join(" "));
});

test("only behind their own door is someone in bed", () => {
  const day = { ...dayOf({}), does: "sleeps" };
  assert.equal(abed(person(0, { home: 3, day })), true);
  assert.equal(abed(person(0, { day })), false);
  assert.equal(abed(person(0, { home: 3, day, fears: { place: 2, left: 1 } })), false);
});

test("who has a low threshold gathers more, and nobody told them to", () => {
  const m = valley(many(12, (i) => ({ craft: at(i < 6 ? 0.12 : 0.88) })));
  const count = trips(m, 3 * SEASON, 7);
  const [low, high] = [sum(count.slice(0, 6)), sum(count.slice(6))];
  assert.ok(low > high, `${low} ${high}`);
});

test("when nothing is missing nobody gathers", () => {
  assert.equal(sum(trips(valley(many(8), { seeds: 1e6 }), 2 * SEASON)), 0);
});

test("a trip that brought dew teaches, and days without one are forgotten", () => {
  const m = valley(many(8, () => ({ craft: at(0.5) })));
  trips(m, 2 * SEASON, 0);
  const { dwellers } = m.state;
  const went = dwellers.filter((d) => d.craft.went > 0);
  assert.ok(went.length > 0);
  assert.ok(went.some((d) => d.craft.at < 0.5));
  const idle = valley(
    many(4, () => ({ craft: at(0.5) })),
    { seeds: 1e6 },
  );
  for (const d of pass(idle, 2 * SEASON + BEAT).state.dwellers) assert.ok(d.craft.at > 0.5);
});

test("who was hungry when the season turned remembers it", () => {
  const m = valley(
    many(4, (i) => ({ craft: at(0.5), unfed: i < 2 ? 1e6 : 0 })),
    { now: SEASON - 1, seeds: 1e6 },
  );
  m.second();
  const { dwellers } = m.state;
  for (const d of dwellers.slice(0, 2)) assert.deepEqual([d.craft.hungry, d.craft.at < 0.35], [1, true]);
  for (const d of dwellers.slice(2)) assert.deepEqual([d.craft.hungry, d.craft.at > 0.5], [null, true]);
});

test("who was caught by the rain once waits at the edge of it, and the others walk in", () => {
  const far = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
  const ways = guide(map);
  const cost = (p) => ways.cost([], map.home, p);
  const field = map.fields[2].filter((p) => far(p, map.home) > 6).sort((a, b) => cost(a) - cost(b))[0];
  const cloud = { id: 0, ...field, from: 0, to: 2000, wide: 3, moved: 0 };
  const path = ways.way([], map.home, field);
  const m = valley(
    many(2, (i) => ({
      craft: { ...at(0.5), caught: i ? 0 : null },
      state: "gathering",
      from: map.home,
      path,
      wait: 1,
      side: map.side(field.x, field.y),
    })),
    { clouds: [cloud] },
  );
  const wet = [0, 0];
  pass(m, 1200, ({ now, dwellers }) => {
    for (const d of dwellers)
      if (d.path.length && now < cloud.to && far(m.where(d), cloud) <= cloud.wide) wet[d.family]++;
  });
  assert.ok(wet[0] > 0);
  assert.equal(wet[1], 0);
  assert.equal(m.state.dwellers[1].state, "gathering");
});

test("a threshold never leaves its bounds, and each life begins again", () => {
  const m = valley(
    many(10, (i) => ({ craft: at(i % 2 ? 0.1 : 0.9), ends: i === 0 ? SEASON : 1e7 })),
    { seeds: 0 },
  );
  pass(m, YEAR, ({ dwellers }) => {
    for (const { craft } of dwellers) if (craft) assert.ok(craft.at >= 0.1 && craft.at <= 0.9, String(craft.at));
  });
  for (let life = 1; life < 50; life++) {
    const { gathers } = nature(SEED, 3, life);
    assert.ok(gathers > GATHERS && gathers < 0.7);
  }
});

test("a saved day is checked, and an older save has none", () => {
  const m = pass(valley(many(8)), 700);
  assert.equal(broken(m.state), null);
  const change = (more) => ({ ...m.state, dwellers: m.state.dwellers.map((d, i) => (i ? d : { ...d, ...more })) });
  assert.equal(broken(change({ day: undefined, craft: undefined, state: "home", path: [] })), null);
  assert.equal(broken(change({ state: "out", day: undefined })), "dweller 0");
  for (const craft of [at(2), at(-1), at(Number.NaN), { ...at(0.5), hungry: 1.5 }])
    assert.equal(broken(change({ craft })), "dweller 0");
});

test("the village is neither one body nor a crowd of strangers, and no meeting is a parade", () => {
  const m = valley(many(24));
  const order = [];
  let most = 0;
  pass(m, 4 * SEASON, ({ now, rhythm, dwellers }) => {
    if (now < 2 * SEASON || now % 50) return;
    order.push(rhythm.order);
    const at = new Map();
    for (const d of dwellers)
      if (d.state === "out" && !d.path.length)
        at.set(`${d.day.x} ${d.day.y}`, (at.get(`${d.day.x} ${d.day.y}`) ?? 0) + 1);
    most = Math.max(most, ...at.values());
  });
  const mean = sum(order) / order.length;
  assert.ok(mean > 0.3 && mean < 0.8, String(mean));
  assert.ok(most <= 9, String(most));
});

test("a kept valley stays as it was while the other one lives on, so that undo gives back the same one", () => {
  const slim = (s) => JSON.stringify({ ...s, dwellers: s.dwellers.map((d) => ({ ...d, world: undefined })) });
  // In both, the rain catches someone on the way in this time.
  for (const seed of [9, 42]) {
    const m = begin(soul, seed);
    const kept = [];
    for (let i = 0; i < 2400; i++) {
      if (i % 50 === 0) kept.push([m.save(), slim(m.save())]);
      m.second();
    }
    for (const [state, text] of kept) assert.equal(slim(state), text, `seed ${seed}, second ${state.now}`);
  }
});
