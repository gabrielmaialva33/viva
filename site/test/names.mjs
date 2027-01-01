// A name is for one life only, for ever: node --test site/test/names.mjs (after `gleam build` in site/live).
import assert from "node:assert/strict";
import { test } from "node:test";
import { KINDS } from "../assets/valley/lines.js";
import { island } from "../assets/valley/map.js";
import { YEAR } from "../assets/valley/rules.js";
import { begin, first, renew } from "../assets/valley/valley.js";
import * as real from "../live/build/dev/javascript/viva_live/viva_live.mjs";
import { COUNTS, naming } from "../valley/names.js";

const SEED = 3;
// The souls stand still here: names are only about who is born, who dies and who comes. Who comes lives the past first.
let past = false;
const soul = {
  ...real,
  new$: (n) => {
    past = true;
    return real.new$(n);
  },
  second: (world, ...more) => (past ? real.second(world, ...more) : world),
};
const map = island(SEED);
const start = first(real, SEED);
const free = Array.from({ length: 36 * 36 }, (_, i) => ({ x: i % 36, y: Math.floor(i / 36) })).filter(
  ({ x, y }) =>
    map.ground(x, y) && !map.water(x, y) && map.side(x, y) === null && Math.hypot(x - map.home.x, y - map.home.y) > 2,
);
/** As it comes back from a save: all of it is new, and the souls keep their class. */
const kept = ({ dwellers, ...state }) => ({
  ...structuredClone(state),
  dwellers: dwellers.map(({ world, ...d }) => ({ ...structuredClone(d), world })),
});
/** A valley of 60 in 20 houses, where many die and there is always dew. */
function crowd(years, { fate = 0, saves = false } = {}) {
  const houses = free.slice(0, 20).map((p, i) => ({ id: start.things.length + i, kind: "house", ...p, at: 0 }));
  let world = real.new$(700);
  for (let i = 0; i < 60; i++) world = real.second(world, true, true);
  const dwellers = Array.from({ length: 60 }, (_, family) => ({
    ...start.dwellers[family % 12],
    family,
    world,
    fears: null,
    state: "home",
    path: [],
    home: houses[Math.floor(family / 3)].id,
    comes: 0,
    ends: 200 + family * 40,
  }));
  const from = {
    ...start,
    seeds: 500,
    things: [...start.things.map((t) => (t.kind === "mill" ? { ...t, fixed: true } : t)), ...houses],
    dwellers,
  };
  let m = begin(soul, SEED, { start: from, fate });
  for (let i = 0; i < years * YEAR; i++) {
    past = false;
    m.second();
    if (i % 150 === 0) {
      // The player takes some of them away, and others come.
      const d = m.state.dwellers.find((d) => d.world && d.state === "home");
      if (d)
        m.load({
          ...m.state,
          seeds: 500,
          dwellers: m.state.dwellers.map((o) => (o === d ? { ...o, world: null, state: "dead", ends: null } : o)),
        });
    }
    if (saves && i % 3000 === 0) m = begin(soul, SEED, { start: kept(m.save()), fate });
  }
  return m;
}
const everyone = (m, name = naming(SEED, () => m.state)) =>
  m.state.dwellers.flatMap((d) => Array.from({ length: d.life }, (_, i) => name(d.family, i + 1)));

test("nobody ever has the name of someone else, and a save changes none", () => {
  const all = everyone(crowd(6));
  assert.ok(all.length > 150, `${all.length} lives`);
  assert.equal(new Set(all).size, all.length);
  assert.ok(all.some((name) => / \d+$/.test(name)));
  const longest = all.reduce((a, b) => (b.length > a.length ? b : a));
  assert.ok(longest.length <= 13, longest);
  assert.deepEqual(everyone(crowd(6, { saves: true })), all);
});

test("who is born takes the next number of the line, and who comes brings a new name", () => {
  const m = crowd(2);
  const name = naming(SEED, () => m.state);
  const base = (text) => text.replace(/ \d+$/, "");
  const [born, came] = [
    m.state.dwellers.filter((d) => d.parent !== undefined),
    m.state.dwellers.slice(60).filter((d) => d.parent === undefined),
  ];
  for (const d of born) assert.equal(base(name(d.family, 1)), base(name(d.parent, 1)));
  for (const d of came) assert.doesNotMatch(name(d.family, 1), /\d/);
  for (const d of m.state.dwellers.filter((d) => d.life > 1))
    assert.equal(base(name(d.family, 2)), base(name(d.family, 1)));
  const lines = Map.groupBy(
    m.state.dwellers.flatMap((d) => d.names),
    (n) => n.line,
  );
  for (const names of lines.values())
    assert.deepEqual(
      names.map((n) => n.n).sort((a, b) => a - b),
      names.map((_, i) => i + 1),
    );
  assert.ok(born.length + came.length > 0);
});

test("the twin valley gives the same names to the same births", () => {
  const [one, two] = [begin(soul, SEED, { start }), begin(soul, SEED, { start, fate: 1 })];
  assert.deepEqual(everyone(one), everyone(two));
  const all = everyone(crowd(1));
  assert.deepEqual(everyone(crowd(1)), all);
});

test("a valley saved before the lines keeps its names", () => {
  const before = naming(SEED);
  const dwellers = start.dwellers.map(({ names: _, ...d }, i) => ({ ...d, life: 1 + (i % 3) }));
  const m = begin(soul, SEED, { start: renew({ ...start, dwellers }, SEED) });
  assert.deepEqual(everyone(m), everyone(m, before));
  assert.deepEqual(everyone(begin(soul, SEED, { start: { ...start, dwellers } })), everyone(m));
});

test("the list has as many names as the rules think, and two hundred lines of it are different", () => {
  assert.deepEqual(COUNTS, KINDS);
  const state = { dwellers: Array.from({ length: 200 }, (_, line) => ({ names: [{ line, n: 1 }] })) };
  const name = naming(SEED, () => state);
  assert.equal(new Set(state.dwellers.map((_, i) => name(i, 1))).size, 200);
});
