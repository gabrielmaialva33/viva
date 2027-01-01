// The garden: bodies that pass on with mistakes, the fruit of knowledge, and crows. With real souls:
// node --test site/test/garden.mjs (after `gleam build` in site/live).
import assert from "node:assert/strict";
import { test } from "node:test";
import { copied, effort, found, mean, size, slowness } from "../assets/valley/genes.js";
import { guide, island, SIZE } from "../assets/valley/map.js";
import {
  BUD,
  CIRCLES,
  DIVE,
  DUSK,
  GENES,
  HARVEST,
  HUNGRY_SEASONS,
  PLUMES,
  REST_BUD,
  RIPE,
  SEASON,
  SOW,
  TOP,
  YEAR,
} from "../assets/valley/rules.js";
import { begin, first, people, renew } from "../assets/valley/valley.js";
import { luck } from "../assets/village/luck.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";

const SEED = 52;
const map = island(SEED);
const { home } = map;
const ways = guide(map);
const tiles = Array.from({ length: SIZE * SIZE }, (_, i) => ({ x: i % SIZE, y: Math.floor(i / SIZE) }));
const same = (a, b) => a.x === b.x && a.y === b.y;
const inland = tiles
  .filter((p) => map.ground(p.x, p.y) && !map.water(p.x, p.y) && map.side(p.x, p.y) === null)
  .filter((p) => Math.hypot(p.x - home.x, p.y - home.y) > 2 && ways.cost([], home, p) < Infinity)
  .filter((p) => [...map.stones, map.mill, map.landing].every((s) => !same(s, p)));
const deep = tiles.find((p) => map.water(p.x, p.y) === 1 && !same(p, map.boat));
const start = first(soul, SEED);
const none = Object.fromEntries(GENES.map((g) => [g, 0]));
const far = [{ id: 0, x: home.x, y: home.y, from: 1e7, to: 1e7 + 9, wide: 3, moved: 0 }];
const older = (world, seconds) => {
  for (let i = 0; i < seconds; i++) world = soul.second(world, true, true);
  return world;
};
const awake = Array.from({ length: 4 }, (_, i) => older(soul.new$(700 + i), 60));
const person = (family, more = {}) => ({
  family,
  life: 1,
  genes: none,
  world: awake[family % 4],
  fears: null,
  side: undefined,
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
const open = (dwellers, more = {}) =>
  begin(soul, SEED, { start: { ...start, dwellers, clouds: far, seeds: 999, ...more } });
const facts = (m, what) => m.state.facts.filter((f) => f.what === what);
/** Lives until something happens, or fails. */
const until = (m, done, most = YEAR) => {
  for (let i = 0; i < most; i++) {
    if (done(m)) return m;
    m.second();
  }
  assert.fail("it never happened");
};
const dusk = HUNGRY_SEASONS[0] * SEASON + Math.floor(SEASON * DUSK);
/** In a house there. */
const housed = (m, count) => {
  assert.ok(m.build("house", inland[0].x, inland[0].y));
  const house = m.at(inland[0].x, inland[0].y);
  m.load({ ...m.state, dwellers: m.state.dwellers.map((d, i) => (i < count ? { ...d, home: house.id } : d)) });
  return house;
};

test("a copy of a body slips one step at most in each part, stays in its limits and is the same for the same luck", () => {
  let slips = 0;
  let wise = 0;
  for (let i = 0; i < 400; i++) {
    const body = Object.fromEntries(GENES.map((g, k) => [g, (i + k) % (TOP + 1)]));
    const copy = copied(body, luck("copy", i));
    assert.deepEqual(copy, copied(body, luck("copy", i)));
    const knows = copied(body, luck("copy", i), true);
    for (const g of GENES) {
      assert.ok(copy[g] >= 0 && copy[g] <= TOP && Math.abs(copy[g] - body[g]) <= 1);
      slips += copy[g] !== body[g];
      wise += knows[g] !== body[g];
    }
  }
  assert.ok(slips > 0 && wise > slips * 1.5, `${slips} and ${wise}`);
});

test("each part has its price: a body with more takes longer to copy, and a shell is slow", () => {
  assert.equal(effort(none), 1);
  assert.ok(effort({ ...none, wax: 2 }) > effort({ ...none, wax: 1 }));
  assert.ok(slowness({ ...none, shell: 2 }) > 1 && slowness({ ...none, feet: 2 }) < 1);
  assert.equal(size({ ...none, feet: 2, cork: 1 }), 3);
  assert.equal(mean([person(0), person(1, { genes: { ...none, wax: 2 } })]).wax, 1);
  assert.deepEqual(found(SEED, 3), found(SEED, 3));
});

test("who lives in a house in peace buds when there is a bed, and the child has the soul that the next life would have", () => {
  const m = open([person(0, { life: 3, genes: { ...none, cork: 2 } })]);
  housed(m, 1);
  m.load({ ...m.state, dwellers: m.state.dwellers.map((d) => ({ ...d, ripe: BUD * 2 })) });
  until(m, () => m.state.dwellers.length > 1, 300);
  const [parent, child] = m.state.dwellers;
  assert.deepEqual([child.parent, child.family, child.life, child.home], [0, 1, 1, parent.home]);
  assert.ok(child.genes.cork >= 1);
  assert.equal(parent.ripe < 300, true);
  // The news names the life that the parent is in now.
  assert.deepEqual(
    facts(m, "bud").map((f) => [f.family, f.life, f.parent, f.parentLife]),
    [[1, 1, 0, 3]],
  );
});

test("nobody buds by the apple tree, with fear, or without a free bed", () => {
  const ripe = { ripe: BUD * 3 };
  const homeless = open([person(0, ripe)]);
  for (let i = 0; i < 200; i++) homeless.second();
  assert.equal(homeless.state.dwellers.length, 1);
  const full = open([person(0, ripe), person(1, ripe), person(2, ripe)]);
  housed(full, 3);
  for (let i = 0; i < 200; i++) full.second();
  assert.equal(full.state.dwellers.length, 3);
});

test("in a full valley the next body comes from who was ready for the longest", () => {
  const genes = { ...none, feet: 3 };
  const m = open([person(0, { ends: 5 }), person(1, { ripe: BUD * 9, genes }), person(2)]);
  housed(m, 3);
  until(m, () => facts(m, "born").length, 20);
  assert.ok(m.state.dwellers[0].genes.feet >= 2);
  assert.ok(m.state.dwellers[1].ripe < 20);
});

test("the player can offer a bud, for its price, and it can be undone", () => {
  const m = open([person(0), person(1)]);
  assert.equal(m.forbids("sow", { family: 0 }), "beds");
  housed(m, 1);
  const before = m.save();
  assert.ok(m.use("sow", { family: 1 }));
  assert.equal(m.state.dwellers.length, 2, "it is an offer, and they think");
  assert.equal(before.seeds - m.state.seeds, SOW);
  assert.equal(m.forbids("sow", { family: 1 }), "busy");
  until(m, () => facts(m, "bud").length, SEASON);
  assert.equal(m.state.dwellers.length, 3);
  assert.equal(m.forbids("sow", { family: 1 }), "bore");
  assert.equal(REST_BUD > 0, true);
  m.load(before);
  assert.equal(m.state.dwellers.length, 2);
  m.load({ ...before, seeds: SOW - 1 });
  assert.equal(m.forbids("sow", { family: 1 }), "poor");
});

test("a strong shell takes one rock, and the second one kills", () => {
  const m = open([person(0, { genes: { ...none, shell: 2 } })]);
  assert.ok(m.use("rock", { family: 0 }));
  assert.equal(m.state.dwellers[0].cracked, true);
  assert.ok(m.state.dwellers[0].fears);
  assert.ok(m.use("rock", { family: 0 }));
  assert.equal(m.state.dwellers[0].state, "dead");
});

test("cork floats to the bank, and the others drown", () => {
  const m = open([person(0, { genes: { ...none, cork: 2 } }), person(1)]);
  assert.equal(m.put(0, deep.x, deep.y), "floats");
  const [d] = m.state.dwellers;
  assert.equal(d.state, "back");
  assert.notEqual(map.water(d.from.x, d.from.y), 1);
  assert.equal(m.put(1, deep.x, deep.y), "drowned");
});

test("a tall shoot brings twice as much", () => {
  const bring = (shoot) => {
    const way = ways.way([], inland[0], home);
    const d = person(0, {
      genes: { ...none, shoot },
      state: "bringing",
      from: inland[0],
      path: way.slice(-1),
      wait: 1,
    });
    const m = open([d], { seeds: 0 });
    m.second();
    return m.state.seeds;
  };
  assert.deepEqual([bring(0), bring(2)], [HARVEST, HARVEST * 2]);
});

test("the fruit ripens once in a season; who eats it knows, and so do their children", () => {
  const m = open([person(0), person(1)]);
  until(m, () => m.state.fruit, RIPE + 2);
  const picked = begin(soul, SEED, { start: m.save() });
  assert.ok(picked.pick());
  assert.equal(picked.pick(), false);
  for (let i = 0; i < 500; i++) picked.second();
  assert.equal(facts(picked, "ate").length, 0);
  until(m, () => facts(m, "ate").length, SEASON);
  assert.equal(m.state.fruit, false);
  const eater = m.state.dwellers.find((d) => d.knows);
  housed(m, 1);
  m.load({ ...m.save(), dwellers: m.state.dwellers.map((d) => ({ ...d, world: awake[0], fears: null })) });
  assert.ok(m.use("sow", { family: eater.family }));
  until(m, () => facts(m, "bud").length, SEASON);
  assert.equal(m.state.dwellers.at(-1).knows, true);
});

test("who knows leaves the garden when the player hurts them, and who does not know stays", () => {
  const shell = { ...none, shell: 2 };
  const m = open([person(0, { knows: true, genes: shell }), person(1, { genes: shell })]);
  m.use("rock", { family: 0 });
  m.use("rock", { family: 1 });
  const [wise, innocent] = m.state.dwellers;
  assert.deepEqual([wise.state, innocent.state], ["leaving", "hiding"]);
  until(m, () => m.state.dwellers[0].state === "dead", 3000);
  assert.equal(m.state.dwellers[0].cause, "left");
  assert.equal(m.state.dwellers[1].state !== "dead", true);
});

test("a crow eats who is outside at dusk, never who is in a house, and a rock brings it down", () => {
  const sleepy = (family, more) => person(family, { world: older(soul.new$(800), 420), ...more });
  const at = { now: dusk, fruit: false };
  const m = open([sleepy(0), sleepy(1)], at);
  housed(m, 1);
  m.second();
  assert.equal(m.state.crows.length, 1);
  const shot = begin(soul, SEED, { start: m.save() });
  const { seeds } = shot.state;
  assert.ok(shot.shoot(shot.state.crows[0].id));
  assert.equal(shot.state.seeds, seeds + PLUMES);
  for (let i = 0; i < 400; i++) shot.second();
  assert.deepEqual(
    people(shot.state)
      .map((d) => d.family)
      .filter((family) => family < 2),
    [0, 1],
  );
  until(m, () => m.state.crows[0]?.prey === 1, CIRCLES * 3);
  const saved = begin(soul, SEED, { start: m.save() });
  assert.equal(saved.put(1, inland[0].x, inland[0].y), "home");
  for (let i = 0; i < DIVE + 5; i++) m.second();
  const dodged = facts(m, "dodged").length;
  assert.equal(m.state.dwellers[1].state === "dead", !dodged);
  assert.notEqual(m.state.dwellers[0].state, "dead");
  assert.equal(
    facts(m, "lost").every((f) => f.cause === "eaten" && !f.by),
    true,
  );
});

test("a valley saved before all this opens, and everyone has a body", () => {
  const old = structuredClone({ ...start, dwellers: [] });
  delete old.crows;
  delete old.fruit;
  const dwellers = start.dwellers.map(({ genes, ...d }) => d);
  const now = renew({ ...old, dwellers }, SEED);
  assert.deepEqual([now.crows, now.fruit], [[], false]);
  for (const d of now.dwellers) assert.deepEqual(d.genes, found(SEED, d.family));
  const m = begin(soul, SEED, { start: now });
  for (let i = 0; i < 300; i++) m.second();
});

test("years with everything give the same valley again, and nothing of it changes a saved one", () => {
  const play = () => {
    const m = begin(soul, SEED);
    for (let i = 0; i < 3; i++) m.build("house", inland[i * 3].x, inland[i * 3].y);
    const kept = m.save();
    const before = JSON.stringify(kept.dwellers.map(({ world, ...d }) => d));
    while (m.state.now < YEAR * 1.2) m.second();
    assert.equal(JSON.stringify(kept.dwellers.map(({ world, ...d }) => d)), before);
    return JSON.stringify(m.state.dwellers.map(({ world, ...d }) => d));
  };
  assert.equal(play(), play());
});
