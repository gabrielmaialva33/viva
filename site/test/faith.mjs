// What the seeds make of whoever plays: they see, remember, hide, worship and hate. With real souls:
// node --test site/test/faith.mjs (after `gleam build` in site/live).
import assert from "node:assert/strict";
import { test } from "node:test";
import { asks } from "../assets/valley/asks.js";
import { guide, island, SIZE } from "../assets/valley/map.js";
import {
  ABLAZE,
  ANSWERED,
  BUD,
  CARE_AGAIN,
  DAWN,
  DEEDS,
  DEVOUT,
  FAITH,
  GENES,
  GIFT,
  HARVEST,
  HIDE,
  LISTEN,
  PEEK,
  PLENTY,
  ROOMS,
  SEASON,
  SEEN_DEEDS,
  SIGHT,
  SMOKE,
  SOOTHE,
  STEP,
  TALK,
  TOLD,
  WARY,
  WIDE,
  WILTS,
  YEAR,
} from "../assets/valley/rules.js";
import { begin, belief, first, renew, SIDES } from "../assets/valley/valley.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";

const SEED = 52;
const map = island(SEED);
const { home } = map;
const tiles = Array.from({ length: SIZE * SIZE }, (_, i) => ({ x: i % SIZE, y: Math.floor(i / SIZE) }));
const far = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const start = first(soul, SEED);
const none = Object.fromEntries(GENES.map((g) => [g, 0]));
const clear = [{ id: 0, x: home.x, y: home.y, from: 1e7, to: 1e7 + 9, wide: 3, moved: 0 }];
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
  side: 2,
  state: "home",
  home: null,
  roof: null,
  path: [],
  step: 0,
  wait: 0,
  ends: 1e7,
  ...more,
});
const valley = (dwellers, more = {}) =>
  begin(soul, SEED, { start: { ...start, clouds: clear, fires: [], marks: [], dwellers, ...more } });
const pass = (m, seconds) => {
  for (let i = 0; i < seconds; i++) m.second();
};
const four = () => [0, 1, 2, 3].map((i) => person(i));
const facts = (m, what) => m.state.facts.filter((f) => f.what === what);

test("who sees someone crushed runs away from there and goes into the ground", () => {
  const m = valley(four());
  m.use("rock", { family: 0 });
  for (const d of m.state.dwellers.slice(1)) {
    assert.equal(d.state, "hiding");
    assert.ok(far(d.lair, home) >= 2.9, "the lair is away from the rock");
    assert.ok(!map.water(d.lair.x, d.lair.y));
  }
  const lairs = new Set(m.state.dwellers.slice(1).map((d) => `${d.lair.x} ${d.lair.y}`));
  assert.equal(lairs.size, 3, "each one has a hole of their own");
  pass(m, 8 * STEP.grass);
  for (const d of m.state.dwellers.slice(1)) assert.ok(m.buried(d), "they ran there in a hurry");
  assert.ok(
    m.state.dwellers.slice(1).every((d) => !m.outside(d)),
    "and a crow cannot find them",
  );
});
test("they come out when it has been quiet, or when a kind hand calls", () => {
  const m = valley(four());
  // A rock that hurt nobody: they ran, and have nothing to fear the hand for.
  const beside = tiles.find((p) => far(p, home) === 2 && !m.forbids("rock", p));
  m.use("rock", beside);
  while (!m.buried(m.state.dwellers[1]) || !m.buried(m.state.dwellers[2])) m.second();
  m.use("care", { family: 1 });
  pass(m, 2);
  assert.notEqual(m.state.dwellers[1].state, "hiding");
  assert.equal(m.state.dwellers[2].state, "hiding");
  // Who hates looks for longer.
  pass(m, HIDE + WARY * PEEK);
  assert.notEqual(m.state.dwellers[2].state, "hiding");
});
test("who has a house hides in it", () => {
  const spot = tiles.find(
    (p) =>
      map.ground(p.x, p.y) &&
      !map.water(p.x, p.y) &&
      map.side(p.x, p.y) === null &&
      far(p, home) > 2 &&
      far(p, home) < 4,
  );
  const house = { id: start.things.length, kind: "house", ...spot, at: 0 };
  const m = valley([person(0), person(1, { home: house.id })], { things: [...start.things, house] });
  m.use("rock", { family: 0 });
  const d = m.state.dwellers[1];
  assert.deepEqual([d.state, d.lair, m.buried(d)], ["hiding", spot, true]);
});
test("they remember what they saw, and two deaths are enough to hate", () => {
  const m = valley(four());
  m.use("rock", { family: 0 });
  const d = () => m.state.dwellers[3];
  assert.equal(belief(d()), "hates");
  assert.deepEqual(d().deed, { what: "saw kill", family: 0, life: 1 });
  assert.ok(facts(m, "belief").every((f) => f.now === "hates"));
});
test("nobody far away, asleep or in the ground knows", () => {
  const away = tiles.find((p) => map.ground(p.x, p.y) && !map.water(p.x, p.y) && far(p, home) > SIGHT + 2);
  const m = valley([person(0), person(1, { state: "hiding", lair: { x: away.x, y: away.y }, hides: 1e6 })]);
  m.use("rock", { family: 0 });
  assert.equal(m.state.dwellers[1].faith ?? 0, 0);
});
test("care makes them trust, and who worships gives dew at dawn when they feel like it", () => {
  const m = valley(
    Array.from({ length: 20 }, (_, i) => person(i)),
    { now: DAWN - 5 },
  );
  assert.equal(belief(m.state.dwellers[0]), "unaware");
  m.use("care", { family: 0 });
  assert.equal(belief(m.state.dwellers[0]), "trusts");
  m.load({ ...m.save(), dwellers: m.state.dwellers.map((d) => ({ ...d, faith: d.family < 16 ? DEVOUT : 0 })) });
  const { seeds } = m.state;
  pass(m, 8);
  const [{ many }] = facts(m, "gift");
  assert.ok(many > 2 && many < 16, `${many} of 16`);
  assert.equal(m.state.seeds - seeds, many * GIFT);
});
test("who hates brings nothing back from the fields", () => {
  const give = (faith) => {
    const m = valley([person(0, { faith, state: "bringing", from: home, path: [{ ...home }], step: 0, wait: 1 })]);
    const { seeds } = m.state;
    m.second();
    return m.state.seeds - seeds;
  };
  assert.deepEqual([give(0), give(-DEVOUT)], [HARVEST, 0]);
});
test("a child hears half of it, and those who live together agree little by little", () => {
  const m = valley([person(0, { faith: 4 }), person(1, { faith: 0 })], { now: SEASON - 2 });
  pass(m, 3);
  const [a, b] = m.state.dwellers.map((d) => d.faith);
  assert.ok(a < 4 && b > 0 && a > b);
  const old = valley([person(0, { faith: 4, ends: 1 })]);
  pass(old, 3);
  assert.equal(old.state.dwellers[0].faith, 4 * TOLD);
});
test("a valley that nobody touches knows nobody", () => {
  const m = begin(soul, SEED);
  pass(m, 2 * SEASON);
  assert.ok(m.state.dwellers.every((d) => !d.faith && !d.asks));
  assert.equal(facts(m, "answered").length, 0);
});

// --- Hiding when the world changes under them

const ways = guide(map);
const same = (a, b) => a.x === b.x && a.y === b.y;
const open = tiles
  .filter((p) => map.ground(p.x, p.y) && !map.water(p.x, p.y) && map.side(p.x, p.y) === null && far(p, home) > 2)
  .filter((p) => [...map.stones, map.mill, map.landing].every((s) => !same(s, p)) && ways.way([], home, p))
  .sort((a, b) => far(a, home) - far(b, home));
const house = (p, id = start.things.length) => ({ id, kind: "house", x: p.x, y: p.y, at: 0 });
const withHouse = (p, dwellers, more) => valley(dwellers, { things: [...start.things, house(p)], ...more });
const HOUSE = start.things.length;
const shell = { ...none, shell: 2 };
const asleep = older(soul.new$(800), 420);
const buried = (p, more = {}) => ({ state: "hiding", lair: { x: p.x, y: p.y }, hides: 1e6, ...more });
/** Nobody can change a saved state. The souls are left out: the kernel makes a new one for each change. */
const freeze = (v) => {
  if (v === null || typeof v !== "object" || Object.isFrozen(v)) return v;
  Object.freeze(v);
  for (const [key, part] of Object.entries(v)) if (key !== "world") freeze(part);
  return v;
};
const text = (state) =>
  JSON.stringify({ ...state, dwellers: state.dwellers.map((d) => ({ ...d, world: d.world && soul.look(d.world) })) });
/** They come home in the end, whatever happened to them. */
const settles = (m, family = 0, most = 3 * HIDE + 900) => {
  for (let i = 0; i < most; i++) {
    const d = m.state.dwellers[family];
    if (d.state === "home") return d;
    const before = m.where(d);
    m.second();
    const after = m.state.dwellers[family];
    if (after.state !== "home") assert.ok(far(before, m.where(after)) <= 1, `${d.state} jumped at ${m.state.now}`);
  }
  assert.fail(`family ${family} is still ${m.state.dwellers[family].state}`);
};

test("who runs to a house that is destroyed finds a hole from where they are", () => {
  const spot = open.find((p) => far(p, home) > 6);
  const from = open.find((p) => far(p, spot) > SIGHT + 3);
  const path = ways.way([], from, spot);
  const m = withHouse(spot, [
    person(0, { ...buried(spot), home: HOUSE, from: { x: from.x, y: from.y }, path, wait: 5 }),
  ]);
  m.use("rock", { x: spot.x, y: spot.y });
  const [d] = m.state.dwellers;
  assert.deepEqual([d.state, d.home, same(d.lair, spot), same(m.where(d), from)], ["hiding", null, false, true]);
  assert.equal(d.faith, DEEDS.home);
  settles(m);
});
test("who is in a hole runs out when something is built there, and the save before stays as it was", () => {
  const m = valley([person(0, buried(open[9])), person(1)], { seeds: 99 });
  const before = freeze(m.save());
  const was = text(before);
  for (const kind of ["house", "road"]) {
    m.load(before);
    assert.ok(m.build(kind, open[9].x, open[9].y));
    const [d] = freeze(m.save()).dwellers;
    assert.deepEqual([d.state, same(d.lair, open[9]), same(m.where(d), open[9])], ["hiding", false, true]);
    settles(m);
    assert.equal(text(before), was);
  }
});
test("who is awake runs out of a hole or a house that burns, and who sleeps does not", () => {
  const spot = open[9];
  const m = withHouse(spot, [
    person(0, { home: HOUSE }),
    person(1, { home: HOUSE, ...buried(spot) }),
    person(2, { home: HOUSE, world: asleep }),
  ]);
  m.use("fire", { x: spot.x, y: spot.y });
  m.second();
  for (const d of m.state.dwellers.slice(0, 2)) assert.deepEqual([d.state, same(d.lair, spot)], ["hiding", false]);
  pass(m, SMOKE + ABLAZE + 1);
  assert.deepEqual(
    m.state.dwellers.map((d) => d.cause ?? null),
    [null, null, "burned"],
  );
  const ground = valley([person(0, buried(spot))]);
  ground.use("fire", { x: spot.x, y: spot.y });
  pass(ground, 2);
  assert.ok(ground.state.dwellers[0].path.length);
  settles(ground);
});
test("the rain finds who runs and not who is in the ground", () => {
  const [side] = SIDES;
  const field = map.fields[side];
  const p = field.find((a) => ways.way([], a, home)?.length > 6 && !map.stones.some((s) => same(s, a)));
  const rain = [{ id: 0, x: p.x, y: p.y, from: 0, to: 140, wide: WIDE, moved: 0 }];
  const still = valley([person(0, { ...buried(p), side })], { clouds: rain });
  pass(still, 139);
  assert.equal(facts(still, "hurt").length, 0);
  const path = [{ x: p.x, y: p.y }];
  const runs = valley([person(0, { ...buried(p), side, from: path[0], path, wait: 1000 })], { clouds: rain });
  pass(runs, 139);
  assert.ok(facts(runs, "hurt").length > 0);
});
test("the ground feeds them, wherever they ran from", () => {
  const [spot] = open;
  // They lived in a land without food, and have one step to go.
  const world = soul.carry(awake[0], 0);
  const m = valley([person(0, { ...buried(spot), world, from: { ...home }, path: [{ x: spot.x, y: spot.y }] })]);
  m.second();
  m.load({ ...m.save(), dwellers: m.state.dwellers.map((d) => ({ ...d, hides: 1e6 })) });
  pass(m, 900);
  // In a land without food they would have died of hunger by now.
  assert.ok(m.buried(m.state.dwellers[0]));
});
test("whatever they were doing, they leave it to hide, and then go on with their life", () => {
  const way = ways.way([], open[9], home);
  const roof = map.stones[0];
  const id = start.things.find((t) => t.stone && same(t, roof)).id;
  for (const state of ["arriving", "going", "gathering", "bringing", "back"]) {
    const walks = {
      state,
      from: open[9],
      path: way,
      wait: 9,
      side: map.side(roof.x, roof.y),
      roof: state === "going" ? id : null,
    };
    const m = valley([person(0, { state: "back", from: open[9], path: way, wait: 9 }), person(1, walks)]);
    const { seeds } = m.state;
    m.use("rock", { family: 0 });
    const d = m.state.dwellers[1];
    assert.deepEqual([d.state, d.roof], ["hiding", null], state);
    settles(m, 1);
    assert.equal(m.state.seeds, seeds, "they bring nothing");
  }
});
test("someone in a hole can be picked up, have a child, and grow old", () => {
  const spot = open[9];
  const lifted = valley([person(0, buried(spot))]);
  assert.equal(lifted.put(0, open[20].x, open[20].y), "down");
  assert.ok(same(lifted.where(lifted.state.dwellers[0]), open[20]));
  settles(lifted);
  assert.equal(lifted.put(0, home.x, home.y), "home");
  const old = valley([person(0, { ...buried(spot), ends: 3 })]);
  pass(old, 5);
  assert.equal(old.state.dwellers[0].life, 2);
  assert.ok(["home", "out"].includes(old.state.dwellers[0].state), "a new life begins its first day");
  const parent = withHouse(open[0], [person(0, { ...buried(spot), hides: 9, home: HOUSE, ripe: BUD })], { seeds: 99 });
  assert.ok(parent.use("sow", { family: 0 }));
  assert.equal(parent.state.dwellers.length, 1, "they do not answer from the ground");
  settles(parent);
  pass(parent, SEASON / 2);
  assert.equal(facts(parent, "bud").length, 1);
});

// --- Who gets the blame, and the thanks

test("a shell that holds a rock is not a death for who sees it", () => {
  const m = valley([person(0, { genes: shell }), person(1)]);
  m.use("rock", { family: 0 });
  const [hit, other] = m.state.dwellers;
  assert.deepEqual([hit.faith, hit.deed.what, hit.state], [DEEDS.hurt, "hurt", "hiding"]);
  assert.deepEqual([other.faith, other.deed.what, other.state], [SEEN_DEEDS.near, "saw near", "hiding"]);
  assert.equal(facts(m, "saw").length, 0);
});
test("nobody who is dead or not here yet blames the player for a house", () => {
  const coming = person(1, { home: HOUSE, state: "coming", world: null, comes: 1e6 });
  const m = withHouse(open[9], [person(0, { home: HOUSE }), coming]);
  m.use("rock", { x: open[9].x, y: open[9].y });
  assert.deepEqual(
    m.state.dwellers.map((d) => [d.state, d.faith ?? 0]),
    [
      ["dead", 0],
      ["coming", 0],
    ],
  );
});
test("to light someone and then take them to the water is no way to be loved", () => {
  const deep = tiles.find((p) => map.water(p.x, p.y) === 1 && !same(p, map.boat));
  const ford = tiles.find((p) => map.water(p.x, p.y) === 2 && ways.way([], p, home));
  for (const [genes, p, what] of [
    [none, ford, "down"],
    [{ ...none, cork: 2 }, deep, "floats"],
  ]) {
    const m = valley([person(0, { genes })]);
    m.use("fire", { family: 0 });
    pass(m, 5);
    assert.equal(m.put(0, p.x, p.y), what);
    const [d] = m.state.dwellers;
    assert.deepEqual([d.fire, d.faith, belief(d)], [null, DEEDS.hurt + DEEDS.saved, "doubts"]);
    assert.ok(d.fears, "it leaves the same fear as any fire");
    pass(m, 3);
    assert.equal(m.state.dwellers[0].faith, d.faith);
  }
});
test("they thank the player only for a crow that can no longer reach them", () => {
  const crow = { id: 1, at: 0, prey: 0, dive: 0, gone: null };
  const faith = (m) => m.state.dwellers[0].faith ?? 0;
  const walks = { state: "back", from: open[20], path: ways.way([], open[20], home), wait: 9 };
  const tree = valley([person(0, walks)], { crows: [crow] });
  tree.put(0, home.x, home.y);
  assert.ok(tree.outside(tree.state.dwellers[0]));
  assert.equal(faith(tree), 0);
  const indoors = withHouse(open[0], [person(0, { ...walks, home: HOUSE })], { crows: [crow] });
  indoors.put(0, open[0].x, open[0].y);
  assert.equal(faith(indoors), DEEDS.saved);
  assert.ok(indoors.shoot(1));
  assert.equal(faith(indoors), DEEDS.saved, "they were already safe");
  const shot = valley([person(0, walks)], { crows: [crow] });
  assert.ok(shot.shoot(1));
  assert.equal(faith(shot), DEEDS.saved);
});
test("who changes their mind on the last night of the year is in the news of the next one", () => {
  const m = valley([person(0, { faith: 5 }), person(1, { faith: DEVOUT - 0.1 })], { now: YEAR - 1 });
  m.second();
  assert.deepEqual(
    facts(m, "belief").map((f) => [f.family, f.now]),
    [[1, "worships"]],
  );
  assert.deepEqual(m.state.dwellers[1].deed, { what: "told" });
});

// --- Saves

test("a valley in panic can be saved and gives the same future, and an old one opens without opinions", () => {
  const m = begin(soul, SEED, { start: { ...start, seeds: 500 } });
  m.build("house", open[0].x, open[0].y);
  pass(m, 300);
  const { family } = m.state.dwellers.find((d) => d.state === "home");
  m.use("rock", { family });
  pass(m, 20);
  const before = freeze(m.save());
  const was = text(before);
  assert.ok(before.dwellers.some((d) => d.state === "hiding"));
  const future = () => {
    m.load(before);
    m.use("fire", { x: open[3].x, y: open[3].y });
    pass(m, 500);
    return text(m.state);
  };
  assert.equal(future(), future());
  assert.equal(text(before), was);
  const old = { ...start, dwellers: start.dwellers.map(({ genes, ...d }) => d) };
  const opened = valley(renew(old, SEED).dwellers);
  assert.ok(opened.state.dwellers.every((d) => belief(d) === "unaware"));
  opened.use("rock", { family: opened.state.dwellers.find((d) => d.state === "home").family });
  pass(opened, 2 * SEASON);
});

// --- They look before they come out

test("they look before they come out, and harm seen meanwhile sends them back in", () => {
  const spot = open[9];
  const quiet = valley([
    person(0, { ...buried(spot), hides: 5 }),
    person(1, { ...buried(open[40]), hides: 5, faith: -DEVOUT }),
  ]);
  pass(quiet, 7);
  assert.deepEqual(
    quiet.state.dwellers.map((d) => d.peeks),
    [5 + PEEK, 5 + PEEK * WARY],
  );
  assert.ok(quiet.buried(quiet.state.dwellers[0]) && !quiet.outside(quiet.state.dwellers[0]));
  pass(quiet, PEEK);
  assert.deepEqual(
    quiet.state.dwellers.map((d) => [d.state, d.peeks === null]),
    [
      ["back", true],
      ["hiding", false],
    ],
  );

  const near = open.find((p) => far(p, spot) > 1 && far(p, spot) < SIGHT);
  const m = valley([person(0, { ...buried(spot), hides: 5 })]);
  m.use("rock", { ...near });
  assert.equal(m.state.dwellers[0].faith ?? 0, 0, "in the ground nobody sees");
  pass(m, 20);
  m.use("rock", { ...near });
  const [d] = m.state.dwellers;
  assert.deepEqual(
    [d.faith, d.peeks, d.hides, same(d.lair, spot), m.buried(d)],
    [SEEN_DEEDS.near, null, 20 + HIDE, true, true],
  );
  // A hand that lifts them does not leave them looking.
  pass(m, HIDE + 5);
  assert.ok(m.state.dwellers[0].peeks);
  m.put(0, home.x, home.y);
  assert.equal(m.state.dwellers[0].peeks, null);
});

// --- Prayers

const [BUSH] = SIDES;
const grove = map.fields[BUSH].filter((p) => ways.way([], home, p) && !map.stones.some((s) => same(s, p)));
const afraid = (family, more = {}) => {
  const world = soul.carry(soul.hurt(soul.carry(awake[family % 4], BUSH)), 1);
  return person(family, { world, fears: { place: BUSH, left: 600 }, side: BUSH, faith: 1, ...more });
};
/** The stone roof of that side is taken. */
const stone = start.things.find((t) => t.stone && map.side(t.x, t.y) === BUSH);
const noStone = start.things.map((t) => (t === stone ? { ...t, rooms: 0 } : t));
const wishes = (m) => m.state.dwellers.map((d) => d.asks?.what ?? null);

test("who trusts asks for a roof, and who does not know the player, doubts or hates never asks", () => {
  const faiths = [1, 3, 0, 0.3, -1, -3];
  const m = valley(
    faiths.map((faith, i) => afraid(i, { faith })),
    { things: noStone, seeds: 999 },
  );
  pass(m, LISTEN + 1);
  assert.deepEqual(wishes(m), ["roof", "roof", null, null, null, null]);
  assert.deepEqual(m.state.dwellers[0].asks, { what: "roof", side: BUSH, since: 0 });
  const before = freeze(m.save());
  assert.ok(m.build("roof", grove[3].x, grove[3].y));
  assert.deepEqual(
    facts(m, "answered").map((f) => [f.family, f.asked]),
    [
      [0, "roof"],
      [1, "roof"],
    ],
  );
  assert.deepEqual(
    m.state.dwellers.map((d) => d.faith),
    [1 + ANSWERED * (1 - 1 / FAITH), 3 + ANSWERED * (1 - 3 / FAITH), 0, 0.3, -1, -3],
  );
  assert.deepEqual(m.state.dwellers[0].deed, { what: "answered", asked: "roof" });
  assert.equal(before.dwellers[0].asks.what, "roof");
  // Only once in a season.
  pass(m, 3 * LISTEN);
  assert.deepEqual(wishes(m), [null, null, null, null, null, null]);
});
test("a roof answers as many as will fit under it, and its rain answers them too", () => {
  const five = Array.from({ length: 5 }, (_, i) => afraid(i));
  const m = valley(five, { things: noStone, seeds: 999 });
  pass(m, 1);
  m.build("roof", grove[3].x, grove[3].y);
  assert.equal(facts(m, "answered").length, ROOMS);
  pass(m, LISTEN);
  assert.deepEqual(wishes(m), [null, null, null, "roof", "roof"]);

  const cloud = { id: 0, x: home.x, y: home.y, from: 100, to: 300, wide: WIDE, moved: 0 };
  const dry = { id: noStone.length, kind: "roof", ...grove[3], at: 0, rooms: 0, rained: 0 };
  const waits = valley(five, { things: [...noStone, dry], clouds: [cloud], seeds: 999 });
  pass(waits, 1);
  assert.deepEqual(wishes(waits), ["rain", "rain", "rain", "roof", "roof"]);
  const away = grove.find((p) => far(p, grove[3]) > WIDE + 1);
  assert.ok(waits.drag(0, away.x, away.y));
  assert.equal(facts(waits, "answered").length, 0);
  assert.ok(waits.drag(0, grove[3].x, grove[3].y));
  assert.equal(facts(waits, "answered").length, ROOMS);
});
test("the lacks of a side are as many as the rooms that are missing there", () => {
  // The stone roof has one free room, and there are five who want it.
  const m = valley(Array.from({ length: 5 }, (_, i) => afraid(i, { faith: 0 })));
  const [roof] = asks(m);
  assert.deepEqual([roof.what, roof.count], ["roof", m.waiting(BUSH)]);
  assert.equal(roof.count, 4);
});
test("a cloud taken from over the roofs answers who asked for the sun, and silence costs nothing", () => {
  const things = start.things.filter((t) => !t.stone || t === stone).map((t, id) => ({ ...t, id }));
  const clouds = [{ id: 0, x: stone.x, y: stone.y, from: 0, to: 250, wide: WIDE, moved: 0 }];
  const open_ = () =>
    valley([afraid(0, { world: soul.carry(soul.hurt(soul.carry(awake[0], BUSH)), 1) })], { things, clouds });
  const m = open_();
  pass(m, 1);
  assert.deepEqual(wishes(m), ["sun"]);
  assert.ok(m.drag(0, home.x, home.y));
  assert.deepEqual(
    facts(m, "answered").map((f) => f.asked),
    ["sun"],
  );
  const silent = open_();
  pass(silent, 260 + LISTEN);
  assert.deepEqual([wishes(silent), silent.state.dwellers[0].faith], [[null], 1]);
  assert.equal(facts(silent, "answered").length, 0);
});
test("fire near them is a reason to ask for rain, and hunger under a roof for an apple", () => {
  const m = withHouse(open[9], [person(0, { home: HOUSE, faith: 1 })], {
    clouds: [{ id: 0, x: 1, y: 1, from: 0, to: 250, wide: WIDE, moved: 0 }],
  });
  const beside = tiles.find((p) => far(p, open[9]) === 1 && !m.forbids("fire", p));
  m.use("fire", { ...beside });
  m.load({ ...m.save(), dwellers: [person(0, { home: HOUSE, faith: 1 })] });
  m.second();
  assert.deepEqual(wishes(m), ["rain"]);
  assert.ok(m.drag(0, beside.x, beside.y));
  assert.deepEqual(
    facts(m, "answered").map((f) => f.asked),
    ["rain"],
  );

  let world = soul.hurt(soul.carry(awake[1], BUSH));
  while (soul.look(world).satiety > 0.44) world = soul.second(world, true, true);
  const inside = afraid(0, { state: "inside", roof: stone.id, world, faith: 1.1 });
  const hungry = valley([inside]);
  for (let i = 0; i < 60 && !wishes(hungry)[0]; i++) hungry.second();
  assert.deepEqual(wishes(hungry), ["apple"]);
  hungry.use("care", { family: 0 });
  // The apple is the answer, and is not counted twice.
  assert.equal(hungry.state.dwellers[0].faith, 1.1 + DEEDS.care * (1 - 1.1 / FAITH));
  assert.deepEqual(
    facts(hungry, "answered").map((f) => f.asked),
    ["apple"],
  );
});

// --- What the valley asks for

test("everyone has one vote, and the lacks of the most people come first", () => {
  const spot = open[9];
  const m = valley(
    [
      ...Array.from({ length: 4 }, (_, i) => afraid(i, { faith: 0 })),
      person(4, buried(spot)),
      person(5, { fire: 0, state: "back", from: open[20], path: ways.way([], open[20], home), wait: 9 }),
      person(6, { fears: { place: 0, left: 99 }, side: 0, wronged: true }),
      person(7),
    ],
    { things: noStone },
  );
  const before = m.save();
  assert.deepEqual(asks(m), [
    { what: "roof", side: BUSH, count: 4, families: [0, 1, 2, 3] },
    { what: "danger", count: 1, families: [5] },
    { what: "you", count: 1, families: [6] },
  ]);
  assert.equal(m.save(), before);
  assert.deepEqual(asks(valley([person(0)])), []);
});

// --- The golden season

test("peace opens the flower, and then comes one season of plenty", () => {
  const brings = { state: "bringing", from: home, path: [{ ...home }], wait: SEASON / 2 };
  const m = valley([person(0), person(1, brings)], { bloom: 0.99999 });
  m.second();
  assert.deepEqual([m.state.bloom, m.state.golden, m.state.goldens], [0, SEASON, 1]);
  assert.deepEqual(
    facts(m, "golden").map((f) => f.on),
    [true],
  );
  const { seeds } = m.state;
  while (m.state.dwellers[1].state === "bringing") m.second();
  assert.equal(m.state.seeds - seeds, HARVEST * PLENTY);
  while (m.state.golden !== null) m.second();
  assert.deepEqual(
    facts(m, "golden").map((f) => f.on),
    [true, false],
  );
  assert.ok(m.state.now <= SEASON + LISTEN);
  pass(m, 2 * LISTEN);
  assert.ok(m.state.bloom > 0);
  // The next one asks for more.
  const again = (goldens) => {
    const one = valley([person(0)], { goldens });
    pass(one, 5 * LISTEN);
    return one.state.bloom;
  };
  assert.ok(again(1) < again(0));
});
test("violence closes the flower, hate keeps it closed, and a death by the player ends a golden season", () => {
  const m = valley([person(0), person(1, { genes: shell }), person(2)], { bloom: 0.9 });
  m.use("rock", { family: 1 });
  assert.ok(Math.abs(m.state.bloom - (0.9 - WILTS.hurt)) < 1e-9);
  m.use("rock", { family: 0 });
  assert.ok(Math.abs(m.state.bloom - (0.9 - WILTS.hurt - WILTS.kill)) < 1e-9);
  const hated = valley([person(0, { faith: -4 }), person(1, { faith: -4 }), person(2)], { bloom: 0.5 });
  pass(hated, 5 * LISTEN);
  assert.ok(hated.state.bloom < 0.5);
  const golden = valley([person(0), person(1)], { golden: SEASON, goldens: 1 });
  golden.use("rock", { family: 0 });
  pass(golden, LISTEN + 1);
  assert.equal(golden.state.golden, null);
  // A crow is not the player.
  const crow = valley([person(0, { world: asleep }), person(1)], {
    bloom: 0.5,
    crows: [{ id: 1, at: -200, prey: 0, dive: -99, gone: null }],
  });
  crow.second();
  assert.equal(crow.state.dwellers[0].cause, "eaten");
  assert.ok(crow.state.bloom >= 0.5);
});

// --- Care and talk

test("the same kindness again is worth less until the next season", () => {
  const m = valley([person(0), person(1)]);
  const faith = () => m.state.dwellers[0].faith;
  m.use("care", { family: 0 });
  assert.equal(faith(), DEEDS.care);
  assert.equal(m.state.dwellers[1].faith, SEEN_DEEDS.care);
  pass(m, SOOTHE);
  m.use("care", { family: 0 });
  const second = CARE_AGAIN * (1 - DEEDS.care / FAITH);
  assert.equal(faith(), DEEDS.care * (1 + second));
  assert.ok(Math.abs(m.state.dwellers[1].faith - SEEN_DEEDS.care * (1 + CARE_AGAIN)) < 1e-3);
  assert.equal(belief(m.state.dwellers[0]), "trusts", "two apples do not make a worshipper");
  pass(m, SEASON);
  const before = faith();
  m.use("care", { family: 0 });
  assert.ok(Math.abs(faith() - before - DEEDS.care * (1 - before / FAITH)) < 1e-9);
});
test("under the apple tree one voice does not reach everyone at once, and in a house it does", () => {
  const many = Array.from({ length: 24 }, (_, i) => person(i, { world: awake[i % 4], faith: i ? 0 : 5 }));
  const m = valley(many, { now: SEASON - 1 });
  m.second();
  const heard = m.state.dwellers.slice(1).filter((d) => d.faith > 0);
  assert.ok(heard.length > 0 && heard.length < 12, `${heard.length} heard`);
  const house_ = withHouse(
    open[0],
    [0, 1, 2].map((i) => person(i, { home: HOUSE, faith: i ? 0 : 3 })),
    { now: SEASON - 1 },
  );
  house_.second();
  for (const d of house_.state.dwellers.slice(1)) assert.ok(Math.abs(d.faith - TALK) < 1e-9);
});
test("a valley of the rules before this one opens with a closed flower", () => {
  const { bloom: _b, golden: _g, goldens: _n, ...old } = start;
  const now = renew(old, SEED);
  assert.deepEqual([now.bloom, now.golden, now.goldens], [0, null, 0]);
  const m = begin(soul, SEED, { start: now });
  pass(m, 3 * LISTEN);
  assert.ok(m.state.bloom >= 0);
});
