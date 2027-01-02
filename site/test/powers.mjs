// What the player can do to people with the hand, comfort, fire and rocks, with real souls:
// node --test site/test/powers.mjs (after `gleam build` in site/live).
import assert from "node:assert/strict";
import { test } from "node:test";
import { APPLE_TREE, FLOWERS } from "../assets/places.js";
import { guide, island, SIZE } from "../assets/valley/map.js";
import {
  ABLAZE,
  BEDS,
  BURNS,
  CATCH,
  COMING,
  COST,
  GENES,
  HIDE,
  PEACE_SEEDS,
  SCAR,
  SEASON,
  SEASON_SEEDS,
  SIGHT,
  SMOKE,
  SOOTHE,
  TRIP,
  WIDE,
  YEAR,
} from "../assets/valley/rules.js";
import { begin, first, people, renew, SIDES, tally } from "../assets/valley/valley.js";
import { luck } from "../assets/village/luck.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";

const SEED = 52;
const map = island(SEED);
const { home } = map;
const [BUSH, THORN] = SIDES;
const ways = guide(map);
const far = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const same = (a, b) => a.x === b.x && a.y === b.y;
const tiles = Array.from({ length: SIZE * SIZE }, (_, i) => ({ x: i % SIZE, y: Math.floor(i / SIZE) }));
const byTree = (p) => Math.abs(p.x - home.x) <= 1 && Math.abs(p.y - home.y) <= 1;
/** The free tiles of a land that people can reach on foot, the nearest first. */
const free = (side) =>
  tiles
    .filter((p) => map.ground(p.x, p.y) && !map.water(p.x, p.y) && map.side(p.x, p.y) === side && far(p, home) > 2)
    .filter(
      (p) => [...map.stones, map.mill, map.landing].every((s) => !same(s, p)) && ways.cost([], home, p) < Infinity,
    )
    .sort((a, b) => ways.cost([], home, a) - ways.cost([], home, b));
const lands = new Map([
  [BUSH, free(BUSH)],
  [THORN, free(THORN)],
  [FLOWERS, free(null)],
]);
const houses = lands.get(FLOWERS);
const deep = tiles.find((p) => map.water(p.x, p.y) === 1 && !same(p, map.boat));
const ford = tiles.find((p) => map.water(p.x, p.y) === 2 && ways.way([], p, home));
const stoneOf = (side) => map.stones.find((p) => map.side(p.x, p.y) === side);

const rain = (p, from, to) => ({ id: 0, x: p.x, y: p.y, from, to, wide: WIDE, moved: 0 });
/** It never rains, so that only the player does harm. */
const DRY_SKY = [rain(home, 1e6, 1e6 + 9)];

const start = first(soul, SEED);
const older = (world, seconds) => {
  for (let i = 0; i < seconds; i++) world = soul.second(world, true, true);
  return world;
};
/** A blow in a place, and back to the apple tree. */
const scared = (world, place) => soul.carry(soul.hurt(soul.carry(world, place)), APPLE_TREE);
const fresh = Array.from({ length: 16 }, (_, i) => older(soul.new$(700 + i), 60));
const asleep = older(soul.new$(800), 420);
/** A body with nothing special. */
const plain = Object.fromEntries(GENES.map((gene) => [gene, 0]));
/** Someone who fears nothing, at the apple tree. */
const person = (family, more = {}) => ({
  family,
  life: 1,
  genes: plain,
  world: fresh[family],
  fears: null,
  side: undefined,
  state: "home",
  home: null,
  roof: null,
  path: [],
  step: 0,
  wait: 0,
  comes: 0,
  ends: 1e6,
  ...more,
});
/** The same, but on the way home, and now on a tile. */
const walker = (family, p, more = {}) => {
  const from = { x: p.x, y: p.y };
  return person(family, { state: "back", from, path: ways.way([], from, home), wait: 40, ...more });
};
/** Someone at the apple tree who fears a land. The fear is as long as the kernel says. */
const afraid = (family, place, more = {}) =>
  person(family, { world: scared(fresh[family], place), fears: { place, left: 600 }, side: place, ...more });

const open = (more = {}) => begin(soul, SEED, { start: { ...start, clouds: DRY_SKY, ...more } });
const live = (m, seconds) => {
  for (let i = 0; i < seconds; i++) m.second();
  return m;
};
const harms = (d, place) =>
  soul
    .places(d.world)
    .toArray()
    .find((k) => k.place === place)?.harms ?? 0;
const facts = (m, what) => m.state.facts.filter((f) => f.what === what);
const view = (d) => ({ ...d, world: d.world && [soul.look(d.world), soul.places(d.world).toArray()] });
const seen = (state) => JSON.stringify({ ...state, dwellers: state.dwellers.map(view) });
const build = (m, kind, p) => {
  assert.ok(m.build(kind, p.x, p.y), `${kind} at ${p.x} ${p.y}: ${m.refusal(kind, p.x, p.y)}`);
  return m.at(p.x, p.y);
};
const rock = (m, p) => m.use("rock", { x: p.x, y: p.y });
const light = (m, p) => m.use("fire", { x: p.x, y: p.y });

/** What has to be true of any valley at any time. */
function check(m) {
  const { dwellers, things, fires, seeds } = m.state;
  things.forEach((t, id) => {
    assert.equal(t.id, id);
  });
  for (const [i, d] of dwellers.entries()) {
    const who = `family ${i}, ${d.state}, at ${m.state.now}`;
    assert.equal(d.family, i);
    assert.ok(!d.asks || (d.faith > 0 && m.state.now - d.asks.since >= 0), `${who} asks nobody`);
    if (d.home !== null && d.state !== "dead") assert.equal(things[d.home].kind, "house", who);
    if (d.state === "dead") {
      assert.deepEqual([d.world, d.roof, d.path.length, d.fire ?? null], [null, null, 0, null], who);
      continue;
    }
    if (d.state === "coming") continue;
    assert.equal(soul.look(d.world).dead, false, who);
    assert.equal(d.roof !== null, d.state === "going" || d.state === "inside", who);
    if (d.roof !== null) assert.equal(things[d.roof].kind, "roof", who);
    // Who is on the way has somewhere to go: without a way they would stand there for ever. Only who reached their
    // hiding place stands still, and not for ever: behind their own door, or alone in open ground.
    const still = d.state === "home" || d.state === "inside" || m.buried(d) || (d.state === "out" && !d.path.length);
    assert.equal(d.path.length > 0, !still, `${who} has no way`);
    if (d.state !== "hiding") assert.equal(d.peeks ?? null, null, `${who} looks out of nowhere`);
    if (d.state === "hiding") {
      const { x, y } = d.lair;
      const burned = (d.fire ?? null) !== null;
      // The time counts from when they are in: a house may be far from where they ran.
      const runs = d.path.length > 0;
      assert.ok(burned || runs || (d.peeks ?? d.hides) >= m.state.now, `${who} hides for ever`);
      assert.ok(map.ground(x, y) && !map.water(x, y), who);
      const there = m.at(x, y);
      if (there) assert.equal(there.id, d.home, `${who} hides in ${there.kind}`);
      else {
        const same_ = dwellers.filter((o) => o.state === "hiding" && same(o.lair, d.lair));
        assert.equal(same_.length, 1, `${who} shares a hole`);
        assert.ok(ways.way(things, d.lair, d.home === null ? home : things[d.home]), `${who} cannot come back`);
      }
    }
    const p = m.where(d);
    assert.ok(map.ground(p.x, p.y), who);
  }
  for (const t of things) if (t.kind === "roof") assert.ok(m.guests(t) <= t.rooms, `roof ${t.id}`);
  for (const t of things) if (t.kind === "house") assert.ok(m.residents(t) <= BEDS, `house ${t.id}`);
  assert.equal(new Set(fires.map((f) => `${f.x} ${f.y}`)).size, fires.length);
  assert.ok(seeds >= 0);
  assert.ok(m.state.bloom >= 0 && m.state.bloom < 1);
}
const goesOn = (m, seconds = 300) => {
  check(m);
  for (let i = 0; i < seconds; i++) {
    m.second();
    check(m);
  }
};

// --- The hand

test("who is left in deep water drowns, and who is left off the island falls", () => {
  for (const [p, cause] of [
    [deep, "drowned"],
    [{ x: 0, y: 0 }, "fell"],
    [{ x: -3, y: 50 }, "fell"],
  ]) {
    const m = open({ dwellers: [person(0), person(1)] });
    assert.equal(m.landing(0, p.x, p.y), cause);
    assert.equal(m.put(0, p.x, p.y), cause);
    assert.equal(m.state.dwellers[0].state, "dead");
    const [lost] = facts(m, "lost");
    assert.deepEqual([lost.family, lost.cause, lost.by], [0, cause, true]);
    assert.deepEqual([tally(m.state).slain, tally(m.state).afraid, people(m.state).length], [1, 0, 1]);
    goesOn(m, 100);
  }
});

test("a bridge keeps them dry, and a ford is not deep", () => {
  const m = open({ dwellers: [person(0)], seeds: 99 });
  // A bridge that starts from a bank where people can walk.
  const bridge = tiles.find(
    (p) => map.water(p.x, p.y) === 1 && !same(p, map.boat) && ways.way([{ kind: "road", ...p }], p, home),
  );
  build(m, "road", bridge);
  for (const p of [bridge, ford]) {
    assert.equal(m.put(0, p.x, p.y), "down");
    assert.ok(same(m.where(m.state.dwellers[0]), p));
  }
  goesOn(m, 100);
});

test("a roof where their fear is takes them in only while it has a free room", () => {
  for (const side of SIDES) {
    const other = side === BUSH ? THORN : BUSH;
    const roof = stoneOf(side);
    const m = open({ dwellers: [afraid(0, side), afraid(1, side), afraid(2, other), person(3)] });
    assert.equal(m.put(0, roof.x, roof.y), "roof");
    const d = m.state.dwellers[0];
    assert.deepEqual([d.state, d.roof, soul.look(d.world).place], ["inside", m.at(roof.x, roof.y).id, side]);
    // They can be put back in their own room. Nobody else has one: the roof is full, or is not for them.
    assert.equal(m.put(0, roof.x, roof.y), "roof");
    for (const family of [1, 2, 3]) assert.equal(m.put(family, roof.x, roof.y), "down");
    check(m);
    const before = m.state.dwellers[0].fears.left;
    live(m, 50);
    assert.ok(m.state.dwellers[0].fears.left < before);
    goesOn(m);
  }
});

test("the apple tree or a house takes them home, and any other ground makes them walk there", () => {
  const m = open({ dwellers: [afraid(0, BUSH), person(1)], seeds: 99 });
  const house = build(m, "house", houses[0]);
  m.load({ ...m.save(), dwellers: m.state.dwellers.map((d) => (d.family ? { ...d, home: house.id } : d)) });
  const roof = stoneOf(BUSH);
  for (const p of [home, { x: home.x + 1, y: home.y - 1 }, house]) {
    for (const family of [0, 1]) {
      m.put(family, roof.x, roof.y);
      assert.equal(m.put(family, p.x, p.y), "home");
      const d = m.state.dwellers[family];
      assert.deepEqual([d.state, d.roof, soul.look(d.world).place], ["home", null, APPLE_TREE]);
    }
    check(m);
  }
  const p = lands.get(THORN)[10];
  for (const family of [0, 1]) {
    assert.equal(m.put(family, p.x, p.y), "down");
    assert.equal(m.state.dwellers[family].state, "back");
    assert.ok(same(m.where(m.state.dwellers[family]), p));
  }
  let arrived = false;
  for (let i = 0; i < 2000 && !arrived; i++) {
    m.second();
    arrived = m.state.dwellers[1].state === "home";
  }
  assert.ok(arrived);
  assert.ok(same(m.where(m.state.dwellers[1]), house));
});

test("nobody is left where there is no way back", () => {
  // Not every island has such a place.
  let found = 0;
  for (let seed = SEED; seed < SEED + 40 && found < 3; seed++) {
    const other = island(seed);
    const walks = guide(other);
    const cut = tiles.find((p) => other.ground(p.x, p.y) && !other.water(p.x, p.y) && !walks.way([], p, other.home));
    if (!cut) continue;
    found++;
    const m = begin(soul, seed, { start: { ...first(soul, seed, [person(0)]), clouds: DRY_SKY } });
    const before = m.save();
    assert.equal(m.landing(0, cut.x, cut.y), null);
    assert.equal(m.put(0, cut.x, cut.y), null);
    assert.equal(m.save(), before);
  }
  assert.ok(found > 0);
});

test("who is dead, on the way here or unknown can't be moved or touched", () => {
  const coming = person(1, { state: "coming", world: null, comes: 900 });
  const m = open({ dwellers: [person(0), coming] });
  assert.ok(m.use("rock", { family: 0 }));
  const before = m.save();
  for (const family of [0, 1, 7]) assert.equal(m.put(family, home.x, home.y), null);
  for (const family of [0, 1])
    for (const power of ["care", "fire", "rock"]) {
      assert.equal(m.forbids(power, { family }), "nobody");
      assert.equal(m.use(power, { family }), false);
    }
  assert.equal(m.save(), before);
});

// --- Comfort

test("comfort feeds and cheers someone once in a while, and only someone", () => {
  const m = open({ dwellers: [afraid(0, BUSH), person(1)] });
  const was = soul.look(m.state.dwellers[0].world);
  assert.equal(m.forbids("care", { x: home.x, y: home.y }), "nobody");
  assert.ok(m.use("care", { family: 0 }));
  const is = soul.look(m.state.dwellers[0].world);
  assert.ok(is.satiety > was.satiety && is.pleasure > was.pleasure);
  assert.equal(m.forbids("care", { family: 0 }), "soothed");
  const before = m.save();
  assert.equal(m.use("care", { family: 0 }), false);
  assert.equal(m.save(), before);
  // It is for each person.
  assert.ok(m.use("care", { family: 1 }));
  live(m, SOOTHE - 1);
  assert.equal(m.forbids("care", { family: 0 }), "soothed");
  live(m, 1);
  assert.ok(m.use("care", { family: 0 }));
});

test("comfort never makes a fear shorter", () => {
  const healed = (care) => {
    const m = open({ dwellers: [afraid(0, FLOWERS)] });
    for (let i = 0; i < 900; i++) {
      if (care && !m.forbids("care", { family: 0 })) {
        const known = JSON.stringify(soul.places(m.state.dwellers[0].world).toArray());
        const { fears } = m.state.dwellers[0];
        assert.ok(m.use("care", { family: 0 }));
        assert.equal(JSON.stringify(soul.places(m.state.dwellers[0].world).toArray()), known);
        assert.deepEqual(m.state.dwellers[0].fears, fears);
      }
      m.second();
      if (!m.state.dwellers[0].fears) return m.state.now;
    }
    return Infinity;
  };
  const alone = healed(false);
  assert.ok(alone < Infinity);
  assert.ok(healed(true) >= alone);
});

// --- Rocks

test("a rock on someone kills only them, and stays there as a stone", () => {
  const p = lands.get(THORN)[12];
  const m = open({ dwellers: [walker(0, p), person(1)] });
  assert.ok(m.use("rock", { family: 0 }));
  assert.deepEqual(
    m.state.dwellers.map((d) => d.state),
    ["dead", "home"],
  );
  const [lost] = facts(m, "lost");
  assert.deepEqual([lost.cause, lost.by], ["crushed", true]);
  assert.deepEqual(m.state.marks, [{ x: p.x, y: p.y, kind: "rock", at: 0 }]);
  live(m, SCAR - 1);
  assert.equal(m.state.marks.length, 1);
  live(m, 2);
  assert.equal(m.state.marks.length, 1, "a fire leaves no mark after this long, and a stone does");
});

test("a rock on a tile falls on who walks there and not on who is beside it", () => {
  const p = lands.get(BUSH)[12];
  const beside = ways.way([], p, home)[0];
  const m = open({ dwellers: [walker(0, p), walker(1, beside)] });
  assert.ok(rock(m, p));
  assert.deepEqual(
    m.state.dwellers.map((d) => d.state),
    ["dead", "hiding"],
  );
  goesOn(m, 100);
});

test("a rock on a house destroys it with who is in, and who was out has the apple tree for home", () => {
  const spot = houses.find((p) => far(p, home) > 3);
  const setup = open({ dwellers: [], seeds: 999 });
  const { id } = build(setup, "house", spot);
  const out = lands.get(BUSH)[15];
  const roof = stoneOf(BUSH);
  const to = (from) => ways.way([], from, spot);
  const path = ways.way([], spot, out);
  // Too far to see what happens to the house.
  const gathers = { state: "gathering", from: spot, path, step: path.length - 1, wait: 9, side: BUSH };
  assert.ok(far(path.at(-2), spot) > SIGHT);
  // Each house has three beds.
  const families = [
    [
      person(0, { home: id }),
      walker(1, map.gate, { home: id, state: "arriving", path: to(map.gate) }),
      person(2, { home: id, ...gathers }),
    ],
    [
      afraid(0, BUSH, { home: id }),
      person(1, { home: id, state: "coming", world: null, comes: 60 }),
      walker(2, out, { home: id, path: to(out) }),
    ],
  ];
  for (const [i, dwellers] of families.entries()) {
    const m = open({ things: setup.state.things, dwellers });
    if (i) assert.equal(m.put(0, roof.x, roof.y), "roof");
    check(m);
    assert.ok(rock(m, spot));
    assert.equal(m.at(spot.x, spot.y), null);
    assert.equal(facts(m, "wrecked").length, 1);
    assert.deepEqual(
      m.state.dwellers.map((d) => d.state),
      [
        ["dead", "arriving", "gathering"],
        ["inside", "coming", "back"],
      ][i],
    );
    for (const d of m.state.dwellers) assert.ok(d.state === "dead" || d.home === null);
    goesOn(m, 900);
    const walks = m.state.dwellers[i ? 2 : 1];
    assert.ok(!["arriving", "back"].includes(walks.state));
    // The place is free again.
    m.load({ ...m.save(), seeds: 99 });
    build(m, "house", spot);
  }
});

test("a house is destroyed while someone who lives there passes by the apple tree", () => {
  const spot = houses.find((p) => far(p, home) > 3);
  const setup = open({ dwellers: [], seeds: 999 });
  const { id } = build(setup, "house", spot);
  const d = walker(0, home, { home: id, state: "arriving", path: ways.way([], home, spot) });
  const m = open({ things: setup.state.things, dwellers: [d] });
  assert.ok(rock(m, spot));
  // They saw it, so they hide first. Their home is the apple tree now.
  assert.deepEqual([m.state.dwellers[0].state, m.state.dwellers[0].home], ["hiding", null]);
  goesOn(m, 2 * HIDE + 900);
  assert.ok(["home", "out"].includes(m.state.dwellers[0].state), "they have their day again");
});

/** A valley with a planted roof, which has rooms. */
const planted = (side, dwellers) => {
  const [spot] = lands.get(side);
  const setup = open({ dwellers: [], seeds: 999 });
  const { id } = build(setup, "roof", spot);
  const things = setup.state.things.map((t) => (t.id === id ? { ...t, rooms: 2 } : t));
  return { m: open({ things, dwellers: dwellers(id, spot) }), id, spot };
};

test("a rock on a roof destroys it with its guests, and who was going there turns back", () => {
  const { m, spot } = planted(THORN, (id, to) => {
    const path = ways.way([], home, to);
    return [
      afraid(0, THORN),
      afraid(1, THORN, { state: "going", roof: id, from: { ...home }, path, step: 2, wait: 9 }),
    ];
  });
  assert.equal(m.put(0, spot.x, spot.y), "roof");
  check(m);
  assert.ok(rock(m, spot));
  assert.deepEqual(
    m.state.dwellers.map((d) => [d.state, d.roof]),
    [
      ["dead", null],
      ["back", null],
    ],
  );
  assert.equal(m.at(spot.x, spot.y), null);
  goesOn(m);
});

test("a roof is destroyed just when someone sets out for it", () => {
  const { m, spot } = planted(THORN, (id, to) => [
    afraid(0, THORN, { state: "going", roof: id, from: { ...home }, path: ways.way([], home, to), wait: 9 }),
  ]);
  assert.ok(rock(m, spot));
  live(m, 5);
  // They have not left yet, so they are home.
  assert.equal(m.state.dwellers[0].state, "home");
  check(m);
});

test("someone sees a death just when they set out", () => {
  const [to] = lands.get(BUSH);
  const gathers = { state: "gathering", from: { ...home }, path: ways.way([], home, to), wait: 20, side: BUSH };
  const m = open({ dwellers: [person(0), person(1, gathers)] });
  assert.ok(m.use("rock", { family: 0 }));
  live(m, 5);
  const [, d] = m.state.dwellers;
  assert.equal(d.fears?.place, FLOWERS);
  // They forget the errand, and bring nothing.
  assert.equal(d.state, "hiding");
  goesOn(m);
});

test("roads, bridges and old stone roofs resist a rock, but not the people there", () => {
  const road = houses[3];
  const roof = stoneOf(BUSH);
  const m = open({ dwellers: [walker(0, road), afraid(1, BUSH), walker(2, lands.get(THORN)[20])], seeds: 99 });
  build(m, "road", road);
  build(m, "road", deep);
  assert.equal(m.put(1, roof.x, roof.y), "roof");
  const before = m.state.things;
  for (const p of [road, deep, roof]) assert.ok(rock(m, p));
  assert.deepEqual(m.state.things, before);
  assert.equal(facts(m, "wrecked").length, 0);
  assert.deepEqual(
    m.state.dwellers.map((d) => d.state),
    ["dead", "dead", "back"],
  );
  assert.equal(m.guests(m.at(roof.x, roof.y)), 0);
  goesOn(m, 100);
});

test("no rock and no fire falls on the apple tree, but both can find someone there", () => {
  const m = open({ dwellers: [person(0), person(1)] });
  const before = m.save();
  for (const p of tiles.filter(byTree)) {
    for (const power of ["rock", "fire"]) {
      assert.equal(m.forbids(power, p), "apple");
      assert.equal(m.use(power, p), false);
    }
  }
  assert.equal(m.forbids("rock", { x: 0, y: 0 }), "outside");
  assert.equal(m.save(), before);
  assert.ok(m.use("rock", { family: 0 }));
  assert.equal(m.state.marks.length, 0);
});

test("the mill and the boat break again, and can be repaired again", () => {
  for (const kind of ["mill", "boat"]) {
    const m = open({ dwellers: [person(0)], seeds: 2 * COST[kind] });
    const the = () => m.state.things.find((t) => t.kind === kind);
    const { id, x, y } = the();
    // A ruin has nothing left to break.
    assert.ok(rock(m, the()));
    assert.equal(facts(m, "wrecked").length, 0);
    assert.ok(m.fix(id));
    live(m, 10);
    assert.ok(rock(m, the()));
    assert.deepEqual([the().id, the().x, the().y, the().fixed], [id, x, y, false]);
    assert.equal(facts(m, "wrecked").length, 1);
    assert.equal(m.grinds(), false);
    goesOn(m, 50);
    assert.ok(m.fix(id));
    assert.equal(the().fixed, true);
    goesOn(m);
  }
});

test("people who were at sea when their boat was broken still have a life", () => {
  const dwellers = Array.from({ length: 9 }, (_, i) => person(i));
  const m = open({ dwellers, seeds: 999 });
  build(m, "house", houses[0]);
  const { id } = m.state.things.find((t) => t.kind === "boat");
  assert.ok(m.fix(id));
  live(m, 20);
  assert.ok(m.state.dwellers.some((d) => d.boat && d.state === "coming"));
  assert.ok(rock(m, map.boat));
  assert.ok(rock(m, houses[0]));
  goesOn(m, 800);
  assert.ok(m.state.dwellers.every((d) => d.state !== "coming" && d.state !== "arriving"));
});

// --- Fire

test("a fire starts only on dry ground that does not burn yet, and not in the rain", () => {
  const [a, b] = lands.get(BUSH);
  const wetland = lands.get(THORN)[10];
  const m = open({ dwellers: [person(0), walker(1, wetland)], clouds: [rain(wetland, 0, 200)] });
  const why = (p) => m.forbids("fire", p);
  assert.deepEqual([{ x: 0, y: 0 }, home, deep, ford, wetland, { family: 1 }, a].map(why), [
    "outside",
    "apple",
    "river",
    "river",
    "wet",
    "wet",
    null,
  ]);
  assert.ok(light(m, a));
  assert.deepEqual(
    m.state.fires.map(({ x, y, at }) => ({ x, y, at })),
    [{ x: a.x, y: a.y, at: 0 }],
  );
  assert.equal(why(a), "burns");
  assert.equal(light(m, a), false);
  assert.equal(m.refusal("roof", a.x, a.y), "burns");
  assert.notEqual(m.refusal("roof", b.x, b.y), "burns");
  for (const p of [deep, home, wetland]) assert.equal(light(m, p), false);
  assert.equal(m.state.fires.length, 1);
});

test("rain puts a fire out and saves what was burning", () => {
  const spot = houses[0];
  const m = open({ dwellers: [], seeds: 99, clouds: [rain(spot, 30, 200)] });
  build(m, "house", spot);
  assert.ok(light(m, spot));
  live(m, 30);
  assert.ok(m.burns(spot.x, spot.y));
  live(m, 2);
  assert.ok(!m.burns(spot.x, spot.y));
  live(m, BURNS + SCAR / 10);
  assert.equal(m.at(spot.x, spot.y)?.kind, "house");
});

test("a fire destroys a house and a planted roof, but not a road or an old stone roof", () => {
  const road = houses[8];
  const [grove] = lands.get(THORN);
  const m = open({ dwellers: [], seeds: 999 });
  const spot = houses[0];
  for (const [kind, p] of [
    ["house", spot],
    ["road", road],
    ["roof", grove],
  ])
    build(m, kind, p);
  for (const p of [spot, road, grove, map.stones[0], map.mill]) assert.ok(light(m, p));
  m.fix(m.at(map.mill.x, map.mill.y).id);
  live(m, BURNS - 1);
  assert.equal(m.at(spot.x, spot.y)?.kind, "house");
  live(m, 3);
  assert.deepEqual(
    [spot, road, grove, map.stones[0]].map((p) => m.at(p.x, p.y)?.kind ?? null),
    [null, "road", null, "roof"],
  );
  assert.equal(m.at(map.mill.x, map.mill.y).fixed, false);
});

test("a fire never crosses the water or reaches the apple tree, whatever burns on the bank", () => {
  const key = (p) => `${p.x} ${p.y}`;
  const burnable = new Set(tiles.filter((p) => map.ground(p.x, p.y) && !map.water(p.x, p.y) && !byTree(p)).map(key));
  // The pieces of land that the river leaves.
  const pieces = [];
  for (const left = new Set(burnable); left.size; ) {
    const piece = new Set([left.values().next().value]);
    for (const k of piece) {
      const [x, y] = k.split(" ").map(Number);
      for (const near of [key({ x: x + 1, y }), key({ x: x - 1, y }), key({ x, y: y + 1 }), key({ x, y: y - 1 })])
        if (left.has(near)) piece.add(near);
    }
    for (const k of piece) left.delete(k);
    pieces.push(piece);
  }
  pieces.sort((a, b) => b.size - a.size);
  assert.ok(pieces.length > 1 && pieces[1].size > 50);
  for (const piece of pieces.slice(0, 2)) {
    // All the bank at once, and a ring around the apple tree.
    const lit = tiles.filter((p) => piece.has(key(p)) && (map.moist(p.x, p.y) || far(p, home) < 3));
    const m = open({ dwellers: [], fires: lit.map((p) => ({ ...p, at: 0 })) });
    let most = 0;
    while (m.state.fires.length) {
      for (const f of m.state.fires) assert.ok(piece.has(key(f)), key(f));
      most = Math.max(most, m.state.fires.length + m.state.marks.length);
      m.second();
      assert.ok(m.state.now < SCAR);
    }
    assert.ok(most > lit.length, "it did not spread at all");
  }
});

test("a fire leaves marks that go away, and does not come back to them", () => {
  const [, , , p] = lands.get(BUSH);
  const m = open({ dwellers: [] });
  assert.ok(light(m, p));
  const burnt = new Map();
  while (m.state.fires.length) {
    m.second();
    for (const f of m.state.fires) {
      const k = `${f.x} ${f.y}`;
      assert.ok(!burnt.has(k) || burnt.get(k) === f.at, `${k} burned twice`);
      burnt.set(k, f.at);
    }
  }
  assert.ok(burnt.size > 1);
  assert.equal(m.state.marks.length, burnt.size);
  assert.ok(m.state.marks.every((k) => k.kind === "burnt" && burnt.has(`${k.x} ${k.y}`)));
  assert.equal(m.state.marks.find((k) => same(k, p)).at, BURNS);
  // The player can burn it again.
  assert.equal(m.forbids("fire", p), null);
  live(m, SCAR + 1);
  assert.deepEqual(m.state.marks, []);
});

test("a fire spreads the same way for the same seed, whoever lives there, and not before its time", () => {
  const p = lands.get(BUSH)[20];
  const burnt = (dwellers, fate) => {
    const m = begin(soul, SEED, { start: { ...start, clouds: DRY_SKY, dwellers }, fate });
    assert.ok(light(m, p));
    live(m, CATCH);
    assert.equal(m.state.fires.length, 1);
    const steps = [];
    for (let i = 0; i < 200; i++) {
      m.second();
      steps.push(m.state.fires, m.state.marks);
    }
    return steps;
  };
  const one = burnt([], 0);
  assert.ok(one.some((s) => s.length > 1));
  assert.deepEqual(burnt([], 0), one);
  assert.deepEqual(burnt([person(0), afraid(1, BUSH)], 3), one);
});

test("a fire burns who stays in it", () => {
  const roof = stoneOf(BUSH);
  const m = open({ dwellers: [afraid(0, BUSH), person(1)] });
  assert.equal(m.put(0, roof.x, roof.y), "roof");
  assert.ok(light(m, roof));
  live(m, SMOKE);
  assert.equal(m.state.dwellers[0].fire ?? null, null);
  live(m, 1);
  assert.equal(m.state.dwellers[0].fire, SMOKE);
  check(m);
  live(m, ABLAZE - 1);
  assert.equal(m.state.dwellers[0].state, "inside");
  live(m, 1);
  assert.equal(m.state.dwellers[0].state, "dead");
  const [lost] = facts(m, "lost");
  assert.deepEqual([lost.family, lost.cause, lost.by], [0, "burned", true]);
  assert.notEqual(m.state.dwellers[1].state, "dead");
  goesOn(m, 100);
});

test("who is taken out of a fire in time does not burn", () => {
  const roof = stoneOf(BUSH);
  const m = open({ dwellers: [afraid(0, BUSH)] });
  m.put(0, roof.x, roof.y);
  assert.ok(light(m, roof));
  live(m, SMOKE - 1);
  assert.equal(m.put(0, home.x, home.y), "home");
  live(m, 100);
  assert.notEqual(m.state.dwellers[0].state, "dead");
  assert.equal(m.state.dwellers[0].fire ?? null, null);
});

test("who is on fire stands still and dies, from the first second of the valley too", () => {
  for (const now of [0, 1, 500]) {
    const p = lands.get(THORN)[12];
    const m = open({ now, dwellers: [walker(0, p, { wait: 2 })] });
    assert.ok(m.use("fire", { family: 0 }));
    live(m, ABLAZE);
    assert.ok(same(m.where(m.state.dwellers[0]), p), `walked while burning, lit at ${now}`);
    assert.equal(m.state.dwellers[0].state, "back");
    live(m, 1);
    assert.equal(m.state.dwellers[0].state, "dead");
  }
});

test("lighting someone again does not give them more time", () => {
  const m = open({ now: 10, dwellers: [person(0)] });
  assert.ok(m.use("fire", { family: 0 }));
  for (let i = 0; i < ABLAZE + 1; i++) {
    m.second();
    if (i === ABLAZE / 2) m.use("fire", { family: 0 });
  }
  assert.equal(m.state.dwellers[0].state, "dead");
});

test("rain and shallow water save who is on fire, with a fear of that place", () => {
  const p = lands.get(THORN)[12];
  const rained = open({ now: 10, dwellers: [walker(0, p)], clouds: [rain(p, 15, 60)] });
  assert.ok(rained.use("fire", { family: 0 }));
  live(rained, 7);
  const wading = open({ now: 10, dwellers: [walker(0, p)] });
  assert.ok(wading.use("fire", { family: 0 }));
  live(wading, 5);
  assert.equal(wading.put(0, ford.x, ford.y), "down");
  live(wading, 1);
  for (const [m, place] of [
    [rained, THORN],
    [wading, map.side(ford.x, ford.y) ?? FLOWERS],
  ]) {
    const [d] = m.state.dwellers;
    assert.deepEqual([d.state, d.fire, d.fears?.place, harms(d, place)], ["back", null, place, 1]);
    goesOn(m, 100);
    assert.notEqual(m.state.dwellers[0].state, "dead");
  }
});

// --- Who sees it

test("who is awake and near when someone dies fears that place, and nobody else does", () => {
  for (const [place, field] of lands) {
    // The tiles around, by their distance, where someone can walk home.
    const p = field.find((a) => far(a, home) > SIGHT + 4);
    const around = tiles
      .filter((a) => map.ground(a.x, a.y) && !map.water(a.x, a.y) && !byTree(a) && ways.way([], a, home))
      .sort((a, b) => far(a, p) - far(b, p));
    const last = around.findLast((a) => far(a, p) <= SIGHT);
    const next = around.find((a) => far(a, p) > SIGHT);
    const m = open({
      dwellers: [
        walker(0, p),
        walker(1, p),
        walker(2, last),
        walker(3, next),
        walker(4, around[1], { world: asleep }),
        person(5),
      ],
    });
    assert.ok(m.use("rock", { family: 0 }));
    const [, here, edge, out, sleeper, away] = m.state.dwellers;
    for (const d of [here, edge]) {
      assert.deepEqual([d.fears?.place, harms(d, place), d.state], [place, 1, "hiding"]);
      assert.ok(d.fears.left > 0);
      // The blow was there, but they are where they were.
      assert.equal(soul.look(d.world).place, APPLE_TREE);
    }
    for (const d of [out, sleeper, away]) assert.deepEqual([d.fears, harms(d, place)], [null, 0]);
    assert.deepEqual(
      facts(m, "saw").map((f) => f.families),
      [[1, 2]],
    );
    goesOn(m, 100);
  }
});

test("a fall is seen where they were taken from, and a drowning where it happens", () => {
  const near = tiles.find((a) => far(a, deep) < SIGHT && !map.water(a.x, a.y) && !byTree(a) && ways.way([], a, home));
  const p = lands.get(BUSH).find((a) => far(a, home) > SIGHT + 2 && far(a, near) > SIGHT + 2);
  const dwellers = [walker(0, p), walker(1, p), walker(2, near)];
  const fall = open({ dwellers });
  assert.equal(fall.put(0, 0, 0), "fell");
  assert.deepEqual([fall.state.dwellers[1].fears?.place, fall.state.dwellers[2].fears], [BUSH, null]);
  const drown = open({ dwellers });
  assert.equal(drown.put(0, deep.x, deep.y), "drowned");
  const place = map.side(deep.x, deep.y) ?? FLOWERS;
  assert.deepEqual([drown.state.dwellers[1].fears, drown.state.dwellers[2].fears?.place], [null, place]);
});

test("a rock that hurts nobody and comfort scare nobody", () => {
  const p = lands.get(FLOWERS).find((a) => far(a, home) < SIGHT);
  const m = open({ dwellers: [person(0), person(1)] });
  assert.ok(rock(m, p));
  assert.ok(m.use("care", { family: 0 }));
  for (const d of m.state.dwellers) assert.equal(d.fears, null);
});

/** Seeds that came until the fear was gone, and when that was. */
const heals = (m, family = 0) => {
  const before = m.state.seeds;
  const from = m.state.now;
  while (m.state.dwellers[family].fears && m.state.now < 1400) m.second();
  assert.equal(m.state.dwellers[family].fears, null);
  // Every season brings some by itself.
  return m.state.seeds - before - SEASON_SEEDS * (Math.floor(m.state.now / SEASON) - Math.floor(from / SEASON));
};

test("a fear of the middle of the valley heals at home with time, and who made it gets no seeds", () => {
  const m = open({ dwellers: [person(0), person(1)] });
  assert.ok(m.use("rock", { family: 1 }));
  const [d] = m.state.dwellers;
  assert.deepEqual([d.fears.place, d.state], [FLOWERS, "hiding"]);
  // Nothing heals in the ground: it is at home that they get used to it again.
  while (m.state.dwellers[0].state !== "home") m.second();
  assert.ok(Math.abs(d.fears.left - m.state.dwellers[0].fears.left) <= 1);
  const { left } = m.state.dwellers[0].fears;
  live(m, 100);
  assert.ok(Math.abs(left - 100 - m.state.dwellers[0].fears.left) <= 1);
  assert.equal(heals(m), 0);
  const [healed] = facts(m, "healed");
  assert.equal(healed.wronged, true);
  // They go on with their life: a fear that was not the player's work brings its seeds again.
  assert.equal(m.state.dwellers[0].wronged, false);
  assert.equal(heals(open({ dwellers: [afraid(0, FLOWERS)] })), PEACE_SEEDS);
});

test("the next life of someone who was wronged has the same fear, and it brings no seeds either", () => {
  const m = open({ dwellers: [person(0, { ends: 20 }), person(1)] });
  assert.ok(m.use("rock", { family: 1 }));
  live(m, 22);
  const [d] = m.state.dwellers;
  assert.deepEqual([d.life, d.fears?.place], [2, FLOWERS]);
  assert.equal(heals(m), 0);
});

// --- Saves, and the worst that can happen

/** Nobody can change a saved state. The souls are left out: the kernel makes a new one for each change. */
const freeze = (v) => {
  if (v === null || typeof v !== "object" || Object.isFrozen(v)) return v;
  Object.freeze(v);
  for (const [key, part] of Object.entries(v)) if (key !== "world") freeze(part);
  return v;
};

test("going back to before a power gives the same valley and the same future", () => {
  const m = open({ seeds: 999, clouds: start.clouds });
  const [spot, grove] = [houses[0], lands.get(BUSH)[0]];
  build(m, "house", spot);
  build(m, "roof", grove);
  live(m, 400);
  const before = freeze(m.save());
  const text = seen(before);
  const future = () => seen(live(m, 250).state);
  const quiet = future();
  const family = m.state.dwellers.find((d) => d.state !== "dead" && d.state !== "coming").family;
  const far_ = lands.get(THORN)[12];
  for (const power of [
    () => m.put(family, deep.x, deep.y),
    () => m.put(family, 0, 0),
    () => m.put(family, far_.x, far_.y),
    () => m.use("care", { family }),
    () => m.use("fire", { family }),
    () => m.use("rock", { family }),
    () => light(m, grove),
    () => light(m, spot),
    () => rock(m, spot),
    () => rock(m, grove),
  ]) {
    const does = () => {
      m.load(before);
      assert.ok(power());
      // What comes right after a power can be saved as well.
      const after = freeze(m.save());
      const own = seen(after);
      const end = future();
      assert.equal(seen(after), own);
      return end;
    };
    const end = does();
    assert.equal(seen(before), text, `${power}`);
    assert.notEqual(end, quiet, `${power}`);
    assert.equal(does(), end, `${power}`);
  }
  m.load(before);
  assert.equal(future(), quiet);
});

test("a valley where everybody was killed goes on, and people come again if it has a house", () => {
  const kill = (m) => {
    for (const d of m.state.dwellers) if (d.state !== "dead") assert.ok(m.use("rock", { family: d.family }));
    assert.equal(people(m.state).length, 0);
  };
  const empty = open({ dwellers: Array.from({ length: 5 }, (_, i) => person(i)) });
  kill(empty);
  goesOn(empty, YEAR + 300);
  assert.equal(empty.state.years[0].slain, 5);
  assert.equal(people(empty.state).length, 0);

  const m = open({ dwellers: Array.from({ length: 5 }, (_, i) => person(i)), seeds: 99 });
  build(m, "house", houses[0]);
  kill(m);
  goesOn(m, COMING + TRIP[1] + 2);
  assert.equal(people(m.state).length, 1);
  assert.ok(m.state.dwellers.at(-1).world);
  goesOn(m, 600);
});

test("a valley saved before the powers opens, and has them", () => {
  const { fires: _f, marks: _m, ...old } = live(open(), 50).save();
  const now = renew(old, SEED);
  assert.deepEqual([now.fires, now.marks, now.bread], [[], [], 0]);
  assert.deepEqual([now.things, now.seeds, now.now], [old.things, old.seeds, old.now]);
  const m = open();
  m.load(now);
  const p = lands.get(BUSH)[5];
  assert.ok(light(m, p));
  assert.ok(m.use("care", { family: 0 }));
  assert.ok(m.use("fire", { family: 1 }));
  assert.ok(rock(m, lands.get(THORN)[5]));
  assert.ok(live(m, 100).state.marks.length > 1);
  // One that already has them keeps them.
  const again = renew(m.save(), SEED);
  assert.deepEqual([again.marks, again.fires], [m.state.marks, m.state.fires]);
});

test("a cruel player who does anything at any time never breaks a valley", () => {
  for (let run = 0; run < 6; run++) {
    const roll = luck("cruel", run);
    const pick = (list) => list[Math.floor(roll() * list.length)];
    const m = open({ seeds: 9999, clouds: start.clouds });
    for (const p of [houses[0], houses[4], houses[9]]) build(m, "house", p);
    for (const side of SIDES) build(m, "roof", lands.get(side)[0]);
    m.load({ ...m.save(), things: m.state.things.map((t) => (t.kind === "roof" ? { ...t, rooms: 3, rained: 0 } : t)) });
    for (const t of m.state.things) if (t.fixed === false) m.fix(t.id);
    for (let i = 0; i < 900; i++) {
      m.second();
      if (roll() < 0.06) {
        const family = pick(m.state.dwellers).family;
        const p = roll() < 0.5 ? pick(tiles) : pick(m.state.things.filter((t) => t.kind !== "gone"));
        const deed = pick(["put", "put", "put", "care", "fire", "rock", "burn", "drop", "house"]);
        if (deed === "put") m.put(family, p.x, p.y);
        else if (deed === "burn") light(m, p);
        else if (deed === "drop") rock(m, p);
        else if (deed === "house") m.build("house", p.x, p.y);
        else if (deed === "care" || roll() < 0.4) m.use(deed, { family });
      }
      check(m);
    }
  }
});
