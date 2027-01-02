// The valley with real souls: node --test site/test/valley.mjs (after `gleam build` in site/live).
import assert from "node:assert/strict";
import { test } from "node:test";
import { guide, island, SIZE } from "../assets/valley/map.js";
import { read, write } from "../assets/valley/memory.js";
import {
  AGAIN,
  BEDS,
  BREAD,
  COST,
  CROWD,
  DRINKS,
  DRY_OUT,
  FIRST_SEEDS,
  LOAF,
  RANK_SEEDS,
  RANKS,
  REST,
  ROOMS,
  SAIL,
  SEATS,
  STEP,
  WIDE,
  YEAR,
} from "../assets/valley/rules.js";
import { begin, calmOf, first, people, renew, SIDES, tally } from "../assets/valley/valley.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";

const map = island(52);
const { home } = map;
const [BUSH, THORN] = SIDES;
const far = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const tiles = Array.from({ length: SIZE * SIZE }, (_, i) => ({ x: i % SIZE, y: Math.floor(i / SIZE) }));
const ways = guide(map);
/** The free tiles of a land that people can reach on foot, the nearest first. */
const free = (side, more = () => true) =>
  tiles
    .filter((p) => map.ground(p.x, p.y) && !map.water(p.x, p.y) && map.side(p.x, p.y) === side && far(p, home) > 2)
    .filter(
      (p) =>
        [...map.stones, map.mill, map.landing].every((s) => far(s, p) > 0) &&
        ways.cost([], home, p) < Infinity &&
        more(p),
    )
    .sort((a, b) => ways.cost([], home, a) - ways.cost([], home, b));
const dry = (p) => !map.moist(p.x, p.y);
const [roofB, treeB] = free(BUSH, dry);
const [roofT, treeT] = free(THORN, dry);
const houses = free(null);

const start = first(soul, 52);
const open = (more = {}) => begin(soul, 52, { start: { ...start, ...more } });
const view = (d) => ({ ...d, world: d.world && soul.look(d.world) });
const seen = ({ state }) => JSON.stringify({ ...state, dwellers: state.dwellers.map(view) });
const live = (m, seconds) => {
  for (let i = 0; i < seconds; i++) m.second();
  return m;
};
const cloudy = (m) => {
  while (!m.sky.length) m.second();
  return m.sky[0];
};
const rain = (p, from, to, more) => ({ id: 0, x: p.x, y: p.y, from, to, wide: WIDE, moved: 0, ...more });
/** People without fear, so that others want to come. */
const calm = start.dwellers.map((d) => ({ ...d, fears: null }));

test("a valley without gestures is always the same, lives by itself and never ends", () => {
  const [a, b] = [live(open(), YEAR + 600), live(open(), YEAR + 600)];
  assert.equal(seen(a), seen(b));
  assert.equal(a.state.years.length, 1);
  assert.ok(a.state.facts.every((f) => f.at >= YEAR));
  assert.ok(a.state.clouds.some((c) => c.from > YEAR));
  assert.equal(a.state.dwellers.length, 12);
});

test("going back to a gesture and doing nothing gives the valley without it", () => {
  const m = open();
  const cloud = cloudy(m);
  const before = m.save();
  assert.ok(m.build("roof", roofB.x, roofB.y));
  assert.ok(m.drag(cloud.id, roofB.x, roofB.y));
  live(m, 1500);
  const changed = seen(m);
  m.load(before);
  live(m, 1500);
  assert.equal(seen(m), seen(live(open(), before.now + 1500)));
  assert.notEqual(seen(m), changed);
});

test("no gesture touches a soul", () => {
  const m = open({ seeds: 99 });
  const cloud = cloudy(m);
  const worlds = m.state.dwellers.map((d) => d.world);
  assert.ok(m.build("roof", roofT.x, roofT.y));
  assert.ok(m.build("road", houses[1].x, houses[1].y));
  assert.ok(m.build("house", houses[0].x, houses[0].y));
  assert.ok(m.drag(cloud.id, roofT.x, roofT.y));
  m.state.dwellers.forEach((d, i) => assert.equal(d.world, worlds[i]));
});

test("what can be built, where, and for how much", () => {
  const m = open();
  const no = (kind, p) => m.refusal(kind, p.x, p.y);
  const river = tiles.find((p) => map.water(p.x, p.y) === 1);
  const cut = tiles.find(
    (p) =>
      map.ground(p.x, p.y) &&
      map.side(p.x, p.y) !== null &&
      ways.cost([], home, p) === Infinity &&
      !map.water(p.x, p.y),
  );
  assert.equal(no("roof", { x: -1, y: 3 }), "outside");
  assert.equal(no("roof", { x: 0, y: 0 }), "outside");
  assert.equal(no("roof", houses[0]), "middle");
  assert.equal(no("house", roofB), "side");
  assert.equal(no("house", houses[0]), null);
  assert.equal(no("road", houses[0]), null);
  assert.equal(no("roof", map.stones[0]), "taken");
  assert.equal(no("road", home), "taken");
  assert.equal(no("roof", river), "water");
  if (cut) assert.equal(no("roof", cut), "lost");
  assert.deepEqual(
    [m.price("road", river.x, river.y), m.price("road", houses[0].x, houses[0].y)],
    [COST.bridge, COST.road],
  );
  assert.ok(m.build("road", river.x, river.y));
  assert.ok(m.build("roof", roofB.x, roofB.y));
  assert.equal(m.state.seeds, FIRST_SEEDS - COST.roof - COST.bridge);
  assert.equal(no("roof", treeB), "poor");
  assert.equal(m.build("roof", treeB.x, treeB.y), false);
  assert.equal(m.state.seeds, FIRST_SEEDS - COST.roof - COST.bridge);
});

test("only a whole rain over it makes a roof or a tree grow", () => {
  const grown = (cloud) => {
    const m = open({ clouds: [cloud], seeds: 99 });
    m.build("roof", roofB.x, roofB.y);
    m.build("tree", treeB.x, treeB.y);
    live(m, 300);
    return [m.at(roofB.x, roofB.y).rooms, m.at(treeB.x, treeB.y).grown];
  };
  assert.deepEqual(grown(rain(roofB, 50, 200)), [1, true]);
  assert.deepEqual(grown(rain(roofT, 50, 200)), [0, false]);
  assert.deepEqual(grown(rain(roofB, 200, 400)), [0, false]);
  const m = open({ clouds: [0, 1, 2, 3, 4].map((id) => rain(roofB, id * 50, id * 50 + 40, { id })) });
  m.build("roof", roofB.x, roofB.y);
  live(m, 300);
  assert.equal(m.at(roofB.x, roofB.y).rooms, ROOMS);
});

test("an empty room dries after a year without rain, but not beside the river and not in the old stone roofs", () => {
  const roof = (p, id) => ({ id, kind: "roof", x: p.x, y: p.y, at: 0, rooms: 2, rained: YEAR - DRY_OUT });
  const nobody = start.dwellers.map((d) => ({ ...d, state: "dead", world: null }));
  const [bank] = [...free(BUSH), ...free(THORN)].filter((p) => !dry(p));
  const m = open({ now: YEAR - 1, things: [...start.things, roof(roofB, 4), roof(bank, 5)], dwellers: nobody });
  m.second();
  assert.deepEqual(
    m.state.things.filter((t) => t.kind === "roof").map((t) => t.rooms),
    [1, 1, 1, 2],
  );
});

test("an apple tree beside the river grows without rain", () => {
  const [bank] = [...free(BUSH), ...free(THORN)].filter((p) => !dry(p));
  const m = open({ clouds: [rain(home, 1e6, 1e6 + 9)], seeds: 99 });
  m.build("tree", bank.x, bank.y);
  m.build("tree", treeB.x, treeB.y);
  live(m, DRINKS + 2);
  assert.deepEqual([m.at(bank.x, bank.y).grown, m.at(treeB.x, treeB.y).grown], [true, false]);
});

test("the first drag of a cloud is free, each other one costs more, and its time goes on", () => {
  const m = open({ seeds: 3 * AGAIN, clouds: [rain(roofB, 400, 600)] });
  assert.equal(m.drag(0, home.x, home.y), false);
  live(m, 450);
  const { seeds } = m.state;
  const away = free(THORN).at(-1);
  assert.ok(m.wet(roofB));
  assert.ok(m.drag(0, away.x, away.y));
  assert.ok(!m.wet(roofB) && m.wet(away));
  assert.deepEqual([m.state.clouds[0].from, m.state.clouds[0].to], [450, 600]);
  assert.equal(m.state.seeds, seeds);
  assert.ok(m.drag(0, roofB.x, roofB.y));
  assert.ok(m.drag(0, away.x, away.y));
  assert.equal(m.state.seeds, seeds - 3 * AGAIN);
  assert.equal(m.drag(0, roofB.x, roofB.y), false);
});

test("the way is connected, crosses deep water only on a bridge, climbs no wall, and prefers a road", () => {
  const walk = (things, to) => {
    const path = ways.way(things, home, to);
    let [here, time] = [home, 0];
    const roads = new Set(things.map((t) => `${t.x} ${t.y}`));
    for (const tile of path) {
      assert.equal(Math.abs(tile.x - here.x) + Math.abs(tile.y - here.y), 1);
      assert.ok(Math.abs(map.high(tile.x, tile.y) - map.high(here.x, here.y)) <= 1);
      assert.ok(map.water(tile.x, tile.y) !== 1 || roads.has(`${tile.x} ${tile.y}`));
      time += ways.pace(things, here, tile);
      here = tile;
    }
    assert.deepEqual(here, { x: to.x, y: to.y });
    return [path, time];
  };
  const to = free(THORN)[40];
  const [path, slow] = walk([], to);
  const [, quick] = walk(
    path.map((p) => ({ kind: "road", ...p })),
    to,
  );
  assert.ok(quick < slow / 2);
  assert.ok(slow >= path.length * STEP.grass);
  assert.equal(
    ways.way(
      [],
      home,
      tiles.find((p) => map.water(p.x, p.y) === 1),
    ),
    null,
  );
});

test("every island is fair: the same one for a seed, both lands near, and room for everything", () => {
  for (let seed = 9000; seed < 9150; seed++) {
    const m = island(seed);
    const walks = guide(m);
    const reach = (p) => walks.cost([], m.home, p);
    for (const p of [...m.stones, m.gate, m.mill, m.landing]) assert.ok(reach(p) < Infinity, `${seed}`);
    assert.equal(m.side(m.mill.x, m.mill.y), null);
    assert.equal(m.water(m.boat.x, m.boat.y), 1);
    assert.equal(Math.abs(m.boat.x - m.landing.x) + Math.abs(m.boat.y - m.landing.y), 1);
    assert.deepEqual(
      m.stones.map((p) => m.side(p.x, p.y)),
      SIDES,
    );
    const [b, t] = SIDES.map((side) => m.fields[side]);
    assert.ok(Math.min(b.length, t.length) >= 60, `${seed}: ${b.length} ${t.length}`);
    assert.ok(Math.max(b.length, t.length) <= 1.5 * Math.min(b.length, t.length));
    for (const p of [...b, ...t]) assert.ok(reach(p) < Infinity);
    const near = [b, t].map((field) => Math.min(...field.map(reach)));
    assert.ok(Math.max(...near) < STEP.grass * 20, `${seed}: ${near}`);
    const room = tiles.filter(
      (p) => m.ground(p.x, p.y) && !m.water(p.x, p.y) && m.side(p.x, p.y) === null && reach(p) < 700,
    );
    assert.ok(room.length > 50, `${seed}: ${room.length}`);
  }
});

test("people come only to a valley in peace, only when there is a house, and never more than its beds", () => {
  const came = (dwellers, count) => {
    const m = open({ dwellers, seeds: 999, clouds: [rain(home, 1e6, 1e6 + 9)] });
    for (let i = 0; i < count; i++) assert.ok(m.build("house", houses[i].x, houses[i].y));
    for (let i = 0; i < 2200; i++) {
      m.second();
      for (const t of m.state.things) if (t.kind === "house") assert.ok(m.residents(t) <= BEDS);
    }
    return m.state.dwellers.filter((d) => d.family >= 12 && d.state !== "dead");
  };
  assert.equal(came(start.dwellers, 2).length, 0);
  assert.equal(came(calm, 0).length, 0);
  // Those of the apple tree move to the house too, and who comes takes the place that they left.
  const guests = came(calm, 1);
  assert.equal(guests.length, BEDS);
  for (const d of guests) assert.ok(d.world || d.state === "coming");
});

/** A valley with this many people in peace, and a house for each three of them. */
const full = (count, more = {}) => {
  const dwellers = Array.from({ length: count }, (_, i) => ({ ...calm[0], family: i, life: 1, ends: 1e6 }));
  const m = open({ dwellers, seeds: 9999, clouds: [rain(home, 1e6, 1e6 + 9)], ...more });
  for (let i = 0; i < 9; i++) assert.ok(m.build("house", houses[i].x, houses[i].y));
  return m;
};
const the = (m, kind) => m.state.things.find((t) => t.kind === kind);

test("the mill and the boat are repaired once, for their price, and a gesture on them can be undone", () => {
  for (const kind of ["mill", "boat"]) {
    const m = open({ seeds: COST[kind] - 1 });
    const { id } = the(m, kind);
    assert.equal(m.fix(id), false);
    assert.equal(m.turn(id), false);
    m.load({ ...m.save(), seeds: COST[kind] });
    const before = m.save();
    assert.ok(m.fix(id));
    assert.deepEqual([m.state.seeds, m.state.spent, the(m, kind).fixed], [0, COST[kind], true]);
    assert.equal(m.fix(id), false);
    m.load(before);
    assert.deepEqual([m.state.seeds, the(m, kind).fixed], [COST[kind], false]);
  }
  assert.equal(open({ seeds: 999 }).fix(0), false);
});

test("the apple tree feeds a number of people, and the mill feeds more while it has seeds", () => {
  const m = full(CROWD - 1);
  live(m, 1200);
  assert.equal(m.living(), CROWD);
  const { id } = the(m, "mill");
  assert.ok(m.fix(id));
  assert.equal(m.food(), CROWD + BREAD);
  live(m, 1200);
  const grown = m.living();
  assert.ok(grown > CROWD && grown <= CROWD + BREAD);
  // Each one over the limit eats the same.
  const eaten = () => m.state.spent * LOAF + m.state.bread;
  const before = eaten();
  let due = 0;
  for (let i = 0; i < 2 * LOAF; i++) {
    m.second();
    due += m.living() - CROWD;
  }
  // Who comes or dies in a second counts from the next one.
  assert.ok(Math.abs(eaten() - before - due) < 2 * BREAD && due > LOAF, `${eaten() - before} ${due}`);
  // Without seeds, or stopped, it feeds nobody else, and nobody goes away.
  m.load({ ...m.save(), seeds: 0 });
  assert.equal(m.food(), CROWD);
  m.load({ ...m.save(), seeds: 9 });
  assert.ok(m.turn(id));
  assert.equal(m.food(), CROWD);
  const here = m.living();
  live(m, 300);
  assert.ok(m.living() <= here && m.living() > CROWD);
});

test("the boat brings people to the landing, no more than its seats, the beds and the food", () => {
  const trip = (m) => {
    assert.ok(m.fix(the(m, "boat").id));
    const old = m.state.dwellers.length;
    m.second();
    return m.state.dwellers.slice(old).filter((d) => d.boat);
  };
  assert.equal(trip(open({ seeds: 999 })).length, 0);
  assert.equal(trip(full(CROWD)).length, 0);
  assert.equal(trip(full(CROWD - 1)).length, 1);
  const m = full(12);
  const on = trip(m);
  assert.equal(on.length, SEATS);
  const families = on.map((d) => d.family);
  live(m, SAIL - 2);
  for (const f of families) assert.equal(m.state.dwellers[f].state, "coming");
  live(m, 3);
  const [one] = m.state.dwellers.filter((d) => d.family === families[0]);
  assert.equal(one.state, "arriving");
  assert.ok(far(m.where(one), map.landing) <= 1);
  const { left } = the(m, "boat");
  live(m, REST - 10);
  assert.equal(the(m, "boat").left, left);
  live(m, 20);
  assert.ok(the(m, "boat").left > left);
});

test("a valley saved before the mill and the boat gets them, and is paid for what stood there", () => {
  const house = { id: 2, kind: "house", ...map.mill, at: 0 };
  const bridge = { id: 3, kind: "road", ...map.boat, at: 0 };
  const dwellers = start.dwellers.map((d, i) => (i ? d : { ...d, home: 2 }));
  const before = { ...start, seeds: 10, things: [...start.things.slice(0, 2), house, bridge], dwellers };
  const now = renew(before, 52);
  assert.equal(now.seeds, 10 + COST.house + COST.bridge);
  assert.deepEqual(
    now.things.map((t) => [t.id, t.kind]),
    [
      [0, "roof"],
      [1, "roof"],
      [2, "mill"],
      [3, "boat"],
    ],
  );
  assert.equal(now.dwellers[0].home, null);
  const plain = renew({ ...start, things: start.things.slice(0, 2) }, 52);
  assert.deepEqual(plain.things, start.things);
  live(open(now), 200);
});

test("a bigger valley has a new name and its gift once", () => {
  const more = Array.from({ length: RANKS[0] - 9 }, (_, i) => ({ ...calm[0], family: 12 + i }));
  const comes = { ...start.dwellers[0], family: 30, state: "coming", comes: 5 };
  const again = { ...start.dwellers[0], family: 31, state: "coming", comes: 9 };
  const here = calm.filter((d) => d.state === "home");
  const m = open({ dwellers: [...here, ...more.slice(0, RANKS[0] - 1 - here.length), comes, again] });
  live(m, 20);
  const { facts, rank, seeds } = m.state;
  assert.equal(facts.filter((f) => f.what === "rank").length, 1);
  assert.deepEqual([rank, seeds], [1, FIRST_SEEDS + RANK_SEEDS]);
});

test("a year with gestures: no roof takes more guests than its rooms, and rain only hurts who walks under it", () => {
  // It rains again and again on the way to the brambles.
  const clouds = Array.from({ length: 12 }, (_, id) => rain(roofB, 100 + id * 350, 300 + id * 350, { id }));
  const m = open({ seeds: 300, clouds });
  for (const [kind, p] of [
    ["roof", roofB],
    ["roof", roofT],
    ["tree", treeT],
    ["road", houses[1]],
    ["house", houses[0]],
  ])
    assert.ok(m.build(kind, p.x, p.y));
  let blows = 0;
  while (m.state.now < YEAR - 1) {
    const { told, clouds } = m.state;
    m.second();
    for (const f of m.state.facts) {
      if (f.n < told || f.what !== "hurt") continue;
      blows++;
      assert.notEqual(map.side(f.x, f.y), null);
      assert.ok(clouds.some((c) => c.from <= f.at && f.at < c.to && Math.hypot(c.x - f.x, c.y - f.y) <= c.wide));
    }
    for (const t of m.state.things) if (t.kind === "roof") assert.ok(m.guests(t) <= t.rooms);
    assert.ok(m.state.seeds >= 0);
  }
  assert.ok(blows > 0);
  const year = tally(m.state);
  assert.equal(m.state.seeds, 300 + year.earned - year.spent);
  assert.deepEqual([year.people, year.calm], [people(m.state).length, calmOf(m.state)]);
});

test("a soul written down comes back the same and lives the same life", () => {
  // Every class that a soul can be made of. The page gets them from its bundle; here they come from a soul itself.
  const shapes = {};
  const gather = (root) => {
    const known = new Set();
    for (const left = [root]; left.length; ) {
      const thing = left.pop();
      if (thing === null || typeof thing !== "object" || known.has(thing)) continue;
      known.add(thing);
      if (!Array.isArray(thing)) shapes[thing.constructor.name] = thing.constructor;
      left.push(...Object.values(thing));
    }
  };
  let world = live(open(), 2500).state.dwellers.find((d) => d.world).world;
  gather(world);
  const text = write(world, shapes);
  let back = read(text, shapes);
  // The first reading sets the generation of the dictionaries aside (see memory.js). After it, nothing changes.
  const again = write(back, shapes);
  assert.ok(write(read(again, shapes), shapes) === again, "the text changed");
  for (let i = 0; i < 1500; i++) {
    const quiet = i % 90 > 4;
    [world, back] = [soul.second(world, true, quiet), soul.second(back, true, quiet)];
    assert.deepEqual(soul.look(back), soul.look(world));
  }
  assert.deepEqual(soul.places(back).toArray(), soul.places(world).toArray());
  assert.throws(() => read(text, {}), /no shape/);
  // Every number comes back as it was, zero with its sign too. The text of a zero from before this was "n0".
  const odd = [0, -0, -1.5, 5e-324, NaN, Infinity, -Infinity];
  assert.ok(
    read(write(odd, {}), {}).every((x, i) => Object.is(x, odd[i])),
    write(odd, {}),
  );
  assert.ok(Object.is(read('[[],[[-1,"n0"]]]', {})[0], 0));
});
