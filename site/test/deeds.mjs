// A deed is not worth what the god meant by it, but what grows from it. And nobody does anything only because they were asked.
// With real souls: node --test site/test/deeds.mjs (after `gleam build` in site/live).
import assert from "node:assert/strict";
import { test } from "node:test";
import { asks } from "../assets/valley/asks.js";
import { guide, island, SIZE } from "../assets/valley/map.js";
import {
  ABLAZE,
  AWAY,
  BURNS,
  CIRCLES,
  CROWD,
  DEVOUT,
  DIVE,
  EATS,
  ENDURES,
  ERRAND,
  GENES,
  GIVEN,
  HARVEST,
  LEAN,
  MOST_STONES,
  OFFER,
  RICH,
  SCAR,
  SEASON,
  SOOTHE,
  SOW,
  VERSION,
  WIDE,
  YEAR,
} from "../assets/valley/rules.js";
import { begin, belief, first, renew, SIDES, tally } from "../assets/valley/valley.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";

const SEED = 52;
const map = island(SEED);
const { home } = map;
const ways = guide(map);
const tiles = Array.from({ length: SIZE * SIZE }, (_, i) => ({ x: i % SIZE, y: Math.floor(i / SIZE) }));
const far = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const same = (a, b) => a.x === b.x && a.y === b.y;
const start = first(soul, SEED);
const none = Object.fromEntries(GENES.map((g) => [g, 0]));
const clear = [{ id: 0, x: home.x, y: home.y, from: 1e7, to: 1e7 + 9, wide: 3, moved: 0 }];
const older = (world, seconds) => {
  for (let i = 0; i < seconds; i++) world = soul.second(world, true, true);
  return world;
};
const awake = Array.from({ length: 4 }, (_, i) => older(soul.new$(700 + i), 60));
const asleep = older(soul.new$(800), 420);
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
  comes: 0,
  ends: 1e7,
  ...more,
});
const many = (count, more) => Array.from({ length: count }, (_, i) => person(i, more));
const valley = (dwellers, more = {}) =>
  begin(soul, SEED, { start: { ...start, clouds: clear, seeds: 500, dwellers, ...more } });
const pass = (m, seconds) => {
  for (let i = 0; i < seconds; i++) {
    m.second();
    // Who eats the fruit knows better, and that is another story.
    m.pick();
  }
  return m;
};
const facts = (m, what) => m.state.facts.filter((f) => f.what === what);
const turns = (m, deed) => facts(m, "turned").filter((f) => f.deed === deed);
const until = (m, done, most = YEAR) => {
  for (let i = 0; i < most; i++) {
    if (done(m)) return m;
    pass(m, 1);
  }
  assert.fail("it never happened");
};
const open = tiles
  .filter((p) => map.ground(p.x, p.y) && !map.water(p.x, p.y) && map.side(p.x, p.y) === null && far(p, home) > 2)
  .filter((p) => [...map.stones, map.mill, map.landing].every((s) => !same(s, p)) && ways.way([], home, p))
  .sort((a, b) => far(a, home) - far(b, home));
const HOUSE = start.things.length;
const houses = (count) => [
  ...start.things,
  ...open.slice(0, count).map((p, i) => ({ id: HOUSE + i, kind: "house", x: p.x, y: p.y, at: 0 })),
];
/** Nobody can change a saved state. The souls are left out: the kernel makes a new one for each change. */
const freeze = (v) => {
  if (v === null || typeof v !== "object" || Object.isFrozen(v)) return v;
  Object.freeze(v);
  for (const [key, part] of Object.entries(v)) if (key !== "world") freeze(part);
  return v;
};
const [BUSH] = SIDES;
const dryBush = map.fields[BUSH].filter(
  (p) => !map.water(p.x, p.y) && ways.way([], home, p) && !map.stones.some((s) => far(s, p) < 2),
);

// --- Given everything

/** An apple for someone as soon as they can take one, until they wait for it. */
const spoiled = (m, family = 0) => {
  for (let n = 1; n <= GIVEN[1]; n++) {
    assert.ok(m.use("care", { family }));
    if (m.state.dwellers[family].waits) return n;
    pass(m, SOOTHE);
  }
  assert.fail("they never waited");
};

test("who is given everything stops gathering and waits for the hand, each one in their own time", () => {
  const counts = new Set();
  for (let i = 0; i < 8; i++) {
    const m = valley(many(8));
    const n = spoiled(m, i);
    assert.ok(n >= GIVEN[0] && n <= GIVEN[1]);
    counts.add(n);
    assert.deepEqual(
      turns(m, "care").map((f) => [f.good, f.family]),
      [[false, i]],
    );
  }
  assert.ok(counts.size > 1);
  const trips = (waits) => {
    // With nothing in the store: who sees that there is plenty has no reason to go.
    const m = valley([person(0, { waits, soothed: 0 })], { seeds: 0 });
    let out = 0;
    for (let i = 0; i < AWAY - 1; i++) {
      const before = m.state.dwellers[0].state;
      pass(m, 1);
      out += before === "home" && m.state.dwellers[0].state === "gathering";
    }
    return out;
  };
  assert.ok(trips(false) > 0 && ERRAND < AWAY);
  assert.equal(trips(true), 0);
});
test("one more apple is no gift for who waits for it, and who ate the fruit never waits", () => {
  const m = valley([person(0), person(1, { knows: true })]);
  spoiled(m);
  pass(m, SOOTHE);
  const { faith } = m.state.dwellers[0];
  m.use("care", { family: 0 });
  assert.equal(m.state.dwellers[0].faith, faith);
  for (let i = 0; i < GIVEN[1] + 2; i++) {
    m.use("care", { family: 1 });
    pass(m, SOOTHE);
  }
  assert.ok(!m.state.dwellers[1].waits);
});
test("when the hand does not come they are really hungry, ask, get up, and live without it from then on", () => {
  const m = valley([person(0, { waits: true, soothed: 0, faith: 1 })]);
  pass(m, AWAY - 5);
  assert.equal(m.lacks(m.state.dwellers[0]), null);
  until(m, () => m.state.dwellers[0].asks?.what === "apple", 400);
  assert.ok(asks(m).some((a) => a.what === "apple"));
  const fed = begin(soul, SEED, { start: m.save() });
  until(m, () => m.state.dwellers[0].alone, 400);
  const d = m.state.dwellers[0];
  assert.equal(d.waits, false);
  assert.ok(["home", "out"].includes(d.state), "their day goes on");
  assert.deepEqual(
    turns(m, "care").map((f) => f.good),
    [true],
  );
  assert.ok(soul.look(d.world).satiety > EATS, "they ate");
  // The apple that they asked for keeps them waiting.
  assert.ok(fed.use("care", { family: 0 }));
  pass(fed, 400);
  assert.deepEqual([fed.state.dwellers[0].waits, facts(fed, "answered").length], [true, 1]);
  // Who learned it does not forget, and trusts without kneeling.
  for (let i = 0; i < 30; i++) {
    m.use("care", { family: 0 });
    pass(m, SOOTHE);
  }
  assert.ok(!m.state.dwellers[0].waits);
  assert.equal(belief(m.state.dwellers[0]), "trusts");
  assert.ok(m.state.dwellers[0].faith < DEVOUT);
});
test("nobody dies of waiting, awake or asleep", () => {
  for (const world of [...awake, asleep]) {
    const m = valley([person(0, { world, waits: true, soothed: -AWAY })]);
    pass(m, 600);
    assert.ok(m.state.dwellers[0].alone && m.state.dwellers[0].state !== "dead");
  }
});
test("they teach it to who lives with them and to their children", () => {
  const m = valley(
    [
      person(0, { home: HOUSE, alone: true }),
      person(1, { home: HOUSE }),
      person(2, { home: HOUSE, waits: true, soothed: 0 }),
      person(3),
    ],
    { things: houses(2), now: SEASON - 1 },
  );
  pass(m, 2);
  assert.deepEqual(
    m.state.dwellers.map((d) => Boolean(d.alone)),
    [true, true, false, false],
  );
  m.use("sow", { family: 0 });
  until(m, () => facts(m, "bud").length, SEASON);
  assert.equal(m.state.dwellers.at(-1).alone, true);
});

// --- More mouths than bread

const mill = (things, fixed) => things.map((t) => (t.kind === "mill" ? { ...t, fixed } : t));
test("without bread the last ones are hungry, and who is hungry for long goes away when they want to", () => {
  const people = many(CROWD + 2).map((d) => ({ ...d, asked: d.family > CROWD }));
  const m = valley(people, { things: mill(start.things, false) });
  pass(m, LEAN + 1);
  const hungry = m.state.dwellers.filter((d) => d.unfed).map((d) => d.family);
  assert.deepEqual(hungry, [CROWD, CROWD + 1]);
  until(m, () => turns(m, "sow").length, 400);
  assert.equal(turns(m, "sow")[0].good, false);
  assert.equal(facts(m, "leaves").length, 0);
  // The crow may be quicker than their will.
  until(m, () => m.living() === CROWD, ENDURES + YEAR);
  assert.ok(m.state.dwellers.some((d) => d.cause === "left" && hungry.includes(d.family)));
  // There is food for who is left.
  pass(m, LEAN + ENDURES);
  assert.ok(m.state.dwellers.every((d) => !d.unfed || d.state === "dead"));
  assert.ok(m.state.dwellers.every((d) => d.state !== "dead" || ["left", "eaten"].includes(d.cause)));
});
test("with bread nobody is hungry, and a valley where nobody was offered a bud blames no bud", () => {
  const fed = valley(many(CROWD + 2), { things: mill(start.things, true) });
  pass(fed, LEAN + ENDURES);
  assert.ok(fed.state.dwellers.every((d) => !d.unfed));
  const own = valley(many(CROWD + 2), { things: mill(start.things, false) });
  pass(own, 500);
  assert.equal(turns(own, "sow").length, 0);
});

// --- Burnt ground

/** A fire on a tile that did not spread, when it is out. */
const burnt = (p, more, dwellers = []) => {
  const m = valley(dwellers, more);
  assert.ok(m.use("fire", p));
  return until(m, () => !m.state.fires.length, 40 * BURNS);
};
test("burnt ground rests, and then each tile gives more, once, and says so once", () => {
  const p = dryBush[5];
  const m = burnt(p);
  const [deed] = m.state.deeds;
  assert.deepEqual([deed.what, deed.side, m.state.deeds.length], ["fire", BUSH, 1]);
  assert.ok(deed.tiles.some((t) => same(t, p)));
  assert.ok(deed.from >= m.state.now + SCAR - 2);
  const gathers = (now) => {
    const way = [{ x: p.x, y: p.y }];
    const d = person(0, { state: "gathering", from: way[0], path: way, wait: 1, side: BUSH });
    const one = valley([d], { deeds: m.state.deeds, now });
    const { seeds } = one.state;
    until(one, () => one.state.dwellers[0].state === "home");
    return { one, brought: one.state.seeds - seeds };
  };
  assert.equal(gathers(deed.from - 9).brought, HARVEST);
  const { one, brought } = gathers(deed.from);
  assert.equal(brought, HARVEST * RICH);
  assert.deepEqual(
    turns(one, "fire").map((f) => [f.good, f.side]),
    [[true, BUSH]],
  );
  assert.ok(!one.state.deeds.some((t) => t.tiles.some((q) => same(q, p))));
  // Nothing stays for ever.
  pass(m, 1);
  m.load({ ...m.save(), now: deed.until });
  m.second();
  assert.deepEqual(m.state.deeds, []);
});
test("they go to the green ground by themselves, and an apple tree grows there without rain", () => {
  const green = { id: "fire x", what: "fire", side: BUSH, tiles: [dryBush[3]], from: 0, until: 1e6 };
  const m = valley(many(6), { deeds: [green], seeds: 0 });
  until(m, () => turns(m, "fire").length, 2 * YEAR);
  const dry = dryBush.find((p) => !map.moist(p.x, p.y) && !start.things.some((t) => same(t, p)));
  const tree = (deeds) => {
    const t = valley([], { deeds });
    assert.ok(t.build("tree", dry.x, dry.y));
    pass(t, SEASON / 2);
    return t.at(dry.x, dry.y).grown;
  };
  assert.deepEqual([tree([]), tree([{ ...green, tiles: [dry] }])], [false, true]);
});

// --- Stones

const stone = (p) => ({ id: `rock ${p.x}`, what: "rock", x: p.x, y: p.y });
test("the rain does not find who walks beside a stone", () => {
  const p = dryBush[8];
  const rain = [{ id: 0, x: p.x, y: p.y, from: 0, to: 300, wide: WIDE, moved: 0 }];
  const walk = (deeds) => {
    const path = [{ x: p.x, y: p.y }];
    const d = person(0, { side: BUSH, state: "back", from: path[0], path, wait: 1000 });
    return pass(valley([d], { clouds: rain, deeds }), 290);
  };
  assert.ok(facts(walk([]), "hurt").length > 0);
  const safe = walk([stone(p)]);
  assert.equal(facts(safe, "hurt").length, 0);
  assert.deepEqual(
    turns(safe, "rock").map((f) => [f.good, f.family]),
    [[true, 0]],
  );
});
test("a crow does not see who is beside a stone", () => {
  const p = dryBush[8];
  const path = [{ x: p.x, y: p.y }];
  const d = person(0, { world: asleep, state: "back", from: path[0], path, wait: 1000, side: 2 });
  const crows = [{ id: 4, at: -CIRCLES, prey: null, dive: null, gone: null }];
  const hunt = (deeds) => pass(valley([d], { crows, deeds }), DIVE + 2);
  assert.equal(hunt([]).state.dwellers[0].cause, "eaten");
  const safe = hunt([stone(p)]);
  assert.notEqual(safe.state.dwellers[0].state, "dead");
  assert.equal(turns(safe, "rock").length, 1);
});
test("only the last stones stay, and one that is built on is gone", () => {
  const m = valley([]);
  const spots = dryBush.slice(0, MOST_STONES + 2);
  for (const p of spots) {
    assert.ok(m.use("rock", p));
    m.second();
  }
  pass(m, SCAR + 5);
  const stones = () => m.state.deeds.filter((t) => t.what === "rock");
  assert.equal(stones().length, MOST_STONES);
  assert.deepEqual(
    m.state.marks.map(({ x, y }) => ({ x, y })),
    spots.slice(2).map(({ x, y }) => ({ x, y })),
  );
  assert.ok(m.build("road", spots[4].x, spots[4].y));
  assert.equal(stones().length, MOST_STONES - 1);
});

// --- Their will

const offered = (more, state = {}) => {
  const m = valley([person(0, { home: HOUSE, ...more })], { things: houses(1), ...state });
  const { seeds } = m.state;
  assert.ok(m.use("sow", { family: 0 }));
  assert.equal(seeds - m.state.seeds, SOW);
  return { m, seeds };
};
/** What they said, and how much of the dew came back. */
const answer = ({ m, seeds }, most = 2 * OFFER + SEASON) => {
  const at = m.state.told;
  until(m, () => m.state.facts.some((f) => f.n >= at && ["refused", "bud"].includes(f.what)), most);
  const fact = m.state.facts.find((f) => f.n >= at && ["refused", "bud"].includes(f.what));
  return [fact.why ?? fact.what, m.state.seeds - seeds, m.state.spent, m.state.dwellers.length];
};
test("an offer to bud is theirs to take, and the dew comes back with a no", () => {
  assert.deepEqual(answer(offered({})), ["bud", -SOW, SOW, 2]);
  assert.deepEqual(answer(offered({ fears: { place: 2, left: 500 } }), 5), ["fear", 0, 0, 1]);
  assert.deepEqual(answer(offered({ faith: -3 }), 5), ["hate", 0, 0, 1]);
  let world = soul.carry(awake[0], 0);
  while (soul.look(world).satiety > 0.44) world = soul.second(world, true, true);
  // They would eat at home, so the answer is the one of this moment.
  const hungry = soul.look(world).activity === "sleeping" ? null : world;
  if (hungry) assert.deepEqual(answer(offered({ world: hungry }), 3), ["hunger", 0, 0, 1]);
  const full = offered({});
  full.m.load({
    ...full.m.save(),
    dwellers: [...full.m.state.dwellers, person(1, { home: HOUSE }), person(2, { home: HOUSE })],
  });
  assert.deepEqual(answer(full).slice(0, 2), ["room", 0]);
});
test("who has a bad day until the offer is over says no", () => {
  const { m, seeds } = offered({ offer: null });
  m.load({ ...m.save(), dwellers: m.state.dwellers.map((d) => ({ ...d, offer: { left: 0 } })) });
  m.second();
  assert.deepEqual([facts(m, "refused")[0].why, m.state.seeds], ["mood", seeds]);
});
test("who sleeps answers in the morning, and who dies first takes no dew", () => {
  const { m, seeds } = offered({ world: asleep });
  m.second();
  assert.ok(m.state.dwellers[0].offer);
  assert.equal(m.forbids("sow", { family: 0 }), "busy");
  m.use("rock", { family: 0 });
  assert.equal(m.state.seeds, seeds);
});
test("a kind hand calls who hides, and who hates or fears it stays in the ground", () => {
  const lair = { x: open[9].x, y: open[9].y };
  const call = (more) => {
    const m = valley([person(0, { state: "hiding", lair, hides: 1e6, ...more })]);
    m.use("care", { family: 0 });
    pass(m, 2);
    return [m.state.dwellers[0].state, ...facts(m, "refused").map((f) => `${f.power} ${f.why}`)];
  };
  assert.deepEqual(call({}), ["back"]);
  assert.deepEqual(call({ faith: -4 }), ["hiding", "care hate"]);
  assert.deepEqual(call({ fears: { place: 0, left: 99 }, wronged: true }), ["hiding", "care fear"]);
  assert.deepEqual(call({ fears: { place: 2, left: 99 } }), ["back"], "it is the rain that they fear");
});
test("who hates the hand does not stay under the roof where it leaves them", () => {
  const roof = start.things.find((t) => t.stone);
  const side = map.side(roof.x, roof.y);
  const leave = (faith) => {
    const m = valley([person(0, { fears: { place: side, left: 900 }, side, faith })]);
    return [m.put(0, roof.x, roof.y), m.state.dwellers[0].state, facts(m, "refused").length];
  };
  assert.deepEqual(leave(0), ["roof", "inside", 0]);
  assert.deepEqual(leave(-3), ["down", "back", 1]);
});

// --- The whole

test("nothing turns in a valley without a player", () => {
  const m = begin(soul, SEED);
  pass(m, YEAR - 1);
  assert.deepEqual([m.state.deeds, facts(m, "turned"), facts(m, "refused")], [[], [], []]);
  assert.ok(m.state.dwellers.every((d) => !d.waits && !d.unfed && !d.alone));
});
/** An apple of a basket that is always full: how many there are in a season is not what is asked here. */
const give = (m, family) => {
  m.load({ ...m.save(), given: undefined });
  return m.use("care", { family });
};
test("the year counts both faces, the save before stays as it was, and the same deeds give the same valley", () => {
  const live = (frozen) => {
    const m = valley(many(6), { now: 10 });
    for (let i = 0; i < 1500; i++) {
      if (frozen && i % 50 === 0) freeze(m.save());
      if (i % 20 === 0) give(m, (i / 20) % 6);
      if (i === 100) m.use("fire", dryBush[5]);
      if (i % 400 === 200) m.use("rock", dryBush[20 + i / 100]);
      m.second();
    }
    return m.state;
  };
  const [a, b] = [live(true), live(false)];
  const plain = (s) =>
    JSON.stringify({ ...s, dwellers: s.dwellers.map((d) => ({ ...d, world: d.world && soul.look(d.world) })) });
  assert.equal(plain(a), plain(b));
  const year = tally({ ...a, facts: [...a.facts, { what: "turned", deed: "rock", good: true }] });
  assert.ok(year.banes > 0 && year.boons > 0);
});
test("a valley of the rules before this one opens, and its people can be given too much", () => {
  assert.equal(VERSION, 11);
  const { deeds: _d, turns: _t, ...old } = { ...start, marks: [{ x: 3, y: 3, kind: "rock", at: 0 }], clouds: clear };
  const m = begin(soul, SEED, { start: renew(old, SEED) });
  assert.deepEqual([m.state.deeds, m.state.turns], [[], {}]);
  spoiled(m, m.state.dwellers.find((d) => d.state === "home").family);
  pass(m, SCAR + ABLAZE);
  assert.deepEqual(m.state.marks, []);
});
