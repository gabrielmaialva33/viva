// What must never stop a valley or cheat it, found by a review: node --test site/test/robust.mjs (after `gleam build` in
// site/live).
import assert from "node:assert/strict";
import { test } from "node:test";
import { guide, SIZE } from "../assets/valley/map.js";
import { read, write } from "../assets/valley/memory.js";
import { begin, belief, first, people, tally } from "../assets/valley/valley.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";

const SEED = 52;
const start = first(soul, SEED);
const found = (m, what) => m.state.facts.filter((f) => f.what === what);
const fresh = (more) => begin(soul, SEED, { start: { ...start, ...more } });
const until = (m, time) => {
  while (m.state.now < time) m.second();
  return m;
};
const tiles = Array.from({ length: SIZE * SIZE }, (_, i) => ({ x: i % SIZE, y: Math.floor(i / SIZE) }));
function shapesOf(root) {
  const shapes = {};
  const seen = new Set();
  for (const left = [root]; left.length; ) {
    const node = left.pop();
    if (!node || typeof node !== "object" || seen.has(node)) continue;
    seen.add(node);
    if (!Array.isArray(node)) shapes[node.constructor.name] = node.constructor;
    left.push(...Object.values(node));
  }
  return shapes;
}
const shapes = { ...shapesOf(start), ...shapesOf(until(fresh(), 400).save()) };

test("a fire where no way goes does not stop the valley", () => {
  const m = fresh();
  const far = { x: 9, y: 1 };
  assert.equal(guide(m.map).way(m.state.things, m.map.home, far), null);
  assert.ok(m.use("fire", far));
  m.put(0, 18, 25);
  until(m, 2600);
  assert.equal(m.state.now, 2600);
});

test("what nobody knows is refused, and changes nothing", () => {
  const m = fresh();
  const before = m.save();
  for (const power of ["rock", "fire", "care", "sow", "mark"])
    for (const family of [12, -1, 1.5, "x"]) assert.equal(m.use(power, { family }), false, `${power} ${family}`);
  for (const power of ["other", undefined, "toString"]) assert.equal(m.use(power, { family: 0 }), false);
  for (const kind of ["other", "mill", undefined]) assert.equal(m.build(kind, 8, 19), false);
  assert.equal(m.put(99, 18, 25), null);
  assert.equal(m.landing(99, 18, 25), null);
  assert.equal(m.fix(999), false);
  assert.equal(m.shoot(999), false);
  assert.equal(m.drag(999, 3, 3), false);
  assert.equal(m.save(), before);
});

test("roads never take the last place for a house", () => {
  const m = fresh({ seeds: 5000 });
  for (const { x, y } of tiles) if (m.map.side(x, y) === null && !m.map.water(x, y)) m.build("road", x, y);
  const free = tiles.filter(({ x, y }) => !m.refusal("house", x, y));
  assert.equal(free.length, 1);
  assert.equal(m.refusal("road", free[0].x, free[0].y), "last");
  // And with a house in it, the others can't take anything either: it can fall.
  assert.ok(m.build("house", free[0].x, free[0].y));
  m.use("rock", free[0]);
  until(m, m.state.now + 1);
  assert.equal(m.refusal("house", free[0].x, free[0].y), null);
});

const DAMAGE = {
  "no boat": (s) => ({ ...s, things: s.things.filter((t) => t.kind !== "boat") }),
  "no sky": (s) => ({ ...s, clouds: [] }),
  "a hole in the sky": (s) => ({ ...s, clouds: [undefined, ...s.clouds] }),
  clock: (s) => ({ ...s, now: 2 ** 53 }),
  "clock backwards": (s) => ({ ...s, now: -5 }),
  dew: (s) => ({ ...s, seeds: Number.NaN }),
  "dew owed": (s) => ({ ...s, seeds: -99 }),
  "nobody's house": (s) => ({ ...s, dwellers: s.dwellers.map((d, i) => (i ? d : { ...d, home: 400 })) }),
  "no soul": (s) => ({ ...s, dwellers: s.dwellers.map((d, i) => (i ? d : { ...d, world: undefined })) }),
  "no list": ({ facts: _, ...s }) => s,
};
test("a broken state is not taken, and the valley goes on as it was", () => {
  const m = until(fresh(), 400);
  const before = m.save();
  for (const [name, hurt] of Object.entries(DAMAGE)) {
    assert.equal(m.load(hurt(before)), false, name);
    assert.equal(m.save(), before, name);
  }
  assert.equal(m.load(null), false);
  m.second();
  assert.equal(m.load(before), true);
  const text = write(before.dwellers[0].world, shapes);
  assert.throws(() => read(text.slice(0, -1), shapes));
  assert.throws(() => read(text.replace(/"r\d+"/, '"r999999"'), shapes), /no row/);
});

// --- The reasons must be true

test("who decided to leave can be carried, and not kept", () => {
  // Someone who ate the fruit, and saw a death. And someone who was hungry for too long, and is hurt on the way.
  const wise = until(fresh(), 318);
  assert.ok(wise.state.dwellers[3].knows);
  wise.use("rock", { family: 0 });
  assert.equal(wise.state.dwellers[3].state, "leaving");
  const before = wise.save();
  const hungry = until(fresh({ dwellers: start.dwellers.map((d) => (d.family === 3 ? { ...d, unfed: 1e6 } : d)) }), 1);
  while (hungry.state.dwellers[3].state !== "leaving") {
    hungry.load({
      ...hungry.state,
      dwellers: hungry.state.dwellers.map((d) => (d.family === 3 ? { ...d, unfed: 1e6 } : d)),
    });
    hungry.second();
    assert.ok(hungry.state.now < 2000);
  }
  for (const [m, state] of [
    [wise, before],
    [hungry, hungry.save()],
  ])
    for (const [x, y] of [
      [19, 19],
      [18, 25],
      [m.map.home.x, m.map.home.y],
    ]) {
      m.load(state);
      m.put(3, x, y);
      assert.equal(m.state.dwellers[3].state, "leaving", `${x} ${y}`);
      until(m, m.state.now + 900);
      assert.deepEqual([m.state.dwellers[3].state, m.state.dwellers[3].cause], ["dead", "left"]);
    }
});

test("nobody heals in a place where they never were", () => {
  const m = fresh();
  assert.equal(m.put(0, 18, 25), "roof");
  const { left } = m.state.dwellers[0].fears;
  while (m.state.now < 800) {
    if (!(m.state.now % 15)) m.put(0, 31, 25);
    m.second();
  }
  assert.equal(m.state.dwellers[0].fears?.left, left);
  assert.equal(found(m, "healed").filter((f) => f.family === 0).length, 0);
});

test("one dive of a crow is thanked for once, and a new life is not the prey of the old one", () => {
  const m = until(fresh(), 3106);
  const [crow] = m.state.crows;
  const before = m.save();
  const prey = () => m.state.dwellers[crow.prey];
  m.put(crow.prey, 18, 25);
  const once = prey().faith;
  assert.ok(once > 0);
  for (let i = 0; i < 12; i++) m.put(crow.prey, 18, 25);
  m.put(crow.prey, 31, 25);
  m.shoot(crow.id);
  assert.equal(prey().faith, once);
  // They die of age under the crow, and it looks for someone again.
  m.load({
    ...before,
    dwellers: before.dwellers.map((d) => (d.family === crow.prey ? { ...d, ends: m.state.now } : d)),
  });
  m.second();
  assert.equal(prey().life, 2);
  assert.ok(m.state.crows[0].prey !== crow.prey || m.state.crows[0].life === 2);
  assert.ok(m.state.crows[0].dive !== crow.dive);
});

test("the last second of a rain is not a rain, and a cloud can't be dragged to where it is", () => {
  const m = until(fresh(), 391);
  m.build("roof", 26, 13);
  const before = m.save();
  const [cloud] = m.state.clouds;
  assert.equal(m.drag(0, cloud.x, cloud.y), false);
  for (const [x, y] of [
    [26, 13],
    [26, 14],
  ]) {
    m.load(before);
    m.drag(0, x, y);
    until(m, 393);
    assert.equal(m.at(26, 13).rooms, 0);
  }
  // What is left is as long as a whole rain: it is one.
  m.load({ ...before, clouds: before.clouds.map((c) => (c.id ? c : { ...c, to: 600 })) });
  assert.ok(m.drag(0, 26, 14));
  until(m, 601);
  assert.equal(m.at(26, 13).rooms, 1);
});

test("nobody thanks for what they do not need any more, or for a rain that comes too late", () => {
  const m = fresh();
  m.use("care", { family: 3 });
  m.second();
  assert.equal(m.state.dwellers[3].asks.what, "roof");
  m.use("rock", { family: 0 });
  const { faith } = m.state.dwellers[3];
  assert.ok(faith < 0);
  assert.ok(m.build("roof", 8, 19));
  assert.equal(m.state.dwellers[3].faith, faith);
  assert.equal(found(m, "answered").length, 0);

  const late = fresh();
  late.put(0, 18, 25);
  late.use("care", { family: 0 });
  late.use("fire", { x: 19, y: 25 });
  late.second();
  assert.equal(late.state.dwellers[0].asks.what, "rain");
  assert.ok(late.drag(0, 19, 25));
  until(late, 62);
  assert.equal(found(late, "answered").length, 0);
  // And one that is in time is thanked for when the fire is out.
  const early = fresh({ clouds: start.clouds.map((c) => (c.id ? c : { ...c, from: 30 })) });
  early.put(0, 18, 25);
  early.use("care", { family: 0 });
  early.use("fire", { x: 19, y: 25 });
  early.second();
  assert.ok(early.drag(0, 19, 25));
  assert.equal(found(early, "answered").length, 0);
  until(early, 34);
  assert.equal(found(early, "answered").length, 1);
});

test("hate is the reason only when there was a place for them", () => {
  const m = fresh();
  const refused = (family, x, y) => {
    m.load({ ...start, dwellers: start.dwellers.map((d) => (d.family === family ? { ...d, faith: -3 } : d)) });
    assert.equal(belief(m.state.dwellers[family]), "hates");
    assert.equal(m.put(family, x, y), "down");
    return found(m, "refused").length;
  };
  const [stone] = m.state.things.filter((t) => t.stone && m.map.side(t.x, t.y) === start.dwellers[0].side);
  assert.equal(refused(0, stone.x, stone.y), 1);
  const other = m.state.things.find((t) => t.stone && m.map.side(t.x, t.y) !== start.dwellers[0].side);
  assert.equal(refused(0, other.x, other.y), 0);
});

test("a new life was never comforted", () => {
  const m = until(fresh({ dwellers: start.dwellers.map((d) => (d.family === 3 ? { ...d, ends: 40 } : d)) }), 38);
  assert.ok(m.use("care", { family: 3 }));
  until(m, 42);
  assert.equal(m.state.dwellers[3].life, 2);
  assert.equal(m.forbids("care", { family: 3 }), null);
});

test("nobody stays buried under a road", () => {
  const m = until(fresh(), 220);
  m.use("rock", { x: 21, y: 19 });
  until(m, 290);
  const { lair } = m.state.dwellers[0];
  assert.ok(m.buried(m.state.dwellers[0]));
  assert.ok(m.use("fire", { family: 0 }));
  assert.ok(m.build("road", lair.x, lair.y));
  assert.ok(m.drag(0, lair.x, lair.y));
  m.second();
  const d = m.state.dwellers[0];
  assert.equal(d.fire, null);
  assert.ok(!m.buried(d) || m.at(d.lair.x, d.lair.y) === null);
});

test("who is killed by another one was not killed by the player, nor by a crow", () => {
  const m = until(fresh(), 200);
  const near = m.state.dwellers.filter((d) => d.state === "home" && d.home === null).slice(0, 2);
  const [a, b] = near.map((d) => d.family);
  const faith = people(m.state).map((d) => d.faith ?? 0);
  const from = m.save();
  let now = from;
  for (let i = 0; i < 1400 && !found(m, "murder").length; i++) {
    // Someone who has brooded for long enough, on a bad day.
    now = m.save();
    const tie = { who: b, life: 1, worth: -5, what: "theft", root: "theft", since: 0, last: m.state.now, n: 0 };
    const aim = { what: "kill", who: b, life: 1, ready: 0, root: "theft", strikes: 1 };
    m.load({
      ...now,
      bloom: 0.5,
      dwellers: now.dwellers.map((d) => (d.family === a ? { ...d, ties: [tie], aim } : d)),
    });
    m.second();
  }
  const [lost] = found(m, "lost");
  assert.equal(found(m, "lost").length, 1);
  assert.deepEqual([lost.family, lost.cause, lost.hand, lost.by], [b, "murdered", a, undefined]);
  const year = tally(m.state);
  assert.deepEqual([year.slain, year.eaten, year.murders, year.left], [0, 0, 1, 0]);
  assert.ok(m.state.bloom >= 0.5);
  assert.equal(m.state.seeds, from.seeds);
  // The cause was a theft, so nobody blames the god.
  assert.ok(people(m.state).every((d) => (d.faith ?? 0) >= Math.min(...faith)));
});
