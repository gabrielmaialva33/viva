// What a death by the hand leaves in who saw it, how it is forgiven, and why an apple for all is worth less to each one.
// With real souls: node --test site/test/scars.mjs (after `gleam build` in site/live).
import assert from "node:assert/strict";
import { test } from "node:test";
import { broken } from "../assets/valley/check.js";
import { island } from "../assets/valley/map.js";
import {
  CARE_AGAIN,
  CHOSEN,
  DEEDS,
  FAITH,
  GENES,
  HOUR,
  MENDS,
  SCARS,
  SEASON,
  SOOTHE,
  TOLD,
  YEAR,
} from "../assets/valley/rules.js";
import { left } from "../assets/valley/scars.js";
import { begin, belief, first, renew } from "../assets/valley/valley.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";
import { answer, creed, news } from "../valley/words.js";

const SEED = 52;
const { home } = island(SEED);
const start = first(soul, SEED);
const none = Object.fromEntries(GENES.map((g) => [g, 0]));
const clear = [{ id: 0, x: home.x, y: home.y, from: 1e7, to: 1e7 + 9, wide: 3, moved: 0 }];
const older = (world, seconds) => {
  for (let i = 0; i < seconds; i++) world = soul.second(world, true, true);
  return world;
};
// Awake and not hungry.
const awake = Array.from({ length: 4 }, (_, i) => soul.feed(soul.feed(older(soul.new$(700 + i), 60))));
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
  begin(soul, SEED, { start: { ...start, clouds: clear, fires: [], marks: [], dwellers, ...more } });
const pass = (m, seconds) => {
  for (let i = 0; i < seconds; i++) {
    m.second();
    m.pick();
  }
};
const facts = (m, what) => m.state.facts.filter((f) => f.what === what);
const called = (family, life = 1) => `${["Gil", "Nina", "Caio", "Lia", "Tito"][family]}${life > 1 ? ` ${life}` : ""}`;
/** A season goes by for what they think, and the souls stay as they are. */
const season = (m) => {
  const before = m.state.dwellers.map((d) => d.world);
  m.load({ ...m.save(), now: Math.ceil((m.state.now + 1) / SEASON) * SEASON - 1 });
  m.second();
  m.load({
    ...m.save(),
    dwellers: m.state.dwellers.map((d, i) => ({ ...d, ...(d.state !== "dead" && { world: before[i] ?? d.world }) })),
  });
};
const kill = (m, ...families) => {
  for (const family of families) assert.ok(m.use("rock", { family }));
};

test("who saw three deaths still hates a year later, and who saw one is only wary", () => {
  const cruel = valley(many(5));
  kill(cruel, 0, 1, 2);
  const once = valley(many(5));
  kill(once, 0);
  for (let i = 0; i < 4; i++) {
    for (const m of [cruel, once]) season(m);
    assert.equal(belief(cruel.state.dwellers[4]), "hates", `season ${i}`);
    assert.equal(belief(once.state.dwellers[4]), "doubts", `season ${i}`);
  }
  assert.ok(cruel.state.dwellers[4].scar.deep > once.state.dwellers[4].scar.deep);
});
test("what others say does not change the mind of who saw it, and they tell it to who did not", () => {
  const good = many(6, { faith: 3 });
  const scar = { deep: 3, many: 2, family: 9, life: 1 };
  const m = valley([...good, person(6, { faith: -3, deed: { what: "saw kill", family: 0, life: 1 }, scar })]);
  season(m);
  assert.ok(m.state.dwellers[6].faith < -2.8);
  const free = valley([...good, person(6, { faith: -3, deed: { what: "saw kill", family: 0, life: 1 } })]);
  season(free);
  assert.ok(free.state.dwellers[6].faith > -2, "without the scar it goes away in a season or two");
  assert.ok(m.state.dwellers.slice(0, 6).some((d) => d.faith < 2.7));
});
test("one accident is forgiven with care in a year, and they say whose death it was", () => {
  const m = valley(many(5));
  kill(m, 0);
  let seasons = 0;
  while (m.state.dwellers[4].scar) {
    const before = m.state.dwellers[4].scar.deep;
    m.use("care", { family: 4 });
    const { scar } = m.state.dwellers[4];
    assert.ok(before - (scar?.deep ?? 0) >= Math.min(MENDS, before) - 1e-9);
    // Once a season is enough: the second one mends nothing more.
    m.load({ ...m.save(), now: m.state.now + SOOTHE });
    m.use("care", { family: 4 });
    assert.equal(m.state.dwellers[4].scar?.deep, scar?.deep);
    if (!scar) break;
    season(m);
    seasons += 1;
    assert.ok(seasons <= 4, "a year at most");
  }
  assert.ok(seasons >= 2, "and not at once");
  const [f] = facts(m, "forgave you");
  assert.deepEqual([f.family, f.of, f.ofLife, f.many], [4, 0, 1, 1]);
  assert.equal(news(f, called), "Tito perdoou você pela morte de Gil.");
  assert.ok(m.state.dwellers[4].faith >= 0);
  assert.ok(m.state.dwellers[3].scar, "who got no care keeps it");
});
test("a cruel hand needs years of care, and it stays less than that", () => {
  const m = valley(many(6));
  kill(m, 0, 1, 2, 3);
  let seasons = 0;
  for (; m.state.dwellers[5].scar; seasons++) {
    m.use("care", { family: 5 });
    if (seasons < 4) assert.notEqual(belief(m.state.dwellers[5]), "trusts");
    season(m);
  }
  assert.ok(seasons > 5 && seasons <= left({ scar: { deep: FAITH } }), `${seasons}`);
});
test("the next life and a child are told half of it, and it is not their own", () => {
  const scar = { deep: 4, many: 3, family: 1, life: 1, mended: 0 };
  const m = valley([person(0, { faith: -4, scar, ends: 1 })]);
  pass(m, 3);
  const [d] = m.state.dwellers;
  assert.deepEqual([d.life, d.faith, d.scar.deep, d.scar.told], [2, -4 * TOLD, 4 * TOLD, true]);
  assert.match(creed(d, called)[1], /^Quem veio antes viu você matar Nina e mais 2\. Perdoa/);
  // Who is told and then sees one counts only what they saw.
  const n = valley([person(0), person(1, { scar: d.scar })]);
  kill(n, 0);
  const own = n.state.dwellers[1].scar;
  assert.deepEqual([own.many, own.family, own.told], [1, 0, undefined]);
  assert.equal(own.deep, 4 * TOLD + SCARS.kill);
  // What is small is not worth telling.
  const small = valley([person(0, { faith: -1, scar: { ...scar, deep: 0.9 }, ends: 1 })]);
  pass(small, 3);
  assert.equal(small.state.dwellers[0].scar, undefined);
});
test("a kept valley does not change, and one without scars or with a broken one is known", () => {
  const m = valley(many(5));
  kill(m, 0);
  const kept = m.save();
  const text = () => JSON.stringify([kept.dwellers.map((d) => [d.scar, d.cared, d.faith]), kept.gifts]);
  const was = text();
  for (const family of [1, 2, 3, 4]) m.use("care", { family });
  season(m);
  assert.equal(text(), was);
  assert.equal(broken(kept), null);
  assert.equal(broken(renew(start, SEED)), null);
  const bad = (scar) => ({ ...kept, dwellers: kept.dwellers.map((d, i) => (i === 3 ? { ...d, scar } : d)) });
  assert.equal(broken(bad({ deep: Number.NaN })), "dweller 3");
  assert.equal(broken(bad({ deep: 1, family: -4 })), "dweller 3");
  assert.equal(broken({ ...kept, gifts: [{}] }), "gifts");
});
test("nobody has a scar in a valley that nobody touches", () => {
  const m = begin(soul, SEED);
  pass(m, YEAR / 2);
  assert.ok(m.state.dwellers.every((d) => !d.scar && !d.cared));
  assert.equal(m.state.gifts, undefined);
});

// --- An apple for all

const gained = (m, family) => m.state.dwellers[family].faith ?? 0;
/** An apple of a basket that is always full: how many there are in a season is not what is asked here. */
const give = (m, family) => {
  m.load({ ...m.save(), given: undefined });
  return m.use("care", { family });
};
test("an apple for everybody at once is worth less to who sees no choice in it, and they say so", () => {
  const m = valley(many(12));
  for (let i = 0; i < 12; i++) give(m, i);
  const d = (i) => m.state.dwellers[i];
  for (let i = 0; i < CHOSEN; i++) assert.ok(gained(m, i) >= DEEDS.care * 0.9, `${i}`);
  assert.ok(gained(m, 11) < 0.4 && gained(m, 11) > 0);
  assert.deepEqual([d(0).cared.less, d(11).cared.less, d(11).cared.near], [null, "all", 11]);
  assert.equal(answer(d(11), "Gil"), "Para Gil valeu menos: outras 11 ali perto também ganharam.");
  assert.equal(creed(d(11), called)[1], "Recebeu seu carinho, e outras 11 ali perto também.");
});
test("who plays slowly loses nothing, and who is hungry, hides or asked is always worth a hand", () => {
  const slow = valley(many(8));
  for (let i = 0; i < 8; i++) {
    give(slow, i);
    assert.equal(slow.state.dwellers[i].cared.less, null);
    slow.load({ ...slow.save(), now: slow.state.now + HOUR / 2 });
  }
  // Nothing to eat for long.
  let empty = soul.new$(700);
  for (let i = 0; soul.look(empty).satiety >= 0.42 || soul.look(empty).activity === "sleeping"; i++) {
    empty = soul.second(empty, false, true);
    assert.ok(i < 9000 && !soul.look(empty).dead);
  }
  const lair = { x: home.x + 1, y: home.y };
  const needs = [{ world: empty }, { state: "hiding", lair, hides: 1e6 }];
  for (const need of needs) {
    const m = valley([...many(8), person(8, need)]);
    for (let i = 0; i < 9; i++) give(m, i);
    assert.equal(m.state.dwellers[8].cared.less, null);
    assert.equal(gained(m, 8) > 0.99, true);
  }
});
test("the same one again in a season is worth half, and it is said", () => {
  const m = valley(many(1));
  m.use("care", { family: 0 });
  const once = gained(m, 0);
  m.load({ ...m.save(), now: m.state.now + SOOTHE });
  m.use("care", { family: 0 });
  assert.ok(gained(m, 0) - once <= once * CARE_AGAIN);
  assert.equal(answer(m.state.dwellers[0], "Gil"), "Para Gil valeu menos: já ganhou carinho nesta estação.");
});
test("who did harm is not forgiven by an apple for all", () => {
  const m = valley(many(10));
  kill(m, 0);
  // They stand together again, and nobody needs anything.
  m.load({
    ...m.save(),
    dwellers: m.state.dwellers.map((d) => (d.world ? { ...d, state: "home", fears: null, path: [] } : d)),
  });
  for (let i = 1; i < 10; i++) m.use("care", { family: i });
  const deep = (i) => m.state.dwellers[i].scar.deep;
  assert.equal(deep(1), SCARS.kill - MENDS);
  assert.equal(deep(9), SCARS.kill);
});
