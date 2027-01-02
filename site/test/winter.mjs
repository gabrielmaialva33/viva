// The winter, the pantry, who gives and who leaves with nothing: node --test site/test/winter.mjs, after gleam build in site/live.
import assert from "node:assert/strict";
import { test } from "node:test";
import { broken } from "../assets/valley/check.js";
import { island } from "../assets/valley/map.js";
import { AGES, COST, GENES, NEEDS, QUIT, SEASON, SHUNNED, YEAR } from "../assets/valley/rules.js";
import { chronicle, societyOf } from "../assets/valley/society.js";
import { begin, first } from "../assets/valley/valley.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";
import { tells } from "../valley/chronicle.js";

const SEED = 52;
const { home } = island(SEED);
const start = first(soul, SEED);
const none = Object.fromEntries(GENES.map((g) => [g, 0]));
const clear = [{ id: 0, x: home.x, y: home.y, from: 1e7, to: 1e7 + 9, wide: 3, moved: 0 }];
const NEED = NEEDS[3];
const AUTUMN = YEAR + 2 * SEASON;
const calm = (n) => {
  let world = soul.new$(700 + n);
  for (let i = 0; i < 60; i++) world = soul.second(world, true, true);
  return world;
};
const worlds = Array.from({ length: 4 }, (_, i) => calm(i));
const viva = (family, more = {}) => ({
  ...{ family, life: 1, genes: none, world: worlds[family % 4], fears: null, side: 2, state: "home", home: null },
  ...{ roof: null, path: [], step: 0, wait: 0, comes: 0, ends: 1e7, ...more },
});
/** A valley one second before a season, where nothing else goes wrong. */
const valley = (dwellers, { now = AUTUMN - 1, seeds = 500, age = "houses", way = "own", store, ...more } = {}) =>
  begin(soul, SEED, {
    start: {
      ...{ ...start, clouds: clear, fires: [], marks: [], dwellers, now, seeds },
      ...{ society: { ...societyOf({}), age: AGES.indexOf(age), way, ...(store !== undefined && { store }) } },
      ...more,
    },
  });
const pass = (m, seconds) => {
  for (let i = 0; i < seconds; i++) m.second();
};
const pantryOf = (m) => m.state.things.find((t) => t.kind === "pantry");
function build(m) {
  for (let r = 4; r < 12; r++)
    for (let x = -r; x <= r; x++)
      for (let y = -r; y <= r; y++)
        if (!m.refusal("pantry", home.x + x, home.y + y)) return m.build("pantry", home.x + x, home.y + y);
  assert.fail(`nowhere: ${m.refusal("pantry", home.x + 5, home.y + 5)}`);
}
const poor = { has: 0, craft: { at: 0.9, went: 0 } };

test("the question of winter names who has nothing, and does not come when nobody is missing anything", () => {
  const m = valley([viva(0, { has: 9 }), viva(1, { has: 1 }), viva(2, { has: 0 })]);
  pass(m, 1);
  const { seeds } = m.state;
  const q = m.question();
  assert.equal(q.what, "winter");
  assert.deepEqual([q.who, q.many, q.all, q.wants], [2, 2, 3, 2 * NEED - 1]);
  assert.equal(q.stock, null);
  assert.equal(m.state.seeds, seeds, "a question costs nothing");

  const rich = valley([viva(0, { has: 9 }), viva(1, { has: NEED })]);
  pass(rich, 1);
  assert.equal(rich.question(), null);
  const early = valley([viva(0, { has: 0 })], { now: 2 * SEASON - 1 });
  pass(early, 1);
  assert.equal(early.question(), null, "the first winter takes nothing from a valley that has just begun");
});

test("the pantry is one, comes with the age of houses, and holds only what is missing", () => {
  const before = valley([viva(0, poor)], { age: "garden" });
  assert.equal(before.refusal("pantry", home.x + 5, home.y + 5), "age");
  const m = valley([viva(0, poor), viva(1, { has: 9 })]);
  pass(m, 1);
  assert.deepEqual(m.question().answers[0], { id: "fill", cost: COST.pantry, no: null, tool: "pantry" });
  const { seeds } = m.state;
  build(m);
  assert.equal(m.state.seeds, seeds - COST.pantry);
  assert.equal(m.refusal("pantry", home.x + 6, home.y + 6), "one");
  assert.equal(pantryOf(m).stock, NEED, "who paid for an answer does not find it empty");
  assert.equal(m.stock(), false, "nothing is missing any more");
  assert.equal(m.question(), null);
  assert.equal(broken(m.save()), null);
  // Someone new comes with nothing: now there is something to put there.
  const kept = m.state.things;
  m.load({ ...m.save(), dwellers: m.save().dwellers.map((d) => ({ ...d, has: 0 })) });
  assert.equal(m.puts(), NEED);
  assert.equal(m.answer("fill"), null);
  assert.equal(pantryOf(m).stock, 2 * NEED);
  assert.equal(kept.find((t) => t.kind === "pantry").stock, NEED, "what was kept stays as it was");
  assert.equal(m.state.seeds, seeds - COST.pantry - NEED);
});

test("who eats is not hungry, learns nothing from it, and thinks better of the god; who hates the god does not eat", () => {
  const m = valley([viva(0, poor), viva(1, { ...poor, faith: -5 }), viva(2, { has: 9 })]);
  pass(m, 1);
  assert.equal(m.question().hate, 1);
  build(m);
  m.stock();
  const faith = m.state.dwellers[0].faith ?? 0;
  pass(m, SEASON);
  const [eats, hates] = m.state.dwellers;
  assert.equal(eats.bare, false);
  assert.equal(hates.bare, true);
  assert.ok((eats.faith ?? 0) > faith);
  assert.ok(pantryOf(m).stock < NEED);
  assert.ok((hates.craft?.at ?? 1) < (eats.craft?.at ?? 1), "only hunger teaches to gather more");
  pass(m, SEASON);
  const told = chronicle(m).find((e) => e.what === "winter");
  assert.deepEqual([told.fed, told.refused], [1, 1]);
});

test("in one pile the pantry pays what the pile does not have, for all of them", () => {
  const all = [viva(0), viva(1, { faith: -3 }), viva(2)];
  const m = valley(all, { way: "band", store: 1, age: "houses" });
  pass(m, 1);
  const q = m.question();
  assert.equal(q.way, "band");
  assert.equal(q.answers.find((a) => a.id === "ask").no, "band");
});

test("when the pile is short, it is short for as many as it can't pay for, and who paid is not told that there was enough", () => {
  const all = Array.from({ length: 6 }, (_, i) => viva(i, { ends: 1e9 }));
  const made = (more) => {
    const m = valley(all, { way: "band", store: 6 * NEED - 1, age: "houses" });
    while (!m.question()) m.second();
    more?.(m);
    // Just before the winter, what they have is known: one of them is missing something.
    while ((m.state.now + 1) % SEASON) m.second();
    const s = m.save();
    m.load({ ...s, society: { ...s.society, store: 6 * NEED - 1 } });
    m.second();
    return m;
  };
  const m = made();
  assert.equal(m.state.dwellers.filter((d) => d.bare).length, 1);
  const told = chronicle(m).find((e) => e.what === "hungry");
  assert.deepEqual([told.many, told.all], [1, 6]);
  assert.ok(m.state.trials.winter.had > 0);
  const paid = made((m) => {
    const s = m.save();
    m.load({ ...s, trials: { ...s.trials, open: { ...s.trials.open, answer: "fill" } } });
  });
  assert.equal(paid.state.trials.winter.had, undefined);
  assert.equal(paid.state.trials.winter.bare, 1);
});

test("when the god asks, each one answers for a reason of their own", () => {
  const has = { has: 9, faith: 1 };
  const rival = { who: 0, life: 1, worth: -3, what: "theft", root: "theft", since: 0, last: 0 };
  const m = valley([
    viva(0, { has: 0 }),
    viva(1, has),
    viva(2, { ...has, faith: 0 }),
    viva(3, { ...has, faith: -3 }),
    viva(4, { ...has, ties: [rival] }),
  ]);
  pass(m, 1);
  const all = () => m.state.dwellers.reduce((sum, d) => sum + (d.has ?? 0), 0);
  const before = all();
  assert.equal(m.answer("ask"), null);
  assert.equal(m.answer("ask"), "asked");
  for (let i = 0; i < 900 && m.state.dwellers[0].has < NEED; i++) m.second();
  const { said } = m.state.trials.open;
  for (const s of said) {
    const d = m.state.dwellers[s.who];
    if (s.no === "trust") assert.ok((d.faith ?? 0) < 0.5);
    if (s.no === "hate") assert.ok(d.faith <= -2);
    if (s.no === "rival") assert.equal(s.who, 4);
    if (s.gave) {
      assert.ok(d.faith >= 0.5 && s.who !== 4);
      assert.ok(
        m.state.dwellers[0].ties.some((t) => t.who === s.who && t.worth > 0),
        "who was given to likes them",
      );
      assert.equal(d.gave, true);
    }
  }
  assert.ok(said.length > 0);
  assert.ok(all() >= before, "no dew is lost between them");
  assert.equal(m.state.seeds >= 500, true, "and the god paid nothing");
});

test("nothing: who has nothing and has no friend may leave, a few of them, and then nobody comes for a while", () => {
  const many = Array.from({ length: 12 }, (_, i) => viva(i, { has: 0 }));
  const tie = (who) => [{ who, life: 1, worth: 3, what: "fed", root: "fed", since: 0, last: AUTUMN }];
  many[10].ties = tie(11);
  many[11].ties = tie(10);
  const m = valley(many, { seeds: 0 });
  pass(m, 1);
  m.answer("none");
  assert.equal(m.shunned(), false);
  const gone = new Set();
  let until = 0;
  for (let i = 0; i < 2 * SEASON; i++) {
    m.second();
    for (const d of m.state.dwellers)
      if (d.goes === "winter" && !gone.has(d.family)) {
        gone.add(d.family);
        until = m.state.now + SHUNNED;
      }
    if (m.state.now < until) assert.equal(m.shunned(), true);
  }
  assert.ok(gone.size > 0 && gone.size <= QUIT, `${gone.size} left`);
  assert.ok(!gone.has(10) && !gone.has(11), "who has a friend stays");
});

test("the sentence of a winter says only what was so", () => {
  const say = (more) => tells({ what: "winter", ...more }, (x) => x);
  assert.match(say({ fed: 3, learned: 0 }), /Nenhuma aprendeu a guardar/);
  assert.doesNotMatch(say({ fed: 3, learned: 1 }), /Nenhuma/);
  assert.match(say({ fed: 0, bare: 4, had: 90 }), /Você tinha 90 de orvalho/);
  assert.doesNotMatch(say({ fed: 0, bare: 4 }), /Você tinha/);
  assert.doesNotMatch(say({ fed: 0, bare: 4, left: 0 }), /embora/);
});
