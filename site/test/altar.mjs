// The altar, the gift of autumn and who is called back: node --test site/test/altar.mjs, after gleam build in site/live.
import assert from "node:assert/strict";
import { test } from "node:test";
import { broken } from "../assets/valley/check.js";
import { island } from "../assets/valley/map.js";
import { AGES, CALL, CALLS, COST, GENES, SEASON, YEAR } from "../assets/valley/rules.js";
import { chronicle, societyOf, tieTo } from "../assets/valley/society.js";
import { begin, first } from "../assets/valley/valley.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";
import { tells } from "../valley/chronicle.js";
import { weigh } from "../valley/farewell.js";

const SEED = 52;
const { home } = island(SEED);
const start = first(soul, SEED);
const none = Object.fromEntries(GENES.map((g) => [g, 0]));
const clear = [{ id: 0, x: home.x, y: home.y, from: 1e7, to: 1e7 + 9, wide: 3, moved: 0 }];
const AUTUMN = 3 * YEAR + 2 * SEASON;
const worlds = Array.from({ length: 4 }, (_, n) => {
  let world = soul.new$(700 + n);
  for (let i = 0; i < 60; i++) world = soul.second(world, true, true);
  return world;
});
const viva = (family, more = {}) => ({
  ...{ family, life: 1, genes: none, world: worlds[family % 4], fears: null, side: 2, state: "home", home: null },
  ...{ roof: null, path: [], step: 0, wait: 0, comes: 0, ends: 1e7, has: 3, faith: 2, ...more },
});
const tie = (who, worth) => ({ who, life: 1, worth, what: "fed", root: "fed", since: 0, last: 0 });
const stone = { id: start.things.length, kind: "altar", x: home.x + 4, y: home.y + 4, at: 0 };
const valley = (
  dwellers,
  { now = AUTUMN - 1, seeds = 500, built = true, way = "own", store = 0, trials, age = "altar" } = {},
) =>
  begin(soul, SEED, {
    start: {
      ...{ ...start, clouds: clear, fires: [], marks: [], dwellers, now, seeds, ...(trials && { trials }) },
      things: [...start.things, ...(built ? [stone] : [])],
      society: { ...societyOf({}), age: AGES.indexOf(age), way, store, since: now },
    },
  });
const pass = (m, seconds) => {
  for (let i = 0; i < seconds; i++) m.second();
};
const last = (m, what) => chronicle(m).findLast((e) => e.what === what);
/** Someone who died a little before, as the rules keep them. */
const dead = (family, by, more = {}) => ({
  ...viva(family, { faith: 2, ...more }),
  ...{ state: "dead", cause: "eaten", world: null, ends: null },
  gone: {
    at: AUTUMN - 300,
    by: by.map(([who, worth]) => ({ who, life: 1, worth })),
    ties: [tie(by[0][0], 2)],
    world: worlds[0],
    ...more.gone,
  },
});

test("the altar comes with its age, and there is one", () => {
  const early = valley([viva(0)], { built: false, age: "word" });
  assert.equal(early.refusal("altar", home.x + 4, home.y + 4), "age");
  assert.equal(valley([viva(0)]).refusal("altar", home.x + 5, home.y + 5), "one");
  const m = valley([viva(0)], { built: false });
  pass(m, 1);
  const [build] = m.question().answers;
  assert.deepEqual([build.id, build.cost, build.tool], ["build", COST.altar, "altar"]);
  m.answer("none");
  assert.equal(m.question()?.what, undefined);
  pass(m, YEAR);
  assert.notEqual(m.question()?.what, "altar", "it is asked for only once");
});

test("the gift: keep it, give it back, or let it dry", () => {
  const all = () => [viva(0), viva(1), viva(2, { has: 0 }), viva(3, { faith: 0 })];
  const left = (m) => m.state.dwellers.map((d) => d.has);
  const asked = () => {
    const m = valley(all());
    pass(m, 1);
    assert.deepEqual(left(m), [2, 2, 0, 3], "a drop from each one who trusts, and has it");
    assert.equal(m.question().many, 2);
    assert.equal(last(m, "feast"), undefined, "they wait for the answer before they sing");
    return m;
  };
  const keeps = asked();
  const { seeds } = keeps.state;
  keeps.answer("keep");
  assert.equal(keeps.state.seeds, seeds + 2);
  assert.ok(last(keeps, "feast"));
  const back = asked();
  const before = back.state.dwellers[0].faith;
  back.answer("back");
  assert.deepEqual(left(back), [3, 3, 0, 3]);
  assert.ok(back.state.dwellers[0].faith < before);
  assert.equal(last(back, "feast"), undefined);
  const dry = asked();
  pass(dry, SEASON / 2 + 1);
  assert.ok(dry.state.dwellers[0].faith < before - 0.5, "nobody took it");
  assert.notEqual(dry.question()?.what, "altar");
});

test("who comes back is the next life, with half of the ties and half of the faith, and another one envies", () => {
  const m = valley([
    viva(0, { ties: [] }),
    viva(1),
    dead(2, [[0, 2.4]], { ties: [] }),
    dead(3, [[1, 1.5]], { gone: { by: [{ who: 1, life: 1, worth: 1.5 }] } }),
  ]);
  pass(m, 1);
  const q = m.question();
  assert.deepEqual(
    q.names.map((n) => n.who),
    [2, 3],
    "who is missed the most comes first",
  );
  const { seeds } = m.state;
  const kept = m.save();
  assert.equal(broken(kept), null);
  assert.equal(m.answer("call", { who: 2 }), null);
  const d = m.state.dwellers[2];
  assert.deepEqual([d.life, d.state, d.names.length], [2, "home", 2]);
  assert.equal(d.faith, 1);
  const sang = 0.5; // the feast of after
  assert.equal(tieTo(d, m.state.dwellers[0]).worth, 1 + sang);
  assert.ok(Math.abs(tieTo(m.state.dwellers[0], d).worth - 1.2) < 1e-9);
  assert.equal(m.state.seeds, seeds + 2 - CALL, "the gift pays a part");
  assert.equal(broken(m.save()), null);
  // The goodbye counts the life that ended once, and it was not the hand.
  const lives = weigh(m.state, m.state).lives.filter((l) => l.family === 2);
  assert.deepEqual(
    lives.map((l) => [l.life, l.by]),
    [[1, false]],
  );
  const e = last(m, "called");
  assert.deepEqual([e.family, e.of], [2, 3]);
  const grudge = tieTo(m.state.dwellers[1], d);
  assert.deepEqual([grudge.root, grudge.worth < 0], ["called", true]);
  const envy = last(m, "envy");
  assert.deepEqual([envy.family, envy.with, envy.cause, envy.of], [1, 2, "called", 3]);
  assert.match(
    tells(envy, (x) => `V${x}`),
    /V1 viu quem voltou: V2, e não V3/,
  );
  // One a year, and the next one costs more.
  assert.deepEqual(m.state.trials.calls, { many: 1, year: 3 });
  m.load(kept);
  assert.equal(m.state.seeds, seeds, "to go back gives the dew back");
  assert.equal(m.state.trials.calls, undefined, "and the right of the year");
  assert.equal(m.state.dwellers[2].state, "dead");
});

test("the price goes up, and there is one a year at most", () => {
  const one = (calls) => valley([viva(0), dead(1, [[0, 2]])], { trials: { open: null, calls } });
  const next = one({ many: 2, year: 2 });
  pass(next, 1);
  assert.equal(next.question().answers.find((a) => a.id === "call").cost, CALL + 2 * CALLS);
  const again = one({ many: 1, year: 3 });
  pass(again, 1);
  assert.ok(!again.question().answers.some((a) => a.id === "call"));
});

test("who died by the hand, or hating the god, never comes, and the dew comes back", () => {
  for (const [how, more] of [
    ["rock", {}],
    ["hate", { faith: -5 }],
  ]) {
    const m = valley([viva(0, { faith: 5 }), viva(1, { faith: 5 }), viva(2, { has: 0, ...more, ties: [] })], {
      now: AUTUMN - 40,
    });
    if (how === "rock")
      for (let i = 0; i < 9 && m.state.dwellers[2].state !== "dead"; i++) m.use("rock", { family: 2 });
    else {
      // A fall from the edge is the hand too.
      const edge = { x: -1, y: -1 };
      m.put(2, edge.x, edge.y);
    }
    assert.equal(m.state.dwellers[2].state, "dead", how);
    assert.equal(m.state.dwellers[2].gone.no, "hand");
    assert.deepEqual([m.state.fallen.at(-1).family, m.state.fallen.at(-1).life], [2, 1]);
    assert.equal(m.state.dwellers[2].gone.world, undefined);
    pass(m, 40);
    const { seeds } = m.state;
    assert.equal(m.answer("call", { who: 2 }), null);
    assert.equal(m.state.dwellers[2].state, "dead");
    assert.equal(m.state.seeds, seeds);
    assert.deepEqual(m.question().refused, [{ who: 2, life: 1, why: "hand" }]);
    assert.equal(m.state.trials.calls, undefined, "the right of the year is still there");
  }
});

test("old age is not offered, and a copy keeps only two souls", () => {
  const m = valley([viva(0, { ends: AUTUMN - 20 }), ...[1, 2, 3, 4].map((i) => viva(i))], { now: AUTUMN - 40 });
  pass(m, 41);
  assert.equal(m.state.dwellers[0].life, 2, "old age goes on by itself");
  assert.ok(!m.question()?.names?.length);
});

test("who died a year ago can't be called, and what was kept of them goes", () => {
  const m = valley([
    viva(0),
    dead(1, [[0, 2]], { gone: { at: AUTUMN - 1.5 * YEAR, by: [{ who: 0, life: 1, worth: 2 }] } }),
  ]);
  pass(m, 1);
  assert.equal(m.state.dwellers[1].gone, undefined);
  assert.ok(!m.question().answers.some((a) => a.id === "call"));
});

test("the light over who is sent away to calm the god brings her back, and calms nobody", () => {
  const grudge = { who: 0, life: 1, worth: -2, what: "theft", root: "theft", since: 0, last: 0 };
  const m = valley([viva(0, { faith: -1 }), ...[1, 2, 3].map((i) => viva(i, { faith: -1, ties: [{ ...grudge }] }))], {
    built: false,
  });
  pass(m, 1);
  assert.equal(m.state.dwellers[0].goes, "offering");
  const calmed = m.state.dwellers[1].faith;
  assert.equal(m.use("sign", { family: 0 }), true);
  assert.notEqual(m.state.dwellers[0].state, "leaving");
  assert.ok(m.state.dwellers[1].faith < calmed);
  assert.equal(last(m, "spared").family, 0);
});

test("the sentences of the altar say only what was so", () => {
  const say = (e) => tells({ family: 0, life: 2, ...e }, (x) => `V${x}`);
  assert.match(say({ what: "called", of: 3, ofLife: 1 }), /V0.*e não V3/);
  assert.doesNotMatch(say({ what: "called" }), /e não V/);
  // Who refused was chosen too: nobody can say that the god took another one.
  const m = valley([viva(0), viva(1), dead(2, [[0, 2.4]]), dead(3, [[1, 1.5]])]);
  m.state.dwellers[2].gone = { ...m.state.dwellers[2].gone, world: undefined, no: "hand" };
  pass(m, 1);
  m.answer("call", { who: 2 });
  m.answer("call", { who: 3 });
  assert.deepEqual([last(m, "called").family, last(m, "called").of], [3, undefined]);
  assert.match(say({ what: "stays gone", cause: "hand" }), /sua mão/);
});
