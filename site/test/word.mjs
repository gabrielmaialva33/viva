// The light of the god, and the word of the valley about who steals: node --test site/test/word.mjs, after gleam build in
// site/live.
import assert from "node:assert/strict";
import { test } from "node:test";
import { broken } from "../assets/valley/check.js";
import { island } from "../assets/valley/map.js";
import { AGES, AGREES, GENES, SEASON, SHINES, SIGN, WARNED, YEAR } from "../assets/valley/rules.js";
import { lightOf } from "../assets/valley/sign.js";
import { chronicle, societyOf, tieTo } from "../assets/valley/society.js";
import { begin, first } from "../assets/valley/valley.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";
import { tells } from "../valley/chronicle.js";

const SEED = 52;
const { home } = island(SEED);
const start = first(soul, SEED);
const none = Object.fromEntries(GENES.map((g) => [g, 0]));
const clear = [{ id: 0, x: home.x, y: home.y, from: 1e7, to: 1e7 + 9, wide: 3, moved: 0 }];
const SPRING = 2 * YEAR;
const worlds = Array.from({ length: 4 }, (_, n) => {
  let world = soul.new$(700 + n);
  for (let i = 0; i < 60; i++) world = soul.second(world, true, true);
  return world;
});
const viva = (family, more = {}) => ({
  ...{ family, life: 1, genes: none, world: worlds[family % 4], fears: null, side: 2, state: "home", home: null },
  ...{ roof: null, path: [], step: 0, wait: 0, comes: 0, ends: 1e7, has: 9, ...more },
});
const theft = { n: 0, at: SPRING - 900, what: "theft", family: 0, life: 1, with: 1, withLife: 1, cause: "hunger" };
const valley = (dwellers, { now = SPRING - 1, age = "word", stole = true, trials } = {}) =>
  begin(soul, SEED, {
    start: {
      ...{ ...start, clouds: clear, fires: [], marks: [], dwellers, now, seeds: 500, ...(trials && { trials }) },
      society: {
        ...{ ...societyOf({}), age: AGES.indexOf(age), way: "own", told: 1 },
        chronicle: stole ? [{ ...theft, many: 2, seen: true }] : [],
      },
    },
  });
const pass = (m, seconds) => {
  for (let i = 0; i < seconds; i++) m.second();
};
const word = (m) => chronicle(m).findLast((e) => e.what === "word");
const tie = (who, worth) => ({ who, life: 1, worth, what: "fed", root: "fed", since: 0, last: 0 });

test("the valley is asked about a theft that was seen, and only then", () => {
  const all = [viva(0), viva(1), viva(2)];
  const m = valley(all);
  pass(m, 1);
  const q = m.question();
  assert.deepEqual([q.what, q.who, q.with, q.light], ["word", 0, 1, null]);
  assert.deepEqual([q.go, q.stay, q.none], [1, 0, 1], "who was robbed has a side, and the other one has none");
  for (const more of [{ stole: false }, { age: "houses" }]) {
    const other = valley(all, more);
    pass(other, 1);
    assert.equal(other.question(), null);
  }
});

test("each side comes from what they lived, and the light moves only who has none and trusts", () => {
  const m = valley([
    viva(0),
    viva(1),
    viva(2, { ties: [tie(0, 2)] }),
    viva(3, { ties: [tie(0, -2)] }),
    viva(4, { robbed: 6 }),
    viva(5, { lean: 7 }),
    viva(6, { faith: 3 }),
    viva(7, { faith: -5 }),
    viva(8),
    viva(9, { lean: 1 }),
  ]);
  pass(m, 1);
  let q = m.question();
  assert.deepEqual([q.go, q.stay, q.none, q.moved], [3, 2, 4, 0]);
  const { seeds } = m.state;
  for (let i = 0; i < 500 && m.question().moved === 0; i++) {
    if (!m.light()) assert.equal(m.use("sign", { family: 0 }), true);
    m.second();
  }
  q = m.question();
  assert.equal(q.answer, "stay");
  assert.ok(m.state.seeds < seeds + 40);
  assert.deepEqual([q.go, q.stay, q.moved], [3, 3, 1], "only the one who trusts, and has no side");
});

const asked = (more) => ({
  open: {
    ...{ what: "word", turn: 8, answer: null, who: 0, life: 1, with: 1, withLife: 1, because: 0, light: null },
    ...{ saw: [], law: null, ...more },
  },
});

test("without a light nobody blames the god, whatever the valley says", () => {
  const all = [viva(0), viva(1), viva(2, { robbed: 7 }), viva(3, { ties: [tie(0, 3)], faith: 1 })];
  const m = valley(all, { now: SPRING + SEASON - 1, trials: asked() });
  pass(m, 1);
  assert.deepEqual([word(m).says, word(m).go, word(m).stay], ["go", 2, 1]);
  assert.equal(word(m).turned, undefined);
  assert.equal(m.state.dwellers[0].goes, "word");
  assert.ok(!m.state.dwellers.some((d) => d.deed?.what?.startsWith("word")));
  assert.equal(m.state.dwellers[1].warned, 9 + WARNED);
});

test("when the light turns the word, who loses by it thinks less of the god, and who was robbed shuts the door", () => {
  const trials = asked({ light: "stay", answer: "stay", saw: [2, 3].map((who) => ({ who, life: 1 })) });
  const m = valley([viva(0), viva(1), viva(2, { faith: 1 }), viva(3, { faith: 1 })], {
    now: SPRING + SEASON - 1,
    trials,
  });
  assert.equal(broken(m.state), null);
  pass(m, 1);
  const e = word(m);
  assert.deepEqual([e.says, e.light, e.turned], ["stay", "stay", true]);
  const [thief, robbed] = m.state.dwellers;
  assert.equal(thief.state, "home");
  assert.ok(robbed.faith <= -AGREES * 0.8);
  assert.equal(robbed.guards, 10);
  assert.ok(thief.faith > 0);
});

test("what was said goes on being so each spring, until the light asks again", () => {
  const trials = { open: null, law: { says: "go", at: 5 } };
  const all = [viva(0), viva(1), viva(2, { ties: [tie(0, 2)] }), viva(3, { ties: [tie(0, 2)] })];
  const m = valley(all, { trials });
  pass(m, 1);
  assert.equal(m.question().law, "go");
  pass(m, SEASON);
  assert.deepEqual([word(m).says, word(m).old], ["go", true]);
  assert.equal(m.state.dwellers[0].goes, "word");
});

test("who trusts comes to the light, who hates does not, and who stood in it together likes the others more", () => {
  const m = valley(
    Array.from({ length: 9 }, (_, i) => viva(i, { faith: i < 7 ? 4 : -5 })),
    { stole: false, now: SPRING + 200 },
  );
  assert.equal(m.forbids("sign", { family: 0 }), null);
  const { seeds } = m.state;
  m.use("sign", { x: home.x, y: home.y + 2 });
  assert.equal(m.state.seeds, seeds - SIGN);
  const kept = m.state;
  const before = JSON.stringify(kept.trials);
  pass(m, SHINES - 1);
  assert.ok(lightOf(m.state));
  const saw = m.state.trials.sign.saw;
  const came = saw.filter((w) => w.to);
  assert.ok(came.length > 1, JSON.stringify(saw));
  for (const w of saw) if (w.who >= 7) assert.equal(w.no, "hate");
  pass(m, 2);
  assert.equal(lightOf(m.state), null);
  const met = came.map((w) => m.state.dwellers[w.who]);
  assert.ok(met.some((d) => met.some((o) => tieTo(d, o)?.root === "sign")));
  assert.equal(JSON.stringify(kept.trials), before, "what was kept stays as it was");
});

test("the light comes with the age of the word, and costs its dew", () => {
  const early = valley([viva(0)], { age: "houses", stole: false });
  assert.equal(early.forbids("sign", { family: 0 }), "age");
});

test("the sentence of the word says only what was so", () => {
  const say = (more) => tells({ what: "word", family: 0, life: 1, with: 1, withLife: 1, ...more }, (x) => `V${x}`);
  assert.match(say({ says: "go", go: 5, stay: 2 }), /5 contra 2/);
  assert.doesNotMatch(say({ says: "go", go: 5, stay: 2 }), /luz/);
  assert.match(say({ says: "go", go: 5, stay: 2, light: "go", turned: true }), /luz/);
  assert.match(say({ says: "stay", go: 2, stay: 2 }), /2 a 2|empat/);
  assert.match(say({ says: "go", old: true }), /palavra/);
});
