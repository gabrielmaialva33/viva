// What each age asks of the god: node --test site/test/trials.mjs, after gleam build in site/live.
import assert from "node:assert/strict";
import { test } from "node:test";
import { broken } from "../assets/valley/check.js";
import { AGES, LISTEN, SEASON } from "../assets/valley/rules.js";
import { societyOf } from "../assets/valley/society.js";
import { blocked, trials } from "../assets/valley/trials.js";
import { begin } from "../assets/valley/valley.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";

const aged = (state, age, more) => ({
  ...state,
  society: { ...societyOf({}), age: AGES.indexOf(age), way: "own", ...more },
});
/** A frame alone, with a problem that is made up. */
function frame(state, kind) {
  const m = { state };
  const t = trials(m, {
    thing: () => ({
      age: "houses",
      in: 2,
      from: 6,
      answers: { none: {} },
      asks: () => ({}),
      tells: () => ({}),
      ...kind,
    }),
  });
  return { m, t };
}

test("a question comes only in its season, from its age on, and when something is wrong", () => {
  const at = (turn, age, kind) => {
    const { t } = frame(aged({ now: turn * SEASON, dwellers: [] }, age), kind);
    t.season();
    return t.question()?.what ?? null;
  };
  assert.equal(at(6, "houses"), "thing");
  assert.equal(at(7, "houses"), null, "another season");
  assert.equal(at(2, "houses"), null, "too early");
  assert.equal(at(6, "garden"), null, "another age");
  assert.equal(at(6, "houses", { asks: () => null }), null, "nothing is wrong");
  assert.equal(at(10, "altar"), "thing", "and it comes back in a later age");
});

test("it is open for its whole season, goes once in a while, and ends with it", () => {
  const seen = [];
  const { m, t } = frame(aged({ now: 6 * SEASON, dwellers: [] }, "houses"), {
    goes: () => seen.push("goes"),
    ends: (open) => seen.push(open.answer),
  });
  t.season();
  const kept = m.state.trials;
  for (; m.state.now < 7 * SEASON; m.state.now++) t.second();
  assert.equal(seen.length, Math.ceil(SEASON / LISTEN));
  assert.equal(t.forbids("none"), null);
  assert.equal(t.forbids("other"), "unknown");
  t.answer("none");
  assert.equal(kept.open.answer, null, "what was kept before the answer stays as it was");
  t.season();
  assert.equal(seen.at(-1), "none");
  assert.equal(t.question(), null);
});

test("the goal says what keeps it out of reach: the mill when the food is for all who are there, or a house", () => {
  const m = begin(soul, 52);
  const state = aged(m.state, "word");
  const many = (living, food, beds) => blocked({ state, living: () => living, food: () => food, beds: () => beds });
  assert.deepEqual(many(24, 24, 3), { what: "mill", thing: m.state.things.find((t) => t.kind === "mill").id });
  assert.equal(many(20, 24, 0).what, "house");
  assert.equal(many(20, 24, 2), null, "more of them can come");
  assert.equal(many(30, 48, 0), null, "they are enough: what is missing is their trust");
  const fixed = {
    ...state,
    things: state.things.map((t) => (t.kind === "mill" ? { ...t, fixed: true, on: false } : t)),
  };
  assert.equal(blocked({ state: fixed, living: () => 24, food: () => 24, beds: () => 3 }).what, "grinds");
  assert.equal(blocked({ state: aged(m.state, "grown"), living: () => 24, food: () => 24, beds: () => 3 }), null);
});

test("a valley that was never asked anything opens, and a broken question does not", () => {
  const { state } = begin(soul, 52);
  assert.equal(broken(state), null);
  assert.equal(broken({ ...state, trials: { open: null } }), null);
  assert.equal(broken({ ...state, trials: { open: { what: "winter", turn: 6, answer: null, said: [] } } }), null);
  assert.equal(broken({ ...state, trials: { open: { turn: 6 } } }), "trials");
});
