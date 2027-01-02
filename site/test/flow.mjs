// The rest between two peaks: node --test site/test/flow.mjs
import assert from "node:assert/strict";
import { test } from "node:test";
import { BEAT, CALMS, FULL, flies, flow, flowOf, MOURNS, PEAK, rests, SHY, STARVED } from "../assets/valley/flow.js";
import { HUNGRY_SEASONS } from "../assets/valley/rules.js";

/** The flow of a small story: { second: facts }. */
function told(story, until, state = {}) {
  let n = 0;
  let facts = [];
  let s = {
    now: 0,
    facts,
    told: 0,
    dwellers: Array.from({ length: 20 }, (_, family) => ({ family, life: 1, state: "home" })),
    ...state,
  };
  const all = [];
  for (let now = BEAT; now <= until; now += BEAT) {
    for (const f of story[now] ?? []) facts = [...facts, { n: n++, at: now, ...f }];
    s = { ...s, now, facts, told: n };
    s = { ...s, flow: flow(s) };
    all.push(s.flow);
  }
  return { s, all };
}
const death = [
  { what: "lost", family: 1, cause: "eaten" },
  { what: "saw", families: [2, 3, 4, 5] },
];

test("tension comes only from what happened, has a peak, and goes away", () => {
  const { all } = told({ 500: death }, 500 + FULL - BEAT);
  assert.ok(all.slice(0, 48).every((f) => f.tension === 0 && f.phase === "quiet"));
  const top = all[49];
  assert.equal(top.phase, "peak");
  assert.ok(top.tension >= PEAK);
  assert.ok(all.slice(50).every((f, i) => f.tension < all[49 + i].tension));
  assert.equal(all.at(-1).phase, "rest");
  // The same death is half as far from them after half a day.
  const half = all[(49 + CALMS / BEAT) | 0].tension / top.tension;
  assert.ok(half > 0.45 && half < 0.55, String(half));
});

test("who goes out by the gate does not shake the valley", () => {
  assert.equal(told({ 500: [{ what: "lost", family: 1, cause: "left" }] }, 600).s.flow.tension, 0);
});

test("a flock that ate is away, and so is one that heard noise, for less", () => {
  const ate = told({ 500: death }, 600).s;
  assert.deepEqual([ate.flow.why, ate.flow.away], ["fed", 500 + FULL]);
  const noise = told(
    {
      500: [
        { what: "lost", family: 1, cause: "crushed" },
        { what: "saw", families: [2, 3, 4, 5] },
      ],
    },
    600,
  ).s;
  assert.deepEqual([noise.flow.why, noise.flow.away], ["noise", 500 + SHY]);
  const [season] = HUNGRY_SEASONS;
  for (const s of [ate, noise]) {
    assert.equal(flies({ ...s, now: s.flow.away - 1 }, season), null);
    assert.equal(flies({ ...s, now: s.flow.away }, season), "hunger");
  }
});

test("a flock that found nothing for long comes in any season", () => {
  const s = { now: STARVED - 1, flow: undefined };
  assert.equal(flies(s, 0), null);
  assert.equal(flies({ ...s, now: STARVED }, 0), "starved");
  assert.equal(flowOf({}).phase, "quiet");
});

test("who saw a peak starts no quarrel for half a day, and the others can", () => {
  const { s } = told({ 500: death }, 600);
  const [saw, not] = [s.dwellers[2], s.dwellers[9]];
  assert.deepEqual([rests(s, saw), rests(s, not)], [true, false]);
  // Who comes after them did not see it.
  assert.equal(rests(s, { ...saw, life: 2 }), false);
  assert.equal(rests({ ...s, now: 500 + MOURNS - 1 }, saw), true);
  assert.equal(rests({ ...s, now: 500 + MOURNS }, saw), false);
  assert.equal(rests({}, saw), false);
});

test("after a quarrel nobody starts another one for half a day", () => {
  const { s } = told({ 500: [{ what: "quarrel", family: 1, other: 2 }] }, 600);
  assert.notEqual(s.flow.phase, "peak");
  assert.equal(rests(s, s.dwellers[9]), true);
  assert.equal(rests({ ...s, now: 500 + MOURNS }, s.dwellers[9]), false);
});
