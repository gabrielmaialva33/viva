// What the seeds make of each other: envy, ties, murder, pardon, and the ages. With real souls:
// node --test site/test/society.mjs (after `gleam build` in site/live).
import assert from "node:assert/strict";
import { test } from "node:test";
import { island, SIZE } from "../assets/valley/map.js";
import {
  BLOOD,
  CHRONICLE,
  ENVIOUS,
  GENES,
  GOALS,
  RIVAL,
  SEASON,
  SIGHT,
  SOOTHE,
  STARE,
  TIES,
  YEAR,
} from "../assets/valley/rules.js";
import { bond, chain, chronicle, goal, intent, societyOf, ties } from "../assets/valley/society.js";
import { begin, first, people, renew } from "../assets/valley/valley.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";
import { AGE, tells, when } from "../valley/chronicle.js";
import { naming } from "../valley/names.js";

const SEED = 52;
const map = island(SEED);
const { home } = map;
const start = first(soul, SEED);
const none = Object.fromEntries(GENES.map((g) => [g, 0]));
const clear = [{ id: 0, x: home.x, y: home.y, from: 1e7, to: 1e7 + 9, wide: 3, moved: 0 }];
const older = (world, seconds) => {
  for (let i = 0; i < seconds; i++) world = soul.second(world, true, true);
  return world;
};
const awake = Array.from({ length: 4 }, (_, i) => older(soul.new$(700 + i), 60));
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
const valley = (dwellers, more = {}) =>
  begin(soul, SEED, { start: { ...start, clouds: clear, fires: [], marks: [], dwellers, ...more } });
const pass = (m, seconds) => {
  for (let i = 0; i < seconds; i++) m.second();
};
const until = (m, done, most = YEAR) => {
  for (let i = 0; i < most; i++) {
    if (done()) return;
    m.second();
  }
  assert.fail("it never happened");
};
const facts = (m, what) => m.state.facts.filter((f) => f.what === what);
const told = (m, what) => chronicle(m).filter((e) => e.what === what);
const tie = (who, worth, more = {}) => ({
  who,
  life: 1,
  worth,
  what: "favour",
  root: "favour",
  since: 0,
  last: 0,
  ...more,
});
const freeze = (v) => {
  if (v && typeof v === "object" && !Object.isFrozen(v) && !v.constructor?.name?.match(/^(World|Soul)/)) {
    Object.freeze(v);
    for (const key of Object.keys(v)) if (key !== "world") freeze(v[key]);
  }
  return v;
};
/** Two houses, far enough for a walk, and near enough to see one from the other. */
const spots = Array.from({ length: SIZE * SIZE }, (_, i) => ({ x: i % SIZE, y: Math.floor(i / SIZE) })).filter(
  (p) =>
    map.ground(p.x, p.y) &&
    !map.water(p.x, p.y) &&
    map.side(p.x, p.y) === null &&
    Math.hypot(p.x - home.x, p.y - home.y) > 2 &&
    !start.things.some((t) => t.x === p.x && t.y === p.y),
);
const [a] = spots;
const b = spots.find((p) => Math.hypot(p.x - a.x, p.y - a.y) >= 3 && Math.hypot(p.x - a.x, p.y - a.y) < SIGHT);
const ID = start.things.length;
const houses = [a, b].map((p, i) => ({ id: ID + i, kind: "house", x: p.x, y: p.y, at: 0 }));
const built = { things: [...start.things, ...houses] };
/** Cain has wanted Abel dead for long, and the time to go has come. */
const cain = (more = {}) =>
  person(0, {
    home: ID,
    ties: [tie(1, -5, { n: 0 })],
    aim: { what: "kill", who: 1, life: 1, ready: 0, root: "favour", n: 0 },
    ...more,
  });
const abel = (more = {}) => person(1, { home: ID + 1, ...more });

/** An apple of a basket that is always full: how many there are in a season is not what is asked here. */
const give = (m, family) => {
  m.load({ ...m.save(), given: undefined });
  return m.use("care", { family });
};
test("who sees the same one get every apple keeps it, and only so many do", () => {
  const m = valley(Array.from({ length: 8 }, (_, i) => person(i)));
  for (let i = 0; i < 20; i++) {
    give(m, 0);
    pass(m, SOOTHE);
  }
  const against = m.state.dwellers.filter((d) => ties(d).some((t) => t.who === 0 && t.worth <= RIVAL));
  assert.equal(against.length, ENVIOUS + 1, "one more than for a favourite: this one is the darling");
  const [e] = told(m, "envy");
  assert.deepEqual([e.with, e.cause, e.gift], [0, "favour", "apple"]);
  assert.equal(facts(m, "envy")[0].story, e.n, "the news has the same number");
  assert.ok(e.at < 0.8 * YEAR, "within five minutes at speed 1");
});
test("apples for everyone in turn make nobody look twice, and a valley without the player has no favourites", () => {
  const m = valley(Array.from({ length: 8 }, (_, i) => person(i)));
  for (let i = 0; i < 24; i++) {
    give(m, i % 8);
    pass(m, SOOTHE);
  }
  assert.deepEqual(told(m, "envy"), []);
  const alone = begin(soul, 3);
  pass(alone, YEAR);
  assert.ok(!chronicle(alone).some((e) => e.cause === "favour" || e.what === "blamed"));
});
test("nobody keeps more than three, and a name needs weight", () => {
  const m = valley([...Array.from({ length: 6 }, (_, i) => person(i, { home: ID }))], built);
  pass(m, SEASON * 3);
  for (const d of m.state.dwellers) assert.ok((d.ties ?? []).length <= TIES);
  assert.equal(bond({ worth: 0.5 }), null);
  assert.equal(bond({ worth: -4.5 }), "grudge");
  assert.equal(bond({ worth: 1.5, what: "fed" }), "debt");
});
test("who wants someone dead walks there, stands beside them, and the kill has its whole story", () => {
  const before = { n: 0, at: 0, what: "swears", family: 0, life: 1, with: 1, withLife: 1, cause: "favour" };
  const m = valley([cain(), abel()], { ...built, society: { ...societyOf({}), told: 1, chronicle: [before] } });
  assert.equal(intent(m, m.state.dwellers[0]).does, "broods");
  until(m, () => m.state.dwellers[0].state === "seeking", 4 * YEAR);
  assert.equal(intent(m, m.state.dwellers[0]).does, "goes");
  until(m, () => m.state.dwellers[0].aim?.strikes || m.state.dwellers[0].state !== "seeking");
  const at = m.state.now;
  assert.equal(intent(m, m.state.dwellers[0]).does, "strikes");
  assert.ok(m.spot(m.state.dwellers[0]), "they have a place while they stand there");
  until(m, () => m.state.dwellers[1].state === "dead");
  assert.ok(m.state.now - at >= STARE, "there was time to stop it");
  const [lost] = facts(m, "lost");
  assert.deepEqual([lost.cause, lost.hand, lost.by], ["murdered", 0, undefined]);
  const [e] = told(m, "murder");
  assert.deepEqual(
    chain(m, e.n).map((x) => x.what),
    ["swears", "murder"],
  );
  assert.equal(m.state.dwellers[0].mark.family, 1);
});
test("the hand stops it at the last moment, and a friend awake beside the other one does too", () => {
  const m = valley([cain(), abel()], built);
  until(m, () => m.state.dwellers[0].aim?.strikes, 4 * YEAR);
  m.put(0, houses[0].x, houses[0].y);
  assert.equal(m.state.dwellers[0].aim, null);
  assert.equal(told(m, "stopped")[0].by, "hand");
  assert.ok(m.state.dwellers[0].ties[0].worth > -5);
  assert.equal(m.state.dwellers[1].state, "home");
  // A friend who never sleeps would be a wall: here the friend is there all the time.
  const friend = person(2, { home: ID + 1, ties: [tie(1, 5, { root: "house", what: "house" })] });
  const guarded = valley([cain(), abel(), friend], built);
  until(guarded, () => guarded.state.dwellers[0].state === "seeking" || guarded.state.now > YEAR, YEAR + 9);
  for (const e of told(guarded, "murder")) assert.ok(e.seen === 0, "only while the friend sleeps or is away");
});
test("a kind hand makes a grudge smaller, once a season, and can end a plan", () => {
  const m = valley([cain({ ties: [tie(1, BLOOD - 0.5)] }), abel()], built);
  m.use("care", { family: 0 });
  assert.equal(m.state.dwellers[0].aim, null);
  assert.equal(told(m, "stopped")[0].by, "care");
  const { worth } = m.state.dwellers[0].ties[0];
  pass(m, SOOTHE);
  m.use("care", { family: 0 });
  assert.equal(m.state.dwellers[0].ties[0].worth, worth);
});
test("a death that began with the favour of the god is also the fault of the god, and who saw it remembers", () => {
  const near = Array.from({ length: 3 }, (_, i) => person(2 + i, { home: ID + 1, faith: 1 }));
  const m = valley([cain(), abel(), ...near], built);
  until(m, () => told(m, "murder").length, 6 * YEAR);
  const [e] = told(m, "murder");
  const saw = m.state.dwellers.slice(2).filter((d) => d.ties?.some((t) => t.who === 0 && t.worth <= RIVAL));
  assert.ok(saw.length >= Math.min(1, e.seen));
  if (e.seen) {
    assert.equal(told(m, "blamed")[0].because, e.n);
    assert.ok(m.state.dwellers.slice(2).some((d) => d.faith < 1));
  }
});
test("they can forgive, and a mark of the god keeps who believes away", () => {
  const m = valley([person(0, { ties: [tie(1, -3)] }), person(1)]);
  pass(m, SEASON);
  until(m, () => told(m, "forgave").length || told(m, "quarrel").length, 4 * YEAR);
  const killer = person(1, { home: ID + 1, mark: { family: 5, life: 1, seen: true, n: 0 } });
  const g = valley([cain({ faith: 2, ties: [tie(1, -5, { root: "blood" })] }), killer], built);
  assert.equal(g.forbids("mark", { family: 0 }), "nobody");
  assert.equal(g.forbids("mark", { family: 1 }), null);
  assert.ok(g.use("mark", { family: 1 }));
  assert.equal(g.state.dwellers[0].aim, null);
  pass(g, SEASON);
  assert.deepEqual([told(g, "swears"), told(g, "murder")], [[], []]);
  assert.equal(g.forbids("mark", { family: 1 }), "nobody");
});
test("an heir takes half of what was between the two families", () => {
  const m = valley([person(0, { ties: [tie(1, -4)] }), person(1, { ends: 5 })]);
  pass(m, 10);
  const [t] = m.state.dwellers[0].ties;
  assert.deepEqual([t.life, t.worth], [2, -2]);
});
test("an age asks for one thing at a time, lasts a year at least, and both roads lead on", () => {
  const many = (faith) => Array.from({ length: GOALS[1].loved + 2 }, (_, i) => person(i, { faith }));
  for (const [faith, road] of [
    [3, "loved"],
    [-3, "feared"],
  ]) {
    const at = { society: { ...societyOf({}), age: 1, since: 0, way: "own" } };
    const m = valley(many(faith), { ...at, now: YEAR - SEASON });
    const wants = goal(m);
    assert.deepEqual([wants.age, wants.next, wants.road, wants.waits > 0], ["houses", "word", road, true]);
    assert.equal(wants.have, wants.need);
    pass(m, SEASON + 1);
    assert.equal(goal(m).age, "word");
    assert.equal(told(m, "age")[0].road, road);
  }
  assert.equal(goal(valley([], { society: { ...societyOf({}), age: 4 } })), null);
});
test("in the age of the word, who killed in front of others hears what the valley says", () => {
  const angry = (i) => person(i, { ties: [tie(0, -3, { root: "saw" })] });
  const m = valley([person(0, { mark: { family: 9, life: 1, seen: true, n: 0 } }), angry(1), angry(2), person(3)], {
    now: SEASON - 1,
    society: { ...societyOf({}), age: 2 },
  });
  pass(m, 2);
  assert.deepEqual([told(m, "exile")[0].go, m.state.dwellers[0].state], [2, "leaving"]);
});
test("an old save opens, nothing that was saved changes, and the same deeds give the same story", () => {
  const { society: _s, ...old } = begin(soul, SEED).save();
  const m = begin(soul, SEED, { start: renew(old, SEED) });
  assert.equal(goal(m).age, "garden");
  const play = (frozen) => {
    const v = begin(soul, 3);
    for (let i = 0; i < 1.2 * YEAR; i++) {
      if (frozen && i % 50 === 0) freeze(v.save());
      if (i % 95 === 0) v.use("care", { family: people(v.state)[0].family });
      v.second();
    }
    return v;
  };
  const [one, two] = [play(true), play(false)];
  assert.ok(chronicle(one).length > 2);
  assert.deepEqual(chronicle(one), chronicle(two));
  assert.ok(chronicle(one).length <= CHRONICLE);
});
test("everything that can happen has a sentence", () => {
  const name = naming(SEED);
  const e = {
    n: 1,
    at: 2 * SEASON,
    family: 0,
    life: 1,
    with: 1,
    withLife: 1,
    of: 2,
    ofLife: 1,
    many: 3,
    seen: 0,
    go: 3,
    stay: 1,
  };
  const kinds = [
    "envy", "quarrel", "theft", "fed", "forgave", "swears", "let go", "stopped", "attack", "murder", "blamed", "suspects",
    "marked", "exile", "pardon", "offering", "feast",
  ]; // biome-ignore format: a list
  const causes = ["favour", "room", "more", "creed", "quarrel", "side", "theft", "suspect", "saw", "blood", "hunger"];
  for (const what of kinds)
    for (const cause of causes) {
      const line = tells({ ...e, what, cause }, name);
      assert.ok(line.endsWith("."), `${what} ${cause}`);
      assert.doesNotMatch(line, /undefined|pessoa|gente/);
    }
  for (const age of Object.keys(AGE)) assert.match(tells({ what: "age", age, road: "loved" }, name), /^Começa a Idade/);
  assert.equal(when(e.at), "Ano 1, outono");
});
