// What comes after the third year, and what those who hate the god do together: node --test site/test/middle.mjs, after
// gleam build in site/live.
import assert from "node:assert/strict";
import { test } from "node:test";
import { broken } from "../assets/valley/check.js";
import { feud } from "../assets/valley/feud.js";
import { plague } from "../assets/valley/plague.js";
import { revolt } from "../assets/valley/revolt.js";
import { FEUD, FLEES, HANDS, LISTEN, PICKS, SEASON } from "../assets/valley/rules.js";
import { trials } from "../assets/valley/trials.js";
import { begin } from "../assets/valley/valley.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";

const AWAKE = { activity: "awake", pleasure: 1, habit: 0 };
const one = (family, more) => ({ family, life: 1, state: "home", faith: 1, home: 1, world: AWAKE, ties: [], ...more });
/** A small valley that is made up, with what the three of them ask of the real one. */
function valley({ turn, dwellers = [], things = [], left = 5, makes }) {
  const told = [];
  const m = {
    state: { now: turn * SEASON, dwellers, things, society: { age: 2, way: "own" }, given: 0 },
    soul: { look: (world) => world },
    told,
    isHere: (d) => !["dead", "coming"].includes(d.state),
    where: () => ({ x: 0, y: 0 }),
    at: (x, y) => m.state.things.find((t) => t.x === x && t.y === y) ?? null,
    change: (id, more) => {
      m.state.things = m.state.things.map((t) => (t.id === id ? { ...t, ...more } : t));
    },
    fells: (id) => m.change(id, { kind: "gone", x: -9, y: -9, sick: undefined }),
    leave: (d) => Object.assign(d, { state: "leaving" }),
    hides: (d) => Boolean(Object.assign(d, { state: "hiding" })),
    calls: () => true,
    apples: () => ({ all: 5, left: left - m.state.given }),
    gives: (n) => {
      m.state.given += n;
    },
    judge: (d, by, deed) => Object.assign(d, { faith: d.faith + by, deed }),
    feel: (d, o, by, what) => d !== o && d.ties.push({ who: o.family, life: o.life, worth: by, what }),
    record: (what, d, o, more) => told.push({ what, family: d?.family, with: o?.family, ...more }) - 1,
  };
  const t = trials(m, makes);
  return { m, t, told, next: () => ((m.state.now += SEASON), t.season()) };
}
const tree = (id, x, y = 0) => ({ id, kind: "tree", grown: true, x, y });
const house = (id, x, y = 0) => ({ id, kind: "house", x, y });

test("those who hate whisper first, and a season later they pull down the altar or leave together", () => {
  const hate = () => Array.from({ length: 6 }, (_, i) => one(i, { faith: -3 }));
  const a = valley({
    turn: 9,
    dwellers: [...hate(), one(6), one(7)],
    makes: { revolt },
    things: [{ id: 1, kind: "altar", x: 3, y: 3 }],
  });
  a.t.season();
  assert.deepEqual(
    a.told.map((e) => e.what),
    ["plots"],
    "nothing happens without a season to change it",
  );
  assert.ok(a.m.state.things.some((t) => t.kind === "altar"));
  a.next();
  assert.deepEqual(
    a.told.map((e) => e.what),
    ["plots", "torn"],
  );
  assert.ok(!a.m.state.things.some((t) => t.kind === "altar"));
  a.next();
  a.next();
  assert.equal(a.told.at(-1).what, "fled");
  const gone = a.m.state.dwellers.filter((d) => d.state === "leaving");
  assert.equal(gone.length, FLEES, "not all of them at once");
  assert.ok(gone.every((d) => d.faith < 0));
});

test("who is calmed stays, and a few who hate do nothing", () => {
  const few = valley({ turn: 9, dwellers: [one(0, { faith: -3 }), one(1, { faith: -3 }), one(2)], makes: { revolt } });
  few.t.season();
  few.next();
  assert.deepEqual(few.told, []);
  const all = Array.from({ length: 5 }, (_, i) => one(i, { faith: -3 }));
  const calm = valley({ turn: 9, dwellers: all, makes: { revolt } });
  calm.t.season();
  for (const d of calm.m.state.dwellers.slice(0, 3)) d.faith = 0;
  calm.next();
  calm.next();
  assert.deepEqual(
    calm.told.map((e) => e.what),
    ["plots", "calmed"],
  );
});

test("while they whisper, a death by the hand makes them and their friends hide", () => {
  const friend = one(8, { faith: 1 });
  const all = Array.from({ length: 5 }, (_, i) => one(i, { faith: -3 }));
  all[1].ties = [{ who: 8, life: 1, worth: 2 }];
  const v = valley({ turn: 9, dwellers: [...all, friend, one(9)], makes: { revolt } });
  v.t.of.revolt.dies(all[0], "hand");
  assert.equal(friend.state, "home", "not before they whisper");
  v.t.season();
  v.t.of.revolt.dies(all[0], undefined);
  assert.equal(friend.state, "home", "nor for a death that is not of the hand");
  v.t.of.revolt.dies(all[0], "hand");
  assert.equal(friend.state, "hiding");
  assert.equal(v.m.state.dwellers.at(-1).state, "home", "who has nobody among them is not warned");
});

test("a sick tree passes it on, and hands, pulling it out or the cold end it", () => {
  const start = (more) =>
    valley({ turn: 13, things: [tree(1, 0), tree(2, 2), tree(3, 4), tree(4, 20)], makes: { plague }, ...more });
  const sick = (v) => v.m.state.things.filter((t) => t.sick).length;
  const cold = start();
  cold.t.season();
  assert.equal(cold.t.question().many, 1);
  cold.m.state.now += Math.floor(SEASON / 2);
  cold.t.second();
  assert.equal(sick(cold), 2);
  cold.m.state.now = 13 * SEASON;
  cold.next();
  assert.equal(sick(cold), 3, "the one far away is safe");
  cold.next();
  assert.equal(sick(cold), 0);
  assert.equal(cold.m.state.things.filter((t) => t.grown).length, 1);
  assert.deepEqual([cold.told[0].how, cold.told[0].many], ["cold", 3]);

  const cut = start();
  cut.t.season();
  cut.t.answer("cut");
  assert.equal(cut.t.question(), null);
  assert.equal(cut.m.state.things.filter((t) => t.kind === "tree").length, 3);

  const hands = start({ dwellers: [one(0, { faith: -3 }), ...Array.from({ length: HANDS }, (_, i) => one(i + 1))] });
  hands.t.season();
  hands.t.answer("ask");
  hands.m.state.now += 10 - (hands.m.state.now % 10);
  hands.t.second();
  assert.deepEqual(hands.told, [], "they are not there yet");
  hands.m.state.now += Math.ceil(PICKS / LISTEN) * LISTEN;
  hands.t.second();
  assert.equal(hands.told[0].how, "hands");
  assert.equal(sick(hands), 0);
  assert.equal(hands.m.state.things.filter((t) => t.grown).length, 4);
  const nobody = start({ dwellers: Array.from({ length: 5 }, (_, i) => one(i, { faith: 0 })) });
  nobody.t.season();
  nobody.t.answer("ask");
  nobody.m.state.now += 10 - (nobody.m.state.now % 10);
  nobody.t.second();
  assert.equal(sick(nobody), 1, "who does not trust does not go");
});

test("one tree alone gets sick too, and not two summers in a row", () => {
  const v = valley({ turn: 13, things: [tree(1, 0)], makes: { plague } });
  v.t.season();
  assert.equal(v.t.question().next, 0);
  v.t.answer("none");
  v.next();
  v.next();
  v.m.change(1, { grown: true });
  v.next();
  v.next();
  assert.equal(v.t.question(), null);
  for (let i = 0; i < 4; i++) v.next();
  assert.equal(v.t.question()?.what, "plague");
});

test("two houses and one tree: it is given, shared or left, and each way has its price", () => {
  const start = (more) =>
    valley({
      turn: 15,
      things: [tree(1, 0), house(2, 1), house(3, -2)],
      dwellers: [one(0, { home: 2 }), one(1, { home: 2 }), one(2, { home: 3 })],
      makes: { feud },
      ...more,
    });
  const given = start();
  given.t.season();
  given.t.answer("give", { who: 0, life: 1 });
  assert.deepEqual(
    given.m.state.dwellers.map((d) => d.faith),
    [2, 1, 0],
  );
  assert.equal(given.m.state.dwellers[2].ties[0].worth, FEUD.taken);

  const shared = start();
  shared.t.season();
  shared.t.answer("share");
  assert.equal(shared.m.state.given, 2);
  assert.ok(shared.m.state.dwellers.every((d) => d.ties[0].worth === FEUD.shared));
  const refused = start({ dwellers: [one(0, { home: 2, faith: 0 }), one(2, { home: 3 })] });
  refused.t.season();
  refused.t.answer("share");
  assert.equal(refused.m.state.given, 0, "no apple is lost");
  assert.equal(refused.t.question().answer, null);
  assert.deepEqual(
    refused.t.question().refused.map((r) => r.why),
    ["trust"],
  );
  assert.equal(start({ left: 1 }).t.forbids("share"), "unknown");
  const poor = start({ left: 1 });
  poor.t.season();
  assert.equal(poor.t.forbids("share"), "apples");

  const left = start();
  left.t.season();
  left.next();
  assert.ok(left.m.state.dwellers.every((d) => d.ties[0].worth === FEUD.left));
  for (let i = 0; i < 4; i++) left.next();
  assert.equal(left.t.question(), null, "the same tree is not asked about twice");
});

test("a real valley keeps them in what is saved, and a sick tree gives no apple", () => {
  const m = begin(soul, 52);
  m.state.things = [...m.state.things, { ...tree(m.state.things.length, 5, 5), at: 0 }];
  const { all } = m.apples();
  m.state.things = m.state.things.map((t) => (t.kind === "tree" ? { ...t, sick: true } : t));
  assert.equal(m.apples().all, all - 1);
  assert.equal(broken({ ...m.state, trials: { open: null, plots: 9, feuds: [3] } }), broken(m.state));
  assert.ok(broken({ ...m.state, trials: { open: null, feuds: "x" } }));
  assert.ok(broken({ ...m.state, trials: { open: { what: "plague", turn: 1 } } }));
});
