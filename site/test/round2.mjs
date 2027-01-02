// What the second gamer asked for: numbers that explain themselves, a warning before the hunger, whom the player goes along
// with, what the year says to who killed, and tips that end. node --test site/test/round2.mjs, after gleam build in site/live.
import assert from "node:assert/strict";
import { test } from "node:test";
import { THORNS } from "../assets/places.js";
import { broken } from "../assets/valley/check.js";
import { island } from "../assets/valley/map.js";
import { AGES, BASKET, BASKETS, GENES, REACH, SEASON, YEAR } from "../assets/valley/rules.js";
import { chronicle, societyOf } from "../assets/valley/society.js";
import { begin, first, tally } from "../assets/valley/valley.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";
import { gathered, tells } from "../valley/chronicle.js";
import { judges } from "../valley/report.js";
import { MOST, RESTS, STAYS, tips } from "../valley/tips.js";
import { advice, meanings } from "../valley/words.js";

const SEED = 52;
const map = island(SEED);
const { home } = map;
const start = first(soul, SEED);
const none = Object.fromEntries(GENES.map((g) => [g, 0]));
const clear = [{ id: 0, x: home.x, y: home.y, from: 1e7, to: 1e7 + 9, wide: 3, moved: 0 }];
const calm = Array.from({ length: 4 }, (_, n) => {
  let world = soul.new$(700 + n);
  for (let i = 0; i < 60; i++) world = soul.second(world, true, true);
  return world;
});
const viva = (family, more = {}) => ({
  ...{ family, life: 1, genes: none, world: calm[family % 4], fears: null, side: 2, state: "home", home: null },
  ...{ roof: null, path: [], step: 0, wait: 0, comes: 0, ends: 1e7, has: 3, faith: 2, ...more },
});
const valley = (dwellers, more = {}) =>
  begin(soul, SEED, { start: { ...start, clouds: clear, fires: [], marks: [], dwellers, seeds: 500, ...more } });
const name = (f) => ["Gil", "Maya", "Iara", "Bento"][f];

const free = () => {
  const m = valley([]);
  for (let y = 0; y < 80; y++)
    for (let x = 0; x < 80; x++) if (map.side(x, y) === THORNS && !m.refusal("roof", x, y)) return { x, y };
};

test("a roof of the thorns is bare until a grown apple tree stands near it", () => {
  const m = valley([viva(0)]);
  const at = free();
  assert.ok(m.build("roof", at.x, at.y));
  const roof = m.state.things.find((t) => t.kind === "roof" && t.x === at.x && t.y === at.y);
  assert.equal(m.barren(roof), true);
  const tree = { id: 99, kind: "tree", x: at.x + 1, y: at.y, at: 0, grown: false };
  const beside = (more) =>
    valley([viva(0)], {
      things: [
        ...start.things,
        { ...roof, id: start.things.length },
        { ...tree, id: start.things.length + 1, ...more },
      ],
    });
  const bare = (v) => v.barren(v.state.things[start.things.length]);
  assert.equal(bare(beside({})), true, "a tree that did not grow feeds nobody");
  assert.equal(bare(beside({ grown: true })), false);
  assert.equal(bare(beside({ grown: true, x: at.x + REACH + 1 })), true, "and it must be near");
  assert.equal(m.barren({ kind: "roof", x: home.x, y: home.y }), false, "there is food in the middle");
});

test("the player is told before somebody goes hungry there", () => {
  const roof = start.things.find((t) => t.kind === "roof" && map.side(t.x, t.y) === THORNS);
  const say = (state, at) =>
    advice(valley([viva(1, { state, roof: at })]), { held: null, tool: "hand", lifted: true, room: true }, name);
  assert.match(say("going", roof.id), /^Maya vai para um teto dos espinhos, e lá não há comida/);
  assert.match(say("inside", roof.id), /^Maya está em um teto dos espinhos/);
  assert.doesNotMatch(say("home", null), /espinhos, e lá/);
});

test("whom the player goes along with is kept, moves nobody, and is let in only when whole", () => {
  const m = valley([viva(0), viva(1)]);
  const before = m.state;
  m.follows([]);
  assert.equal(m.state, before, "nothing changed");
  m.follows([[1, 1]]);
  assert.deepEqual(m.state.dear, [[1, 1]]);
  const other = valley([viva(0), viva(1)]);
  for (let i = 0; i < 400; i++) {
    m.second();
    other.second();
  }
  const { dear: _, ...rest } = m.state;
  assert.deepEqual(JSON.parse(JSON.stringify(rest)), JSON.parse(JSON.stringify(other.state)), "no rule reads it");
  const save = { ...m.state };
  assert.equal(broken({ ...save, dear: undefined }, map), broken(save, map));
  assert.equal(broken({ ...save, dear: [[1, "x"]] }, map), "dear");
  assert.equal(broken({ ...save, dear: "all" }, map), "dear");
});

test("the altar names first who the player went along with, whoever is missed more", () => {
  const dead = (family, worth, dear) => ({
    ...viva(family),
    ...{ state: "dead", cause: "eaten", world: null, ends: null },
    gone: {
      at: 3 * YEAR + SEASON,
      by: [{ who: 0, life: 1, worth }],
      ties: [],
      world: calm[family],
      ...(dear && { dear }),
    },
  });
  const now = 3 * YEAR + 2 * SEASON - 1;
  const ask = (...more) => {
    const m = begin(soul, SEED, {
      start: {
        ...{ ...start, clouds: clear, fires: [], marks: [], now, seeds: 500 },
        dwellers: [viva(0), dead(1, 9), dead(2, 8), dead(3, 1, ...more)],
        things: [...start.things, { id: start.things.length, kind: "altar", x: home.x + 4, y: home.y + 4, at: 0 }],
        society: { ...societyOf({}), age: AGES.indexOf("altar"), way: "own", store: 0, since: now },
      },
    });
    for (let i = 0; i < 3; i++) m.second();
    return m.question().names.map((n) => [n.who, Boolean(n.dear)]);
  };
  assert.deepEqual(ask(), [
    [1, false],
    [2, false],
  ]);
  assert.deepEqual(ask(true), [
    [3, true],
    [1, false],
  ]);
});

test("the year counts who saw the god kill, and says so only to who did", () => {
  const m = valley([viva(0), viva(1), viva(2)]);
  m.second();
  assert.equal(judges(tally(m.state)), "");
  m.use("rock", { family: 0 });
  m.second();
  const { slain, saw } = tally(m.state);
  assert.ok(slain > 0);
  assert.ok(saw > 0 && saw <= 3, "each one counts once");
  assert.match(judges({ slain: 1, saw: 1, feared: 0 }), /^Você matou uma viva neste ano\. Uma viu/);
  assert.match(judges({ slain: 3, saw: 5, feared: 4 }), /matou 3 vivas.*5 viram.*4 temiam ou odiavam/);
  assert.match(judges({ slain: 2, saw: 0 }), /nenhuma outra viu/);
  assert.equal(judges({ slain: 2 }), "Você matou 2 vivas neste ano.", "a year of an older save did not count it");
});

test("the numbers over the valley explain themselves", () => {
  const twin = valley([viva(0), viva(1)]);
  const { state } = valley(Array.from({ length: 12 }, (_, i) => viva(i)));
  const m = { state, food: () => 24, living: () => 12 };
  const [food, alone] = meanings(m, twin);
  assert.equal(food, "Comida para 24 vivas, e são 12: cabem mais 12.");
  assert.match(alone, /^Sem você: \d de 2 em paz/);
  assert.match(
    meanings({ state, food: () => 24, living: () => 26 }, twin)[0],
    /e são 26, com 14 a caminho: falta para 2\.$/,
  );
  assert.match(meanings({ state, food: () => 24, living: () => 24 }, twin)[0], /não cabe mais nenhuma\.$/);
});

test("a tip stays, rests, and ends; what is still missing only rests", () => {
  let now = 0;
  let kept = null;
  const open = () => tips({ read: () => kept, write: (text) => (kept = text), now: () => now });
  const tip = open();
  for (let i = 0; i < MOST; i++) {
    assert.equal(tip("a", "A"), "A");
    now += STAYS - 1;
    assert.equal(tip("a", "A"), "A", "it stays long enough to be read");
    now += 1;
    assert.equal(tip("a", "A"), null);
    assert.equal(tip("b", "B", Number.POSITIVE_INFINITY), "B", "and gives the place to another");
    now += RESTS;
  }
  now += STAYS;
  assert.equal(tip("a", "A"), null, "it was given enough");
  assert.equal(open()("a", "A"), null, "and that holds after the page opens again");
  assert.equal(tip("b", "B", Number.POSITIVE_INFINITY), "B");
  kept = "not ours";
  assert.equal(open()("a", "A"), "A");
});

test("care is an apple of a basket: it ends, fills again with the season, and each grown tree gives one more", () => {
  const m = valley(Array.from({ length: 8 }, (_, i) => viva(i)));
  assert.deepEqual(m.apples(), { all: BASKET, left: BASKET });
  for (let i = 0; i < BASKET; i++) assert.ok(m.use("care", { family: i }));
  assert.equal(m.forbids("care", { family: 7 }), "apples");
  assert.equal(m.use("care", { family: 7 }), false);
  const kept = m.save();
  assert.equal(broken(kept, map), null);
  assert.equal(broken({ ...kept, given: { season: 0, many: "x" } }, map), "given");
  do m.second();
  while (m.state.now % SEASON);
  assert.equal(m.apples().left, BASKET, "what was left is not kept, and a new season has all of it");
  const grove = (n) =>
    Array.from({ length: n }, (_, i) => ({
      id: start.things.length + i,
      kind: "tree",
      x: 1 + i,
      y: 1,
      at: 0,
      grown: true,
    }));
  assert.equal(valley([viva(0)], { things: [...start.things, ...grove(2)] }).apples().all, BASKET + 2);
  assert.equal(valley([viva(0)], { things: [...start.things, ...grove(20)] }).apples().all, BASKETS);
  assert.equal(valley([viva(0)], { things: [...start.things, { ...grove(1)[0], grown: false }] }).apples().all, BASKET);
});

test("the chronicle has what the hand did: who it killed and who saw, what it broke, and the fire", () => {
  const m = valley([viva(0), viva(1), viva(2)]);
  m.use("rock", { family: 0 });
  const say = (what) =>
    chronicle(m)
      .filter((e) => e.what === what)
      .map((e) => tells(e, name));
  assert.match(say("died")[0], /^Você matou Gil, que morreu debaixo de uma pedra\. (Uma viva viu|2 vivas viram)\.$/);
  const house = (() => {
    for (let y = 0; y < 80; y++) for (let x = 0; x < 80; x++) if (!m.refusal("house", x, y)) return { x, y };
  })();
  assert.ok(m.build("house", house.x, house.y));
  m.use("rock", house);
  assert.deepEqual(say("wrecks"), ["A sua mão destruiu uma casa."]);
  const field = { x: house.x, y: house.y };
  for (let i = 0; i < 2; i++) {
    if (!m.forbids("fire", field)) m.use("fire", field);
    for (let s = 0; s < 60; s++) m.second();
  }
  assert.equal(say("torched").length, 1, "once in a season is enough");
});

test("the same quarrel all the year is one line, and the rest stays", () => {
  const e = (n, what, cause, more) => ({
    n,
    what,
    cause,
    family: 0,
    life: 1,
    with: 1,
    withLife: 1,
    at: n * 10,
    ...more,
  });
  const all = [
    e(0, "envy", "room"),
    e(1, "quarrel", "room", { times: 3 }),
    e(2, "died", "eaten"),
    e(3, "envy", "room"),
    e(4, "envy", "theft"),
    e(5, "envy", "room", { at: YEAR + 1 }),
  ];
  const rows = gathered(all);
  assert.deepEqual(
    rows.map((r) => r.n ?? r.text),
    [5, 4, "5 brigas no ano pelo último lugar no teto.", 2],
  );
  assert.deepEqual(
    rows[2].rows.map((o) => o.n),
    [3, 1, 0],
  );
});
