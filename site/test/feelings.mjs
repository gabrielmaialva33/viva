// The abstract feelings: each one is there with its cause, and not there without it.
// node --test site/test/feelings.mjs (no kernel is needed: what the kernel would say is written here).
import assert from "node:assert/strict";
import { test } from "node:test";
import { company, FEELINGS, feelings } from "../assets/valley/feelings.js";
import { AWAY, FAVOURITE, SEASON, YEAR } from "../assets/valley/rules.js";
import { feels, felt, paired } from "../valley/words.js";

/** The middle of the third year, so that a season ago is still in the facts of this year. */
const NOW = 2.5 * YEAR;
const DAY = YEAR / 360;
const ago = (seconds) => NOW - seconds;
const good = { satiety: 1, energy: 1, rest: 1, pleasure: 0.5, habit: 0.3, activity: "awake" };
const bad = { ...good, pleasure: 0.1 };
/** What they are used to: a hard time, and a good one. */
const hard = { ...good, habit: 0.2 };
const well = { ...good, habit: 0.45 };

/** Someone in the house `family`, old enough to have a past and with nothing in it. */
const one = (family, more = {}) => ({
  family,
  life: 1,
  world: {},
  fears: null,
  side: 2,
  state: "home",
  home: family,
  roof: null,
  path: [],
  step: 0,
  comes: 0,
  ends: NOW + 2 * YEAR,
  ties: [],
  ...more,
});
/** Houses one step from each other. House 3 is far from all. */
const things = [
  [0, 5],
  [1, 5],
  [0, 6],
  [20, 5],
].map(([x, y], id) => ({ id, x, y, kind: "house" }));
const state = (dwellers, { facts = [], chronicle = [], ...more } = {}) => ({
  now: NOW,
  golden: null,
  things,
  dwellers,
  facts,
  society: { chronicle },
  ...more,
});
const tie = (who, worth, more = {}) => ({ who, life: 1, worth, what: "fed", root: "fed", since: 0, last: 0, ...more });
/** Ana is 0, Gil is 1, and Bia is 2. */
const names = (all) => all.map((f) => f.what);
const ask = (s, d = s.dwellers[0], view = good) => feelings(s, d, view);
const has = (what, s, view) => {
  const found = ask(s, s.dwellers[0], view).find((f) => f.what === what);
  assert.ok(found, `no ${what}: ${names(ask(s, s.dwellers[0], view))}`);
  assert.ok(found.strong > 0 && found.strong <= 1, `${what} is ${found.strong}`);
  assert.ok(FEELINGS.includes(what));
  // Each cause has its sentence, with a name where there is somebody.
  const text = feels(found, NOW).map((t) => (typeof t === "string" ? t : t.who === undefined ? "?" : "Ana"));
  assert.match(text.join(""), /^[A-ZÀ-Ú][^?]+\.$/);
  assert.doesNotMatch(text.join("") + felt(found), /undefined|null/);
  return found;
};
const hasNot = (what, s, view) =>
  assert.ok(!names(ask(s, s.dwellers[0], view)).includes(what), `${what} without a cause`);
const gil = { who: 1, life: 1 };
const bia = { who: 2, life: 1 };
const friends = { ties: [tie(2, 2)] };

test("nothing happened, and there is nothing to feel", () => {
  const s = state([one(0, { ...friends, comes: ago(DAY) }), one(1), one(2)]);
  assert.deepEqual(ask(s), []);
  assert.deepEqual(feelings(s, s.dwellers[0], undefined), []);
  assert.deepEqual(feelings(s, { ...s.dwellers[0], world: undefined }, good), []);
});

test("longing: who was theirs is gone for a season, and they are calm", () => {
  const lost = (at, cause = "left") => [{ n: 1, at, what: "lost", family: 1, life: 1, cause }];
  const mother = (at, more) =>
    state(
      [
        one(0, { ...friends, parent: 1, parentLife: 1, ...more }),
        one(1, { state: "dead", cause: "left", world: undefined }),
        one(2),
      ],
      { facts: lost(at) },
    );
  const f = has("longing", mother(ago(1.2 * SEASON)));
  assert.deepEqual(f.of, gil);
  assert.deepEqual(f.cause, { what: "left", at: ago(1.2 * SEASON) });
  hasNot("longing", mother(ago(2 * DAY)));
  hasNot("longing", mother(ago(1.2 * SEASON), { fears: { place: 2, left: 9 } }));
  hasNot("longing", mother(ago(1.2 * SEASON)), { ...good, satiety: 0.1 });
  // Who is still here is not missed, and who did them wrong is not either.
  hasNot("longing", state([one(0, { ...friends, parent: 1, parentLife: 1 }), one(1), one(2)]));
  const wrong = mother(ago(1.2 * SEASON));
  wrong.society.chronicle.push({
    n: 3,
    at: ago(2 * SEASON),
    what: "theft",
    family: 1,
    life: 1,
    with: 0,
    withLife: 1,
    many: 1,
  });
  hasNot("longing", wrong);
});

test("longing: a child, a friend who grew old, and who was killed on their side", () => {
  const at = ago(1.2 * SEASON);
  const child = state(
    [one(0, friends), one(1, { parent: 0, parentLife: 1, state: "dead", cause: "eaten", world: undefined }), one(2)],
    {
      facts: [{ n: 1, at, what: "lost", family: 1, life: 1, cause: "eaten" }],
    },
  );
  assert.deepEqual([has("longing", child).of, has("longing", child).cause.what], [gil, "eaten"]);
  const friend = state(
    [one(0, { ties: [tie(1, 2, { life: 2, since: ago(2 * YEAR) })] }), one(1, { life: 2 }), one(2)],
    {
      facts: [
        { n: 1, at, what: "died", family: 1, life: 1 },
        { n: 2, at, what: "born", family: 1, life: 2 },
      ],
    },
  );
  assert.deepEqual(has("longing", friend).of, gil);
  const blood = state(
    [
      one(0, { ties: [tie(2, -3, { root: "blood", n: 7 })] }),
      one(1, { state: "dead", cause: "murdered", world: undefined }),
      one(2),
    ],
    {
      chronicle: [{ n: 7, at, what: "murder", family: 2, life: 1, with: 1, withLife: 1 }],
      facts: [{ n: 1, at, what: "lost", family: 1, life: 1, cause: "murdered" }],
    },
  );
  const f = has("longing", blood);
  assert.deepEqual([f.of, f.cause.what, f.cause.n], [gil, "killed", 7]);
});

test("longing: somebody they liked died, while the valley remembers it", () => {
  const s = (ties) =>
    state([one(0, { ties }), one(1, { state: "dead", cause: "eaten", world: undefined }), one(2)], {
      facts: [{ n: 1, at: ago(20 * DAY), what: "lost", family: 1, life: 1, cause: "eaten" }],
    });
  assert.deepEqual(has("longing", s([tie(1, 0.3)])).of, gil);
  hasNot("longing", s([tie(1, -0.5)]));
  hasNot("longing", s([]));
});

test("longing for a partner begins when the grief is over", () => {
  const s = (until) =>
    state([
      one(0, { ...friends, heart: { life: 1, grief: { who: 1, life: 1, at: until - SEASON, until, cause: "died" } } }),
      one(1, { state: "dead", cause: "burned", world: undefined }),
      one(2),
    ]);
  const f = has("longing", s(ago(10)));
  assert.deepEqual([f.of, f.cause.what, f.cause.at], [gil, "died", ago(10) - SEASON]);
  hasNot("longing", s(NOW + 10));
});

test("nostalgia: the same, of somebody old", () => {
  const s = (ends) =>
    state([one(0, { ...friends, parent: 1, parentLife: 1, ends }), one(1, { life: 2 }), one(2)], {
      facts: [{ n: 1, at: ago(1.5 * SEASON), what: "died", family: 1, life: 1 }],
    });
  assert.deepEqual(has("nostalgia", s(NOW + 1)).of, gil);
  hasNot("longing", s(NOW + 1));
  hasNot("nostalgia", s(NOW + 2 * YEAR));
  has("longing", s(NOW + 2 * YEAR));
});

const murder = (at, more) => ({
  n: 7,
  at,
  what: "murder",
  family: 0,
  life: 1,
  with: 1,
  withLife: 1,
  cause: "theft",
  seen: false,
  ...more,
});
const killer = (at, more, others = {}) =>
  state(
    [
      one(0, { ...friends, mark: { family: 1, life: 1, at, seen: Boolean(more?.seen), n: 7 } }),
      one(1, { state: "dead", cause: "murdered", world: undefined }),
      one(2, { parent: 1, parentLife: 1, ...others }),
    ],
    { chronicle: [murder(at, more)] },
  );

test("guilt: they killed, and one of the other's people is near", () => {
  const f = has("guilt", killer(ago(50 * DAY)));
  assert.deepEqual([f.of, f.near, f.cause.what, f.cause.n], [gil, bia, "murder", 7]);
  hasNot("guilt", killer(ago(50 * DAY), {}, { home: 3 }));
  hasNot("guilt", killer(ago(50 * DAY), {}, { parent: undefined }));
  hasNot("guilt", killer(ago(1.1 * YEAR)));
  hasNot("guilt", state([one(0, friends), one(1), one(2, { parent: 1, parentLife: 1 })]));
});

const theft = (at, more) => ({
  n: 4,
  story: 4,
  at,
  what: "theft",
  family: 0,
  life: 1,
  with: 1,
  withLife: 1,
  many: 1,
  seen: false,
  ...more,
});
const thief = (fact, more) => state([one(0, { ...friends, ...more }), one(1), one(2)], { facts: fact ? [fact] : [] });

test("guilt: they stole from somebody who is near, and who is no rival", () => {
  const f = has("guilt", thief(theft(ago(5 * DAY))));
  assert.deepEqual([f.of, f.near, f.cause.what], [gil, gil, "theft"]);
  hasNot("guilt", thief(theft(ago(5 * DAY), { many: 0 })));
  hasNot("guilt", thief(theft(ago(5 * DAY)), { ties: [tie(1, -2)] }));
  hasNot("guilt", thief(theft(ago(5 * DAY)), { home: 3 }));
  hasNot("guilt", thief(null));
});

test("shame: somebody saw it, from a few days after until the season turns", () => {
  const seen = thief(theft(ago(5 * DAY), { seen: true }));
  assert.equal(has("shame", seen).cause.what, "theft");
  const killed = killer(ago(5 * DAY), { seen: true }, { ties: [tie(0, -3, { n: 7, root: "saw" })] });
  const f = has("shame", killed);
  assert.deepEqual([f.of, f.victim], [bia, gil]);
  hasNot("shame", thief(theft(ago(5 * DAY))));
  hasNot("shame", thief(theft(ago(DAY), { seen: true })));
  hasNot("shame", thief(theft(ago(SEASON), { seen: true })));
});

test("empty: they have the revenge that they swore, and it gave nothing back", () => {
  const f = has("empty", killer(ago(9 * DAY), { revenge: true }));
  assert.deepEqual([f.of, f.cause.what], [gil, "revenge"]);
  hasNot("empty", killer(ago(9 * DAY)));
  hasNot("empty", killer(ago(DAY), { revenge: true }));
});

const fed = (from, to, at) => ({ n: 2, story: 2, at, what: "fed", family: from, life: 1, with: to, withLife: 1 });
const meal = (fact, more) => state([one(0, { ...friends, ...more }), one(1), one(2)], { facts: fact ? [fact] : [] });

test("gratitude: somebody fed them or sat beside them, and the day is good", () => {
  const f = has("gratitude", meal(fed(1, 0, ago(9 * DAY))));
  assert.deepEqual([f.of, f.cause.what], [gil, "fed"]);
  hasNot("gratitude", meal(fed(1, 0, ago(9 * DAY))), bad);
  hasNot("gratitude", meal(fed(1, 0, ago(1.1 * SEASON))));
  hasNot("gratitude", meal(fed(0, 1, ago(9 * DAY))));
  const sat = has("gratitude", meal(null, { heart: { life: 1, helped: { who: 1, life: 1, at: ago(DAY) } } }));
  assert.deepEqual([sat.of, sat.cause.what], [gil, "helped"]);
  hasNot("gratitude", meal(null, { heart: { life: 9, helped: { who: 1, life: 1, at: ago(DAY) } } }));
});

test("gratitude: who did them wrong, or who they wronged, let it go", () => {
  const f = has(
    "gratitude",
    meal({ n: 3, story: 3, at: ago(9 * DAY), what: "forgave", family: 1, life: 1, with: 0, withLife: 1 }),
  );
  assert.deepEqual([f.of, f.cause.what], [gil, "forgave"]);
});

test("gratitude: they lost a fear under the roof of the god, and first they breathe", () => {
  const s = (at, more) =>
    state([one(0, { ...friends, faith: 1, deed: { what: "roof" }, ...more }), one(1), one(2)], {
      facts: [{ n: 1, at, what: "healed", family: 0, life: 1 }],
    });
  const f = has("gratitude", s(ago(9 * DAY)));
  assert.deepEqual([f.of, f.cause.what], [null, "roof"]);
  hasNot("relief", s(ago(9 * DAY)));
  has("relief", s(ago(2 * DAY)));
  hasNot("gratitude", s(ago(2 * DAY)));
  hasNot("gratitude", s(ago(30 * DAY)));
  hasNot("gratitude", s(ago(9 * DAY), { deed: { what: "care" } }));
  hasNot("gratitude", s(ago(9 * DAY), { faith: -1 }));
});

test("pride: a child sprouted from them, or they are the only one with a gift", () => {
  const s = (at, more) =>
    state([one(0, friends), one(1, { parent: 0, parentLife: 1, ...more }), one(2)], {
      facts: [{ n: 1, at, what: "bud", family: 1, life: 1, parent: 0, parentLife: 1 }],
    });
  const f = has("pride", s(ago(9 * DAY)));
  assert.deepEqual([f.of, f.cause.what], [gil, "child"]);
  hasNot("pride", s(ago(30 * DAY)));
  hasNot("pride", s(ago(9 * DAY), { state: "dead", world: undefined }));
  const gift = { favours: { many: 1, turn: Math.floor(NOW / SEASON) } };
  const only = (other) => state([one(0, { ...friends, ...gift }), one(1, other), one(2)]);
  assert.equal(has("pride", only({})).cause.what, "only");
  hasNot("pride", only(gift));
});

test("pride: they shared, or the apples came to them", () => {
  const f = has("pride", meal(fed(0, 1, ago(9 * DAY))));
  assert.deepEqual([f.of, f.cause.what], [gil, "shared"]);
  hasNot("pride", meal(fed(0, 1, ago(9 * DAY))), bad);
  hasNot("pride", meal(fed(1, 0, ago(9 * DAY))));
  const turn = Math.floor(NOW / SEASON);
  const apple = has("pride", meal(null, { favours: { many: FAVOURITE, turn } }));
  assert.deepEqual([apple.of, apple.cause.what], [null, "chosen"]);
  hasNot("pride", meal(null, { favours: { many: FAVOURITE, turn: turn - 1 } }));
});

test("jealousy: the best friend lives with somebody they like more", () => {
  const s = (third, back = 1) =>
    state([one(0, { ties: [tie(1, 2)] }), one(1, { ties: [tie(0, back), ...third] }), one(2, { home: 1 })]);
  const f = has("jealousy", s([tie(2, 2)]));
  assert.deepEqual([f.of, f.third], [gil, bia]);
  hasNot("jealousy", s([]));
  hasNot("jealousy", s([tie(2, 2)], 3));
});

test("jealousy: the partner likes somebody else more, wherever they live", () => {
  const pair = (who) => ({ life: 1, partner: { who, life: 1, since: 0 } });
  const s = (third, worth = 2) =>
    state([one(0, { heart: pair(1) }), one(1, { home: 0, heart: pair(0), ties: [tie(0, worth), ...third] }), one(2)]);
  const f = has("jealousy", s([tie(2, 3)]));
  assert.deepEqual([f.of, f.third, f.cause.home], [gil, bia, false]);
  hasNot("jealousy", s([tie(2, 3)], 4));
  hasNot("jealousy", s([]));
});

test("lonely: two seasons here, and nobody", () => {
  const s = (more) => state([one(0, more), one(1)]);
  assert.equal(has("lonely", s({}), hard).of, null);
  hasNot("lonely", s({}), well);
  hasNot("lonely", s({ ties: [tie(1, 0.5)] }), hard);
  hasNot("lonely", s({ comes: ago(SEASON) }), hard);
  hasNot("lonely", state([one(0)]), hard);
  // Somebody under the same roof, or a child, is somebody.
  hasNot("lonely", state([one(0), one(1, { home: 0 })]), hard);
  hasNot("lonely", state([one(0), one(1, { parent: 0, parentLife: 1 })]), hard);
});

test("bored: nothing is missing, and nothing happened to them for a season", () => {
  const s = (facts = [], more) => state([one(0, { ...friends, ...more }), one(1), one(2)], { facts });
  has("bored", s(), well);
  has("bored", s([{ n: 1, at: ago(9), what: "sets out", family: 0, life: 1 }]), well);
  hasNot("bored", s([{ n: 1, at: ago(9), what: "bud", family: 2, life: 1, with: 0 }]), well);
  hasNot("bored", s([{ n: 1, at: ago(9), what: "hurt", family: 0, life: 1 }]), well);
  hasNot("bored", s([], { asks: { what: "apple", side: 2, since: ago(9) } }), well);
  hasNot("bored", s(), { ...well, satiety: 0.3 });
  hasNot("bored", s(), hard);
  // Nobody can say it in the first season of a year: the year before is not written any more.
  hasNot("bored", { ...s(), now: 2 * YEAR + 9 }, well);
});

test("hope: a prayer was answered, and they like who answered", () => {
  const s = (facts, faith = 2) => state([one(0, { ...friends, faith }), one(1), one(2)], { facts });
  const answered = { n: 1, at: ago(9 * DAY), what: "answered", family: 0, life: 1, asked: "rain" };
  const f = has("hope", s([answered]));
  assert.deepEqual([f.of, f.cause.asked], [null, "rain"]);
  // To move the clouds is a miracle: first they stare, and then they hope.
  const rain = s([{ ...answered, at: ago(2 * DAY) }]);
  assert.equal(has("awe", rain).cause.what, "rain");
  hasNot("hope", rain);
  hasNot("awe", s([{ ...answered, at: ago(2 * DAY), asked: "apple" }]));
  has("hope", s([{ ...answered, at: ago(2 * DAY), asked: "apple" }]));
  hasNot("hope", s([]));
  hasNot("hope", s([answered], -2));
  hasNot("hope", s([{ ...answered, at: ago(SEASON) }]));
  hasNot("hope", s([{ ...answered, family: 1 }]));
});

test("awe: the flower of peace opened, or they saw the god save somebody", () => {
  const s = (more, facts = [], golden = null) =>
    state([one(0, { ...friends, ...more }), one(1), one(2)], { facts, golden });
  const opened = [{ n: 1, at: ago(2 * DAY), what: "golden", on: true }];
  assert.equal(has("awe", s({}, opened, NOW + 9)).cause.what, "flower");
  hasNot("awe", s({}, opened));
  const saw = { deed: { what: "saw saved", family: 1, life: 1 }, faith: 1 };
  assert.deepEqual(has("awe", s(saw)).of, gil);
  hasNot("awe", s({ ...saw, faith: -1 }));
  hasNot("awe", s({ deed: { what: "saw care", family: 1, life: 1 }, faith: 1 }));
});

test("forsaken: a prayer with no answer, or an apple that does not come any more", () => {
  const s = (more) => state([one(0, { ...friends, ...more }), one(1), one(2)]);
  const f = has("forsaken", s({ asks: { what: "roof", side: 2, since: ago(0.6 * SEASON) } }));
  assert.deepEqual([f.cause.what, f.cause.asked], ["silence", "roof"]);
  hasNot("forsaken", s({ asks: { what: "roof", side: 2, since: ago(DAY) } }));
  hasNot("forsaken", s({}));
  assert.equal(has("forsaken", s({ waits: true, soothed: ago(AWAY + 1) })).cause.what, "waits");
  hasNot("forsaken", s({ waits: true, soothed: ago(DAY) }));
});

test("relief: the danger went away", () => {
  const s = (what, at, more) =>
    state([one(0, { ...friends, ...more }), one(1), one(2)], { facts: [{ n: 1, at, what, family: 0, life: 1 }] });
  for (const what of ["dodged", "cracked", "healed"])
    assert.equal(has("relief", s(what, ago(3 * DAY))).cause.what, what);
  hasNot("relief", s("dodged", ago(30 * DAY)));
  hasNot("relief", s("healed", ago(3 * DAY), { fears: { place: 2, left: 9 } }));
  hasNot("relief", s("hurt", ago(3 * DAY)));
});

test("at most two, the strongest first, and nothing is changed", () => {
  const s = state([one(0, { faith: 2, waits: true, soothed: ago(AWAY + 1) }), one(1), one(2)], {
    facts: [fed(1, 0, ago(DAY)), fed(0, 2, ago(DAY)), { n: 1, at: ago(DAY), what: "dodged", family: 0, life: 1 }],
  });
  const before = JSON.stringify(s);
  const all = ask(s);
  assert.equal(all.length, 2);
  assert.ok(all[0].strong >= all[1].strong);
  assert.equal(JSON.stringify(s), before);
  assert.equal(ask(s), all, "the second time in the same second is the same list");
  assert.ok(Object.isFrozen(all));
});

test("who is with them, who they are in grief for, and why they watch their door", () => {
  const nobody = { partner: null, grief: null, wary: null };
  const of = (more, others = {}) => {
    const back = { life: 1, partner: { who: 0, life: 1, since: 0 } };
    const s = state([one(0, more), one(1, { heart: back, ...others }), one(2)]);
    return company(s, s.dwellers[0]);
  };
  assert.deepEqual(of({}), nobody);
  const heart = { life: 1, partner: { who: 1, life: 1, since: 0 } };
  assert.deepEqual(of({ heart }).partner, gil);
  assert.deepEqual(of({ heart }, { heart: undefined }), nobody);
  assert.deepEqual(of({ heart: { ...heart, life: 2 } }), nobody);
  assert.deepEqual(of({ heart }, { life: 2 }), nobody);
  const grief = { who: 1, life: 1, at: ago(9), until: NOW + 9, cause: "died" };
  assert.equal(of({ heart: { life: 1, grief } }).grief, grief);
  assert.deepEqual(of({ heart: { life: 1, grief: { ...grief, until: NOW } } }), nobody);
  const doors = (until) => ({
    life: 1,
    west: { risk: 1, of: 1, ofLife: 1, to: 2, toLife: 1, cause: "theft" },
    watch: { side: "west", until, who: 1, life: 1 },
  });
  const { wary } = of({ doors: doors(NOW + 9) });
  assert.deepEqual(wary, { of: gil, to: bia, cause: "theft" });
  assert.deepEqual(of({ doors: doors(NOW) }), nobody);
  assert.equal(paired({ ...nobody, wary }, NOW).length, 1);
});

test("the dead and who is not here yet feel nothing", () => {
  for (const where of ["dead", "coming", "arriving"])
    assert.deepEqual(ask(state([one(0, { state: where }), one(1)])), []);
});
