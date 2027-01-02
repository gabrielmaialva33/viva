// What they are to each other when nobody fights: a face that is read, two who choose, a child of two, an empty place, and
// a door kept against a side. With real souls: node --test site/test/bonds.mjs (after `gleam build` in site/live).
import assert from "node:assert/strict";
import { test } from "node:test";
import {
  bonds,
  griefOf,
  guard,
  influence,
  keepsDoor,
  partnerOf,
  related,
  sign,
  waryOf,
} from "../assets/valley/bonds.js";
import {
  ASKS,
  DUSK,
  GENES,
  GRIEF,
  GROWN,
  HOPS,
  LIMIT,
  RESTS,
  SEASON,
  SPILL,
  THINKS,
  VISITS,
  YEAR,
} from "../assets/valley/rules.js";
import { begin, first, renew } from "../assets/valley/valley.js";
import { luck } from "../assets/village/luck.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";
import { tells } from "../valley/chronicle.js";
import { still } from "../valley/face.js";

const SEED = 52;
const none = Object.fromEntries(GENES.map((g) => [g, 0]));
const EVENING = Math.floor(SEASON * DUSK);
const DAY = {
  pleasure: 0.3,
  arousal: 0,
  dominance: 0.1,
  satiety: 0.8,
  energy: 0.8,
  rest: 0.8,
  stress: 0,
  wellbeing: 0.8,
};
const day = (more) => ({ ...DAY, habit: 0.2, dread: 0, age: 2000, activity: "awake", place: 1, ...more });
const good = day();
const sad = day({ pleasure: 0, habit: 0.4 });
const scared = day({ pleasure: -0.3, arousal: 0.5, dominance: -0.3, habit: 0 });
const poor = day({ pleasure: 0.1 });

/** A street where each soul is what the test says: `worlds` are plain days, and `told` what was recorded. */
function street(people, { now = 0, seed = SEED, houses = [10, 11, 16], way = "own" } = {}) {
  const fake = {
    look: (w) => w,
    comfort: (w) => ({ ...w, pleasure: w.pleasure + 0.2 }),
    scare: (w) => ({ ...w, pleasure: -0.4, arousal: 0.6, dominance: -0.4 }),
    carry: (w) => w,
  };
  const told = [];
  const dwellers = people.map((more, family) => ({
    family,
    life: 1,
    state: "home",
    home: 0,
    path: [],
    fears: null,
    comes: 0,
    genes: none,
    world: good,
    names: [{ line: family, n: 1 }],
    ...more,
  }));
  const m = {
    soul: fake,
    seed,
    home: { x: 12, y: 10 },
    state: { now, dwellers },
    isLit: (d) => (d.fire ?? null) !== null,
    still: (d) => d.state === "home" || (d.state === "out" && !d.path.length),
    homeOf: (d) => ({ x: houses[d.home], y: 10 }),
    where: (d) => ({ x: houses[d.home ?? 0], y: 10 }),
    suffer: (d, _, blow) => Object.assign(d, { world: blow(d.world), fears: { place: 0, left: 50 } }),
    record: (what, d, o, more) =>
      told.push({ what, family: d.family, life: d.life, with: o.family, withLife: o.life, ...more }) - 1,
    ownDew: () => way === "own",
    kin: (a, b) => (friends(a, b), friends(b, a)),
  };
  const links = bonds(m);
  const run = (to) => {
    for (; m.state.now < to; m.state.now++) links.second();
  };
  return { m, links, told, dwellers, run, what: (w) => told.filter((e) => e.what === w) };
}
const tie = (who, worth = 2, root = "house") => ({ who, life: 1, worth, what: root, root, since: 0, last: 0 });
function friends(d, o, worth = 2) {
  d.ties = [...(d.ties ?? []), tie(o.family, worth)];
}

test("a sign is what the page draws, and a calm face asks for nothing", () => {
  const roll = luck(1, "faces");
  const shown = { afraid: new Set(), sad: new Set(), worn: new Set(), angry: new Set() };
  for (let i = 0; i < 60_000; i++) {
    const [pleasure, arousal, dominance, habit] = Array.from({ length: 4 }, () => roll() * 2 - 1);
    const [satiety, energy, rest] = [roll(), roll(), roll()];
    const more = {
      stress: roll() / 2,
      wellbeing: 0.3 + 0.7 * roll(),
      dread: Math.max(0, roll() - 0.8),
      age: roll() * 2000,
    };
    const activity = ["awake", "foraging", "sleeping"][Math.floor(roll() * 3)];
    const look = { pleasure, arousal, dominance, habit, satiety, energy, rest, activity, ...more };
    const is = sign(look);
    const face = still(look);
    if (is) shown[is.word].add(face.sweat && is.word === "afraid" ? "sweat" : face.state);
    if (activity === "sleeping") assert.equal(is, null);
  }
  assert.deepEqual(
    [...shown.afraid].sort(),
    ["haunted", "sweat", "terrified"].filter((s) => shown.afraid.has(s)),
  );
  for (const s of shown.sad) assert.ok(["sad", "gloomy", "weeping", "let down"].includes(s), s);
  assert.deepEqual([...shown.worn], ["worn out"]);
  for (const s of shown.angry) assert.ok(["angry", "sullen"].includes(s), s);
  for (const calm of [good, day({ pleasure: 0.5 }), day({ activity: "foraging", pleasure: 0 })])
    assert.equal(sign(calm), null);
});

/** The spectral radius by brute force: the growth of a long product. */
function radius(rows) {
  let x = rows.map(() => 1);
  let grows = 0;
  for (let i = 0; i < 3000; i++) {
    x = rows.map((row, k) => x[k] + row.reduce((sum, [j, w]) => sum + w * x[j], 0));
    grows = Math.max(...x);
    x = x.map((v) => v / grows);
  }
  return grows - 1;
}
test("no fright grows: the radius is under the limit and no face reaches too many", () => {
  const roll = luck(2, "graphs");
  const graphs = [
    [[]],
    [[[1, 0.8]], [[0, 0.8]]],
    Array.from({ length: 60 }, (_, i) => [[(i + 1) % 60, 0.9]]),
    Array.from({ length: 30 }, (_, i) => (i ? [[0, 0.5]] : [])),
    ...Array.from({ length: 40 }, () =>
      Array.from({ length: 24 }, (_, i) =>
        [1, 2].map(() => [Math.floor(roll() * 24), roll() * 0.7]).filter(([j]) => j !== i),
      ),
    ),
  ];
  for (const rows of graphs) {
    const { upper, scale } = guard(rows);
    const columns = rows.map((_, j) => rows.flat().reduce((sum, [k, w]) => sum + (k === j ? w : 0), 0));
    assert.ok(upper >= radius(rows) - 1e-6, "the bound is true");
    assert.ok(upper * scale <= LIMIT + 1e-9 && Math.max(...columns) * scale <= SPILL + 1e-9);
    assert.ok(scale > 0 && scale <= 1);
  }
});

test("what is heard only brings trust, and who has nobody keeps what they saw", () => {
  const roll = luck(3, "heard");
  for (let k = 0; k < 50; k++) {
    const rows = Array.from({ length: 12 }, (_, i) =>
      i % 4
        ? [
            [Math.floor(roll() * 12), 1 + roll() * 4],
            [Math.floor(roll() * 12), 1],
          ]
        : [],
    );
    const seen = rows.map(() => Number(roll() < 0.5));
    const heard = influence(rows, seen);
    for (const [i, v] of heard.entries()) {
      assert.ok(v >= 0 && v <= 1);
      if (!rows[i].length) assert.equal(v, seen[i]);
      if (!seen[i]) assert.ok(v <= 0.3 + 1e-9, "most of it is what they saw themselves");
    }
  }
  assert.deepEqual(influence([[[1, 2]], []], [0, 0]), [0, 0]);
});

test("who is well sits beside who is not, and both rest from it", () => {
  const s = street([{}, { world: sad }]);
  s.run(RESTS);
  const [e, ...more] = s.what("sat beside");
  assert.deepEqual([e.family, e.with, e.cause, more.length], [0, 1, "sad", 0]);
  assert.ok(s.dwellers[1].world.pleasure > sad.pleasure);
  assert.deepEqual({ ...s.dwellers[1].heart.helped, at: 0 }, { who: 0, life: 1, at: 0 });
  // Nobody can sit with anyone on a bad day, hungry, tired, asleep, too far, or not at home.
  for (const [d, o] of [
    [{ world: day({ pleasure: 0.1, satiety: 0.4 }) }, {}],
    [{ world: day({ energy: 0.48 }) }, {}],
    [{ world: poor }, {}],
    [{ world: day({ activity: "sleeping" }) }, {}],
    [{ home: 2 }, {}],
    [{ state: "hiding" }, {}],
    [{}, { state: "leaving" }],
    [{}, { mark: { n: 1 } }],
  ]) {
    const other = street([d, { world: sad, ...o }]);
    other.run(SEASON);
    assert.equal(other.told.length, 0, JSON.stringify([d, o]));
  }
});

test("a fright can pass on a bad day, at most HOPS times from the first", () => {
  let most = 0;
  for (let seed = 0; seed < 40; seed++) {
    const s = street([{ world: scared }, ...Array.from({ length: 9 }, () => ({ world: poor }))], { seed });
    s.run(6 * THINKS);
    assert.equal(s.what("sat beside").length, 0);
    for (const d of s.dwellers) most = Math.max(most, d.heart?.echo?.depth ?? 0);
  }
  assert.equal(most, HOPS);
});

test("who walks by afraid can give a fright, and nobody sits beside them", () => {
  let many = 0;
  for (let seed = 0; seed < 30; seed++) {
    const by = { world: scared, state: "back", path: [{ x: 10, y: 10 }] };
    const s = street([by, { world: poor }, { world: good }], { seed });
    s.run(4 * THINKS);
    assert.equal(s.what("sat beside").filter((e) => e.with === 0).length, 0);
    many += s.what("startled").filter((e) => e.with === 0).length;
  }
  assert.ok(many > 0);
});
test("who is afraid can take fear for anger: nothing but a step back comes of it", () => {
  let seen = 0;
  for (let seed = 0; seed < 60; seed++) {
    const s = street([{ world: poor, fears: { left: 9, place: 0 }, home: 1 }, { world: sad }], { seed });
    s.run(2 * SEASON);
    for (const e of s.what("misread")) {
      seen++;
      assert.deepEqual([e.family, e.with, e.cause, e.was], [0, 1, "fear", "sad"]);
    }
    assert.equal(s.dwellers[0].ties, undefined);
  }
  assert.ok(seen > 3);
});

const pair = (a = {}, b = {}, more = []) => {
  const s = street([a, b, ...more], { now: EVENING - 5 });
  friends(s.dwellers[0], s.dwellers[1]);
  friends(s.dwellers[1], s.dwellers[0]);
  return s;
};
test("two choose each other only when both want it", () => {
  const s = pair();
  s.run(EVENING + 1);
  const [e] = s.what("couple");
  assert.deepEqual([e.family, e.with, e.cause], [0, 1, "house"]);
  assert.equal(partnerOf(s.m.state, s.dwellers[0]), s.dwellers[1]);
  assert.equal(partnerOf(s.m.state, s.dwellers[1]), s.dwellers[0]);
  for (const [why, more] of Object.entries({
    "bad day": { world: poor },
    tired: { world: day({ energy: 0.48 }) },
    busy: { fears: { left: 1 } },
    "not close": {},
  })) {
    const other = street([{}, more], { now: EVENING - 5 });
    friends(other.dwellers[0], other.dwellers[1]);
    if (why !== "not close") friends(other.dwellers[1], other.dwellers[0]);
    other.run(EVENING + 1);
    assert.deepEqual(
      other.told.map((e) => [e.what, e.family, e.with, e.cause]),
      [["no", 1, 0, why]],
    );
    // A no is a no for a good while.
    Object.assign(other.dwellers[1], { world: good, fears: null, ties: undefined });
    other.run(EVENING + ASKS - 1);
    assert.equal(other.told.length, 1);
  }
});
test("who sleeps or is out is not asked, and can be a little later in the same evening", () => {
  const s = pair({}, { world: day({ activity: "sleeping" }) });
  s.run(EVENING + 1);
  assert.equal(s.told.length, 0);
  s.dwellers[1].world = good;
  s.run(EVENING + THINKS + 1);
  assert.equal(s.what("couple").length, 1);
});
test("never the young, never of the same blood, never one who is mourning", () => {
  const young = day({ age: GROWN - 1 });
  const cases = {
    young: [{ world: young }, {}],
    "born here a moment ago": [{}, { parent: 2, comes: EVENING - 100 }],
    "parent and child": [{}, { parent: 0 }],
    "two of one parent": [{ parent: 2 }, { parent: 2 }],
    "half of one blood": [
      { parent: 2, otherParent: { who: 3, life: 1 } },
      { parent: 4, otherParent: { who: 3, life: 1 } },
    ],
    mourning: [{ heart: { life: 1, grief: { who: 4, life: 1, at: 0, until: 1e6, cause: "died" } } }, {}],
  };
  for (const [why, [a, b]] of Object.entries(cases)) {
    const s = pair(a, b, [{ home: 2 }, { home: 2 }, { home: 2 }]);
    s.run(EVENING + 1);
    assert.equal(s.what("couple").length, 0, why);
  }
  const far = {
    dwellers: Array.from({ length: 30 }, (_, family) => ({ family, ...(family && { parent: family - 1 }) })),
  };
  assert.ok(related(far.dwellers, far.dwellers[0], far.dwellers[29]));
  // Two who came through the same roots many times do not take long.
  const knot = Array.from({ length: 60 }, (_, family) => ({
    family,
    ...(family > 1 && { parent: family - 1, otherParent: { who: family - 2, life: 1 } }),
  }));
  assert.ok(related(knot, knot[58], knot[59]));
});

test("the place of who died or left stays empty for a season, and the next life is someone else", () => {
  for (const [cause, change] of [
    ["died", { state: "dead" }],
    ["died", { life: 2 }],
    ["left", { state: "leaving" }],
  ]) {
    const s = pair();
    s.run(EVENING + 1);
    Object.assign(s.dwellers[1], change);
    s.run(EVENING + 3);
    const [e, ...more] = s.what("empty place");
    assert.deepEqual([e.family, e.with, e.withLife, e.cause, more.length], [0, 1, 1, cause, 0]);
    assert.equal(partnerOf(s.m.state, s.dwellers[0]), null);
    assert.equal(partnerOf(s.m.state, s.dwellers[1]), null);
    assert.equal(griefOf(s.m.state, s.dwellers[0]).who, 1);
    assert.equal(griefOf({ now: EVENING + GRIEF + 9 }, s.dwellers[0]), null);
    assert.equal(s.dwellers[0].heart.grief.cause, cause, "the memory stays");
  }
});

test("a child of two has something of each, and is of both", () => {
  const [a, b] = [0, 2].map((v) => Object.fromEntries(GENES.map((g) => [g, v])));
  const s = pair({ genes: a }, { genes: b });
  s.run(EVENING + 1);
  const { dwellers } = s.m.state;
  const lines = [];
  for (let i = 0; i < 4; i++) {
    const child = {
      ...dwellers[0],
      family: 2 + i,
      parent: 0,
      parentLife: 1,
      comes: s.m.state.now,
      heart: undefined,
      ties: [],
      names: [{ line: 0, n: 9 }],
      genes: a,
    };
    dwellers.push(child);
    s.links.born(child, dwellers[0]);
    assert.deepEqual(child.otherParent, { who: 1, life: 1 });
    assert.ok(Object.values(child.genes).some((v) => v < 1.5) && Object.values(child.genes).some((v) => v > 0.5));
    assert.ok(child.ties.some((t) => t.who === 1));
    lines.push(child.names[0].line);
  }
  assert.deepEqual(lines, [0, 1, 0, 1], "the name goes by turns");
  assert.equal(s.what("two").length, 4);
  // Who was asked for by the player is of one, as before.
  const asked = { ...dwellers[2], family: 9, asked: true, otherParent: undefined };
  s.links.born(asked, dwellers[0]);
  assert.equal(asked.otherParent, undefined);
});
test("a child is of two only while both still want it, and no room is told to the player", () => {
  const child = (s) => ({ ...s.dwellers[0], family: 2, parent: 0, parentLife: 1, heart: undefined, ties: [] });
  const after = (change, later = 5) => {
    const s = pair();
    s.run(EVENING + 1);
    // Nobody says yes again in the evenings that follow.
    s.dwellers[1].world = poor;
    change(s.dwellers[1], s.dwellers[0], s);
    s.m.state.now = EVENING + later;
    const c = child(s);
    s.links.born(c, s.dwellers[0]);
    s.links.crowded(s.dwellers[0]);
    assert.equal(s.what("no room").length, Number(Boolean(c.otherParent)));
    return Boolean(c.otherParent);
  };
  // The day does not have to be as good as when they said yes.
  assert.equal(
    after(() => {}),
    true,
  );
  assert.equal(
    after(() => {}, SEASON),
    true,
  );
  assert.equal(
    after(() => {}, SEASON + 2),
    false,
    "the yes is old",
  );
  const noes = {
    afraid: (o) => (o.fears = { left: 9 }),
    "turned away": (o, _, s) => (o.heart = { ...o.heart, turned: s.m.state.now + THINKS }),
    "fell out": (o) => (o.ties = o.ties.map((t) => ({ ...t, worth: 0.5 }))),
    gone: (o) => (o.state = "leaving"),
    "another life": (o) => (o.life = 2),
    "another house": (o) => (o.home = 1),
  };
  for (const [why, change] of Object.entries(noes)) assert.equal(after(change), false, why);
});

// The tree is at 12: houses 10 and 11 are in the west, 15 in the east.
test("who saw one of a side steal does not trust that side: only who saw it, and never for a body", () => {
  const s = street([{ home: 2 }, {}, {}, {}]);
  const [thief, victim, eye, other] = s.dwellers;
  s.links.saw([victim, eye, thief], "theft", thief, victim, 7);
  assert.deepEqual(
    waryOf(eye).map(({ side, of, ofLife, cause, story }) => [side, of, ofLife, cause, story]),
    [["east", 0, 1, "theft", 7]],
  );
  assert.equal(waryOf(victim).length, 1);
  assert.deepEqual([waryOf(other), waryOf(thief)], [[], []]);
  // A good deed of someone of that side is the way back.
  s.links.saw([eye], "fed", { ...thief, family: 9 }, victim, 8);
  assert.deepEqual(waryOf(eye), []);
  s.links.saw([other], "fed", thief, victim, 9);
  assert.equal(other.doors, undefined, "a good deed alone makes nothing");
  // Another life has seen nothing.
  assert.deepEqual(waryOf({ ...victim, life: 2 }), []);
  const looks = [{}, { genes: Object.fromEntries(GENES.map((g) => [g, 3])), faith: -5, knows: true, parent: 1 }].map(
    (more) => {
      const r = street([
        { home: 1, ...more },
        { world: poor, has: 2 },
      ]);
      r.links.saw([r.dwellers[1]], "theft", { ...r.dwellers[0], family: 5 }, r.dwellers[1], 1);
      r.run(4 * VISITS);
      return r.told.map((e) => e.what);
    },
  );
  assert.deepEqual(looks[0], looks[1]);
});

test("a door shuts once, on a bad day, to who did nothing; living near opens it", () => {
  // The guest lives in the next house, on the same side as who did it.
  const s = street([{ home: 1 }, { world: poor, has: 2 }, { home: 1 }]);
  const [guest, eye, did] = s.dwellers;
  s.links.saw([eye], "theft", did, eye, 3);
  s.run(1);
  const [e] = s.what("shut");
  assert.deepEqual([e.family, e.with, e.of, e.cause, e.because, e.side], [1, 0, 2, "theft", 3, "west"]);
  assert.ok(keepsDoor(eye, 1) && s.links.keeps(eye, guest) && !keepsDoor(eye, e.until));
  s.run(20 * VISITS);
  assert.equal(s.what("shut").length, 1);
  const [o] = s.what("opened");
  assert.deepEqual([o.family, o.of, o.cause, o.because], [1, 2, "contact", s.told.indexOf(e)]);
  assert.deepEqual(waryOf(eye), []);
  // Nothing to keep, or nothing of their own: the door stays open, and it still gets better.
  for (const [more, way] of [
    [{ has: 0 }, "own"],
    [{ has: 2 }, "band"],
    [{ has: 2, world: good }, "own"],
  ]) {
    const r = street([{ home: 1 }, { world: poor, ...more }, { home: 1 }], { way });
    r.links.saw([r.dwellers[1]], "quarrel", r.dwellers[2], r.dwellers[1], 3);
    r.run(20 * VISITS);
    assert.deepEqual([r.told.length, waryOf(r.dwellers[1]).length], [0, 0]);
  }
  // Nobody of that side is near: nothing changes, for the better or the worse.
  const alone = street([{ home: 2 }, {}, { home: 2 }]);
  alone.links.saw([alone.dwellers[1]], "theft", alone.dwellers[2], alone.dwellers[1], 3);
  alone.run(YEAR);
  assert.equal(waryOf(alone.dwellers[1]).length, 1);
  assert.equal(alone.told.length, 0);
});
test("who does not trust a side does not sit beside one of it", () => {
  for (const [wary, many] of [
    [false, 1],
    [true, 0],
  ]) {
    const s = street([{ home: 1 }, { world: sad, home: 1 }]);
    const d = s.dwellers[0];
    if (wary) d.doors = { life: 1, west: { risk: 1, used: true, of: 1, ofLife: 1, cause: "theft", story: 1, at: 0 } };
    s.run(VISITS - 1);
    for (let i = 0; i < 20 && !s.told.length; i++) {
      if (wary) d.doors.west.risk = 1;
      s.run(s.m.state.now + VISITS - 1);
    }
    assert.equal(s.what("sat beside").length, many);
  }
});

const whole = (state) => JSON.stringify(state, (_, v) => (Object.is(v, -0) ? 0 : v));
test("in the real valley: saved and read in the middle it goes on the same, and an old save opens", () => {
  const start = first(soul, 3);
  const m = begin(soul, 3, { start });
  for (let i = 0; i < 2 * SEASON; i++) m.second();
  m.state.dwellers
    .filter((d) => d.world)
    .slice(0, 2)
    .forEach((d, i, two) => {
      d.heart = { life: d.life, partner: { who: two[1 - i].family, life: two[1 - i].life, since: 1 }, rest: 9 };
      d.doors = { life: d.life, west: { risk: 0.5, of: 0, ofLife: 1, cause: "theft", story: 1, at: 1 } };
    });
  // What is not a soul goes through text, as a save does.
  const text = (d) => ({ ...JSON.parse(JSON.stringify({ ...d, world: null })), world: d.world });
  const save = m.save();
  const again = begin(soul, 3, { start: { ...save, dwellers: save.dwellers.map(text) } });
  for (let i = 0; i < SEASON; i++) m.second(), again.second();
  assert.equal(whole(again.state), whole(m.state));
  const old = { ...m.save(), dwellers: m.state.dwellers.map(({ heart: _h, doors: _d, otherParent: _o, ...d }) => d) };
  const next = begin(soul, 3, { start: renew(old, 3) });
  for (let i = 0; i < SEASON; i++) next.second();
  assert.ok(next.state.now > m.state.now);
});

test("each has a short sentence with its cause", () => {
  const name = (family, life) => ["Luiza", "Bento Gil 2", "Maria Flor", "Zeca"][family] + (life > 1 ? " 2" : "");
  const two = { family: 0, life: 1, with: 1, withLife: 1 };
  const all = [
    ...["sad", "afraid", "worn"].flatMap((w) => [
      { what: "sat beside", cause: w },
      { what: "misread", cause: "fear", was: w },
    ]),
    { what: "startled", cause: "afraid" },
    { what: "couple", cause: "house" },
    ...["busy", "not close", "tired", "bad day"].map((cause) => ({ what: "no", cause })),
    { what: "two", other: 2, otherLife: 1 },
    { what: "no room" },
    ...["died", "left"].map((cause) => ({ what: "empty place", cause })),
    ...["theft", "quarrel"].map((cause) => ({ what: "shut", cause, of: 2, ofLife: 1, to: 3, toLife: 1 })),
    ...["contact", "fed", "forgave"].map((cause) => ({ what: "opened", cause, side: "west" })),
    { what: "opened", cause: "contact", side: "east", like: 3, likeLife: 1 },
  ];
  for (const e of all) {
    const line = tells({ ...two, ...e }, name);
    assert.ok(line.length > 10 && line.length < 140 && !/undefined|pessoa|gente|morador/.test(line), line);
  }
});
