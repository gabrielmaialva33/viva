// The game may read her and change the world around her, nothing else. Run after `gleam build` in site/live:
//   node site/test/game.mjs
// It lives the same lives with the game and with bare calls to the soul, and compares everything she is, every second.
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { availableParallelism } from "node:os";
import { isMainThread, parentPort, Worker, workerData } from "node:worker_threads";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";
import { DESPAIR, STRESS_LIMIT, WELLBEING_LIMIT } from "../assets/game/body.js";
import { happened } from "../assets/game/journal.js";
import { begin, replay } from "../assets/game/life.js";
import * as notebook from "../assets/game/notebook.js";
import { danger, SLOW, speed } from "../assets/game/pace.js";

/**
 * First difference between two worlds, or "". The one thing left out is `state.imprint`: its vectors come from
 * Math.random, differ between two bare runs too, and nothing in a step reads them back into her mood.
 */
function differ(a, b, path = "world") {
  if (Object.is(a, b) || path === "world.state.imprint") return "";
  if (typeof a !== "object" || typeof b !== "object" || !a || !b || a.constructor !== b.constructor) return path;
  // Lists are long chains, so walk the tail in a loop.
  while ("tail" in a && "tail" in b) {
    const found = differ(a.head, b.head, `${path}[]`);
    if (found) return found;
    [a, b] = [a.tail, b.tail];
    if (a === b) return "";
    if (a.constructor !== b.constructor) return `${path}.length`;
  }
  for (const key of new Set([...Object.keys(a), ...Object.keys(b)])) {
    const found = differ(a[key], b[key], `${path}.${key}`);
    if (found) return found;
  }
  return "";
}

/** A visitor who does a bit of everything, from a seed of their own. */
function visitor(seed, seconds) {
  let x = seed * 7919 + 17;
  const roll = (n) => (x = (x * 48271) % 2147483647) % n;
  const plan = new Map();
  for (let t = 5; t < seconds; t += 20 + roll(90)) {
    plan.set(t, [["feed"], ["carry", roll(4)], ["stay", roll(2) === 1], ["calm", roll(2) === 1], ["carry", 2 + roll(2)], ["hurt"]][roll(6)]);
  }
  return plan;
}

/** The same visit with nothing but the soul: no life.js, no game. */
function* bare(seed, plan, seconds) {
  let world = soul.new$(seed);
  let [stay, calm] = [false, false];
  for (let t = 0; t < seconds; t++) {
    const [deed, value] = plan.get(t) ?? [];
    if (deed === "stay") stay = value;
    if (deed === "calm") calm = value;
    if (deed === "feed") world = soul.feed(world);
    if (deed === "hurt") world = soul.hurt(world);
    if (deed === "carry") world = soul.carry(world, value);
    if (soul.look(world).dead) world = soul.next_life(world);
    world = soul.second(world, stay, calm);
    yield world;
  }
}

/** The visit with the whole game watching. `band` is the guess, `cheat` a game that breaks the rule. */
function* played(seed, plan, seconds, { band = null, cheat } = {}) {
  const life = begin(soul, seed);
  let page = notebook.blank();
  let risk = "";
  let diary = [];
  const watch = (before, after, by) => {
    diary = [...diary, ...happened(before, after, by)].slice(-30);
    page = notebook.see(page, before, after, by);
    if (page.phase === "asking") page = band === null ? notebook.later(page) : notebook.guess(page, band);
    if (page.phase === "answered") page = notebook.again(page);
    risk = danger(after, risk);
    speed(30, { asking: page.stopped, danger: risk });
  };
  for (let t = 0; t < seconds; t++) {
    const [deed, value] = plan.get(t) ?? [];
    if (deed) watch(life.view, life.act(deed, value), deed);
    if (life.view.dead) life.act("next");
    watch(life.view, life.second(), "world");
    cheat?.(life, t);
    yield life.world;
  }
  return { life, diary };
}

function firstDifference(one, other) {
  for (let t = 0; ; t++) {
    const [a, b] = [one.next(), other.next()];
    if (a.done || b.done) return "";
    const found = differ(a.value, b.value);
    if (found) return `second ${t}: ${found}`;
  }
}

const SECONDS = 1200;
const SEEDS = 24;
const FAIR_LIVES = 200;

const jobs = {
  /** With and without the game, whatever the guess. */
  same(seed) {
    const plan = visitor(seed, SECONDS);
    const band = [null, 0, 1, 2][seed % 4];
    return firstDifference(bare(seed, plan, SECONDS), played(seed, plan, SECONDS, { band }));
  },
  /** A body death in a life nobody touches, at the fastest speed: real seconds from the warning to the end. */
  fair(seed) {
    const life = begin(soul, seed);
    let [risk, real] = ["", 0];
    for (let t = 0; t < 3600 && !life.view.dead; t++) {
      real = risk ? real + 1 / speed(30, { asking: false, danger: risk }) : 0;
      risk = danger(life.second(), risk);
    }
    const { dead, cause, stress, wellbeing, pleasure } = life.view;
    return { dead, cause, stress, wellbeing, pleasure, real };
  },
};

if (!isMainThread) {
  parentPort.postMessage(workerData.map(([job, seed]) => jobs[job](seed)));
} else {
  const pool = async (list) => {
    const size = Math.min(8, availableParallelism());
    const shares = Array.from({ length: size }, (_, i) => list.filter((_, j) => j % size === i));
    const done = await Promise.all(shares.map((share) => new Promise((resolve, reject) => {
      new Worker(new URL(import.meta.url), { workerData: share }).on("message", resolve).on("error", reject);
    })));
    return list.map((_, j) => done[j % size][Math.floor(j / size)]);
  };
  const seeds = (count, from) => Array.from({ length: count }, (_, i) => from + i);
  const heavy = pool([...seeds(SEEDS, 1).map((s) => ["same", s]), ...seeds(FAIR_LIVES, 9001).map((s) => ["fair", s])]);
  const ok = (what) => console.log(`ok  ${what}`);

  // The comparison has to notice a game that cheats, even where the page shows nothing.
  const plan = visitor(5, 300);
  const cheats = {
    "feeds her in secret": (life, t) => t === 100 && life.act("feed"),
    "lives an extra second": (life, t) => t === 100 && life.second(),
    "touches her mood": (life, t) => t === 100 && (life.world.state.body.stress += 1e-9),
    "makes a memory weigh more": (life, t) => t === 299 && (life.world.state.karma_bank.memories.head.karma_weight += 1e-9),
    "draws from her dice": (life, t) => t === 100 && (life.world.dice = soul.second(life.world, false, false).dice),
  };
  assert("karma_weight" in [...played(5, plan, 300)].at(-1).state.karma_bank.memories.head);
  assert.equal(firstDifference(bare(5, plan, 300), bare(5, plan, 300)), "");
  for (const [name, cheat] of Object.entries(cheats)) {
    assert.notEqual(firstDifference(bare(5, plan, 300), played(5, plan, 300, { cheat })), "", `not caught: ${name}`);
  }
  ok(`${Object.keys(cheats).length} planted cheats are caught`);

  // The prize is not an input: any guess, or none, gives the same life.
  for (const band of [0, 1, 2]) {
    assert.equal(firstDifference(played(8, visitor(8, 600), 600), played(8, visitor(8, 600), 600, { band })), "");
  }
  ok("the guess changes nothing");

  // Seed and deeds are the whole life.
  const visit = played(6, visitor(6, 900), 900);
  let end;
  do end = visit.next(); while (!end.done);
  const record = JSON.parse(JSON.stringify(end.value.life.record()));
  assert(record.deeds.length > 5);
  assert.equal(differ(end.value.life.world, replay(soul, record).world), "");
  assert(Object.isFrozen(end.value.life.view));
  ok("a life can be lived again from its record");

  // Only life.js speaks to the soul, and the page gives it nothing but the module.
  const game = new URL("../assets/game/", import.meta.url);
  for (const name of readdirSync(game)) {
    const code = readFileSync(new URL(name, game), "utf8").replace(/^\s*(\/\/|\/?\*).*$/gm, "");
    assert.doesNotMatch(code, /Math\.random|Date\b|soul\.js/, name);
    if (name !== "life.js") assert.doesNotMatch(code, /\bsoul\b|\bworld\s*[.=(]/, name);
  }
  const home = readFileSync(new URL("../assets/home.js", import.meta.url), "utf8").replace(/^\s*\/\/.*$/gm, "");
  assert.deepEqual(home.match(/\bsoul\b(?!\.js)[^;\n]*/g), ['soul from "./soul.js"', "soul, Math.floor(Math.random() * 1e6) + 1)"]);
  assert.doesNotMatch(home, /life\.world/);
  ok("one door between the page and her");

  // The page, from the storm to the answer.
  const run = (seed, { place = 3, band = 1, hands = 0 } = {}) => {
    const life = begin(soul, seed);
    let page = notebook.blank();
    const step = (by, after) => { page = notebook.see(page, before, after, by); };
    let before = life.view;
    const act = (...deed) => { before = life.view; step(deed[0], life.act(...deed)); };
    act("carry", place);
    act("stay", true);
    for (let i = 0; i < hands; i++) act("hurt");
    assert.equal(page.phase, "waiting", "a blow by hand does not open the page");
    while (page.phase === "waiting" && !life.view.dead) { before = life.view; step("world", life.second()); }
    if (life.view.dead) return { life, page };
    assert.deepEqual([page.phase, page.place, page.stopped], ["asking", place, true]);
    page = notebook.guess(page, band);
    assert.equal(notebook.missing(page, life.view, life), "storm");
    act("calm", true);
    page = notebook.later(page);
    assert.equal(notebook.missing(page, life.view, life), "");
    for (let t = 0; page.phase === "watching" && t < 4000; t++) {
      if (life.view.satiety < 0.35) act("feed");
      before = life.view;
      step("world", life.second());
    }
    return { life, page };
  };
  const bands = [0, 0, 0];
  for (const seed of seeds(20, 301)) {
    const { page: { phase, answer } } = run(seed, { place: 2 + (seed % 2), band: seed % 3 });
    assert.equal(phase, "answered");
    assert.equal(answer.guess, seed % 3);
    const rule = notebook.calmNeeded(answer.lived, answer.blows);
    assert(Math.abs(answer.calm - rule) < 11, `calm ${answer.calm}, rule ${rule}`);
    bands[notebook.bandOf(answer.calm)]++;
  }
  ok(`the rule on the page is the one she follows (${bands.join(", ")} answers per option)`);
  assert(run(310, { hands: 1 }).page.answer.blows >= 2, "her earlier blows count");

  // A death closes the page and costs nothing.
  const [seen] = [begin(soul, 1).view];
  const asking = notebook.see(notebook.blank(), seen, { ...seen, place: 3, event: "hurt" }, "world");
  assert.equal(asking.phase, "asking");
  assert.deepEqual(notebook.see(asking, seen, { ...seen, dead: true }, "world"), notebook.blank({ lapsed: true }));
  // Another place healing, or another place hurting, is not the answer.
  const open = notebook.guess(asking, 2);
  assert.equal(notebook.see(open, seen, { ...seen, place: 2, event: "hurt", trust: 1 }, "world"), open);
  assert.equal(notebook.missing(open, { ...seen, place: 2 }, { stay: true, calm: true }), "elsewhere");
  assert.equal(notebook.missing(open, { ...seen, place: 3 }, { stay: false, calm: true }), "loose");
  assert.equal(notebook.guess(open, 0), open, "a guess is not changed");
  ok("the page survives deaths, other places and second thoughts");

  // What is kept, and what storage can do to it.
  const box = (value) => ({ value, getItem() { return this.value; }, setItem(_, next) { this.value = next; } });
  const good = box(null);
  const { page: done } = run(301);
  notebook.save(good, done);
  assert.deepEqual(notebook.load(good).answer, done.answer);
  const broken = ["", "{", "null", "[]", '{"version":0}', '{"version":1}', '{"version":1,"answer":{"place":3,"guess":7}}',
    good.value.replace(/"calm":\d+/, '"calm":"<b>"'), good.value.replace('"version":1', '"version":2')];
  for (const value of broken) assert.deepEqual(notebook.load(box(value)), notebook.blank(), value);
  assert.deepEqual(notebook.load(null), notebook.blank());
  notebook.save({ setItem() { throw new Error("full"); } }, done);
  const untouched = box("mine");
  notebook.save(untouched, open);
  assert.equal(untouched.value, "mine", "only an answer is saved");
  ok("broken, old, blocked and full storage");

  // The same words in the three languages, with the same blanks to fill.
  const shape = (x) => (typeof x === "string" ? (x.match(/(?<!\{)\{\w+\}(?!\})/g) ?? []).sort() : Object.fromEntries(Object.entries(x).map(([k, v]) => [k, shape(v)])));
  const words = (lang) => JSON.parse(readFileSync(new URL(`../text/${lang}.json`, import.meta.url), "utf8"));
  for (const lang of ["pt-br", "zh-cn"]) assert.deepEqual(shape(words(lang)), shape(words("en")), lang);
  ok("three languages");

  const results = await heavy;
  results.slice(0, SEEDS).forEach((found, i) => assert.equal(found, "", `seed ${i + 1}, ${found}`));
  ok(`${SEEDS} lives of ${SECONDS} s are identical with and without the game, every second`);

  const deaths = results.slice(SEEDS).filter((life) => life.dead);
  for (const { cause, stress, wellbeing, pleasure } of deaths) {
    if (cause === "body") assert(stress > STRESS_LIMIT && wellbeing < WELLBEING_LIMIT);
    if (cause === "despair") assert(pleasure < DESPAIR);
  }
  const warned = deaths.filter((life) => life.cause === "body").map((life) => life.real).sort((a, b) => a - b);
  const tenth = warned[Math.floor(warned.length / 10)];
  assert(warned.length > 50 && tenth >= 10, `one body death in ten comes ${tenth} s after the warning`);
  ok(`at 30×, slowed to ${SLOW}×, 9 in 10 of ${warned.length} body deaths come ${tenth.toFixed(1)} s or more after the warning`);
}
