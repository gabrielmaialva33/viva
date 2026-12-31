// The game may read her and change the world around her, nothing else. Run after `gleam build` in site/live:
//   node site/test/game.mjs
// It runs the controller the page runs (game/visit.js) next to bare calls to the soul, and compares everything she is,
// every second.
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { availableParallelism } from "node:os";
import { isMainThread, parentPort, Worker, workerData } from "node:worker_threads";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";
import { DESPAIR, STRESS_LIMIT, WELLBEING_LIMIT } from "../assets/game/body.js";
import { TRUSTS } from "../assets/game/journal.js";
import { replay } from "../assets/game/life.js";
import * as notebook from "../assets/game/notebook.js";
import { RISK, SLOW } from "../assets/game/pace.js";
import { visit } from "../assets/game/visit.js";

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

/** A life with nothing but the soul: a seed and what was done when, as game/life.js records it. */
function* bare({ seed, deeds }, seconds) {
  let world = soul.new$(seed);
  let [stay, calm] = [false, false];
  let next = 0;
  for (let t = 0; t < seconds; t++) {
    for (; next < deeds.length && deeds[next][0] === t; next++) {
      const [, deed, value] = deeds[next];
      if (deed === "stay") stay = value;
      if (deed === "calm") calm = value;
      if (deed === "feed") world = soul.feed(world);
      if (deed === "hurt") world = soul.hurt(world);
      if (deed === "carry") world = soul.carry(world, value);
      if (deed === "next") world = soul.next_life(world);
    }
    world = soul.second(world, stay, calm);
    yield world;
  }
}

/** The visit as the page runs it. `band` is the guess, or null for "not now"; `cheat` is a game that breaks the rule. */
function* played(seed, plan, seconds, { band = null, cheat } = {}) {
  const game = visit(soul, seed);
  game.choose(30);
  for (let t = 0; t < seconds; t++) {
    if (game.view.dead) game.rebirth();
    const [deed, value] = plan.get(t) ?? [];
    if (deed) game.act(deed, value);
    if (game.page.phase === "asking") band === null ? game.later() : game.guess(band);
    if (game.page.phase === "watching" && t % 7 === 0) game.hasten();
    if (game.page.phase === "answered") game.again();
    game.second();
    cheat?.(game, t);
    yield game.world;
  }
  return game;
}
const finish = (run) => {
  let step;
  do step = run.next(); while (!step.done);
  return step.value;
};

function firstDifference(one, other) {
  for (let t = 0; ; t++) {
    const [a, b] = [one.next(), other.next()];
    if (a.done || b.done) return a.done === b.done ? "" : `second ${t}: one of them stopped`;
    const found = differ(a.value, b.value);
    if (found) return `second ${t}: ${found}`;
  }
}

/**
 * What the game did that the visitor did not ask for. It may only give up what was asked: open the fence and let the
 * storms back. Returns the first deed that is neither.
 */
function uninvited(record, plan) {
  const asked = [...plan.values()];
  for (const [t, deed, value] of record.deeds) {
    if (asked.length && asked[0][0] === deed && asked[0][1] === value) asked.shift();
    else if (deed !== "next" && !((deed === "stay" || deed === "calm") && value === false)) return `second ${t}: ${deed}`;
  }
  return asked.length ? `ignored: ${asked[0]}` : "";
}

const SECONDS = 1200;
const SEEDS = 24;
const FAIR_LIVES = 200;

const jobs = {
  /** The game with a busy visitor, against the same deeds on the bare soul. */
  busy(seed) {
    const plan = visitor(seed, SECONDS);
    const how = { band: [null, 0, 1, 2][seed % 4] };
    const record = finish(played(seed, plan, SECONDS, how)).record();
    return uninvited(record, plan) || firstDifference(bare(record, SECONDS), played(seed, plan, SECONDS, how));
  },
  /** The game with somebody who only watches and guesses, against a life with no game at all. */
  watched(seed) {
    const nobody = visit(soul, seed);
    const rebirths = [];
    for (let t = 0; t < SECONDS; t++) {
      if (nobody.view.dead) nobody.rebirth(rebirths.push([t, "next"]));
      nobody.second();
    }
    return firstDifference(bare({ seed, deeds: rebirths }, SECONDS), played(seed, new Map(), SECONDS, { band: seed % 3 }));
  },
  /** A death nobody prevents, at the fastest speed: real seconds from the last time the clock slowed to the end. */
  fair(seed) {
    const game = visit(soul, seed);
    game.choose(30);
    let real = 0;
    for (let t = 0; t < 3600 && !game.view.dead; t++) {
      real = game.view.stress >= RISK ? real + 1 / game.pace : 0;
      game.second();
    }
    const { dead, cause, stress, wellbeing, pleasure } = game.view;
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
  const job = (name, list) => list.map((seed) => [name, seed]);
  const heavy = pool([...job("busy", seeds(SEEDS, 1)), ...job("watched", seeds(SEEDS, 101)), ...job("fair", seeds(FAIR_LIVES, 9001))]);
  const ok = (what) => console.log(`ok  ${what}`);

  // The comparison has to notice a game that cheats, even where the page shows nothing.
  const plan = visitor(5, 300);
  const honest = finish(played(5, plan, 300)).record();
  const cheats = {
    "feeds her in secret": (game, t) => t === 100 && game.act("feed"),
    "lives an extra second": (game, t) => t === 100 && game.second(),
    "touches her stress": (game, t) => t === 100 && (game.world.state.body.stress += 1e-9),
    "makes a memory weigh more": (game, t) => t === 299 && (game.world.state.karma_bank.memories.head.karma_weight += 1e-9),
    "draws from her dice": (game, t) => t === 100 && (game.world.dice = soul.second(game.world, false, false).dice),
  };
  assert("karma_weight" in [...played(5, plan, 300)].at(-1).state.karma_bank.memories.head);
  assert.equal(firstDifference(bare(honest, 300), played(5, plan, 300)), "");
  for (const [name, cheat] of Object.entries(cheats)) {
    assert.notEqual(firstDifference(bare(honest, 300), played(5, plan, 300, { cheat })), "", `not caught: ${name}`);
  }
  assert.notEqual(uninvited(finish(played(5, plan, 300, { cheat: cheats["feeds her in secret"] })).record(), plan), "");
  ok(`${Object.keys(cheats).length} planted cheats are caught`);

  // Seed and deeds are the whole life.
  const long = finish(played(6, visitor(6, 900), 900, { band: 1 }));
  const record = JSON.parse(JSON.stringify(long.record()));
  assert(record.deeds.length > 5);
  assert.equal(differ(long.world, replay(soul, record).world), "");
  assert(Object.isFrozen(long.view));
  ok("a life can be lived again from its record");

  // Only life.js speaks to the soul, and the page gives it nothing but the module.
  const folder = new URL("../assets/game/", import.meta.url);
  for (const name of readdirSync(folder)) {
    const code = readFileSync(new URL(name, folder), "utf8").replace(/^\s*(\/\/|\/?\*).*$/gm, "");
    assert.doesNotMatch(code, /Math\.random|Date\b|soul\.js/, name);
    if (name !== "life.js") assert.doesNotMatch(code, /\bsoul\.|\bworld\s*[.=]/, name);
  }
  const home = readFileSync(new URL("../assets/home.js", import.meta.url), "utf8").replace(/^\s*\/\/.*$/gm, "");
  assert.deepEqual(home.match(/\bsoul\b(?!\.js)[^;,\n]*/g), ['soul from "./soul.js"', "soul"]);
  assert.doesNotMatch(home, /game\.world|\brecord\b/);
  ok("one door between the page and her");

  const until = (game, done, limit = 7200) => {
    for (let t = 0; t < limit && !game.view.dead && !done(game); t++) game.second();
    return game;
  };
  /** A visit at 30×, at the second a storm hurts her in `place`. Tries seeds until one gets there alive. */
  const storm = (seed, place = 3, before = () => {}) => {
    for (let s = seed; s < seed + 50; s++) {
      const game = visit(soul, s);
      game.choose(30);
      game.act("carry", place);
      before(game);
      game.act("stay", true);
      until(game, ({ page, view }) => page.phase !== "waiting" || view.harms_here > 3);
      if (!game.view.dead) return game;
    }
    throw new Error("no storm");
  };
  const heal = (seed, band = seed % 3) => {
    const game = storm(seed);
    game.guess(band);
    game.shelter();
    return until(game, ({ page }) => page.phase === "answered");
  };
  const clean = (game) => assert.deepEqual([game.stay, game.calm, game.boost], [false, false, false]);

  // The page, from the storm to the answer.
  const bands = [0, 0, 0];
  for (const seed of seeds(20, 301)) {
    const game = heal(seed);
    const { phase, answer, urgent } = game.page;
    assert.deepEqual([phase, answer.guess, urgent, game.view.place], ["answered", seed % 3, false, 3], `seed ${seed}`);
    assert(game.view.trust > TRUSTS);
    const rule = notebook.calmNeeded(answer.lived, answer.blows);
    assert(Math.abs(answer.calm - rule) < 11, `calm ${answer.calm}, rule ${rule}`);
    bands[notebook.bandOf(answer.calm)]++;
    clean(game);
  }
  assert(bands.every((n) => n > 0), `an option is never right: ${bands}`);
  ok(`the rule on the page is the one she follows (${bands.join(", ")} answers per option)`);

  // The clock: slow in a crisis, back by itself, and never against a pause.
  {
    const game = storm(320);
    assert.deepEqual([game.page.phase, game.pace, game.chosen], ["asking", SLOW, 30]);
    game.choose(0);
    assert.equal(game.pace, 0);
    game.choose(30);
    game.guess(1);
    assert.equal(game.pace, SLOW, "the storm is still there");
    game.shelter();
    assert.deepEqual([game.page.phase, game.stay, game.calm, game.pace], ["watching", true, true, 30]);
    game.choose(5);
    game.hasten();
    assert.equal(game.pace, 30);
    until(game, ({ page }) => page.phase === "answered");
    assert.equal(game.pace, 5, "the fast-forward ends with the page");
    const closed = storm(321);
    closed.later();
    assert.deepEqual([closed.page.phase, closed.pace], ["waiting", 30]);
    until(closed, ({ view }) => view.stress >= RISK);
    if (!closed.view.dead) assert.equal(closed.pace, SLOW, "stress slows it too");
  }
  ok("the clock slows in a crisis and comes back");

  // Blows by hand never open the page, nor help it along.
  {
    const game = visit(soul, 330);
    game.act("carry", 3);
    game.act("calm", true);
    game.act("hurt");
    assert.equal(game.page.phase, "waiting");
    game.act("calm", false);
    game.act("stay", true);
    until(game, ({ view }) => view.harms_here > 1);
    assert.equal(game.page.phase, "waiting", "a marked place does not open a page");
    for (const step of [() => {}, (g) => g.guess(1), (g) => (g.guess(1), g.shelter())]) {
      const hit = storm(331);
      step(hit);
      hit.act("hurt");
      assert.equal(hit.page.phase, "waiting");
      clean(hit);
      hit.act("stay", true);
      hit.act("calm", true);
      until(hit, ({ view }) => view.trust > TRUSTS);
      assert.notEqual(hit.page.phase, "answered");
    }
    const elsewhere = storm(332);
    elsewhere.act("carry", 0);
    const { page } = elsewhere;
    elsewhere.act("hurt");
    assert.equal(elsewhere.page, page, "a blow in another place says nothing about this one");
  }
  ok("a blow by hand never opens the page nor moves it on");

  // She can't live on thorns. The page takes her to food and shelter, and does not call that trusting again.
  {
    const game = storm(340, 2);
    assert.deepEqual([game.page.phase, game.pace], ["rescue", SLOW]);
    game.shelter();
    assert.deepEqual([game.view.place, game.page.phase, game.page.note, game.pace], [notebook.REFUGE, "waiting", "rescued", 30]);
    until(game, ({ view }) => view.age > 2000);
    assert.notEqual(game.page.phase, "answered");
    if (!game.view.dead) {
      game.act("carry", 2);
      assert(game.view.trust < TRUSTS, "only calm time there would do it");
    }
  }
  ok("the thorns' page takes her to food and shelter");

  // Another blow voids the guess; a death ends the page; a new life starts clean.
  {
    const game = storm(350);
    game.guess(2);
    const { harms_here } = game.view;
    until(game, ({ view }) => view.harms_here > harms_here);
    assert.deepEqual([game.page.phase, game.page.guess, game.page.retry], ["asking", null, true]);
    game.shelter();
    game.hasten();
    for (let i = 0; i < 40 && !game.view.dead; i++) {
      game.act("carry", 0);
      game.act("hurt");
    }
    assert.deepEqual([game.view.dead, game.page.phase, game.page.note], [true, "waiting", "died"]);
    clean(game);
    game.act("stay", true);
    game.rebirth();
    clean(game);
    assert.deepEqual([game.view.dead, game.page.note, game.diary.length, game.pace], [false, "", 0, 30]);
  }
  // The fence opens by itself when her stress rises, and the visitor can still close it.
  {
    const game = visit(soul, 355);
    game.act("carry", 0);
    game.act("stay", true);
    until(game, ({ view }) => view.stress >= RISK);
    assert.deepEqual([game.view.dead, game.stay, game.diary.at(-1).kind], [false, false, "opened"]);
    game.act("stay", true);
    game.second();
    assert.equal(game.stay, true);
  }
  // A place she lived in for hours forgives too slowly to be a page, and the page says so instead of waiting in silence.
  {
    const view = { ...visit(soul, 1).view, place: notebook.BRAMBLES, event: "hurt", harms_here: 1, harms_before: 0, calm_here: 0, lived_here: 4000 };
    const page = notebook.see(notebook.blank(), view, view, "world", { stay: false, calm: false });
    assert.deepEqual([page.phase, page.note], ["waiting", "long"]);
  }
  // Nobody answers: she may heal or the page may end, but it never waits forever.
  for (const seed of seeds(10, 360)) {
    const game = storm(seed);
    const opened = game.page.at;
    for (let t = 0; t <= notebook.WINDOW + 1 && !game.view.dead && game.page.at === opened; t++) game.second();
    assert(game.view.dead || game.page.at !== opened || !game.page.urgent, `seed ${seed} still slow`);
  }
  ok("new blows, deaths, new lives and nobody answering");

  // What is kept, and what storage can do to it.
  const box = (value) => ({ value, getItem() { return this.value; }, setItem(_, next) { this.value = next; } });
  const good = box(null);
  const done = heal(301).page;
  notebook.save(good, done);
  assert.deepEqual(notebook.load(good).answer, done.answer);
  const broken = ["", "{", "null", "[]", '{"version":0}', '{"version":1}', '{"version":1,"answer":{"guess":7,"calm":1,"blows":1,"lived":1}}',
    good.value.replace(/"calm":\d+/, '"calm":"<b>"'), good.value.replace('"version":1', '"version":2')];
  for (const value of broken) assert.deepEqual(notebook.load(box(value)), notebook.blank(), value);
  assert.deepEqual(notebook.load(null), notebook.blank());
  notebook.save({ setItem() { throw new Error("full"); } }, done);
  const untouched = box("mine");
  notebook.save(untouched, storm(302).page);
  assert.equal(untouched.value, "mine", "only an answer is saved");
  ok("broken, old, blocked and full storage");

  // The same words in the three languages, with the same blanks to fill.
  const shape = (x) => (typeof x === "string" ? (x.match(/(?<!\{)\{\w+\}(?!\})/g) ?? []).sort() : Object.fromEntries(Object.entries(x).map(([k, v]) => [k, shape(v)])));
  const words = (lang) => JSON.parse(readFileSync(new URL(`../text/${lang}.json`, import.meta.url), "utf8"));
  for (const lang of ["pt-br", "zh-cn"]) assert.deepEqual(shape(words(lang)), shape(words("en")), lang);
  ok("three languages");

  const results = await heavy;
  results.slice(0, 2 * SEEDS).forEach((found, i) => assert.equal(found, "", `life ${i}, ${found}`));
  ok(`${2 * SEEDS} lives of ${SECONDS} s are identical with and without the game, every second`);

  const deaths = results.slice(2 * SEEDS).filter((life) => life.dead);
  for (const { cause, stress, wellbeing, pleasure } of deaths) {
    if (cause === "body") assert(stress > STRESS_LIMIT && wellbeing < WELLBEING_LIMIT);
    if (cause === "despair") assert(pleasure < DESPAIR);
  }
  const warned = deaths.filter((life) => life.cause === "body").map((life) => life.real).sort((a, b) => a - b);
  const tenth = warned[Math.floor(warned.length / 10)];
  assert(warned.length > 50 && tenth >= 10, `one body death in ten comes ${tenth} s after the warning`);
  ok(`at 30×, slowed to ${SLOW}×, 9 in 10 of ${warned.length} body deaths come ${tenth.toFixed(1)} s or more after the warning`);
}
