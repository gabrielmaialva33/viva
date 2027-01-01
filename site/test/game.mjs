// The game may read her and change the world around her, nothing else. Run after `gleam build` in site/live:
//   node site/test/game.mjs
// It runs the controller the page runs (game/visit.js) next to bare calls to the soul, and compares everything she is,
// every second.
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { availableParallelism } from "node:os";
import { isMainThread, parentPort, Worker, workerData } from "node:worker_threads";
import { DESPAIR, lacking, STRESS_LIMIT, WELLBEING_LIMIT } from "../assets/game/body.js";
import { happened, TRUSTS } from "../assets/game/journal.js";
import { replay } from "../assets/game/life.js";
import * as notebook from "../assets/game/notebook.js";
import { clock, FAST, NORMAL, RISK, SLOW } from "../assets/game/pace.js";
import { TRUCE, visit } from "../assets/game/visit.js";
import { BRAMBLES, hasFood, hostile, ORDER } from "../assets/places.js";
import { fearOf } from "../assets/village/fear.js";
import { mood } from "../assets/village/mood.js";
import * as hrr from "../live/build/dev/javascript/viva/viva/memory/hrr.mjs";
import * as sensory from "../live/build/dev/javascript/viva/viva/memory/imprint/sensory.mjs";
import { advance, Step } from "../live/build/dev/javascript/viva/viva/soul/soul.mjs";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";

/** First difference between two worlds, or "". */
function differ(a, b, path = "world") {
  if (Object.is(a, b)) return "";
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
    plan.set(
      t,
      [
        ["feed"],
        ["carry", roll(4)],
        ["stay", roll(2) === 1],
        ["calm", roll(2) === 1],
        ["carry", 2 + roll(2)],
        ["hurt"],
      ][roll(6)],
    );
  }
  return plan;
}

/**
 * Lives one life twice, step by step: the game as the page runs it, and a reference with bare calls to the soul. The
 * reference never asks the game anything. It has its own world, its own switches and its own copy of the notebook, fed
 * with what it sees in its own world, and decides from them what the visitor does next. Returns the first difference in
 * her, in the switches or in the notebook, or "".
 *
 * `plan` is what the visitor does in her world and when. `band` is the guess, or null for "skip it"; `answer` is
 * whether they press the page's button. `cheat` is a game that breaks the rule.
 */
function lockstep(seed, plan, seconds, { band = null, answer = false, cheat = () => {} } = {}) {
  const game = visit(soul, seed);
  game.choose(30);
  let world = soul.new$(seed);
  let page = notebook.blank();
  const ways = { stay: false, calm: false };
  let truce = null; // her age when the storms come back after she heals
  let found = "";

  const compare = (t, by) => {
    const difference =
      differ(world, game.world) ||
      differ(page, game.page, "page") ||
      differ(ways, { stay: game.stay, calm: game.calm }, "switches");
    if (difference) found ||= `second ${t}, ${by}: ${difference}`;
  };
  /** The reference sees what it did, and lets go of what it should. */
  const change = (by, next) => {
    const before = soul.look(world);
    world = next;
    const after = soul.look(world);
    const was = page.phase;
    if (after.stress >= RISK && before.stress < RISK && !after.dead) ways.stay = false;
    page = notebook.see(page, before, after, by, ways);
    const trusts =
      by === "world" &&
      before.place === after.place &&
      after.harms_here + after.harms_before > 0 &&
      before.trust <= TRUSTS &&
      after.trust > TRUSTS;
    const dropped = by === "hurt" && was !== "waiting" && page.phase === "waiting";
    const answered = page.phase === "answered" && was !== "answered";
    if (after.dead || dropped) {
      ways.stay = ways.calm = false;
      truce = null;
    } else if (trusts || answered) {
      ways.stay = false;
      if (answered && was === "watching") ways.calm = true;
      if (ways.calm) truce = after.age + 60;
    } else if (truce !== null && after.age > truce - 0.5) {
      truce = null;
      ways.calm = false;
    }
  };
  const deeds = {
    feed: () => change("feed", soul.feed(world)),
    hurt: () => change("hurt", soul.hurt(world)),
    carry: (place) => change("carry", soul.carry(world, place)),
    stay: (on) => {
      ways.stay = on;
      change("stay", world);
    },
    calm: (on) => {
      truce = null;
      ways.calm = on;
      change("calm", world);
    },
  };
  const step = (t, by, theirs, mine) => {
    theirs();
    cheat(game, t, by);
    mine();
    compare(t, by);
  };

  for (let t = 0; t < seconds && !found; t++) {
    if (soul.look(world).dead) {
      step(t, "rebirth", game.rebirth, () => {
        world = soul.next_life(world);
        page = notebook.reborn(page);
      });
    }
    const [deed, value] = plan.get(t) ?? [];
    if (deed)
      step(
        t,
        deed,
        () => game.act(deed, value),
        () => deeds[deed](value),
      );
    // What the page's own buttons do to her world is written here too, not read from the game.
    if (answer && page.phase === "rescue") step(t, "rescue", game.shelter, () => deeds.carry(1));
    if (page.phase === "asking" && band === null)
      step(t, "skip", game.later, () => {
        page = notebook.later(page);
      });
    if (page.phase === "asking") {
      step(
        t,
        "guess",
        () => game.guess(band),
        () => {
          page = notebook.guess(page, band);
          change("guess", world);
        },
      );
    }
    if (answer && page.phase === "watching" && notebook.missing(soul.look(world), ways) !== "") {
      step(t, "shelter", game.shelter, () => {
        if (!ways.calm) deeds.calm(true);
        if (!ways.stay) deeds.stay(true);
        if (soul.look(world).place !== 3) deeds.carry(3);
      });
    }
    if (page.phase === "watching" && t % 7 === 0) step(t, "hasten", game.hasten, () => {});
    if (page.phase === "answered")
      step(t, "again", game.again, () => {
        page = notebook.again(page);
      });
    // One second of hers, through the clock the page uses and in frames too short for a second, as on the screen.
    step(
      t,
      "second",
      () => {
        for (const part of [0.3, 0.3, 0.3, 0.1 + 1e-9]) game.pass(part / game.pace);
      },
      () => change("world", soul.second(world, ways.stay, ways.calm)),
    );
  }
  lockstep.last = game;
  return found;
}

const SECONDS = 1200;
const SEEDS = 24;
const FAIR_LIVES = 200;
const HEEDED = 300;
/** Lives where doing what the warning says comes too late, the first one sooner than in any other of 9000. */
const LATE = [4003, 352, 1052, 6337, 7588, 8833, 1276, 3803, 4162];
/** Lives that end with two needs under 30% at the same time, which halves the time stress takes. */
const JOINT = [9377, 9484];
/** Lives that end in despair one second after the warning, by a last blow. */
const SUDDEN = [9152, 9166, 9353];

const jobs = {
  /** A busy visitor who guesses, skips or uses the page's buttons, and hurts her now and then. */
  busy: (seed) =>
    lockstep(seed, visitor(seed, SECONDS), SECONDS, { band: [null, 0, 1, 2][seed % 4], answer: seed % 3 > 0 }),
  /** Somebody who only watches and guesses. */
  watched: (seed) => lockstep(seed, new Map(), SECONDS, { band: seed % 3 }),
  /**
   * Somebody who keeps her in the bushes and answers the first warning of her mood in one of three ways: takes her to the
   * tree without holding her there, stops the storms and brings them back, or takes her out and back. Real seconds from
   * the warning to her death, or how long the clock stayed slow if she lived.
   */
  heeds(seed) {
    const game = visit(soul, seed);
    game.choose(30);
    game.act("carry", 3);
    game.act("stay", true);
    let [now, warned] = [0, null];
    const frames = (count) => {
      for (let i = 0; i < count && !game.view.dead; i++) (now += 32), game.pass(0.032);
    };
    while (!game.view.dead && game.view.age < 3600 && !game.sinking) frames(1);
    if (game.view.dead || !game.sinking) return null;
    warned = now;
    frames(15);
    if (seed % 3 === 0) game.act("stay", false), game.act("carry", 1);
    else if (seed % 3 === 1) game.act("calm", true), frames(6), game.act("calm", false);
    else game.act("carry", 1), frames(6), game.act("carry", 3);
    while (!game.view.dead && game.sinking && now - warned < 600_000) frames(1);
    return { dead: game.view.dead, real: (now - warned) / 1000 };
  },
  /** A death nobody prevents, at the fastest speed: real seconds from the last time the clock slowed to the end. */
  fair(seed) {
    const game = visit(soul, seed);
    game.choose(30);
    // The clock of the page, with frames of 100 ms and a window being resized all the time.
    const tick = clock();
    let joint = 0;
    let [now, risk, low] = [0, null, null];
    while (game.view.age < 3600 && !game.view.dead) {
      game.pass(tick((now += 50)) ?? 0);
      game.pass(tick((now += 50), true) ?? 0);
      const { view } = game;
      if (view.dead) break;
      risk = view.stress >= RISK ? (risk ?? now) : null;
      low = game.sinking ? (low ?? now) : null;
      joint = lacking(view).length;
    }
    const { dead, cause, stress, wellbeing, pleasure } = game.view;
    return {
      dead,
      cause,
      stress,
      wellbeing,
      pleasure,
      joint,
      real: (now - ((cause === "despair" ? low : risk) ?? now)) / 1000,
    };
  },
};

if (!isMainThread) {
  parentPort.postMessage(workerData.map(([job, seed]) => jobs[job](seed)));
} else {
  const pool = async (list) => {
    const size = Math.min(8, availableParallelism());
    const shares = Array.from({ length: size }, (_, i) => list.filter((_, j) => j % size === i));
    const done = await Promise.all(
      shares.map(
        (share) =>
          new Promise((resolve, reject) => {
            new Worker(new URL(import.meta.url), { workerData: share }).on("message", resolve).on("error", reject);
          }),
      ),
    );
    return list.map((_, j) => done[j % size][Math.floor(j / size)]);
  };
  const seeds = (count, from) => Array.from({ length: count }, (_, i) => from + i);
  const job = (name, list) => list.map((seed) => [name, seed]);
  const heavy = pool([
    ...job("busy", seeds(SEEDS, 1)),
    ...job("watched", seeds(SEEDS, 101)),
    ...job("fair", [...seeds(FAIR_LIVES, 9001), ...JOINT, ...SUDDEN]),
    ...job("heeds", [...seeds(HEEDED, 1), ...LATE]),
  ]);
  const ok = (what) => console.log(`ok  ${what}`);

  // The comparison has to notice a game that cheats, even where the page shows nothing.
  const plan = visitor(5, 300).set(50, ["feed"]);
  const once = (when, how) => (game, t, by) => t === when && by === "second" && how(game);
  const cheats = {
    "feeds her in secret": once(100, (game) => game.act("feed")),
    "lives an extra second": once(100, (game) => game.second()),
    "touches her stress": once(100, (game) => (game.world.state.body.stress += 1e-9)),
    "makes a memory weigh more": once(299, (game) => (game.world.state.karma_bank.memories.head.karma_weight += 1e-9)),
    "draws from her dice": once(100, (game) => (game.world.dice = soul.second(game.world, false, false).dice)),
    "starts her over with every apple": (game, _, by) =>
      by === "feed" && (game.world.state = soul.next_life(game.world).state),
    "closes the fence": once(100, (game) => game.act("stay", !game.stay)),
    "stops the storms": once(100, (game) => game.act("calm", !game.calm)),
    "counts one more sight": once(100, (game) => (game.world.state.imprint.total_observations += 1)),
  };
  assert.equal(lockstep(5, plan, 300), "");
  for (const [name, cheat] of Object.entries(cheats))
    assert.notEqual(lockstep(5, plan, 300, { cheat }), "", `not caught: ${name}`);

  // These hide behind something the visitor did, so each one gets the visit it needs.
  const held = new Map([
    [0, ["carry", 3]],
    [1, ["stay", true]],
  ]);
  const hit = new Map([
    [0, ["stay", true]],
    [1, ["calm", true]],
    [2, ["hurt"]],
  ]);
  const hidden = {
    "lets go of her after a blow by hand": [
      hit,
      {},
      (game, _, by) => by === "hurt" && (game.act("stay", false), game.act("calm", false)),
    ],
    "feeds her while the page is open": [
      held,
      { band: 1, answer: true },
      (game, t, by) => {
        if (t !== 0 || by !== "carry") return;
        const { pass } = game;
        game.pass = (real) => (game.page.phase === "watching" && game.act("feed"), pass(real));
      },
    ],
    "feeds her between two seconds": [
      held,
      { band: 1, answer: true },
      (game, t, by) => {
        if (t !== 0 || by !== "carry") return;
        const { pass } = game;
        game.pass = (real) => {
          if (game.page.phase === "watching" && real * game.pace < 0.9) game.world.state.body.satiety = 1;
          pass(real);
        };
      },
    ],
    "makes up a question": [
      new Map(),
      { band: 1, answer: true },
      (game, t, by) => t === 1 && by === "second" && Object.assign(game.page, { phase: "asking", urgent: true, at: 1 }),
    ],
  };
  for (const [name, [visitor, how, cheat]] of Object.entries(hidden)) {
    assert.equal(lockstep(3, visitor, 100, how), "", name);
    assert.notEqual(lockstep(3, visitor, 100, { ...how, cheat }), "", `not caught: ${name}`);
  }
  ok(`${Object.keys(cheats).length + Object.keys(hidden).length} planted cheats are caught`);

  // Seed and deeds are the whole life.
  assert.equal(lockstep(6, visitor(6, 900), 900, { band: 1, answer: true }), "");
  const long = lockstep.last;
  const record = JSON.parse(JSON.stringify(long.record()));
  assert(record.deeds.length > 5);
  assert.equal(differ(long.world, replay(soul, record).world), "");
  assert(Object.isFrozen(long.view));
  const alive = visit(soul, 1);
  alive.rebirth();
  assert.equal(alive.view.life, 1, "only a death starts another life");
  ok("a life can be lived again from its record");

  // Nothing but the seed and the deeds: neither luck nor a clock of the machine can reach her, in any life.
  {
    const closed = [
      [Math, "random"],
      [Date, "now"],
      [performance, "now"],
      [crypto, "getRandomValues"],
    ].map(([owner, name]) => {
      const was = Object.getOwnPropertyDescriptor(owner, name);
      const value = () => assert.fail(`she used ${name}`);
      Object.defineProperty(owner, name, { value, configurable: true, writable: true });
      return () => (was ? Object.defineProperty(owner, name, was) : delete owner[name]);
    });
    const gestures = [soul.feed, soul.comfort, soul.scare, soul.hurt, (world) => soul.carry(world, 3), soul.next_life];
    try {
      let world = soul.new$(3);
      for (const gesture of [...gestures, ...gestures]) {
        world = gesture(world);
        for (let t = 0; t < 120; t++) world = soul.second(world, t % 2 === 0, t % 3 === 0);
        soul.look(world);
        soul.places(world);
      }
    } finally {
      for (const open of closed) open();
    }
  }
  // Her vectors for light and sound, and one sum over all there are. test/imprint_test.gleam has the same numbers.
  {
    const bins = Array.from({ length: 11 }, (_, bin) => bin);
    let all = sensory.new$(256);
    for (const bin of bins)
      for (const pleasure of [0.5, -0.5]) [all] = sensory.observe(all, bin * 100, bin * 100, true, pleasure, 1, 1);
    const numbers = (known) => known.hrr.vector.data.toArray();
    const by = (known) => known.toSorted((a, b) => a.stimulus.level - b.stimulus.level).map(numbers);
    const known = sensory.all_associations(all).toArray();
    const light = by(known.filter((k) => k.stimulus instanceof sensory.Light));
    const sound = by(known.filter((k) => k.stimulus instanceof sensory.Sound));
    const vectors = [...light, ...sound, numbers(all.touch_positive[0]), numbers(all.touch_negative[0])];
    assert.equal(vectors.length, 24);
    assert.equal(light[5][0], 0.0206935127793472);
    assert.equal(sound[2][0], 0.046209141897807685);
    assert.equal(
      vectors.flat().reduce((sum, x) => x - sum * 0.9921875, 0),
      -0.0022369232493164443,
    );
    assert(hrr.seeded(4, 7) instanceof hrr.HRR);
  }
  ok("she takes nothing from the machine, and her vectors are the ones of Erlang");

  // What only JavaScript can send. A bad seed is a good one for her, always the same, and the rest changes nothing.
  for (const [seed, good] of [
    [NaN, 0],
    [Infinity, 0],
    [-Infinity, 0],
    [0.5, 0],
    [7.9, 7],
    [-7.9, -7],
    [-0, -0],
    [2 ** 52, 2 ** 52],
    [2 ** 52 + 1, 0],
    [2 ** 73, 2 ** 73 % (2 ** 52 + 1)],
  ])
    assert.equal(differ(soul.new$(seed), soul.new$(good)), "", `seed ${seed}`);
  {
    const world = soul.carry(soul.hurt(soul.new$(3)), 3);
    for (const place of [NaN, 1.5, -1, 4, Number.MAX_VALUE, Infinity, "2", undefined])
      assert.equal(soul.carry(world, place), world, `place ${place}`);
    for (const dt of [NaN, Infinity, -Infinity, 0, -1]) assert.equal(advance(world.state, new Step(dt)), world.state);
    const old = advance(world.state, new Step(1e308));
    assert.equal(old.age, 1e308);
    assert.equal(advance(old, new Step(1e308)), old);
  }
  ok("a wrong seed, place or step cannot break her");

  // Healing never makes her remember: a blow in high spirits and a sad kindness in the same place.
  {
    let world = soul.new$(23);
    for (let i = 0; i < 6; i++) world = soul.comfort(world);
    world = soul.carry(soul.hurt(soul.carry(world, 3)), 1);
    for (let i = 0; i < 4; i++) world = soul.hurt(world);
    world = soul.carry(soul.carry(soul.comfort(soul.carry(world, 3)), 1), 3);
    const felt = new Set();
    for (let t = 0, was; t < 700; t++) {
      felt.add((was = mood(soul.look(world), was)));
      world = soul.second(world, true, true);
    }
    assert(!felt.has("remembers"), [...felt].join());
    // A plain fear is still there at first, and calm ends it.
    world = soul.carry(soul.carry(soul.hurt(soul.hurt(soul.carry(soul.new$(3), 3))), 1), 3);
    assert.equal(mood(soul.look(world)), "remembers");
    for (let t = 0; t < 700; t++) world = soul.second(world, true, true);
    assert.notEqual(mood(soul.look(world), "remembers"), "remembers");
  }
  ok("only a real fear makes her remember");

  // What the page tells today after 591 frights and comforts in no time and then a storm: hurt and trusting again in one
  // second. Nobody is that fast. See burst_then_storm_test in site/live/test.
  {
    let before = soul.carry(soul.new$(41), 3);
    for (let i = 0; i < 591; i++) before = soul.comfort(soul.scare(before));
    const after = soul.second(before, true, false);
    const lines = happened(soul.look(before), soul.look(after), "world");
    assert.deepEqual(
      lines.map(({ kind }) => kind),
      ["storm", "trust"],
    );
    assert.deepEqual([fearOf(soul, before)?.left, fearOf(soul, after)], [2, null]);
  }
  ok("a burst of blows and then a storm: the journal says storm, then trust");

  // Only life.js speaks to the soul, and the page gives it nothing but the module.
  const source = (path) =>
    readFileSync(new URL(`../assets/${path}`, import.meta.url), "utf8").replace(/^\s*(\/\/|\/?\*).*$/gm, "");
  const files = (folder) =>
    readdirSync(new URL(`../assets/${folder}`, import.meta.url)).filter((name) => name.endsWith(".js"));
  for (const name of files("game/")) {
    const code = source(`game/${name}`);
    assert.doesNotMatch(code, /Math\.random|Date\b|soul\.js/, name);
    if (name !== "life.js") assert.doesNotMatch(code, /\bsoul\.|\bworld\s*[.=]/, name);
  }
  assert.deepEqual(source("home.js").match(/\bsoul\b(?!\.js)[^;,\n]*/g), ['soul from "./soul.js"', "soul"]);
  for (const name of files("home/")) assert.doesNotMatch(source(`home/${name}`), /\bsoul\b|\blife\.js/, name);
  for (const path of ["home.js", ...files("home/").map((name) => `home/${name}`)])
    assert.doesNotMatch(source(path), /\.world\b|\brecord\b/, path);
  ok("one door between the page and her");

  // What the page believes about each place is what the soul's world does there.
  assert.deepEqual([...ORDER].sort(), [0, 1, 2, 3]);
  for (const place of ORDER) {
    let world = soul.carry(soul.new$(1), place);
    assert.equal(world.state.body.food_supply, hasFood(place) ? 1 : 0, `food in place ${place}`);
    const events = new Set();
    for (let t = 0; t < 300 && !soul.look(world).dead; t++)
      events.add(soul.look((world = soul.second(world, true, false))).event);
    events.delete("");
    assert.deepEqual([...events], [hostile(place) ? "hurt" : "kind"], `what happens in place ${place}`);
  }
  ok("the page knows which places have food and which ones hurt");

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
  const clean = (game) =>
    assert.deepEqual([game.stay, game.calm, game.boost, game.truce], [false, false, false, false]);
  const healed = (game) => assert.deepEqual([game.stay, game.calm, game.boost, game.truce], [false, true, false, true]);

  // The page, from the storm to the answer.
  const bands = [0, 0, 0];
  for (const seed of seeds(20, 301)) {
    const game = heal(seed);
    const { phase, answer, urgent } = game.page;
    assert.deepEqual([phase, answer.guess, urgent, game.view.place], ["answered", seed % 3, false, 3], `seed ${seed}`);
    assert(game.view.trust > TRUSTS);
    assert.equal(
      answer.calm,
      Math.floor(notebook.calmNeeded(answer.lived, answer.blows)) + 1,
      "the first second past the rule",
    );
    bands[notebook.bandOf(answer.calm)]++;
    healed(game);
  }
  assert(
    bands.every((n) => n > 0),
    `an option is never right: ${bands}`,
  );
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
  // A storm nobody answers slows time once. The next ones go by at the chosen speed, until somebody does something.
  {
    const next = (game) => {
      const { at } = game.page;
      return until(game, ({ page }) => page.phase === "asking" && page.at !== at);
    };
    const alone = () => {
      for (let seed = 320; ; seed++) {
        const game = visit(soul, seed);
        game.choose(30);
        game.act("carry", 3);
        until(game, ({ page }) => page.phase === "asking");
        if (!game.view.dead)
          assert.deepEqual([game.page.urgent, game.pace <= SLOW], [true, true], "the first question waits");
        if (!next(game).view.dead && game.page.ignored) return game;
      }
    };
    const game = alone();
    assert.equal(game.page.urgent, false, "nobody is there to wait for");
    game.guess(1);
    assert.deepEqual(
      [game.page.phase, game.page.urgent, game.pace <= SLOW],
      ["watching", true, true],
      "a guess brings the wait back",
    );
    const back = alone();
    back.act("feed");
    assert.deepEqual(
      [back.page.phase, back.page.ignored, back.page.urgent],
      ["asking", false, true],
      "so does anything else the visitor does",
    );
  }
  ok("the clock slows in a crisis and comes back, and waits once for somebody who isn't there");

  // After she heals no storm reaches her for a minute of hers. The rest of her life goes on: hunger, blows by hand, death.
  {
    let struck = 0;
    for (const seed of seeds(20, 301)) {
      const game = heal(seed);
      const { age } = game.view;
      const before = game.world.state;
      while (game.truce && !game.view.dead) {
        game.second();
        assert.notEqual(game.view.event, "hurt", `seed ${seed}`);
      }
      assert(game.view.dead || Math.round(game.view.age - age) === TRUCE, `seed ${seed}: ${game.view.age - age} s`);
      assert.notEqual(game.world.state, before);
      if (game.view.dead) continue;
      clean(game);
      game.act("carry", 3);
      until(game, ({ view }) => view.event === "hurt" || view.age > age + 400);
      struck += game.view.event === "hurt";
    }
    assert(struck > 10, `the storms come back: ${struck}`);
    const hand = heal(301);
    const { pleasure, satiety } = hand.view;
    hand.act("hurt");
    assert(hand.view.pleasure < pleasure, "a blow by hand still hurts");
    until(hand, ({ truce }) => !truce);
    assert(hand.view.satiety < satiety || hand.view.activity === "foraging", "she still gets hungry");
    const fenced = heal(304);
    fenced.act("stay", true);
    until(fenced, ({ truce, stay }) => !truce || !stay);
    assert(fenced.view.dead || fenced.view.stress >= RISK || fenced.stay, "the end of the truce opens no fence");
    // The same healing and the same truce, next to the bare soul.
    const visitor = new Map([
      [0, ["carry", 3]],
      [1, ["stay", true]],
    ]);
    let healings = 0;
    for (const seed of seeds(4, 301)) {
      let truces = 0;
      const cheat = (game, _, by) => {
        truces += by === "second" && game.truce;
      };
      assert.equal(lockstep(seed, visitor, 1000, { band: 1, answer: true, cheat }), "", `seed ${seed}`);
      healings += truces >= TRUCE;
    }
    assert(healings > 0, "no healing was compared");
    const asked = heal(302);
    asked.act("calm", false);
    clean(asked);
    asked.act("calm", true);
    until(asked, ({ view }) => view.age > 1e9, TRUCE * 2);
    assert(asked.view.dead || asked.calm, "a shelter the visitor asked for is theirs to end");
    // Healed in one place and then in another, the second healing gets its own whole truce.
    const twice = visit(soul, 3);
    twice.choose(30);
    twice.act("carry", 3);
    twice.act("stay", true);
    until(twice, ({ page }) => page.phase === "asking");
    twice.guess(1);
    twice.shelter();
    until(twice, ({ view }) => view.age >= 667);
    twice.act("carry", 1);
    twice.act("hurt");
    until(twice, ({ truce }) => truce);
    assert(twice.truce && twice.view.place === 1);
    twice.act("stay", true);
    until(twice, ({ view }, start = (twice.first ??= twice.view.age)) => view.age >= start + 57);
    assert(twice.truce);
    twice.act("carry", 3);
    until(twice, ({ page }) => page.phase === "answered");
    const again = twice.view.age;
    assert(twice.truce && twice.page.phase === "answered");
    until(twice, ({ truce }) => !truce);
    assert.equal(Math.round(twice.view.age - again), TRUCE, "the second truce was cut short");
    const gone = heal(303);
    for (let i = 0; i < 40 && !gone.view.dead; i++) gone.act("hurt");
    assert.equal(gone.view.dead, true, "the truce doesn't keep her alive");
    clean(gone);
  }
  ok(`${TRUCE} s of hers without storms after she heals, and nothing else held back`);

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
    assert.deepEqual(
      [game.view.place, game.page.phase, game.page.note, game.pace],
      [notebook.REFUGE, "waiting", "rescued", 30],
    );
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
    const view = {
      ...visit(soul, 1).view,
      place: BRAMBLES,
      event: "hurt",
      harms_here: 1,
      harms_before: 0,
      calm_here: 0,
      lived_here: 4000,
    };
    const page = notebook.see(notebook.blank(), view, view, "world", { stay: false, calm: false });
    assert.deepEqual([page.phase, page.note], ["waiting", "long"]);
  }
  // Dead with no page open: the fence and the storms are let go all the same.
  {
    const game = visit(soul, 3);
    game.act("calm", true);
    game.act("stay", true);
    for (let i = 0; i < 40 && !game.view.dead; i++) game.act("hurt");
    assert.equal(game.view.dead, true);
    clean(game);
  }
  // A fatal blow by hand still marks the place for her next life.
  {
    const game = visit(soul, 3);
    game.act("hurt");
    game.act("hurt");
    game.act("carry", BRAMBLES);
    game.act("hurt");
    assert.deepEqual([game.view.dead, game.page.marked, game.page.note], [true, true, ""]);
    game.rebirth();
    game.act("carry", BRAMBLES);
    game.act("stay", true);
    until(game, ({ view }) => view.harms_here > 0);
    assert.equal(game.page.phase, "waiting");
  }
  // Out of the thorns and hurt at the brambles in the same second: the question opens, slowly.
  {
    const ways = { stay: false, calm: false };
    const at = (place, event) => ({
      ...visit(soul, 1).view,
      place,
      event,
      trust: 0,
      harms_here: 1,
      harms_before: 0,
      calm_here: 0,
      lived_here: 10,
    });
    const rescue = notebook.see(notebook.blank(), at(2, ""), at(2, "hurt"), "world", ways);
    const next = notebook.see(rescue, at(2, ""), at(3, "hurt"), "world", ways);
    assert.deepEqual([rescue.phase, next.phase, next.urgent], ["rescue", "asking", true]);
  }
  // Storms let back in while she waits: slow again, and no fast-forward left over.
  {
    const game = storm(3);
    game.choose(5);
    game.guess(1);
    game.shelter();
    game.hasten();
    assert.equal(game.pace, 30);
    game.act("calm", false);
    until(game, ({ page }) => page.phase === "asking");
    assert.deepEqual([game.page.urgent, game.page.retry, game.pace <= SLOW, game.boost], [true, true, true, false]);
    game.later();
    game.act("carry", 0);
    assert.equal(game.pace, 5);
  }
  // Healed in the very second she walks back in: the page ends, so what it asked for ends too.
  {
    const game = storm(3);
    game.guess(1);
    game.shelter();
    game.hasten();
    until(game, ({ view }) => view.age >= 667);
    game.act("stay", false);
    game.act("carry", 1);
    until(game, ({ page }) => page.phase === "answered");
    assert.equal(game.page.phase, "answered");
    healed(game);
  }
  // A blow after the deadline asks again from the start. It does not keep an old question open.
  {
    const ways = { stay: true, calm: false };
    const at = (age) => ({
      ...visit(soul, 1).view,
      place: 3,
      event: "hurt",
      trust: 0,
      harms_here: 1,
      harms_before: 0,
      calm_here: 0,
      lived_here: 10,
      age,
    });
    const first = notebook.see(notebook.blank(), at(0), at(1), "world", ways);
    const soon = notebook.see(first, at(1), at(notebook.WINDOW), "world", ways);
    const late = notebook.see(first, at(1), at(notebook.WINDOW + 2), "world", ways);
    assert.deepEqual([soon.at, late.at], [1, notebook.WINDOW + 2]);
  }
  assert.deepEqual([599, 600, 900, 901].map(notebook.bandOf), [0, 1, 1, 2]);
  // Nobody answers: she may heal or the page may end, but it never waits forever.
  for (const seed of seeds(10, 360)) {
    const game = storm(seed);
    const opened = game.page.at;
    for (let t = 0; t <= notebook.WINDOW + 1 && !game.view.dead && game.page.at === opened; t++) game.second();
    assert(game.view.dead || game.page.at !== opened || !game.page.urgent, `seed ${seed} still slow`);
  }
  ok("new blows, deaths, new lives and nobody answering");

  // What is kept, and what storage can do to it.
  const box = (value) => ({
    value,
    getItem() {
      return this.value;
    },
    setItem(_, next) {
      this.value = next;
    },
  });
  const good = box(null);
  const done = heal(301).page;
  notebook.save(good, done);
  assert.deepEqual(notebook.load(good).answer, done.answer);
  const broken = [
    "",
    "{",
    "null",
    "[]",
    '{"version":0}',
    '{"version":1}',
    '{"version":1,"answer":{"guess":7,"calm":1,"blows":1,"lived":1}}',
    '{"version":1,"answer":{"guess":0,"calm":0,"blows":1,"lived":0}}',
    '{"version":1,"answer":{"guess":1,"calm":600,"blows":1,"lived":0}}',
    good.value.replace(/"calm":\d+/, '"calm":"<b>"'),
    good.value.replace('"version":1', '"version":2'),
  ];
  for (const value of broken) assert.deepEqual(notebook.load(box(value)), notebook.blank(), value);
  assert.deepEqual(notebook.load(null), notebook.blank());
  notebook.save(
    {
      setItem() {
        throw new Error("full");
      },
    },
    done,
  );
  const untouched = box("mine");
  notebook.save(untouched, storm(302).page);
  assert.equal(untouched.value, "mine", "only an answer is saved");
  ok("broken, old, blocked and full storage");

  // The same words in the three languages, with the same blanks to fill.
  const shape = (x) =>
    typeof x === "string"
      ? (x.match(/(?<!\{)\{\w+\}(?!\})/g) ?? []).sort()
      : Object.fromEntries(Object.entries(x).map(([k, v]) => [k, shape(v)]));
  const words = (lang) => JSON.parse(readFileSync(new URL(`../text/${lang}.json`, import.meta.url), "utf8"));
  for (const lang of ["pt-br", "zh-cn"]) assert.deepEqual(shape(words(lang)), shape(words("en")), lang);
  for (const lang of ["en", "pt-br", "zh-cn"]) {
    const {
      live: { game },
      guess0,
      guess1,
      guess2,
      normal,
      fast,
      hasten,
    } = words(lang);
    const [first, last] = notebook.MARKS;
    const numbers = (sentence) => (sentence.match(/\d+/g) ?? []).map(Number);
    for (const guesses of [game.guesses, [guess0, guess1, guess2]])
      assert.deepEqual(
        guesses.map(numbers),
        [[first], [first, last], [last]],
        `${lang}: the guesses and the marks disagree`,
      );
    assert.deepEqual(
      [normal, fast, hasten].map(numbers),
      [[NORMAL], [FAST], [FAST]],
      `${lang}: the buttons and the speeds disagree`,
    );
    assert.match(
      game.diary.stress_blow,
      new RegExp(`(?<!\\d)${RISK * 100}%`),
      `${lang}: the diary and the brake disagree about where a crisis starts`,
    );
  }
  ok("three languages");

  const results = await heavy;
  results.slice(0, 2 * SEEDS).forEach((found, i) => assert.equal(found, "", `life ${i}, ${found}`));
  ok(`${2 * SEEDS} lives of ${SECONDS} s are identical with and without the game, every second`);

  const fair = FAIR_LIVES + JOINT.length + SUDDEN.length;
  const deaths = results.slice(2 * SEEDS, 2 * SEEDS + fair).filter((life) => life.dead);
  for (const { cause, stress, wellbeing, pleasure } of deaths) {
    if (cause === "body") assert(stress > STRESS_LIMIT && wellbeing < WELLBEING_LIMIT);
    if (cause === "despair") assert(pleasure < DESPAIR);
  }
  const wait = (lives) => lives.map((life) => life.real).sort((a, b) => a - b);
  const body = deaths.filter((life) => life.cause === "body");
  const [warned, joint, despair] = [
    body,
    body.filter((life) => life.joint > 1),
    deaths.filter((life) => life.cause === "despair"),
  ].map(wait);
  assert(warned.length > 50 && warned[0] >= 10, `a body death comes ${warned[0]} s after the warning`);
  assert.equal(joint.length, JOINT.length, "the lives with two needs at once still end like that");
  assert(
    despair.length >= SUDDEN.length && despair[0] >= 10,
    `a death of despair comes ${despair[0]} s after the warning`,
  );
  ok(
    `at 30×, ${warned.length} body deaths come ${warned[0].toFixed(1)} s or more after the warning (two needs at once: ${joint[0].toFixed(1)}), ${despair.length} of despair ${despair[0].toFixed(1)} s`,
  );

  // Doing what the warning says, or switching things on and off after it, never makes the end come sooner.
  const heeded = results.slice(2 * SEEDS + fair).filter(Boolean);
  const [lost, saved] = [true, false].map((dead) => wait(heeded.filter((life) => life.dead === dead)));
  assert(
    lost.length >= LATE.length && lost[0] >= 10,
    `${lost.length} deaths, one ${lost[0]} s after the visitor heeded the warning`,
  );
  assert(saved.length > lost.length);
  ok(
    `${heeded.length} warnings heeded: ${lost.length} still die, ${lost[0].toFixed(1)} s later or more; the clock is back to 30× in ${saved[saved.length >> 1].toFixed(0)} s for half of the others, ${saved.at(-1).toFixed(0)} at most`,
  );
}
