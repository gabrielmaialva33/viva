// Whole matches of the village, by automatic players, with the real souls. It is slow, so each match goes to a worker.
// Run after `gleam build` in site/live:
//   node site/test/village-matches.mjs
import assert from "node:assert/strict";
import { availableParallelism } from "node:os";
import { isMainThread, parentPort, Worker } from "node:worker_threads";
import { TRUSTS } from "../assets/game/journal.js";
import { APPLE_TREE } from "../assets/places.js";
import { ahead } from "../assets/village/ahead.js";
import { cast } from "../assets/village/cast.js";
import { fearOf } from "../assets/village/fear.js";
import { luck } from "../assets/village/luck.js";
import { past } from "../assets/village/past.js";
import * as rules from "../assets/village/rules.js";
import { dryFor } from "../assets/village/sky.js";
import { story } from "../assets/village/story.js";
import { begin, replay } from "../assets/village/village.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";

const raining = (sky, place, now) => dryFor(sky[place], now) === 0;

// ---------------------------------------------------------------- players

/** Who goes next, for each way to choose. "age": the old ones who still have time, then the smallest fear. */
const CHOICES = {
  nobody: () => [],
  biggest: (waiting) => waiting.sort((a, b) => b.fears.left - a.fears.left),
  age: (waiting) => {
    const rank = (who) => (who.old === null ? 1 : rules.WALK + who.fears.left < who.old ? 0 : 2);
    const size = (who) => (rank(who) === 0 ? who.old : who.fears.left);
    return waiting.sort((a, b) => rank(a) - rank(b) || size(a) - size(b));
  },
};

/** One order, if there is someone to send and somewhere to send them. */
function choose(match, choice) {
  const { dwellers, shelters } = match.view;
  const shelter = shelters.indexOf(null);
  if (shelter < 0) return false;
  const waiting = dwellers.filter((who) => who.state === "home" && who.fears);
  const next = CHOICES[choice](waiting).find((who) => who.ready);
  return next !== undefined && match.order("shelter", next.family, shelter).ok;
}

/** A whole match, looking at it every three of our seconds. */
function play(seed, choice) {
  const match = begin(soul, seed);
  for (let now = 0; now < rules.LENGTH; now++) {
    if (choice !== "nobody" && now % 15 === 0) choose(match, choice);
    match.second();
  }
  return match;
}

// ---------------------------------------------------------------- slow parts, each in a worker

const JOBS = {
  /** The villages of some seeds, only as they begin. */
  begins: (from, to) => {
    const fears = [];
    for (let seed = from; seed < to; seed++)
      for (let family = 0; family < rules.FAMILIES; family++) {
        const world = past(soul, seed, family);
        fears.push({ part: cast(seed)[family], fear: fearOf(soul, world), view: soul.look(world) });
      }
    return fears;
  },
  score: (seed, choice) => {
    const match = play(seed, choice);
    return story(match.facts, match.view).peace;
  },
  /** With no orders, every fear ends as big as it began. */
  untouched: (seed) => {
    const match = play(seed, "nobody");
    return story(match.facts, match.view).lives.map(({ began, left, alone }) => [began, left, alone]);
  },
  /** A careless player: random orders at random times, several in the same pause, and a look at every second. */
  careless: (seed) => {
    const match = begin(soul, seed);
    const roll = luck(seed, "careless");
    const pick = (many) => Math.floor(roll() * many);
    const wrong = [];
    for (let now = 0; now < rules.LENGTH; now++) {
      for (let orders = roll() < 0.05 ? 1 + pick(4) : 0; orders > 0; orders--) {
        const before = match.view.dwellers.map((who) => who.body);
        const family = pick(rules.FAMILIES);
        if (roll() < 0.8) match.order("shelter", family, pick(rules.SHELTERS));
        else match.order("leave", family);
        const moved = match.view.dwellers.findIndex((who, i) => !sameBody(who.body, before[i]));
        if (moved >= 0) wrong.push(`second ${now}: an order changed how ${moved} feels`);
      }
      match.second();
      const { sky, dwellers, shelters } = match.view;
      for (const who of dwellers) {
        if (who.body.place !== APPLE_TREE && (who.fears !== null) !== who.body.trust < TRUSTS)
          wrong.push(`second ${now}: the page and the soul disagree about ${who.family}`);
        if (who.body.event === "hurt") wrong.push(`second ${now}: ${who.family} was hurt`);
        const walks = who.state === "going" || who.state === "back";
        // The view is taken after the second, so the step they just took was in second `now`.
        if (walks && who.walk < rules.WALK && raining(sky, who.goal, now))
          wrong.push(`second ${now}: ${who.family} walks in the rain`);
        if ((who.state === "going" || who.state === "inside") !== (who.shelter !== null))
          wrong.push(`second ${now}: ${who.family} is ${who.state} with shelter ${who.shelter}`);
      }
      const taken = shelters.filter((family) => family !== null);
      if (new Set(taken).size !== taken.length) wrong.push(`second ${now}: one dweller in two shelters`);
    }
    for (const [i, died] of match.facts.entries())
      if (died.what === "died") {
        const born = match.facts[i + 1];
        if (born.what !== "born" || born.family !== died.family || born.left !== died.left)
          wrong.push(`${died.family} left ${died.left} s and the heir got ${born.left}`);
      }
    return { wrong: wrong.slice(0, 5), orders: match.record().orders.length };
  },
  /** What the page promises before and after an order, and every 50 seconds in the shelter, against what happened. */
  promises: (seed, choice) => {
    const match = begin(soul, seed);
    const open = new Map();
    const seen = { heals: 0, life: 0, match: 0, held: 0 };
    const promise = (family) => {
      const who = match.view.dwellers.find((dweller) => dweller.family === family);
      const next = ahead(match.view, who);
      if (next) open.set(family, [...(open.get(family) ?? []), { ...next, at: match.view.now, life: who.life }]);
    };
    for (let now = 0; now < rules.LENGTH; now++) {
      if (now % 15 === 0) {
        const before = match.view;
        if (choose(match, choice)) {
          const { family } = match.view.dwellers.find((who, i) => who.state !== before.dwellers[i].state);
          open.set(family, [
            { ...ahead(before, before.dwellers[family]), at: now, life: before.dwellers[family].life },
          ]);
          promise(family);
        }
      }
      if (now % 50 === 0) for (const who of match.view.dwellers) if (who.state === "inside") promise(who.family);
      match.second();
      for (const [family, promises] of open) {
        const who = match.view.dwellers.find((dweller) => dweller.family === family);
        const healed = match.facts.findLast((fact) => fact.family === family && fact.what === "healed");
        const died = match.facts.findLast((fact) => fact.family === family && fact.what === "died");
        if (who.shelter !== null && !match.view.over) continue;
        open.delete(family);
        for (const { at, life, heals, ends, left, frees } of promises) {
          assert.equal(frees, who.shelter === null ? match.view.now - at : null, `when ${family} leaves the shelter`);
          if (heals !== null) assert.equal(heals, healed.at + 1 - at, `when ${family} heals`);
          if (ends === "life") assert.deepEqual([died.life, died.left], [life, left], `what ${family} leaves`);
          if (ends === "match") assert.equal(who.fears.left, left, `what ${family} still misses`);
          seen[ends ?? "heals"]++;
          if (heals !== null && frees !== null && frees > heals) seen.held++;
        }
      }
    }
    return seen;
  },
  /** Jumping from stop to stop, and living the same match again one second at a time. */
  again: (seed) => {
    const match = begin(soul, seed);
    while (!match.view.over) {
      while (choose(match, "age"));
      match.skip(200);
    }
    const copy = replay(soul, JSON.parse(JSON.stringify(match.record())));
    assert.deepEqual(copy.view, match.view);
    assert.deepEqual(copy.facts, match.facts);
    return match.record().orders.length;
  },
};
const sameBody = (a, b) => Object.keys(a).every((key) => key === "event" || Object.is(a[key], b[key]));

if (!isMainThread)
  parentPort.on("message", ({ job, name, args }) => parentPort.postMessage({ job, answer: JOBS[name](...args) }));

/** Runs the jobs on every core but one, and answers in their order. */
function work(jobs) {
  return new Promise((resolve, reject) => {
    const answers = [];
    let sent = 0;
    let done = 0;
    for (let i = 0; i < Math.max(1, Math.min(jobs.length, availableParallelism() - 1)); i++) {
      const worker = new Worker(new URL(import.meta.url));
      const next = () => {
        if (sent === jobs.length) return worker.terminate();
        const [name, ...args] = jobs[sent];
        worker.postMessage({ job: sent++, name, args });
      };
      worker.on("message", ({ job, answer }) => {
        answers[job] = answer;
        if (++done === jobs.length) resolve(answers);
        next();
      });
      worker.on("error", reject);
      next();
    }
  });
}

if (isMainThread) {
  const ok = (what) => console.log(`ok  ${what}`);
  const SCORED = [101, 102, 103, 104, 105, 106];
  const CARELESS = [201, 202, 203];
  const jobs = [
    ...SCORED.flatMap((seed) => [
      ["score", seed, "age"],
      ["score", seed, "biggest"],
    ]),
    ...CARELESS.map((seed) => ["careless", seed]),
    ["again", 301],
    ["again", 302],
    ["untouched", 401],
    ...[501, 502, 503].map((seed) => ["promises", seed, "biggest"]),
    ["promises", 504, "age"],
    ...[0, 1, 2, 3].map((part) => ["begins", 1 + part * 10, 11 + part * 10]),
  ];
  const answers = await work(jobs);
  const of = (name, choice) => answers.filter((_, i) => jobs[i][0] === name && (!choice || jobs[i][2] === choice));

  const starts = of("begins").flat();
  for (const { part, fear, view } of starts) {
    assert.equal(fear.place, part.place);
    assert(fear.left >= rules.FEAR[0] && fear.left <= rules.FEAR[1], `a fear of ${fear.left} s`);
    assert.equal(view.life, part.heir ? 2 : 1);
    assert.equal(view.place, APPLE_TREE);
  }
  ok(`${starts.length} dwellers of 40 villages begin with a fear that can heal`);

  for (const lives of of("untouched")) {
    assert.equal(lives.length, rules.LIVES);
    for (const [began, left, alone] of lives) assert(began === left && left === alone && left > 0);
  }
  ok("with no orders, every fear ends as big as it began");

  for (const { wrong, orders } of of("careless")) {
    assert.deepEqual(wrong, []);
    assert(orders > 10);
  }
  ok(`${CARELESS.length} careless players: nobody is hurt or walks in the rain, and every heir gets what was left`);

  const kept = of("promises");
  for (const kind of ["heals", "life", "match", "held"])
    assert(
      kept.some((seen) => seen[kind] > 0),
      `no case of ${kind}`,
    );
  ok("what the page says a shelter would give is what it gives, to the second");

  assert(of("again").every((orders) => orders >= 5));
  ok("a match with jumps is the same one, second by second");

  const mean = (scores) => scores.reduce((a, b) => a + b, 0) / scores.length;
  const [age, biggest] = [mean(of("score", "age")), mean(of("score", "biggest"))];
  assert(age >= 8, `looking at age and fear saves ${age}`);
  assert(age - biggest >= 3, `${age} against ${biggest}`);
  ok(
    `lives in peace, of ${rules.LIVES}: ${age.toFixed(1)} looking at age and fear, ${biggest.toFixed(1)} the biggest fear first`,
  );
}
