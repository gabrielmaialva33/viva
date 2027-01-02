// What the chronicle and the light say, against what happened: node --test site/test/told.mjs, after gleam build in site/live.
import assert from "node:assert/strict";
import { test } from "node:test";
import { THORNS } from "../assets/places.js";
import { CHRONICLE, YEAR } from "../assets/valley/rules.js";
import { chronicle } from "../assets/valley/society.js";
import { begin, people, tally } from "../assets/valley/valley.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";
import { AGE, gathered, tells } from "../valley/chronicle.js";
import { news } from "../valley/words.js";

const name = (family, life) => `${family}.${life}`;

test("every thing of the chronicle has the time when it happened", () => {
  const m = begin(soul, 7);
  let last = -1;
  while (m.state.now < 2 * YEAR) {
    m.second();
    for (const e of chronicle(m).filter((e) => e.n > last)) {
      assert.ok(m.state.now - e.at <= 1, `${e.what} says ${e.at} at ${m.state.now}`);
      last = e.n;
    }
  }
  assert.ok(last > 5);
});

test("a death by the hand is in the chronicle, and says whose hand it was", () => {
  const m = begin(soul, 52);
  while (m.state.now < 900) m.second();
  const { family, life } = people(m.state).find((d) => d.state === "home");
  for (let i = 0; i < 9 && m.state.dwellers[family].state !== "dead"; i++) m.use("rock", { family });
  const all = chronicle(m).filter((e) => e.what === "died" && e.family === family);
  assert.equal(all.length, 1);
  const saw = m.state.facts.find((f) => f.what === "saw").families.length;
  const text = `Você matou ${name(family, life)}, que morreu debaixo de uma pedra. ${saw} vivas viram.`;
  assert.ok(saw > 1);
  assert.equal(tells(all[0], name), text);
});

test("who leaves because of the god is told with the reason", () => {
  const m = begin(soul, 52);
  while (m.state.now < 900) m.second();
  const { family, life } = people(m.state).find((d) => d.state === "home");
  const s = m.save();
  const goes = { state: "leaving", goes: "knows", path: [m.map.gate], step: 0, roof: null, home: null };
  m.load({ ...s, dwellers: s.dwellers.map((d) => (d.family === family ? { ...d, ...goes } : d)) });
  for (let i = 0; i < 99 && m.state.dwellers[family].state !== "dead"; i++) m.second();
  const e = chronicle(m).find((e) => e.what === "gone" && e.family === family);
  assert.ok(e, m.state.dwellers[family].state);
  assert.equal(tells(e, name), `${name(family, life)} foi embora do jardim, porque sabe o que você fez.`);
});

test("when nobody gave, the winter says that the god asked", () => {
  const e = { what: "winter", fed: 0, bare: 2, left: 0, gave: 0, givers: 0 };
  assert.match(tells({ ...e, no: 0 }, name), /^Você pediu, e ninguém tinha de sobra\./);
  assert.match(tells({ ...e, no: 3 }, name), /as 3 que tinham de sobra disseram não/);
  assert.doesNotMatch(tells({ what: "winter", fed: 0, bare: 2 }, name), /pediu/);
});

test("what an age gives is said apart from what it is", () => {
  for (const age of ["houses", "word", "altar"]) assert.match(AGE[age][2], /^Você /);
  assert.equal(AGE.garden.length, 2);
});

test("a stain too small to have a pixel does not stop the drawing", async () => {
  const pen = { fillRect() {}, drawImage() {} };
  globalThis.document = { createElement: () => ({ getContext: () => pen }) };
  const { create } = await import("../valley/effects.js");
  const fx = create();
  for (let time = 0; time < 4; time++) {
    for (const size of [0, 0.1, 0.4, 1, 9])
      for (const [x, kind] of ["sap", "ash"].entries()) fx.stain(x, 5, { seed: size * 7, size, kind, age: 0.99 });
    fx.draw({ pen, deep: pen, dot() {}, put: (_, paint) => paint() }, { time });
  }
  delete globalThis.document;
});

test("a fire of any size, from its first moment to its last, has a picture that can be drawn", async () => {
  const pen = {
    fillRect(x, y, w, h) {
      for (const n of [x, y, w, h]) assert.ok(Number.isFinite(n));
    },
    drawImage(drawing) {
      assert.ok(drawing.width > 0 && drawing.height > 0);
    },
  };
  globalThis.document = { createElement: () => ({ getContext: () => pen }) };
  const { create } = await import("../valley/effects.js");
  for (const density of [1, 2, 3]) {
    const fx = create({ density });
    const dot = (_, x, y, w = 1, h = 1) => pen.fillRect(x, y, w, h);
    for (let i = 0; i < 200; i++) {
      const time = 5 + i * 0.016;
      // The second one begins in the same moment in which it is seen, and goes out later.
      fx.emit("burn", { x: 5, y: 5, id: 1, depth: 1 }, time);
      if (i > 20 && i < 90) fx.emit("burn", { x: 50, y: 5, id: 2, depth: 1 }, time);
      for (const part of ["behind", "before"])
        fx.emit("burn", { x: 9, y: 9, id: 3, person: true, since: 5, age: i / 200, lift: 1, tall: -2, part }, time);
      for (const sheets of [true, false])
        fx.draw({ pen, deep: pen, dot, sheets, put: (_, paint) => paint() }, { time, gore: true });
    }
  }
  delete globalThis.document;
});

test("an effect that fails is left out, and told once", async () => {
  const { attempt } = await import("../valley/effects.js");
  const told = [];
  const before = globalThis.reportError;
  globalThis.reportError = (e) => told.push(e.message);
  const fails = () => {
    throw new Error("no picture");
  };
  for (let i = 0; i < 5; i++) attempt(fails);
  let drawn = 0;
  attempt(() => drawn++);
  globalThis.reportError = before;
  assert.deepEqual([told, drawn], [["no picture"], 1]);
});

test("a death is told once, and only old age is a death in peace", () => {
  const deaths = { lost: 0, died: 0 };
  for (const seed of [7, 52]) {
    const m = begin(soul, seed);
    const told = new Map();
    let last = -1;
    const read = () => {
      for (const f of m.state.facts.filter((f) => f.n > last)) {
        last = f.n;
        if (f.what !== "lost" && f.what !== "died") continue;
        deaths[f.what]++;
        const who = name(f.family, f.life);
        assert.ok(!told.has(who), `${who}: ${told.get(who)} and ${news(f, name)}`);
        told.set(who, news(f, name));
        assert.equal(/velhice/.test(told.get(who)), f.what === "died", told.get(who));
      }
    };
    while (m.state.now < 2 * YEAR - 1) {
      m.second();
      if (m.state.now === 700) m.use("rock", { family: people(m.state).find((d) => d.state === "home").family });
      read();
    }
    const { facts } = m.state;
    const old = facts.filter((f) => f.what === "died").length;
    const lost = facts.filter((f) => f.what === "lost" && f.cause !== "left" && !f.by).length;
    const { peaceful, afraid } = tally(m.state);
    assert.equal(peaceful + afraid, old + lost);
  }
  assert.ok(deaths.lost > 2, JSON.stringify(deaths));
});

test("the chronicle opens with an entry that counts all of them", () => {
  const all = [
    { n: 0, at: 1, what: "hungry", many: 2, all: 9 },
    { n: 1, at: 2, what: "plots", family: 1, life: 1, many: 4, all: 9 },
  ];
  for (const e of gathered(all)) {
    assert.equal(e.rows, undefined);
    assert.ok(tells(e, name));
  }
});

test("in an old valley, what the people do against the god is still told", () => {
  const m = begin(soul, 52);
  while (m.state.now < 900) m.second();
  // Sixty things that matter more than most, as after many years.
  const old = Array.from({ length: CHRONICLE }, (_, n) => ({ n, at: n, what: "ways", way: "own" }));
  m.load({ ...m.save(), society: { ...m.state.society, told: CHRONICLE, chronicle: old } });
  const from = m.state.now;
  while (m.state.now < 3 * YEAR && chronicle(m).filter((e) => e.n >= CHRONICLE).length < 3) {
    const { told } = m.state.society;
    m.second();
    const now = m.state.society;
    if (now.told > told)
      assert.equal(now.chronicle.at(-1).n, now.told - 1, `${m.state.now}: nobody can read the last one`);
  }
  assert.ok(m.state.now > from);
  assert.ok(m.state.society.chronicle.length <= CHRONICLE);
});

test("who leaves does not die of hunger on the way", () => {
  const m = begin(soul, 52);
  while (m.state.now < 900) m.second();
  const { family, life } = people(m.state).find((d) => d.state === "home");
  // They were in the thorns without food, and go with almost nothing in the body.
  let world = soul.carry(m.state.dwellers[family].world, THORNS);
  while (soul.look(world).satiety > 0.32) world = soul.second(world, true, true);
  const s = m.save();
  const path = Array.from({ length: 200 }, () => m.where(s.dwellers[family]));
  const goes = { world, fears: null, state: "leaving", goes: "exile", path, from: path[0], step: 0, wait: 9 };
  m.load({
    ...s,
    dwellers: s.dwellers.map((d) => (d.family === family ? { ...d, ...goes, roof: null, home: null } : d)),
  });
  while (m.state.now < 1300 && m.state.dwellers[family].state === "leaving") m.second();
  const d = m.state.dwellers[family];
  assert.ok(!d.starved && d.life === life && d.cause !== "body", `${d.state} ${d.cause}`);
});
