// What the chronicle and the light say, against what happened: node --test site/test/told.mjs, after gleam build in site/live.
import assert from "node:assert/strict";
import { test } from "node:test";
import { YEAR } from "../assets/valley/rules.js";
import { chronicle } from "../assets/valley/society.js";
import { begin, people } from "../assets/valley/valley.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";
import { AGE, tells } from "../valley/chronicle.js";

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
