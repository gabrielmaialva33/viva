// Who lives under the apple tree moves to a house, by their own will. The player can only invite. With real souls:
// node --test site/test/houses.mjs (after `gleam build` in site/live).
import assert from "node:assert/strict";
import { test } from "node:test";
import { broken } from "../assets/valley/check.js";
import { BEDS, DEEDS, LOOKS, MOVED } from "../assets/valley/rules.js";
import { begin, belief, people } from "../assets/valley/valley.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";
import { advice, leaving, news, person } from "../valley/words.js";

const name = () => "Maya";
/** A valley with dew, and the `n` places for a house that are the nearest to the apple tree. */
function valley(seed = 52, n = 1, houses = true) {
  const m = begin(soul, seed);
  const all = Array.from({ length: m.map.size ** 2 || 24 ** 2 }, (_, i) => i);
  const size = Math.sqrt(all.length);
  const far = (p) => Math.hypot(p.x - m.map.home.x, p.y - m.map.home.y);
  const spots = all
    .map((i) => ({ x: i % size, y: Math.floor(i / size) }))
    .filter((p) => !["outside", "side", "taken", "water", "lost"].includes(m.refusal("house", p.x, p.y)))
    .sort((a, b) => far(a) - far(b));
  m.load({ ...m.save(), seeds: 500 });
  const built = [];
  for (const p of houses ? spots : []) if (built.length < n && m.build("house", p.x, p.y)) built.push(p);
  return { m, built };
}
const moves = (m, seconds) => {
  const found = new Map();
  for (let i = 0; i < seconds; i++) {
    m.second();
    for (const f of m.state.facts) if (f.what === "moved") found.set(f.n, f);
  }
  return [...found.values()];
};
const house = (m, p) => m.at(p.x, p.y);

test("a house fills by itself, one at a time, and the apple tree has a place for each who left", () => {
  const { m, built } = valley();
  const all = moves(m, 1500);
  assert.ok(all.length > 0 && all.length <= BEDS, `${all.length} moved`);
  for (const [i, f] of all.entries()) if (i) assert.ok(f.at - all[i - 1].at >= MOVED);
  assert.ok(m.residents(house(m, built[0])) <= BEDS);
  const came = people(m.state).filter((d) => d.family >= 12 && d.home === null).length;
  assert.equal(m.state.places + came, all.length);
  const [one] = all;
  assert.equal(m.state.dwellers[one.family].home, house(m, built[0]).id);
});
test("they walk there, and the card says why", () => {
  const { m } = valley();
  let d;
  for (let i = 0; i < 2500 && !d; i++) {
    m.second();
    d = m.state.dwellers.find((o) => o.moving);
  }
  assert.equal(d.state, "back");
  assert.match(person(d, m.state.now, name).join(" "), /De mudança para uma casa/);
  while (m.state.dwellers[d.family].state === "back") m.second();
  assert.equal(m.state.dwellers[d.family].moving, undefined);
});
test("without a house nobody moves", () => {
  const { m } = valley(52, 0, false);
  assert.equal(moves(m, 1500).length, 0);
  assert.equal(m.state.places, undefined);
});
test("the same valley moves the same way twice, and after a save", () => {
  const [a, b] = [valley().m, valley().m];
  const first = moves(a, 1200).map((f) => [f.at, f.family]);
  const half = moves(b, 600);
  const c = begin(soul, 52);
  c.load(b.save());
  assert.deepEqual(
    [...half, ...moves(c, 600)].map((f) => [f.at, f.family]),
    first,
  );
});
test("an invitation is accepted, or refused for a true reason", () => {
  const { m, built } = valley();
  const [p] = built;
  const facts = (what) => m.state.facts.filter((f) => f.what === what);
  assert.equal(leaving(m.state.dwellers[0], m.landing(0, p.x, p.y), house(m, p), 0, null), "Convidar para morar aqui");
  for (const family of [0, 1, 2]) assert.equal(m.put(family, p.x, p.y), "home");
  assert.deepEqual(
    facts("moved").map((f) => [f.family, f.asked]),
    [
      [0, true],
      [1, true],
      [2, true],
    ],
  );
  m.put(3, p.x, p.y);
  assert.equal(m.state.dwellers[3].home, null);
  assert.equal(facts("refused").at(-1).why, "full");
  assert.match(news(facts("refused").at(-1), name), /está cheia/);
  // Who has a house goes home, and it is not news.
  m.put(0, p.x, p.y);
  assert.equal(facts("moved").length, 3);
});
test("nobody takes a house from who they hate, or lives with a rival", () => {
  const { m, built } = valley();
  const [p] = built;
  const s = m.save();
  const hates = (d) => ({ ...d, faith: -9 });
  m.load({ ...s, dwellers: s.dwellers.map((d, i) => (i === 4 ? hates(d) : d)) });
  assert.equal(belief(m.state.dwellers[4]), "hates");
  m.put(4, p.x, p.y);
  assert.equal(m.state.facts.at(-1).why, "hate");
  m.put(0, p.x, p.y);
  const t = m.save();
  const tie = { who: 0, life: 1, worth: -9, what: "stole", n: 0 };
  m.load({ ...t, dwellers: t.dwellers.map((d, i) => (i === 1 ? { ...d, ties: [tie] } : d)) });
  m.put(1, p.x, p.y);
  assert.equal(m.state.facts.at(-1).why, "rival");
  assert.match(news(m.state.facts.at(-1), name), /não se dá com quem mora lá/);
  assert.equal(m.state.dwellers[1].home, null);
});
test("who lost a house under them finds the next one first, and the valley holds as many as before", () => {
  const { m, built } = valley(52, 2);
  const [p, q] = built;
  m.put(0, p.x, p.y);
  assert.equal(m.state.places, 1);
  // They are out when the rock falls.
  const d = () => m.state.dwellers[0];
  const away = [-4, 4].map((n) => ({ x: p.x + n, y: p.y })).find((t) => m.landing(0, t.x, t.y) === "down");
  m.put(0, away.x, away.y);
  m.use("rock", p);
  assert.notEqual(d().state, "dead");
  assert.equal(d().home, null);
  assert.equal(d().lost, true);
  assert.ok(DEEDS.home < 0);
  m.load({ ...m.save(), dwellers: m.save().dwellers.map((o) => (o.family ? o : { ...o, faith: 0 })) });
  for (let i = 0; i < 40 * LOOKS && d().home === null; i++) m.second();
  assert.equal(d().home, house(m, q).id);
  assert.equal(d().lost, undefined);
});
test("a save with broken places stays out", () => {
  const { m } = valley();
  const s = m.save();
  assert.equal(broken({ ...s, places: 2, moved: 30 }), null);
  assert.equal(broken({ ...s, places: -1 }), "places");
  assert.equal(broken({ ...s, moved: "x" }), "places");
});

test("the chronicle has the year of a death, also when the one who stays lives in a house", () => {
  const { m, built } = valley();
  moves(m, 1500);
  const d = m.state.dwellers.find((d) => d.home === house(m, built[0]).id && d.state === "home" && !d.path.length);
  const o = people(m.state).find((o) => o !== d);
  const couple = (a, b) => {
    a.heart = {
      ...a.heart,
      life: a.life,
      partner: { who: b.family, life: b.life, since: m.state.now, yes: m.state.now },
    };
  };
  couple(d, o);
  couple(o, d);
  // It goes without a witness: who sees a death hides, and is not at home.
  o.state = "dead";
  for (let i = 0; i < 60 && !m.state.society.chronicle.some((e) => e.what === "empty place"); i++) m.second();
  const all = m.state.society.chronicle;
  const e = all.find((e) => e.what === "empty place");
  assert.ok(e, "nobody kept the place");
  assert.ok(e.at >= 1500, `it says ${e.at}`);
  // A game that was saved with the false year is mended when it opens, and only that.
  const saved = m.save();
  const chronicle = all.map((x) => (x === e ? { ...x, at: 1 } : x));
  assert.ok(m.load({ ...saved, society: { ...saved.society, chronicle } }));
  const now = m.state.society.chronicle;
  const i = now.findIndex((x) => x.what === "empty place");
  assert.equal(now[i].at, i ? now[i - 1].at : 1);
  assert.ok(now.every((x, k) => k === i || x === chronicle[k]));
});

test("a body that gives out with nothing in it died of hunger, and with food it lives", () => {
  const starved = (fed) => {
    const m = begin(soul, 11);
    const found = new Map();
    for (let i = 0; i < 6000; i++) {
      for (const d of fed ? m.state.dwellers : [])
        if (d.world && d.state !== "dead" && soul.look(d.world).satiety < 0.35) d.world = soul.feed(d.world);
      m.second();
      for (const f of m.state.facts) if (f.what === "lost" && f.cause === "body") found.set(f.n, f);
    }
    return [...found.values()];
  };
  const all = starved(false);
  assert.ok(all.length > 2);
  assert.ok(all.every((f) => f.starved));
  assert.equal(starved(true).length, 0);
});

test("after a crow has eaten somebody the advice is about the crow", () => {
  const m = begin(soul, 52);
  m.state.facts = [{ n: 0, at: m.state.now, what: "lost", cause: "eaten", family: 1, life: 1 }];
  const say = () => advice(m, { held: null, tool: "hand", lifted: true, room: true }, (f) => ["Gil", "Maya"][f]);
  if (m.living() <= m.food()) assert.match(say(), /^Um corvo comeu Maya/);
  m.state.facts[0].at -= 100;
  assert.doesNotMatch(say(), /corvo comeu/);
});
