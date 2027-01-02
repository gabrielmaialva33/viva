// The words of the valley: every state and every deed has its text. node --test site/test/words.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { BRAMBLES, FLOWERS, THORNS } from "../assets/places.js";
import { SEEN_DEEDS } from "../assets/valley/rules.js";
import { tells } from "../valley/chronicle.js";
import { answer, creed, lack, news, outcome, person } from "../valley/words.js";

const NAMES = ["Gil", "Maya", "Davi"];
const name = (family, life = 1) => (life > 1 ? `${NAMES[family]} ${life}` : NAMES[family]);
const genes = { shell: 0, wax: 0, feet: 0, cork: 0, shoot: 0 };
const someone = (more) => ({
  family: 1,
  life: 1,
  genes,
  path: [],
  home: null,
  ends: 1e6,
  fears: null,
  side: THORNS,
  ...more,
});
const good = (text) => text && !/undefined|null|NaN|\[object/.test(text);

test("every state has a text, in the ground, at home or on the run", () => {
  const states = "coming arriving gathering bringing home going inside back leaving hiding dead".split(" ");
  for (const state of states)
    for (const more of [{}, { home: 3 }, { path: [{ x: 1, y: 1 }] }])
      assert.ok(person(someone({ state, ...more }), 0, name).every(good), state);
});
test("what they make of the player has a reason, and a deed against it says but", () => {
  // Every deed that the rules can judge, read from the rules, so that a new one without words is found here.
  const rules = ["valley.js", "society.js"]
    .map((f) => readFileSync(new URL(`../assets/valley/${f}`, import.meta.url), "utf8"))
    .join("\n");
  const judged = [...rules.matchAll(/judge\([^\n]*what: "([\w ]+)"/g)].map((m) => m[1]);
  const deeds = new Set([...judged, "told", ...Object.keys(SEEN_DEEDS).map((deed) => `saw ${deed}`)]);
  for (const what of ["care", "hurt", "blamed", "paid", "saw kill"]) assert.ok(deeds.has(what), what);
  for (const faith of [3, 1, 0.2, 0, -1, -3])
    for (const what of deeds) {
      const [says, why] = creed({ faith, deed: { what, family: 0 } }, name);
      assert.ok(good(says), what);
      assert.ok(good(why), `${what} has no reason`);
    }
  // Nothing happened yet, so there is nothing to tell.
  assert.deepEqual(creed({}, name), ["Não sabe que você existe", ""]);
  assert.deepEqual(creed({ faith: -2, deed: { what: "saw kill", family: 0, life: 2 } }, name), [
    "Odeia você",
    "Viu você matar Gil 2.",
  ]);
  assert.deepEqual(creed({ faith: -2, deed: { what: "care" } }, name), ["Odeia você", "Mas recebeu seu carinho."]);
  assert.equal(answer({ faith: -2 }, "Gil"), "Gil ainda odeia você.");
});
test("every prayer and every lack has a text", () => {
  for (const side of [undefined, BRAMBLES, THORNS]) {
    for (const what of ["roof", "rain", "sun", "apple"])
      assert.ok(
        person(someone({ state: "home", asks: { what, side } }), 0, name).some(
          (l) => l.startsWith("Pede a você") && good(l),
        ),
      );
    for (const what of ["danger", "rain", "sun", "roof", "apple", "you", "hides"])
      assert.ok(good(lack({ what, side })), what);
  }
});
test("a gesture says who died, who saw and who hates", () => {
  const facts = [
    { what: "lost", family: 0, life: 1, cause: "crushed" },
    { what: "belief", family: 1, life: 1, now: "hates" },
    { what: "saw", families: [1, 2] },
  ];
  assert.equal(
    outcome(facts, name, { hides: (family) => family === 1 }),
    "Uma pedra esmagou Gil. 2 vivas viram, e 1 foi se esconder. Agora Maya odeia você.",
  );
});
test("who was warned did not see, and who goes because of it is counted", () => {
  const facts = [
    { what: "lost", family: 0, life: 1, cause: "crushed" },
    { what: "warned", family: 4, life: 1, many: 3 },
    { what: "saw", families: [1, 2] },
  ];
  const said = outcome(facts, name, { ran: [4, 5, 6] });
  assert.match(said, /2 vivas viram\. Outras 3 foram avisadas, e se esconderam\./);
  // Without the whisper, who ran did see the rock.
  assert.match(outcome(facts.slice(2), name, { ran: [4, 5, 6] }), /^5 vivas viram/);
  const goes = [1, 2].map((family) => ({ what: "leaves", family, life: 1, why: "knows" }));
  assert.match(outcome([...facts, ...goes], name), /2 sabem o que você fez, e vão embora\./);
  assert.match(outcome([...facts, goes[0]], name), /Maya sabe o que você fez, e vai embora\./);
});
test("a bud names the life of its parent, and a lack names its land", () => {
  assert.match(news({ what: "bud", family: 1, life: 1, parent: 0, parentLife: 3 }, name), /^Gil 3 brotou/);
  assert.equal(lack({ what: "roof", side: BRAMBLES }), "sem teto nas amoreiras");
});
test("they are called vivas, by age when it is known, and never people", () => {
  for (const file of ["words.js", "report.js", "play.js", "genesis.js", "stage.js", "index.html"]) {
    const text = readFileSync(new URL(`../valley/${file}`, import.meta.url), "utf8");
    assert.deepEqual(text.match(/(?<![\p{L}])(pessoas?|gente|morador(es)?|habitantes?)(?![\p{L}])/giu), null, file);
  }
  const first = (more, young) => person(someone({ state: "home", ...more }), 0, name, young)[0];
  assert.equal(first({ home: 3 }), "Viva. Em casa.");
  assert.equal(first({ home: 3 }, true), "Vivinha. Em casa.");
  assert.equal(first({ home: 3, ends: 1 }), "Vivão. Em casa.");
  assert.equal(first({ home: null }), "Viva. Debaixo da macieira, onde mora.");
  assert.equal(first({ home: 3, state: "back", moving: true }), "Viva. De mudança para uma casa.");
  assert.match(news({ what: "born", family: 1, life: 2 }, name), /^Nasceu uma vivinha sem medo: Maya 2\.$/);
});

test("who leaves is said to leave for the true reason, and a card has a word for every place", () => {
  const name = () => "Maya";
  const said = (why) => news({ what: "leaves", family: 0, life: 1, why }, name);
  const leaver = (goes) => person(someone({ state: "leaving", goes }), 100, name)[0];
  assert.match(said("knows"), /sabe o que você fez/);
  assert.match(said("hunger"), /comida/);
  assert.match(leaver("hunger"), /comida/);
  for (const why of ["hunger", "exile", "pushed", "offering", undefined])
    for (const text of [said(why), leaver(why)]) assert.doesNotMatch(text, /sabe o que|escolha própria|undefined/);
  // Under a roof, the fear may turn to the middle of the valley.
  for (const state of ["inside", "going", "gathering"])
    for (const side of [THORNS, BRAMBLES, FLOWERS])
      assert.doesNotMatch(person(someone({ state, side }), 100, name).join(" "), /undefined/);
  // The hunger of the whole village has no name in it.
  assert.equal(news({ what: "hungry", many: 9 }, name), null);
  assert.match(tells({ what: "theft", family: 0, with: 1, many: 0, empty: true, seen: true }, name), /não tinha nada/);
  assert.match(tells({ what: "theft", family: 0, with: 1, many: 0, seen: true }, name), /de guarda/);
});

test("who dies of hunger is said to, on the news and on the card", () => {
  const fact = { what: "lost", cause: "body", family: 1, life: 1 };
  assert.equal(news({ ...fact, starved: true, side: THORNS }, name), "Maya morreu de fome.");
  assert.doesNotMatch(news(fact, name), /fome/);
  assert.equal(person(someone({ state: "dead", cause: "body", starved: true }), 0, name)[0], "Morreu de fome.");
});
