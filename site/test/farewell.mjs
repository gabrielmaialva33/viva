// The goodbye to a valley that does not look up any more: which one it is, and that each line of it is true.
// node --test site/test/farewell.mjs (after `gleam build` in site/live).
import assert from "node:assert/strict";
import { test } from "node:test";
import { broken } from "../assets/valley/check.js";
import { YEAR } from "../assets/valley/rules.js";
import { begin, belief, first, people, tally } from "../assets/valley/valley.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";
import { grown, lines, quiet, weigh } from "../valley/farewell.js";

const SEED = 52;
const AGES = ["houses", "word", "altar", "grown"];
const { state } = begin(soul, SEED, { start: first(soul, SEED) });
/** A valley of eight that came to the last age by these roads, and what each one makes of the player. */
function valley({
  roads = ["loved", "loved", "loved", "loved"],
  minds = {},
  slain = 0,
  fallen,
  feast = true,
  age = 4,
}) {
  const now = 6 * YEAR;
  const faith = Object.entries({ worships: 8, ...minds }).flatMap(([mind, n]) => Array(n).fill(mind));
  const FAITH = { worships: 3, trusts: 1, unaware: 0, doubts: -1, hates: -3 };
  const last = faith.slice(-8);
  return {
    ...state,
    now,
    dwellers: state.dwellers.slice(0, 8).map((d, i) => ({
      ...d,
      ...{ state: "home", path: [], life: 2, faith: FAITH[last[i]], deed: { what: "care", family: 0 } },
      world: d.world ?? soul.new$(i + 1),
    })),
    years: Array.from({ length: 6 }, (_, i) => ({ slain: i === 2 ? slain : 0 })),
    facts: [],
    ...(fallen && { fallen }),
    society: {
      ...state.society,
      age,
      since: now - 60,
      chronicle: [
        ...AGES.slice(0, age).map((name, i) => ({ n: i, at: (i + 1) * YEAR, what: "age", age: name, road: roads[i] })),
        ...(feast ? [{ n: 9, at: 4.5 * YEAR, what: "feast" }] : []),
      ],
    },
  };
}
const told = (more) => weigh(valley(more), valley({ age: 1 }));

test("the goodbye is for the last age, and only when somebody lives", () => {
  assert.ok(grown(valley({})));
  assert.ok(!grown(valley({ age: 3 })));
  const empty = valley({});
  assert.ok(!grown({ ...empty, dwellers: empty.dwellers.map((d) => ({ ...d, state: "dead" })) }));
});

test("who came by fear does not get the scene of love", () => {
  assert.equal(told({}).kind, "love");
  assert.equal(told({ roads: ["loved", "loved", "loved", null] }).kind, "love");
  assert.equal(told({ roads: ["loved", "loved", "loved", "feared"], minds: { doubts: 1 } }).kind, "fear");
  // The road says love, and since then they have learned to hide.
  assert.equal(told({ minds: { hates: 5 } }).kind, "fear");
  assert.equal(told({ roads: ["feared", "loved", "loved", "loved"] }).kind, "stones");
  // They came by fear, and nobody is afraid of the player any more.
  assert.equal(told({ roads: ["loved", "loved", "loved", "feared"] }).kind, "stones");
  assert.equal(told({ slain: 2 }).kind, "love");
  assert.equal(told({ slain: 3 }).kind, "stones");
});

test("every line is true of the valley", () => {
  const says = (more) => lines(told(more));
  const love = says({});
  assert.equal(love.turn, "Agora olham umas para as outras.");
  assert.equal(love.lived, "Todas estas viveram aqui.");
  assert.equal(love.killed, null);
  assert.equal(love.out, null);
  // The valley has not learned to sing and has had no feast, so nothing is said of a song.
  for (const more of [{}, { feast: false }]) assert.equal(says(more).last, "Não precisam mais olhar para cima.");
  assert.equal(lines({ ...told({}), sings: true }).last, "Elas ainda cantam. Só não é mais para você.");
  assert.equal(lines({ ...told({ feast: false }), sings: true }).last, "Não precisam mais olhar para cima.");

  assert.equal(says({ slain: 1 }).killed, "Esta, a sua mão matou.");
  assert.equal(says({ slain: 4 }).killed, "Estas 4, a sua mão matou.");
  assert.equal(says({ slain: 4 }).last, "Elas seguem. Aquelas 4, não.");
  assert.equal(
    says({ roads: ["feared", "loved", "loved", "loved"] }).last,
    "Já tiveram medo de você. Seguiram assim mesmo.",
  );

  const feared = { roads: ["loved", "loved", "loved", "feared"], minds: { doubts: 2 } };
  assert.equal(says({ ...feared, minds: { hates: 5 } }).turn, "Elas se escondem de você.");
  assert.equal(says({ ...feared, minds: { hates: 3 } }).turn, "Umas se escondem de você. Outras, não.");
  assert.equal(says(feared).last, "Pararam de olhar para cima. Foi por medo.");
  // Not by fear: the road was love, so the line does not say it.
  assert.equal(says({ minds: { hates: 5 } }).last, "Não olham mais para cima. Nem todas confiam em você.");
  assert.equal(says({ minds: { hates: 7 } }).last, "Não olham mais para cima. Poucas ainda confiam em você.");
  for (const more of [{}, { slain: 4 }, feared])
    for (const line of Object.values(says(more)))
      assert.ok(!/undefined|null|NaN|pessoa|gente|morador/.test(line ?? ""));
});

test("everyone who was here has one light, and who the hand killed has a name when the valley kept it", () => {
  const scene = told({ slain: 1, fallen: [{ family: 3, life: 1, at: 2.5 * YEAR }] });
  assert.equal(scene.lives.length, 8);
  assert.deepEqual(
    scene.lives.filter((l) => l.by),
    [{ family: 3, life: 1, at: 2.5 * YEAR, by: true }],
  );
  const old = valley({});
  const gone = { ...old, dwellers: old.dwellers.map((d, i) => (i ? d : { ...d, state: "dead" })) };
  assert.equal(weigh(gone, null).lives.length, 9);
  assert.equal(weigh(gone, null).twin, null);
});

test("the valley keeps who died by the hand, and not who died without it", () => {
  const m = begin(soul, SEED, { start: first(soul, SEED) });
  while (!people(m.state).some((d) => d.state !== "inside" && m.where(d))) m.second();
  const { family, life } = people(m.state).find((d) => m.where(d));
  const before = m.state;
  const text = JSON.stringify(before.fallen ?? null);
  m.put(family, 0, 0);
  assert.deepEqual(m.state.fallen, [{ family, life, at: m.state.now }]);
  assert.equal(tally(m.state).slain, 1);
  assert.equal(JSON.stringify(before.fallen ?? null), before === m.state ? JSON.stringify(m.state.fallen) : text);
  // It is checked when it comes from a file, and a valley of before has none.
  assert.equal(broken(m.state), null);
  assert.equal(broken({ ...m.state, fallen: undefined }), null);
  for (const fallen of [3, [null], [{ family: 1 }]]) assert.equal(broken({ ...m.state, fallen }), "fallen");
  const twin = begin(soul, SEED, { start: first(soul, SEED) });
  for (let i = 0; i < 1200; i++) twin.second();
  assert.equal(twin.state.fallen, undefined);
});

test("it waits for a quiet moment", () => {
  const calm = { ...valley({}), fires: [], crows: [] };
  const sings = { ...calm, culture: { ...calm.culture, stage: 3, hush: 0 } };
  assert.ok(quiet(sings));
  assert.ok(!quiet({ ...sings, fires: [{ id: 1 }] }));
  assert.ok(!quiet({ ...sings, crows: [{ prey: 2, gone: null }] }));
  assert.ok(quiet({ ...sings, crows: [{ prey: null, gone: 10 }] }));
  assert.ok(!quiet({ ...sings, dwellers: sings.dwellers.map((d, i) => (i ? d : { ...d, aim: { strikes: 5 } })) }));
  assert.equal(
    people(sings).every((d) => belief(d) === "worships"),
    true,
  );
});
