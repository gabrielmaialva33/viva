// The rules of the village (specs/2027-01-01-village-logic.md), with the real soul. Run after `gleam build` in site/live:
//   node site/test/village.mjs
import assert from "node:assert/strict";
import { TRUSTS } from "../assets/game/journal.js";
import { RISK } from "../assets/game/pace.js";
import { APPLE_TREE, BRAMBLES, THORNS } from "../assets/places.js";
import { ahead } from "../assets/village/ahead.js";
import { cast } from "../assets/village/cast.js";
import { fearOf } from "../assets/village/fear.js";
import { luck } from "../assets/village/luck.js";
import { mood } from "../assets/village/mood.js";
import { past } from "../assets/village/past.js";
import * as rules from "../assets/village/rules.js";
import { dryFor, forecast, openFrom } from "../assets/village/sky.js";
import { story } from "../assets/village/story.js";
import { begin, replay } from "../assets/village/village.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";
import * as words from "../village/words.js";

const ok = (what) => console.log(`ok  ${what}`);

// The same words give the same luck, and another subject gives another.
const draw = (...subject) => Array.from({ length: 5 }, luck(...subject));
assert.deepEqual(draw(1, "rain", 2), draw(1, "rain", 2));
assert.notDeepEqual(draw(1, "rain", 2), draw(1, "rain", 3));
assert.notDeepEqual(draw(1, "rain", 2), draw(2, "rain", 2));
ok("luck comes from the seed and the subject");

for (let seed = 1; seed <= 500; seed++) {
  const sky = forecast(seed);
  for (const place of [THORNS, BRAMBLES]) {
    let dry = 0;
    for (const [i, [from, to]] of sky[place].entries()) {
      const [least, most] = i ? rules.DRY : rules.FIRST_RAIN;
      assert(from - dry >= least && from - dry <= most, `village ${seed}: ${from - dry} s without rain`);
      assert(to - from >= rules.RAIN[0] && to - from <= rules.RAIN[1], `village ${seed}: it rains for ${to - from} s`);
      assert(to <= rules.LAST_RAIN);
      assert.equal(dryFor(sky[place], from - 1), 1);
      assert.equal(dryFor(sky[place], from), 0);
      assert.equal(dryFor(sky[place], to - 1), 0);
      assert(dryFor(sky[place], to) > 0);
      dry = to;
    }
    assert.equal(dryFor(sky[place], dry), Number.POSITIVE_INFINITY);
    const [[from, to]] = sky[place];
    for (const [now, open] of [
      [from - rules.WALK - 1, from - rules.WALK - 1],
      [from - rules.WALK, to],
      [to - 1, to],
      [to, to],
    ])
      assert.equal(openFrom(sky[place], now), open, `village ${seed}: who wants to set out at ${now}`);
  }
}
ok("the rain keeps its times in 500 villages");

// The same twelve parts in every village, dealt again by each seed: nobody can learn who comes by the road.
{
  const here = rules.FAMILIES - rules.ROAD.length;
  const seen = new Set();
  for (let seed = 1; seed <= 200; seed++) {
    const parts = cast(seed);
    assert.deepEqual(parts, cast(seed));
    const count = (some, test) => some.filter(test).length;
    for (const some of [parts.slice(0, here), parts.slice(here)])
      assert.equal(
        count(some, ({ place }) => place === THORNS),
        some.length / 2,
      );
    assert.equal(
      count(parts, ({ heir }) => heir),
      4,
    );
    assert.equal(
      count(parts, ({ old }) => old),
      rules.LIVES - rules.FAMILIES,
    );
    assert.equal(
      count(parts, ({ heir, old }) => heir && old),
      0,
    );
    for (const [family, { place, heir, old }] of parts.entries())
      for (const fact of [`fears ${place}`, heir && "is an heir", old && "is old"])
        if (fact) seen.add(`${family} ${fact}`);
  }
  assert.equal(seen.size, 4 * rules.FAMILIES, "every family can have every part");
}
ok("the parts are the same in every village, and the seed deals them");

// The calm that is missing is the soul's own count: one second before the end she does not trust yet.
for (let family = 0; family < rules.FAMILIES; family++) {
  let world = past(soul, 1, family);
  const { place, left } = fearOf(soul, world);
  const part = cast(1)[family];
  assert.equal(place, part.place);
  assert(left >= rules.FEAR[0] && left <= rules.FEAR[1], `a fear of ${left} s`);
  assert.equal(soul.look(world).life, part.heir ? 2 : 1);
  assert.equal(soul.look(world).place, APPLE_TREE);
  if (family > 2) continue; // an heir, an old one and another: the count is the same for the rest
  const trust = () => soul.look(world).trust;
  world = soul.carry(world, place);
  for (let s = 0; s < left - 1; s++) world = soul.second(soul.feed(world), true, true);
  assert.equal(fearOf(soul, world).left, 1);
  assert(trust() < TRUSTS);
  world = soul.second(world, true, true);
  assert.equal(fearOf(soul, world), null);
  assert(trust() >= TRUSTS);
}
ok("the missing calm is what the soul needs to trust again, to the second");

// Each refusal, which changes nothing.
{
  const match = begin(soul, 1);
  const refused = (why, name, ...rest) => {
    const before = [match.view, match.facts, match.record()];
    assert.deepEqual(match.order(name, ...rest), { ok: false, why });
    assert.deepEqual([match.view, match.facts, match.record()], before);
  };
  /** The view is kept until something changes, so only living the record again shows what a refusal did in secret. */
  const same = () => {
    match.second();
    assert.deepEqual(replay(soul, match.record()).view, match.view);
  };
  const first = (test) => match.view.dwellers.find(test);
  refused("busy", "shelter", rules.FAMILIES - 1, 0); // still on the road
  refused("busy", "shelter", 99, 0);
  refused("busy", "leave", 0);
  refused("taken", "shelter", 0, rules.SHELTERS);
  refused("taken", "shelter", 0, -1);
  const one = first((who) => who.ready).family;
  assert.deepEqual(match.order("shelter", one, 0), { ok: true });
  refused("busy", "shelter", one, 1); // a second click
  refused("busy", "leave", one); // on the way
  refused("taken", "shelter", first((who) => who.ready).family, 0);
  const { place } = first((who) => who.family === one).fears;
  const dry = () => dryFor(match.view.sky[place], match.view.now);
  while (dry() > rules.WALK + 1) match.second();
  assert(first((who) => who.state === "home" && who.fears.place === place).ready, "the last second to set out");
  match.second();
  refused("rain", "shelter", first((who) => who.state === "home" && who.fears.place === place).family, 1);
  refused("rain", "leave", one);
  same();
  while (match.view.dwellers.some((who) => who.family === one && who.fears)) match.second();
  while (first((who) => who.family === one).state !== "home") match.second();
  refused("calm", "shelter", one, 0);
  same();
  while (!match.view.over) match.skip(1000);
  refused("over", "shelter", one, 0);
  assert.deepEqual(match.second(), []);
  assert.equal(match.view.now, rules.LENGTH);
  assert.equal(replay(soul, { ...match.record(), version: rules.VERSION + 1 }), null);
}
ok("every refusal says why and changes nothing");

// Called back before healing: the calm already lived there still counts.
{
  const match = begin(soul, 2);
  const who = () => match.view.dwellers.find(({ family }) => family === one);
  const one = match.view.dwellers.find(({ ready, fears }) => ready && fears.left > 500).family;
  const { left } = who().fears;
  match.order("shelter", one, 0);
  while (who().state !== "inside") match.second();
  for (let s = 0; s < 100; s++) match.second();
  while (!match.order("leave", one).ok) match.second();
  const kept = who().fears.left;
  assert(kept <= left - 100);
  assert.equal(match.view.shelters[0], null);
  let why = [];
  while (who().state !== "home") why = match.second();
  assert(why.includes("home"), "whoever is still afraid can be sent again, so a jump stops here");
  assert.equal(who().body.place, APPLE_TREE);
  const home = who().fears.left;
  assert(home < kept, "the walk back begins where the calm was lived, so its first seconds count");
  for (let s = 0; s < 50; s++) match.second();
  assert.equal(who().fears.left, home);
}
ok("who is called back keeps the calm already lived");

// An old one dies on the way, and another one in the shelter: the shelter is free, and the heir is at home.
for (const [state, before] of [
  ["going", 10],
  ["inside", 200],
]) {
  const match = begin(soul, 3);
  const old = match.view.dwellers.find((who) => who.old !== null && who.fears.left > before).family;
  const who = () => match.view.dwellers.find(({ family }) => family === old);
  while (who().old > before || !who().ready) match.second();
  assert(match.order("shelter", old, 0).ok);
  while (who().old > 1) match.second();
  assert.equal(who().state, state);
  const { left } = who().fears;
  while (who().life === 1) match.second();
  const { life, walk, old: ends, fears, body } = who();
  assert.deepEqual([who().state, life, walk, ends, body.place], ["home", 2, 0, null, APPLE_TREE]);
  assert(fears.left <= left && fears.left >= left - 1);
  assert.equal(match.view.shelters[0], null);
  assert.deepEqual(match.view.stops, ["died"]);
}
ok("who dies on the way or in the shelter leaves it free, and the heir begins at home");

// Every reason to stop a jump, against what the sky and the facts say.
{
  const match = begin(soul, 4);
  const stops = { came: [], died: [], dry: [], free: [], home: [], over: [] };
  while (!match.view.over) for (const why of match.skip(rules.LENGTH)) stops[why].push(match.view.now);
  const times = (list) => [...new Set(list)].sort((a, b) => a - b);
  const after = (what) =>
    times(match.facts.filter((fact) => fact.what === what && fact.at > 0).map(({ at }) => at + 1));
  const dry = times(Object.values(match.view.sky).flatMap((rains) => rains.map(([, to]) => to)));
  assert.deepEqual(stops, { came: after("came"), died: after("died"), dry, free: [], home: [], over: [rules.LENGTH] });
  assert.deepEqual([stops.came.length, stops.died.length], [rules.ROAD.length, rules.LIVES - rules.FAMILIES]);
}
{
  const match = begin(soul, 4);
  const shortest = match.view.dwellers.toSorted((a, b) => a.fears.left - b.fears.left);
  for (let shelter = 0; shelter < rules.SHELTERS; shelter++)
    assert(match.order("shelter", shortest[shelter].family, shelter).ok);
  let why = [];
  while (!why.includes("free")) {
    assert(!match.view.shelters.includes(null) && !why.includes("dry"), "with no free shelter the rain is no news");
    why = match.skip(rules.LENGTH);
  }
  assert(match.view.shelters.includes(null));
  assert.equal(match.facts.findLast(({ what }) => what === "healed")?.family, shortest[0].family);
  for (let s = 0; s <= rules.WALK; s++) assert(!match.second().includes("home"), "who healed asks for nothing at home");
}
ok("a jump stops for every reason there is, and for nothing else");

// A shelter is not a prison, and not a promise. Real souls never got this far in a match, so the body here is invented.
{
  let trouble = null;
  const look = (world) => {
    const view = soul.look(world);
    return trouble && view.place !== APPLE_TREE ? { ...view, ...trouble } : view;
  };
  const match = begin({ ...soul, look }, 2);
  const [one, other] = match.view.dwellers.filter(({ old }) => old === null).map(({ family }) => family);
  const who = (family) => match.view.dwellers.find((dweller) => dweller.family === family);
  match.order("shelter", one, 0);
  while (who(one).state !== "inside") match.second();
  trouble = { stress: RISK, energy: 0.2 };
  match.second();
  assert.deepEqual([who(one).state, who(one).shelter, who(one).fears !== null], ["back", null, true]);
  assert.equal(match.facts.at(-1).what, "needed");
  trouble = null;
  while (who(one).state !== "home") match.second();
  while (!who(other).ready) match.second();
  match.order("shelter", other, 0);
  while (who(other).state !== "inside") match.second();
  trouble = { dead: true, cause: "hunger" };
  assert(match.second().includes("died"));
  assert.deepEqual([who(other).state, who(other).life, match.view.shelters[0]], ["dead", 1, null]);
  assert.deepEqual(match.order("shelter", other, 0), { ok: false, why: "busy" });
}
ok("who needs to leaves the shelter, and who dies before their time has no heir");

// The story of a match made by hand: what the heir got, and what would be left without the player.
{
  const facts = [
    { what: "came", family: 0, life: 1, left: 900 },
    { what: "came", family: 1, life: 1, left: 600 },
    { what: "came", family: 2, life: 1, left: 300 },
    { what: "sent", family: 0, life: 1 },
    { what: "sent", family: 1, life: 1 },
    { what: "called", family: 1, life: 1 },
    { what: "died", family: 1, life: 1, left: 250, at: 2000 },
    { what: "born", family: 1, life: 2, left: 250, at: 2000 },
    { what: "lost", family: 2, life: 1, left: 0, at: 3000, cause: "hunger" },
  ];
  const view = {
    dwellers: [
      { family: 0, life: 1, state: "home", fears: null },
      { family: 1, life: 2, state: "inside", fears: { left: 100 } },
      { family: 2, life: 1, state: "dead", fears: null },
    ],
  };
  const usual = { sent: 0, gift: 0, died: null, cause: "", peace: false };
  assert.deepEqual(story(facts, view), {
    peace: 1,
    of: rules.LIVES,
    lives: [
      { ...usual, family: 0, life: 1, began: 900, left: 0, calm: 900, sent: 1, alone: 900, peace: true },
      { ...usual, family: 1, life: 1, began: 600, left: 250, calm: 350, sent: 1, alone: 600, died: 2000 },
      { ...usual, family: 1, life: 2, began: 250, left: 100, calm: 150, gift: 350, alone: 600 },
      // Hunger took them without fear, and that is not peace.
      { ...usual, family: 2, life: 1, began: 300, left: 0, calm: 300, alone: 300, died: 3000, cause: "hunger" },
    ],
  });
}
ok("the story tells what each one lived, what the heir got and what would be left without the player");

// What a shelter would give, on the edges that a match seldom meets: 100 seconds of calm missing at the thorns.
{
  const fears = { place: THORNS, left: 100 };
  const who = { state: "home", fears, goal: null, walk: 0, old: null };
  const view = { now: 1000, sky: { [THORNS]: [[1100, 1200]] } };
  const gives = (more, at = {}) => Object.values(ahead({ ...view, ...at }, { ...who, ...more }));
  const heals = (after, frees) => [after, null, 0, frees];
  const inside = { state: "inside", goal: THORNS };
  const end = rules.LENGTH;
  const arrives = rules.WALK - 1;
  // Healed at 1123, in the rain, so out at 1200: the 201st second.
  assert.deepEqual(gives({}), heals(arrives + 100, 201));
  assert.deepEqual(gives({ state: "going", goal: THORNS, walk: 5 }), heals(104, 201));
  // The last second to set out dry is 1074: whoever heals in it leaves at once, and one second later waits for the sky.
  assert.deepEqual(gives(inside, { now: 975 }), heals(100, 100));
  assert.deepEqual(gives(inside, { now: 976 }), heals(100, 225));
  // To die in the second after healing is to die in peace; the shelter is free from then on, rain or not.
  assert.deepEqual(gives({ ...inside, old: 100 }), heals(100, 101));
  assert.deepEqual(gives({ ...inside, old: 99 }), [null, "life", 1, 100]);
  assert.deepEqual(gives({ old: 10 }), [null, "life", 100, 11]);
  assert.deepEqual(gives(inside, { now: end - 100 }), heals(100, 100));
  assert.deepEqual(gives(inside, { now: end - 99 }), [null, "match", 1, null]);
  assert.deepEqual(gives(inside, { now: end - 100, sky: { [THORNS]: [[end - 50, end]] } }), heals(100, null));
  for (const state of ["back", "dead"]) assert.equal(ahead(view, { ...who, state }), null);
  assert.equal(ahead(view, { ...who, fears: null }), null);
  assert(rules.OLD_AGE[1] < end);
}
ok("what a shelter would give is right to the second, at every edge");

// How they feel. Each mood is harder to begin than to keep, and what the body does comes before it.
{
  const body = { dead: false, activity: "awake", pleasure: 0.25, dread: 0 };
  const feels = (more, was) => mood({ ...body, ...more }, was);
  assert.equal(feels({}), "even");
  assert.deepEqual(
    [feels({ pleasure: 0.36 }), feels({}, "fine"), feels({ pleasure: 0.1 }, "fine")],
    ["fine", "fine", "even"],
  );
  assert.deepEqual(
    [feels({ pleasure: -0.2 }), feels({ pleasure: -0.1 }, "low"), feels({ pleasure: -0.1 })],
    ["low", "low", "even"],
  );
  assert.deepEqual(
    [feels({ dread: 0.07, pleasure: 0.5 }), feels({ dread: 0.05 }, "remembers"), feels({ dread: 0.05 })],
    ["remembers", "remembers", "even"],
  );
  assert.deepEqual([feels({ activity: "sleeping", dread: 1 }), feels({ activity: "foraging" })], ["asleep", "hungry"]);
  assert.equal(feels({ dead: true }), "dead");
}
ok("a mood is easier to keep than to begin");

// The words of the play page: the twelve have names of their own, and the end says what the story says.
for (let seed = 1; seed <= 50; seed++) {
  const name = words.naming(seed);
  const names = [1, 2].flatMap((life) => Array.from({ length: rules.FAMILIES }, (_, family) => name(family, life)));
  assert.equal(new Set(names).size, 2 * rules.FAMILIES);
  assert(names.indexOf("VIVA") >= 0 && names.indexOf("VIVA") < rules.FAMILIES);
}
assert.equal(words.score({ peace: 1, of: 16 }), "1 de 16 vidas terminou em paz");
assert.equal(words.score({ peace: 11, of: 16 }), "11 de 16 vidas terminaram em paz");
assert.deepEqual([0, 1, 300, 301, 4500].map(words.clock), ["0:00", "0:01", "1:00", "1:01", "15:00"]);
{
  const name = words.naming(7);
  const usual = { cause: "", peace: false };
  const old = {
    ...usual,
    family: 1,
    life: 1,
    began: 600,
    left: 250,
    calm: 350,
    sent: 1,
    gift: 0,
    alone: 600,
    died: 2000,
  };
  const heir = {
    ...usual,
    family: 1,
    life: 2,
    began: 250,
    left: 0,
    calm: 250,
    sent: 1,
    gift: 350,
    alone: 600,
    died: null,
    peace: true,
  };
  assert.deepEqual(words.ending([old, heir], name), {
    lives: [
      {
        who: name(1, 1),
        said: `Viveu 1:10 de calma no abrigo. Morreu com medo: faltavam 0:50, que ficaram para ${name(1, 2)}.`,
      },
      {
        who: name(1, 2),
        said: `Recebeu de ${name(1, 1)} 1:10 de calma já vivida. Viveu 0:50 de calma no abrigo. Terminou sem medo.`,
      },
    ],
    without: `Sem você: ${name(1, 1)} teria morrido com 2:00 de medo, e ${name(1, 2)} herdaria tudo.`,
  });
  const waited = {
    ...usual,
    family: 2,
    life: 1,
    began: 300,
    left: 300,
    calm: 0,
    sent: 0,
    gift: 0,
    alone: 300,
    died: null,
  };
  assert.deepEqual(words.ending([waited], name), {
    lives: [{ who: name(2, 1), said: "Esperou, e a ajuda não chegou. Ainda faltavam 1:00." }],
    without: "Sem você: teria terminado com 1:00 de medo.",
  });
  assert.equal(
    words.total({ lives: [old, heir, waited] }),
    "Sem você, seriam 0. O vilarejo viveu 2:00 de calma nos abrigos.",
  );
  assert.equal(words.feeling("asleep", null), "dorme.");
  assert.equal(words.feeling("low", 300), "está mal. Vive mais 1:00.");
  for (const felt of ["asleep", "hungry", "remembers", "low", "fine", "even"])
    assert(words.feeling(felt, 300).length <= words.longestFeeling(300).length);
  const says = (state, next, dry = 0) => words.outlook({ state }, next && { ends: null, left: 0, ...next }, dry);
  assert.equal(says("home", null), "");
  assert.equal(says("home", { heals: 300 }, 50), "Chuva no caminho: dá para sair em 0:10.");
  assert.equal(says("home", { heals: 300 }), "Indo agora: perde o medo em 1:00.");
  assert.equal(says("home", { ends: "life", left: 100 }), "Indo agora: morre antes e deixa 0:20.");
  assert.equal(says("inside", { ends: "life", left: 100 }), "Morre antes e deixa 0:20.");
  assert.equal(says("inside", { ends: "match", left: 100 }), "No fim, ainda faltam 0:20.");
  assert.equal(says("inside", { heals: 300, frees: 400 }), "A vaga abre em 1:20.");
  assert.equal(says("inside", { heals: 300, frees: null }), "Fica no abrigo até o fim.");
}
ok("everybody has a name, VIVA is one of the twelve, and the end says how each life went");
