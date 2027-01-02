// How the seeds learn to sing, and what breaks it: node --test site/test/song.mjs
import assert from "node:assert/strict";
import { test } from "node:test";
import { SEASON, YEAR } from "../assets/valley/rules.js";
import {
  BEGINS,
  CYCLE,
  culture,
  EVENING,
  euclid,
  event,
  every,
  harmony,
  late,
  line,
  MASSACRE,
  near,
  off,
  PHRASE,
  pattern,
  poem,
  rev,
  SILENCE,
  STAGES,
  stack,
  stage,
  tempo,
  thin,
  turns,
  VERSE,
  word,
} from "../assets/valley/song.js";
import { CONCEPTS, compose, FORMS, formOf, LINE } from "../assets/valley/verses.js";
import { luck } from "../assets/village/luck.js";
import { create, reciting } from "../valley/choir.js";
import { fader } from "../valley/score.js";

const SEED = 52;
const genes = { shell: 0, wax: 0, feet: 0, cork: 0, shoot: 0 };
const person = (family, more = {}) => ({
  family,
  life: 1,
  genes,
  fears: null,
  state: "home",
  home: family < 6 ? null : family - (family % 3),
  comes: 0,
  ends: 50 * YEAR,
  faith: 0,
  ...more,
});
const village = (many = 12, more = {}) => ({
  now: 0,
  told: 0,
  facts: [],
  dwellers: Array.from({ length: many }, (_, i) => person(i)),
  ...more,
});
/** Live for some time. `change(state)` can add facts, or change people, before each look at the culture. */
function live(state, seconds, change = (s) => s, seed = SEED) {
  for (let i = 0; i < seconds / VERSE; i++) {
    const now = state.now + VERSE;
    state = change({ ...state, now });
    // As in the valley: the year forgets its facts after the culture has read them.
    state = { ...state, culture: culture(state, seed), facts: now % YEAR ? state.facts : [] };
  }
  return state;
}
const told = (state, fact) => ({
  ...state,
  told: state.told + 1,
  facts: [...state.facts, { n: state.told, at: state.now, life: 1, left: 0, ...fact }],
});
function kill(state, families) {
  for (const family of families) {
    state = told(state, { what: "lost", family, cause: "crushed", by: true });
    state = { ...state, dwellers: state.dwellers.map((d) => (d.family === family ? { ...d, state: "dead" } : d)) };
  }
  return state;
}
const frozen = (thing) => {
  for (const v of Object.values(thing)) if (v && typeof v === "object" && !Object.isFrozen(v)) frozen(v);
  return Object.freeze(thing);
};
const cycles = (state, many = PHRASE * 4, seed = SEED) =>
  Array.from({ length: many }, (_, c) => pattern(state, seed, c)).flat();
const peace = live(village(), 4 * YEAR);

test("patterns are functions of time", () => {
  assert.deepEqual(euclid(3, 8), [0, 3, 6]);
  const p = line(
    [0, 4, 8, 12],
    [1, 2, 3, 4].map((step) => ({ step })),
  );
  const steps = (q, c = 0) =>
    q(c)
      .sort((a, b) => a.at - b.at)
      .map((e) => e.step);
  assert.deepEqual(steps(p), [1, 2, 3, 4]);
  assert.deepEqual(steps(rev(p)), [4, 3, 2, 1]);
  assert.deepEqual(
    [0, 1, 2, 3].map((c) => steps(every(4, rev, p), c)[0]),
    [1, 1, 1, 4],
  );
  assert.deepEqual(steps(late(0.5, p)), [3, 4, 1, 2], "what passes the end falls in the next cycle");
  assert.equal(off(0.125, rev, p)(0).length, 8);
  assert.equal(stack(p, p)(0).length, 8);
  assert.deepEqual(
    [-1, 0, 1, 2].map(
      (c) =>
        turns(
          () => ["a"],
          () => ["b"],
        )(c)[0],
    ),
    ["b", "a", "b", "a"],
  );
  const some = thin(0.5, (c) => luck("thin", c), p);
  assert.deepEqual(some(3), some(3));
  assert.ok(Array.from({ length: 40 }, (_, c) => some(c).length).reduce((a, b) => a + b) < 120);
});
test("the same valley sings the same, and nothing of it is changed", () => {
  const again = live(village(), 4 * YEAR);
  assert.deepEqual(again.culture, peace.culture);
  const state = frozen(structuredClone(peace));
  assert.deepEqual(culture(state, SEED), culture(peace, SEED));
  assert.deepEqual(cycles(state), cycles(peace));
  assert.deepEqual(poem(state, SEED), poem(peace, SEED));
  assert.notDeepEqual(live(village(), YEAR, undefined, 7).culture.songs, live(village(), YEAR).culture.songs);
  assert.deepEqual(structuredClone(peace.culture), peace.culture, "it can be saved");
});
test("a valley saved before there was a culture can still be read", () => {
  const old = village();
  assert.equal(harmony(old), 0);
  assert.equal(stage(old), "babble");
  assert.deepEqual(pattern(old, SEED, 0), []);
  assert.equal(poem(old, SEED), null);
  assert.equal(event(old), null);
});
test("with peace the stages come one after the other, and with fear they do not", () => {
  const seen = [];
  live(village(), 5 * YEAR, (s) => {
    if (seen.at(-1) !== stage(s)) seen.push(stage(s));
    return s;
  });
  assert.deepEqual(seen, STAGES);
  const afraid = village(12, { dwellers: village().dwellers.map((d) => ({ ...d, fears: { left: 9, place: 2 } })) });
  assert.ok(harmony(live(afraid, 5 * YEAR)) < BEGINS[1]);
  const hates = village(12, { dwellers: village().dwellers.map((d) => ({ ...d, faith: -4 })) });
  const silent = live(hates, 5 * YEAR);
  assert.equal(stage(silent), "babble");
  assert.deepEqual(cycles(silent), [], "who hates does not sing for the player");
});
test("who lives together in peace sings alike, and fear puts holes in the song", () => {
  const start = live(village(), VERSE);
  const alike = (s) => near(s.culture.songs[0], s.culture.songs[1]);
  const mean = (s) => s.culture.alike;
  assert.ok(mean(peace) > mean(start) + 0.2, `${mean(start)} to ${mean(peace)}`);
  assert.ok(alike(peace) > 0.5);
  const scared = live(peace, SEASON, (s) => ({
    ...s,
    dwellers: s.dwellers.map((d) => ({ ...d, fears: { left: 9, place: 2 } })),
  }));
  const holes = (s) =>
    Object.values(s.culture.songs)
      .flatMap((x) => x.tune)
      .filter((n) => n === null).length;
  assert.equal(holes(peace), 0);
  assert.ok(holes(scared) > 5);
});
test("a child has the song of who they budded from, with small mistakes, and a stranger has another one", () => {
  const child = person(12, { home: 6, parent: 7, comes: peace.now });
  const stranger = person(13, { home: 6, comes: peace.now });
  const s = { ...peace, dwellers: [...peace.dwellers, child, stranger] };
  const { songs } = culture(s, SEED);
  assert.ok(near(songs[12], peace.culture.songs[7]) > 0.85);
  assert.ok(near(songs[13], peace.culture.songs[7]) < near(songs[12], peace.culture.songs[7]));
  const reborn = culture(
    { ...peace, dwellers: peace.dwellers.map((d) => (d.family === 3 ? { ...d, life: 2 } : d)) },
    SEED,
  );
  assert.equal(reborn.songs[3].life, 2);
  assert.ok(near(reborn.songs[3], peace.culture.songs[3]) > 0.7);
});
test("a death by the player brings silence at once, and a massacre brings a lament", () => {
  assert.equal(stage(peace), "poem");
  let s = kill(peace, [0, 1, 2].slice(0, MASSACRE));
  assert.equal(stage(s), "silence", "before the culture has looked");
  assert.deepEqual(cycles(s), []);
  const before = s.culture.poems.length;
  s = live(s, VERSE);
  assert.ok(harmony(s) < harmony(peace) * 0.6);
  s = live(s, SILENCE - VERSE * 2);
  assert.equal(stage(s), "silence");
  assert.equal(s.culture.poems.length, before);
  s = live(s, VERSE * 3);
  const sung = poem(s, SEED);
  assert.equal(sung.about.what, "massacre");
  assert.equal(sung.form, "gone");
  assert.equal(s.culture.poems.length, before + 1, "one lament, and only one");
  assert.ok(cycles(s, PHRASE).length > 0);
  assert.equal(tempo({ ...s, now: Math.floor(s.now / SEASON) * SEASON + 90 }), 2 * CYCLE, "slowly");
  const notes = new Set(cycles(s, PHRASE).map((e) => (Math.round(e.note) - 62 + 120) % 12));
  assert.ok(
    [...notes].every((n) => [0, 3, 5, 7, 10].includes(n)),
    "in D minor",
  );
});
test("poems begin with one line, grow with the harmony, and there are never two in a season", () => {
  const sizes = {};
  const long = live(village(), 8 * YEAR, (s) => {
    const last = s.culture?.poems.at(-1);
    if (last?.at === s.now - VERSE) sizes[stage(s)] = last.size;
    return s;
  });
  assert.deepEqual(sizes, { motif: 1, answer: 1, harmony: 2, poem: 4 });
  const at = long.culture.poems.map((p) => p.at);
  assert.ok(at.length > 10);
  for (const [i, t] of at.entries()) {
    if (!i) continue;
    assert.ok(t - at[i - 1] > SEASON / 2);
    assert.ok(Math.abs((t % SEASON) / SEASON - EVENING) < VERSE / SEASON, "in the last light");
  }
  const early = kill(live(village(), SEASON / 2), [0, 1, 2, 3]);
  live(early, YEAR, (s) => {
    if (s.culture.best < 2) assert.equal(s.culture.poems.length, 0, "who only babbled cannot say one yet");
    return s;
  });
});
test("the first one who is not afraid sings alone, at once", () => {
  const all = village(12, { dwellers: village().dwellers.map((d) => ({ ...d, fears: { left: 1, place: 2 } })) });
  let s = live(all, VERSE * 3);
  assert.equal(event(s), null);
  const heal = (s, family) =>
    told(
      { ...s, dwellers: s.dwellers.map((d) => (d.family === family ? { ...d, fears: null } : d)) },
      { what: "healed", family },
    );
  s = heal(s, 4);
  const now = event(s);
  assert.equal(now.by, 4, "before the culture has looked");
  const song = poem(s, SEED, now);
  assert.deepEqual(song.families, [4]);
  assert.ok(song.long > 12 && song.long < 20);
  assert.ok(song.notes.every((n) => [0, 2, 4, 7, 9].includes((n.note - 62 + 24) % 12)));
  s = heal(live(s, VERSE), 5);
  assert.equal(event(s).by, 4, "there is only one first time");
  assert.equal(event(live(s, VERSE * 5)), null);
});
test("what is sung can be sung", () => {
  for (const s of [
    live(village(), SEASON),
    live(village(), YEAR),
    live(village(), 1.5 * YEAR),
    live(village(), 2.2 * YEAR),
    peace,
  ]) {
    const all = cycles(s);
    assert.ok(all.length, stage(s));
    for (const e of all) {
      assert.ok(e.at >= 0 && e.at < 1 && e.long > 0 && e.long <= 1, JSON.stringify(e));
      assert.ok(e.note >= 45 && e.note <= 88, `${stage(s)} ${e.note}`);
      assert.ok(e.loud > 0 && e.loud <= 1);
      assert.match(e.vowel, /^[aeioum]$/);
    }
    for (let c = 0; c < PHRASE * 4; c++) assert.ok(new Set(pattern(s, SEED, c).map((e) => e.family)).size <= 6);
    assert.ok(
      Array.from({ length: PHRASE * 4 }, (_, c) => pattern(s, SEED, c).length).filter((n) => !n).length >= PHRASE,
      "rests",
    );
  }
  const day = cycles(peace).filter((e) => e.vowel !== "m");
  assert.ok(
    day.every((e) => [0, 2, 4, 7, 9].includes((e.note - 62 + 120) % 12)),
    "in D major pentatonic",
  );
  assert.deepEqual(
    pattern(peace, SEED, 0, () => false),
    [],
    "nobody sings asleep",
  );
  const hidden = { ...peace, dwellers: peace.dwellers.map((d) => ({ ...d, state: "hiding" })) };
  assert.deepEqual(cycles(hidden), []);
});
test("the same word always means the same thing, and houses say it in their own way", () => {
  const words = CONCEPTS.map((c) => word(SEED, "tree", c));
  assert.equal(new Set(words).size, CONCEPTS.length);
  assert.ok(
    Array.from({ length: 9 }, (_, i) => word(SEED, String(i), "rain")).some((w) => w !== word(SEED, "tree", "rain")),
  );
});

// The poems. What a person who knows music would check on paper.
const mod = (n, of) => ((n % of) + of) % of;
const songOf = (n) => {
  const roll = luck("some song", n);
  const places = Array.from({ length: 16 }, (_, i) => i);
  const beat = Array.from({ length: 6 }, () => places.splice(Math.floor(roll() * places.length), 1)[0]);
  const tune = beat.map(() => (roll() < 0.1 ? null : Math.floor(roll() * 9)));
  return { tune: tune.some((t) => t !== null) ? tune : [3, ...tune.slice(1)], beat: beat.sort((a, b) => a - b) };
};
const piece = (form, n, more = {}) =>
  compose({
    form,
    about: { what: form === "gone" ? "crushed" : form, family: 5, song: songOf(n + 500) },
    families: [0, 1, 2, 3, 4, 5],
    song: songOf(n),
    seed: n,
    ...more,
  });
const voice = (p, part, family = null) =>
  p.notes.filter((n) => n.part === part && (family === null || n.family === family));
const during = (notes, t) => notes.findLast((n) => n.at <= t + 1e-6 && t < n.at + n.long - 1e-6);
const SOME = Array.from({ length: 60 }, (_, i) => i);

test("each form can be sung by one to six, and its silence is a part of it", () => {
  for (const form of FORMS)
    for (const n of SOME)
      for (const size of [1, 2, 4]) {
        const p = piece(form, n, { size, families: [0, 1, 2, 3, 4, 5].slice(0, 1 + (n % 6)) });
        assert.ok(p.notes.length >= 3, form);
        for (const e of p.notes) {
          assert.ok(e.at >= 0 && e.long > 0 && e.loud > 0 && e.loud <= 1, JSON.stringify(e));
          assert.ok(e.note >= 45 && e.note <= 90, `${form} ${e.note}`);
          assert.match(e.vowel, /^[aeioum]$/);
        }
        assert.equal(p.long % 8, 0, "whole bars, two by two");
        assert.ok(p.long - Math.max(...p.notes.map((e) => e.at + e.long)) >= 2.5, `${form} ends in silence`);
      }
  assert.ok((40 * CYCLE) / 4 > 20 && (40 * CYCLE) / 4 < 30, "a whole one takes 20 to 30 seconds");
});
test("lines are as long as each other, fall at the end, end in the same vowel, and breathe", () => {
  for (const form of ["first", "loved", "river"])
    for (const n of SOME) {
      const p = piece(form, n);
      const lines = Map.groupBy(voice(p, "verse"), (e) => Math.floor(e.at / LINE));
      const rhythm = (l) => l.map((e) => e.at % LINE).join();
      const all = [...lines.values()];
      assert.ok(
        all.every((l) => l.length === 5 && rhythm(l) === rhythm(all[0])),
        form,
      );
      const gaps = all[0].map((e, i, l) => (l[i + 1]?.at ?? 7) - e.at);
      assert.deepEqual(gaps, gaps.toReversed(), "the rhythm is its own mirror");
      assert.equal(new Set(all.map((l) => l[4].vowel)).size, 1);
      for (const l of all) {
        const fall = l[3].note - l[4].note;
        assert.ok(fall === 1 || fall === 2, `${form} ${fall}`);
        assert.equal(new Set(l.map((e) => e.begins)).size, 1);
      }
      for (const l of all.slice(0, -1)) assert.ok(l[4].at + l[4].long <= (Math.floor(l[4].at / LINE) + 1) * LINE - 0.9);
    }
});
test("each melody has one highest note, and it is a little after the middle", () => {
  for (const form of ["first", "loved", "hated", "river", "rock"]) {
    const places = SOME.map((n) => {
      const p = piece(form, n);
      const all = voice(p, "verse");
      const top = Math.max(...all.map((e) => e.note));
      assert.equal(all.filter((e) => e.note === top).length, 1, form);
      return all.find((e) => e.note === top).at / (p.long - 8);
    });
    const mean = places.reduce((a, b) => a + b) / places.length;
    assert.ok(mean > 0.5 && mean < 0.7, `${form} ${mean}`);
  }
});
test("who sings is heard in it: other songs make other melodies", () => {
  for (const form of ["first", "loved", "river", "rock"]) {
    const all = SOME.map((n) =>
      voice(piece(form, n), "verse")
        .map((e) => [e.at, e.note])
        .join(),
    );
    assert.ok(new Set(all).size > SOME.length * 0.4, `${form} ${new Set(all).size}`);
  }
});
test("no two voices go together from one fifth or octave to the next", () => {
  for (const form of ["loved", "hated", "river", "rock", "rain", "night"]) {
    let [bad, all] = [0, 0];
    for (const n of SOME) {
      const p = piece(form, n);
      const lines = [...Map.groupBy(p.notes, (e) => (form === "night" ? "" : e.part) + e.family).entries()]
        .filter(([part]) => !/^(drop|flow|chord)/.test(part))
        .map(([, notes]) => notes.map((e, i) => ({ ...e, long: Math.min(e.long, (notes[i + 1]?.at ?? 99) - e.at) })));
      const times = [...new Set(p.notes.map((e) => e.at))];
      for (const [i, a] of lines.entries())
        for (const b of lines.slice(i + 1)) {
          let was = null;
          for (const t of times) {
            const [x, y] = [during(a, t), during(b, t)];
            if (x && y && was && was[0] !== x && was[1] !== y) {
              all += 1;
              const wide = Math.abs(x.note - y.note) % 12;
              const same = (x.note - was[0].note) * (y.note - was[1].note) > 0;
              if (same && (wide === 0 || wide === 7) && Math.abs(was[0].note - was[1].note) % 12 === wide) bad += 1;
            }
            was = x && y ? [x, y] : null;
          }
        }
    }
    assert.ok(all > 100, form);
    assert.ok(bad <= all * 0.01, `${form}: ${bad} of ${all}`);
  }
});
test("what rubs was prepared, and gives way by a step", () => {
  let rubs = 0;
  for (const n of SOME) {
    const p = piece("loved", n);
    const [high, low] = [voice(p, "verse", 0), voice(p, "under")];
    for (const e of high.filter((e) => e.at >= LINE * 2)) {
      const under = during(low, e.at);
      if (!under || ![1, 2].includes(e.note - under.note)) continue;
      rubs += 1;
      const before = during(high, under.at);
      assert.ok(under.at < e.at && [3, 4].includes(before.note - under.note), "it was a third before");
      const next = low[low.indexOf(under) + 1];
      assert.ok(
        [1, 2].includes(under.note - next.note) && [3, 4].includes(e.note - next.note),
        "and it is a third again",
      );
    }
  }
  assert.ok(rubs > SOME.length * 2, String(rubs));
});
test("the loved hand and the hated one take the same steps, and only one of them arrives", () => {
  for (const n of SOME) {
    const [loved, hated] = [piece("loved", n, { seed: 1 }), piece("hated", n, { seed: 1 })].map((p) =>
      voice(p, "verse"),
    );
    assert.equal(hated.length, loved.length - 1);
    assert.equal(mod(loved.at(-1).note - 62, 12), 0, "home");
    assert.equal(mod(hated.at(-1).note - 62, 12), 1, "the flat second");
    for (const [i, e] of hated.entries()) {
      assert.ok(Math.abs(e.note - loved[i].note) <= 1);
      assert.equal(e.at, loved[i].at);
    }
  }
});
test("the place of who is gone is kept, and filled once", () => {
  const holes = (p) =>
    [0, 1, 2, 3].filter((k) => p.notes.every((e) => e.at >= k * LINE + 6 || e.at + e.long <= k * LINE + 4 + 1e-6));
  for (const n of SOME) {
    assert.deepEqual(holes(piece("gone", n)), [0, 1, 2]);
    assert.deepEqual(holes(piece("gone", n, { about: { what: "massacre", song: songOf(3) } })), [0, 1, 2, 3]);
  }
  const s = live(kill(peace, [2]), VERSE);
  const lost = s.culture.memory.find((m) => m.what === "crushed");
  assert.deepEqual(lost.song, { tune: peace.culture.songs[2].tune, beat: peace.culture.songs[2].beat });
});
test("after the rock the third of the harmony is gone", () => {
  for (const n of SOME) {
    const p = piece("rock", n);
    const thirds = (from, to) => p.notes.filter((e) => e.at >= from && e.at < to && mod(e.note - 62, 12) === 4).length;
    assert.ok(thirds(0, LINE) > 0);
    assert.equal(thirds(LINE * 2.5, p.long), 0);
  }
});
test("rain gets denser, and the newborn has the note that was missing", () => {
  for (const n of SOME) {
    const drops = voice(piece("rain", n), "drop").filter((e) => e.at < LINE * 3);
    const many = (k) => drops.filter((e) => Math.floor(e.at / LINE) === k).length;
    assert.ok(many(0) < many(1) && many(1) < many(2) * 1.2, `${many(0)} ${many(1)} ${many(2)}`);
    const born = piece("birth", n).notes.filter((e) => e.family === 5);
    assert.ok(born[0].at > LINE * 2 && born.length === 5);
  }
});
test("what it is about gives the form, and who hates turns the hand", () => {
  assert.equal(formOf({ what: "care" }), "loved");
  assert.equal(formOf({ what: "care" }, true), "hated");
  assert.equal(formOf({ what: "drowned" }), "gone");
  const before = { ...peace, dwellers: peace.dwellers.map((d) => ({ ...d, faith: -4 })) };
  const s = live(before, SEASON);
  assert.equal(s.culture.poems.at(-1).about.what, "hates");
  assert.equal(poem(s, SEED).form, "hated");
});

/** A clock instead of the sound of the page. */
function stage_() {
  const given = [];
  const audio = { currentTime: 0, state: "running" };
  const timers = [];
  const real = globalThis.setInterval;
  globalThis.setInterval = (look) => timers.push(look);
  const choir = create(audio, null, { voice: { sing: (who, tone) => given.push({ family: who.family, ...tone }) } });
  globalThis.setInterval = real;
  const run = (state, seconds, speed = 12) => {
    for (const end = audio.currentTime + seconds; audio.currentTime < end; audio.currentTime += 0.09) {
      choir.hear({ state, seed: SEED, speed });
      for (const look of timers) look();
    }
  };
  return { audio, choir, given, run };
}
test("a poem is an event: the others are silent, the score makes room, and the picture knows who says it", () => {
  const { audio, choir, given, run } = stage_();
  const last = peace.culture.poems.at(-1);
  run(peace, 8);
  assert.equal(choir.reciting, null, "what was there when the page opened is not news");
  const made = { ...last, n: last.n + 1, at: peace.now };
  const s = { ...peace, culture: { ...peace.culture, poems: [...peace.culture.poems, made] } };
  const from = given.length;
  const began = audio.currentTime;
  while (!choir.reciting && audio.currentTime < began + 7) run(s, 0.1);
  const at = audio.currentTime;
  assert.ok(at - began < 2 * CYCLE, "soon");
  run(s, 10);
  const music = poem(s, SEED, made);
  assert.deepEqual(choir.reciting, { families: music.families, about: made.about, form: music.form });
  assert.ok(choir.level > 0.97);
  const first = given.findIndex((n, i) => i >= from && n.hall !== undefined);
  const notes = given.slice(first);
  const heard = reciting(s, music, 0).filter(([, n]) => n.at <= audio.currentTime - at);
  assert.ok(notes.length >= heard.length && notes.every((n) => n.hall !== undefined), "nobody else sings");
  run(s, music.long - 10 + 0.5);
  assert.equal(choir.reciting, null);
  run(s, 60);
  assert.equal(choir.reciting, null, "once");
});
test("a death by the player cuts a poem, and a pause near its beginning makes it begin again", () => {
  const made = { about: { what: "worships" }, size: 4 };
  const one = stage_();
  one.run(peace, 1);
  assert.ok(one.choir.recite(made));
  one.run(peace, 6);
  assert.ok(one.choir.reciting);
  const many = one.given.length;
  one.run(kill(peace, [7]), 1);
  assert.equal(one.choir.reciting, null);
  assert.equal(one.given.length, many);
  const two = stage_();
  two.run(peace, 1);
  two.choir.recite(made);
  two.run(peace, 6);
  two.run(peace, 2, 0);
  assert.equal(two.choir.reciting, null);
  two.run(peace, 4);
  assert.ok(two.choir.reciting);
});

test("a fade that is asked late begins after the clock of the sound, and ends when it was asked to", () => {
  const made = [];
  const param = {
    setValueAtTime: () => {},
    cancelScheduledValues: (t) => made.push(["cancel", t]),
    linearRampToValueAtTime: (level, t) => made.push([level, t]),
  };
  const clock = { currentTime: 10 };
  const level = fader(param, clock);
  level.move(1, 9.98, 0.5); // the page was busy since it read the clock
  const [[, cancel], [was, begins], [to, ends]] = made;
  assert.ok(cancel > 10.02 && begins === cancel, `${cancel} ${begins}`);
  assert.deepEqual([was, to], [0, 1]);
  assert.ok(Math.abs(ends - 10.48) < 1e-9, `${ends}`);
  assert.equal(level.end, ends);
  // And the next one goes on from where this one is.
  made.length = 0;
  clock.currentTime = 10.2;
  level.move(0, 10.2, 0.5);
  assert.ok(Math.abs(made[1][0] - level.at(made[1][1])) < 1e-9 && made[1][0] > 0.3 && made[1][0] < 0.6);
});
