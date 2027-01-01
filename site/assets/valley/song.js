// How the seeds learn to sing. Everyone is born with a short song of their own, made of chance. Who lives together in
// peace learns from each other, each copy has small mistakes, and what is easier to sing lasts: so the songs of a house
// come near, and a music appears that nobody wrote. Fear and hate put holes in it, and a massacre ends it for a while.
// Nothing here changes the valley: `culture(state, seed)` gives a new `state.culture`, and everything else reads it.
import { luck } from "../village/luck.js";
import { SEASON, YEAR } from "./rules.js";
import { belief, calmOf, isLit, isOld, people } from "./valley.js";
import { CONCEPTS, compose, formOf, PLAIN_WORDS, syllables, vowelOf, word } from "./verses.js";

export { word } from "./verses.js";

/** How often the culture moves, in seconds of their lives. A year has a whole number of these. */
export const VERSE = 75;
/** The stages, and the harmony where each one begins. One is lost a little below where it began. */
export const STAGES = ["babble", "pulse", "motif", "answer", "harmony", "poem"];
export const BEGINS = [0, 0.12, 0.26, 0.4, 0.54, 0.68];
export const HOLDS = 0.03;
/** How long harmony takes to come most of the way up to what the valley deserves, and to come down to it. */
export const RISES = 1.2 * YEAR;
export const FALLS = YEAR;
/** A valley with this part of its people in peace is at peace: rain and crows never leave anyone alone for long. */
export const ENOUGH = 0.65;
/** What is left of the harmony after each death that the player caused, and after each one that nobody did. */
export const AFTER_KILL = 0.82;
export const AFTER_LOSS = 0.97;
/** This many deaths by the player in one season are a massacre. */
export const MASSACRE = 3;
/** How long nobody sings after one death by the player, and after a massacre. */
export const HUSH = 120;
export const SILENCE = 500;
/** How long a wound takes to close, and how deep it has to be for the songs to be sad. */
export const MOURNS = 0.8 * SEASON;
export const WOUNDED = 0.25;
/** A song: how many notes, from which step to which, and in how many parts of a cycle. */
export const NOTES = 6;
export const TOP_STEP = 8;
export const GRID = 16;
/** The chance that a copy of a song changes each note: from parents to children, and between those who live together. */
export const MISHEARD = 0.15;
export const SLIPS = 0.04;
/** The chance, each time, that someone in peace learns from someone at home, and that it is from another house. */
export const LEARNS = 0.3;
export const ABROAD = 0.12;
/** A leap between two notes that is larger than this is hard to sing, and gets smaller with time. */
export const LEAP = 2;
/** When in a season a poem is said: in the last light, and never two in one season. */
export const EVENING = 0.6;
/** From which stage on there are poems, and how many lines and voices they have in each stage from there. */
export const FIRST_POEM = 2;
export const LINES = [1, 1, 2, 4];
export const VOICES = [2, 3, 4, 6];
/** For how long the first song of the valley, and the last poem, are still new. */
export const FRESH = 300;
/** How many things they remember, and how many poems. */
export const MEMORY = 40;
export const BOOK = 16;
/** The music: seconds of a cycle by day (four beats at 84 a minute), how many cycles a phrase has, and the lowest note. */
export const CYCLE = (4 * 60) / 84;
export const PHRASE = 8;
export const LOW = 62;
/** The part of the day when the night begins (see `hour` in light.js). */
export const NIGHT = 0.74;
/** Steps of the scales, in half tones above D. The four of peace are the same five notes, D E F# A B, and each season
 * calls another one of them home. The last one is for after violence: D minor. */
const SCALES = [
  { home: 0, steps: [0, 2, 4, 7, 9] },
  { home: -5, steps: [0, 2, 5, 7, 9] },
  { home: -3, steps: [0, 3, 5, 7, 10] },
  { home: 2, steps: [0, 2, 5, 7, 10] },
];
const SAD = { home: 0, steps: [0, 3, 5, 7, 10] };

// Patterns. A pattern is a function from a cycle to what happens in it: [{ at, long, ...anything }], `at` and `long` in
// parts of the cycle. Patterns make other patterns, so a whole music is one function of time, and nothing is kept.
const turn = (n, of) => ((n % of) + of) % of;
export const silence = () => [];
/** Each of these at the same time. */
export const stack =
  (...all) =>
  (c) =>
    all.flatMap((p) => p(c));
/** One of these in each cycle, and again. */
export const turns =
  (...all) =>
  (c) =>
    all[turn(c, all.length)](c);
export const each = (change, p) => (c) => p(c).map(change);
/** From the end to the beginning. */
export const rev = (p) => each((e) => ({ ...e, at: Math.max(0, 1 - e.at - e.long) }), p);
/** The change only happens in the last of each `n` cycles. */
export const every = (n, change, p) => (c) => (turn(c, n) === n - 1 ? change(p) : p)(c);
/** Later by a part of a cycle. What passes the end falls in the next one. */
export const late = (by, p) => (c) =>
  [...p(c - 1).map((e) => ({ ...e, at: e.at + by - 1 })), ...p(c).map((e) => ({ ...e, at: e.at + by }))].filter(
    (e) => e.at >= 0 && e.at < 1,
  );
/** The pattern, and over it a changed copy that comes later. */
export const off = (by, change, p) => stack(p, late(by, change(p)));
/** Some of it is missing. `roll(cycle)` gives a stream of luck. */
export const thin = (chance, roll, p) => (c) => {
  const dice = roll(c);
  return p(c).filter(() => dice() >= chance);
};
/** `k` beats as far from each other as they can be in `n` places. */
export const euclid = (k, n) => Array.from({ length: k }, (_, i) => Math.ceil((i * n) / k));
/** Things at some places of a grid, each one until the next, or at most `most` places long. */
export const line = (beats, things, grid = GRID, most = 5) => {
  const events = beats
    .map((b, i) => ({ at: b / grid, long: Math.min(most, (beats[i + 1] ?? grid) - b) / grid, ...things[i] }))
    .filter((e) => e.step !== null);
  return () => events;
};

const clamp = (step) => Math.max(0, Math.min(TOP_STEP, step));
const whole = (least, most, roll) => least + Math.floor(roll() * (most - least + 1));
const clanOf = (d) => String(d.home ?? "tree");
const NOBODY = {
  harmony: 0,
  stage: 0,
  best: 0,
  at: 0,
  told: 0,
  songs: {},
  clans: {},
  graves: [],
  wound: 0,
  hush: 0,
  first: null,
};
/** The culture of a valley at its first second, and of one saved before there was any. */
export const DAWN_OF_SONG = { ...NOBODY, calmSince: 0, memory: [], grief: null, poems: [] };
const cultureOf = (state) => state.culture ?? DAWN_OF_SONG;

/** A song of someone who never heard another one: any notes, at any time. */
function newborn(roll) {
  const places = Array.from({ length: GRID }, (_, i) => i);
  const beat = Array.from({ length: NOTES }, () => places.splice(whole(0, places.length - 1, roll), 1)[0]);
  return { tune: beat.map(() => whole(0, TOP_STEP, roll)), beat: beat.sort((a, b) => a - b) };
}
/** A beat that is easy to keep: on the quarters and the eighths, or in threes, which is how a step becomes a dance. */
const steady = (b) => b % 2 === 0 || b % 3 === 0;
/** One note and one beat move to where a throat would rather have them: near the last one, higher in the middle, home at
 * the end, and in time. Nobody knows that they do this. */
function ease({ tune, beat }, roll) {
  const [notes, beats] = [[...tune], [...beat]];
  for (const i of [whole(0, NOTES - 2, roll), NOTES - 1]) {
    if (notes[i] === null) continue;
    const before = notes.slice(0, i).findLast((n) => n !== null);
    if (i === NOTES - 1) notes[i] += Math.sign(((before ?? 0) > 3 ? 5 : 0) - notes[i]);
    else if (before !== undefined && Math.abs(notes[i] - before) > LEAP) notes[i] += Math.sign(before - notes[i]);
    else if ((i === 2 || i === 3) && notes[0] !== null && notes[i] < notes[0] + 2) notes[i] = clamp(notes[i] + 1);
    else if (i === 0 && notes[0] > 4) notes[0] -= 1;
    // Three times the same note is a call, not a song.
    else if (before === notes[i] && notes[i + 1] === notes[i]) notes[i] = clamp(notes[i] + (roll() < 0.5 ? 1 : -1));
  }
  const j = whole(0, NOTES - 1, roll);
  const free = (b) => b >= 0 && b < GRID && !beats.includes(b);
  // The first note comes soon, and the last one leaves time to breathe.
  const early = (j === 0 && beats[0] > 3) || (j === NOTES - 1 && beats[j] > 12);
  const to = beats[j] + (early || roll() < 0.5 ? -1 : 1);
  if ((early || !steady(beats[j])) && free(to)) beats[j] = to;
  return { tune: notes, beat: beats.sort((a, b) => a - b) };
}
/** A copy of a song, with mistakes. */
const copy = ({ tune, beat }, slip, roll) => ({
  tune: tune.map((n) => (n !== null && roll() < slip ? clamp(n + (roll() < 0.5 ? -1 : 1)) : n)),
  beat: [...beat],
});
/** Who hears a song brings their own nearer to it: some of the notes now, others another day. */
function learn(own, heard, roll) {
  const mine = copy(own, SLIPS, roll);
  const near = (from, to) => (from === null ? to : to === null ? from : from + Math.sign(to - from));
  for (let i = 0; i < NOTES; i++) {
    if (roll() < 0.5) mine.tune[i] = near(mine.tune[i], heard.tune[i]);
    if (roll() < 0.5) {
      const to = near(mine.beat[i], heard.beat[i]);
      if (!mine.beat.includes(to)) mine.beat[i] = to;
    }
  }
  mine.beat.sort((a, b) => a - b);
  return ease(mine, roll);
}
/** Fear takes a note away, or moves it far. */
function tear({ tune, beat }, roll) {
  const i = whole(0, NOTES - 1, roll);
  const kept = tune.filter((n) => n !== null).length;
  return { tune: tune.map((n, k) => (k !== i ? n : kept > 2 && roll() < 0.6 ? null : whole(0, TOP_STEP, roll))), beat };
}
/** How near two songs are, from 0 to 1. */
export function near(a, b) {
  const same = (x, y, far) => (x === null || y === null ? (x === y ? 1 : 0) : Math.max(0, 1 - Math.abs(x - y) / far));
  const sum = (x, y, far) => x.reduce((all, n, i) => all + same(n, y[i], far), 0) / NOTES;
  return (sum(a.tune, b.tune, 4) + sum(a.beat, b.beat, 4)) / 2;
}

/** Someone who can sing: no fear, nothing against the player, at home or on an errand, and alive in every sense. */
const sings = (d) =>
  !d.fears &&
  !isLit(d) &&
  belief(d) !== "hates" &&
  ["home", "gathering", "bringing", "arriving", "inside"].includes(d.state);

/** What of each fact is worth remembering, as a subject of verses.js, and how much it asks for a poem. */
function subject(f, songs) {
  const kind = { died: f.left ? "afraid" : "peace", wrecked: f.kind === "house" ? "house" : null, lost: f.cause }[
    f.what
  ];
  const what = kind === undefined ? f.what : kind;
  const WEIGHT = {
    crushed: 9,
    burned: 9,
    drowned: 9,
    fell: 9,
    eaten: 6,
    peace: 4,
    afraid: 3,
    bud: 4,
    healed: 3,
    hurt: 2,
  };
  const MORE = { came: 2, ate: 6, left: 7, dodged: 5, shot: 5, house: 6, cracked: 6 };
  const asks = WEIGHT[what] ?? MORE[what];
  if (!asks || f.at === 0 || (f.what === "lost" && what === "eaten" && f.by)) return null;
  const gone = ["lost", "died"].includes(f.what) && songs[f.family];
  return {
    what,
    asks,
    at: f.at,
    n: f.n,
    family: f.family,
    life: f.life,
    parent: f.parent,
    by: Boolean(f.by),
    // Who is gone leaves their song.
    ...(gone && { song: { tune: gone.tune, beat: gone.beat } }),
  };
}

/** The culture of a valley now. Call it when `state.now % VERSE === 0`, after the second has passed and before a year
 * ends and its facts are gone. It changes nothing of the state. */
export function culture(state, seed) {
  const was = cultureOf(state);
  const { now } = state;
  const here = people(state);
  const fresh = state.facts.filter((f) => f.n >= was.told);
  const roll = luck(seed, "culture", now);

  // Deaths.
  const kills = fresh.filter((f) => f.what === "lost" && f.by);
  const losses = fresh.filter((f) => f.what === "lost" && !f.by && f.cause !== "left").length;
  const graves = [
    ...was.graves,
    ...kills.map(({ at, family, life }) => ({ at, family, life, song: was.songs[family] })),
  ].filter((g) => g.at > now - SEASON);
  const massacre = kills.length > 0 && graves.length >= MASSACRE;
  const gone = Math.exp(-VERSE / MOURNS);
  const wound = massacre ? 1 : Math.min(1, was.wound * gone + kills.length * 0.3 + losses * 0.04);
  const quiet = massacre ? SILENCE : kills.length ? HUSH * kills.length : 0;
  const hush = Math.max(was.hush, quiet && now + quiet);
  const calmSince = kills.length || losses ? now : was.calmSince;
  // A lament waits for its silence, and is forgotten if nobody can sing it for a year.
  const people_ = here.length + graves.length;
  const grief = massacre
    ? { at: now, dead: graves, many: people_ }
    : was.grief && now - was.grief.at > YEAR
      ? null
      : was.grief;

  // Songs.
  const songs = {};
  for (const d of here) {
    const own = was.songs[d.family];
    const from = own ?? was.songs[d.parent];
    if (own?.life === d.life) songs[d.family] = own;
    else {
      const song = from
        ? copy(from, MISHEARD, luck(seed, "song", d.family, d.life))
        : newborn(luck(seed, "song", d.family));
      songs[d.family] = { ...song, life: d.life, since: from ? now : d.comes || 0 };
    }
  }
  const homes = Map.groupBy(here, clanOf);
  const heard = { ...songs };
  const shaken = new Set(fresh.filter((f) => f.what === "saw").flatMap((f) => f.families));
  const able = here.filter(sings);
  for (const d of here) {
    const own = heard[d.family];
    const mine = luck(seed, "learns", d.family, now);
    let next = own;
    if (shaken.has(d.family)) next = tear(tear(own, mine), mine);
    else if (!sings(d)) {
      if (mine() < 0.12) next = tear(own, mine);
    } else if (mine() < LEARNS) {
      const away = mine() < ABROAD;
      const others = (away ? able : homes.get(clanOf(d)).filter(sings)).filter((o) => o !== d);
      // They listen to who has sung here the longest.
      others.sort((a, b) => heard[a.family].since - heard[b.family].since || a.family - b.family);
      if (others.length) next = learn(own, heard[others[Math.floor(mine() ** 2 * others.length)].family], mine);
    }
    songs[d.family] = next === own ? own : { ...own, ...next };
  }

  // Harmony: peace, lived together, without hate, and with songs that are alike.
  const share = (test) => (here.length ? here.filter(test).length / here.length : 0);
  const alike = likeness(here, songs);
  const calm = here.length > 1 ? calmOf(state) / here.length : 0;
  const hate = share((d) => belief(d) === "hates");
  const trust = share((d) => (d.faith ?? 0) >= 0.5);
  const deserves = Math.min(
    1,
    Math.min(1, calm / ENOUGH) ** 0.7 * (0.7 + 0.3 * alike) * (1 - hate) * (1 - wound * 0.6) + trust * 0.12,
  );
  const pace = deserves > was.harmony ? RISES : FALLS;
  const moved = was.harmony + (deserves - was.harmony) * (1 - Math.exp(-VERSE / pace));
  const harmony =
    moved * AFTER_KILL ** kills.length * AFTER_LOSS ** losses * (massacre && !was.graves.length ? 0.8 : 1);
  let stage = BEGINS.findLastIndex((b) => harmony >= b);
  if (stage < was.stage) stage = BEGINS.findLastIndex((b, i) => harmony >= b - (i <= was.stage ? HOLDS : 0));

  // Words. A house begins with the ones of the apple tree, and learns one at a time, first for what it has lived.
  const seen = fresh.map((f) => subject(f, was.songs)).filter(Boolean);
  const memory = [...was.memory, ...seen, ...deeds(here, was, now)].slice(-MEMORY);
  const LIVED = {
    crushed: ["stone", "hand", "end"],
    burned: ["fire", "hand", "end"],
    drowned: ["hand", "end"],
    fell: ["sky", "hand", "end"],
    eaten: ["crow", "wing", "end"],
    dodged: ["crow", "foot"],
    shot: ["crow", "stone", "wing"],
    hurt: ["rain", "cloud", "fear"],
    healed: ["roof", "rain", "fear"],
    bud: ["sprout", "name"],
    came: ["come", "name"],
    care: ["hand", "apple"],
    saved: ["hand", "sky"],
    peace: ["end", "name"],
    afraid: ["fear", "end"],
  };
  const lived = [...new Set(memory.flatMap((m) => LIVED[m.what] ?? []))];
  const clans = {};
  const old = was.clans.tree ?? [];
  for (const clan of [...homes.keys()].sort()) {
    const words = was.clans[clan] ?? old.slice(0, Math.ceil(old.length / 2));
    const next = [...lived, ...PLAIN_WORDS, ...CONCEPTS].filter((c) => !words.includes(c));
    const room = Math.floor(harmony * 1.2 * CONCEPTS.length);
    const learns = homes.get(clan).some(sings) && words.length < room && next.length && roll() < 0.5;
    clans[clan] = learns ? [...words, next[Math.floor(roll() ** 2 * Math.min(6, next.length))]] : words;
  }
  if (!clans.tree) clans.tree = old;

  const made = {
    at: now,
    told: state.told,
    harmony,
    stage,
    best: Math.max(was.best, stage),
    alike,
    songs,
    clans,
    graves,
    wound,
    hush,
    calmSince,
    memory,
    grief,
    first: was.first ?? healed(fresh),
    poems: was.poems,
  };
  const poem_ = verse({ ...state, culture: made }, seed);
  if (poem_) made.poems = [...made.poems, poem_].slice(-BOOK);
  if (poem_?.about.what === "massacre") made.grief = null;
  return made;
}
/** The first of these who lost a fear. */
function healed(facts) {
  const f = facts.find((f) => f.what === "healed");
  return f ? { at: f.at, family: f.family } : null;
}
/** How near the songs of each house are, and of the houses together. */
function likeness(here, songs) {
  const pairs = [];
  for (const [i, a] of here.entries())
    for (const b of here.slice(i + 1)) if (clanOf(a) === clanOf(b)) pairs.push(near(songs[a.family], songs[b.family]));
  return pairs.length ? pairs.reduce((sum, n) => sum + n, 0) / pairs.length : 0;
}
/** The deeds of the player are not facts of the valley: they are in who lived them. */
function deeds(here, was, now) {
  return here
    .filter((d) => ["saved", "care"].includes(d.deed?.what))
    .filter((d) => !was.memory.some((m) => m.what === d.deed.what && m.family === d.family && m.life === d.life))
    .map((d) => ({
      what: d.deed.what,
      asks: d.deed.what === "saved" ? 8 : 4,
      at: now,
      n: -1,
      family: d.family,
      life: d.life,
    }));
}

/** From 0 to 1. */
export const harmony = (state) => cultureOf(state).harmony;
/** Does nobody dare to sing? From the second of a death by the player, before the culture has even heard of it. */
const hushed = (state) => {
  const own = cultureOf(state);
  return state.now < own.hush || state.facts.some((f) => f.n >= own.told && f.what === "lost" && f.by);
};
/** The name of the stage: one of STAGES, or "silence" while nobody dares to sing. */
export const stage = (state) => (hushed(state) ? "silence" : STAGES[cultureOf(state).stage]);
/** Do they still mourn? */
export const mourns = (state) => cultureOf(state).wound > WOUNDED;
const night = ({ now }) => (now % SEASON) / SEASON >= NIGHT;
const seasonOf = (now) => Math.floor(now / SEASON) % 4;
/** Seconds of a cycle: twice as long at night and while they mourn. It is time of the player, at any speed of the game. */
export const tempo = (state) => CYCLE * (night(state) || mourns(state) ? 2 : 1);

/** The note of a step of the scale, as a MIDI number. */
function tone({ home, steps }, step) {
  const high = Math.floor(step / steps.length);
  return LOW + home + 12 * high + steps[step - high * steps.length];
}
const SWEET = [0, 3, 4, 5, 7, 8, 9];
/** The step nearest to this one that sounds well over another one. */
function over(scale, step, under) {
  for (const by of [0, -1, 1, -2, 2]) {
    if (SWEET.includes(turn(tone(scale, step + by) - tone(scale, under), 12))) return step + by;
  }
  return step;
}

/** What is sung in a cycle: [{ family, note, long, vowel, loud, at, says }], with `at` and `long` in parts of the cycle.
 * `awake(d)` says who is not asleep, because only a soul knows that. */
export function pattern(state, seed, cycle, awake = () => true) {
  const own = cultureOf(state);
  const able = people(state).filter((d) => own.songs[d.family] && sings(d) && awake(d));
  if (!able.length || hushed(state)) return [];
  const [phrase, bar] = [Math.floor(cycle / PHRASE), turn(cycle, PHRASE)];
  const late_ = night(state);
  const sad = mourns(state);
  const scale = sad ? SAD : SCALES[seasonOf(state.now)];
  const lucky = (...subject) => luck(seed, "sings", phrase, ...subject);
  // Each one has a number for this phrase, so who leaves does not change who else sings.
  const order = able
    .map((d) => ({ d, n: lucky(d.family)() }))
    .sort((a, b) => a.n - b.n)
    .map(({ d }) => d);
  const lead = order[0];
  const kin = order.filter((d) => d !== lead && clanOf(d) === clanOf(lead));
  const far = order.filter((d) => clanOf(d) !== clanOf(lead));
  const others = [...kin, ...far];
  // The old sing low.
  const deep = [...others].sort(
    (a, b) => isOld(b, state.now) - isOld(a, state.now) || b.genes.shell - a.genes.shell,
  )[0];

  const tune = (d, change = (n) => n, most = 5) => {
    const { tune: notes, beat } = own.songs[d.family];
    return line(
      beat,
      notes.map((n, i) => ({ step: n === null ? null : change(n, i) })),
      GRID,
      most,
    );
  };
  /** Who sings a pattern of steps, how loud, and with which words. */
  const sung = (d, p, loud, { low = 0, vowel = null, tones = scale } = {}) => {
    const said = speech(state, seed, d);
    return (c) =>
      p(c)
        .sort((a, b) => a.at - b.at)
        .map(({ at, long, step, soft = 1 }, i) => {
          const says = vowel ?? said[turn(i + c * NOTES, said.length)];
          // The beat is a little stronger, and a song breathes: nothing is as loud as the thing before it.
          const weight =
            (at % 0.5 === 0 ? 1 : at % 0.25 === 0 ? 0.88 : 0.76) * soft * (0.94 + 0.06 * Math.cos(i * 2.4));
          const note = tone(tones, step) - 12 * low;
          return {
            family: d.family,
            note,
            long: long * 0.92,
            vowel: vowel ?? vowelOf(says),
            loud: loud * weight * (late_ ? 0.7 : 1),
            at,
            says,
          };
        });
  };
  const only = (bars, p) => (c) => (bars.includes(turn(c, PHRASE)) ? p(c) : []);
  const held =
    (step, long = 0.9) =>
    () => [{ at: 0, long, step }];

  if (sad) return lament();
  // Nobody sings all day: after three phrases, one of silence. At night every second one.
  if (own.stage > 0 && (late_ ? phrase % 2 : phrase % 4 === 3)) return [];
  // At night it is a lullaby: fewer of them, and no beat.
  const play = [babble, pulse, motif, answer, harmonize, harmonize][own.stage]();
  return play(cycle).filter((e) => e.at >= 0 && e.at < 1 && e.note !== undefined);

  /** Before there is a music: someone says something, and then nothing. The notes are of no scale. */
  function babble() {
    return () => {
      const roll = lucky("babble", bar);
      if (bar > 5 || roll() < (late_ ? 0.75 : 0.45)) return [];
      const d = order[whole(0, Math.min(3, order.length - 1), roll)];
      const many = whole(1, 4, roll);
      const syllable = "ba da ma na bu mi pa go lu".split(" ")[whole(0, 8, roll)];
      let note = LOW + roll() * 14;
      let at = roll() * 0.4;
      return Array.from({ length: many }, () => {
        const long = 0.05 + roll() * 0.12;
        const e = {
          family: d.family,
          note,
          long,
          vowel: vowelOf(syllable),
          loud: 0.35 + roll() * 0.3,
          at,
          says: syllable,
        };
        at += long + 0.02 + roll() * 0.09;
        note += roll() * 7 - 3.5;
        return e;
      }).filter((e) => e.at < 1);
    };
  }
  /** One note, together, and a place to breathe. */
  function beat(loud, bars = [0, 1, 2, 3, 4, 5]) {
    if (late_ || !deep) return silence;
    const three = line(
      euclid(3, 8),
      [0, 0, 0].map((step) => ({ step })),
      8,
      1.4,
    );
    const with_ = others.find((d) => d !== deep);
    return only(
      bars,
      stack(
        sung(
          deep,
          every(
            4,
            () =>
              line(
                [0, 3, 5, 6],
                [0, 0, 0, 0].map((step) => ({ step })),
                8,
                1,
              ),
            three,
          ),
          loud,
          { low: 1, vowel: "m" },
        ),
        with_ ? sung(with_, line([4], [{ step: 3 }], 8, 1.4), loud * 0.7, { low: 1, vowel: "m" }) : silence,
      ),
    );
  }
  function pulse() {
    const calls = only([1, 3, 5], (c) => tune(lead)(c).slice(0, 1 + (phrase % 3)));
    return stack(late_ ? only([0, 4], sung(lead, held(0), 0.3, { vowel: "m" })) : beat(0.5), sung(lead, calls, 0.4));
  }
  /** One of them has something to say, says it again, and changes the end. */
  function motif() {
    const ends = (n, i) => (i >= NOTES - 2 ? clamp(n + (i === NOTES - 1 ? 2 : 1)) : n);
    const form = turns(tune(lead), silence, tune(lead), silence, tune(lead, ends), tune(lead), silence, silence);
    return stack(beat(0.28), sung(lead, form, 0.62));
  }
  /** A question ends in the air, and another one brings it home with the same beat. */
  function asks(d) {
    return tune(d, (n, i) => (i === NOTES - 1 ? 3 : n));
  }
  function replies(d, to) {
    const [mine, theirs] = [own.songs[d.family], own.songs[to.family]];
    const steps = theirs.beat.map((_, i) => ({ step: i === NOTES - 1 ? 0 : i < 2 ? theirs.tune[i] : mine.tune[i] }));
    return line(theirs.beat, steps, GRID, 6);
  }
  function answer() {
    const other = kin[0] ?? far[0];
    if (!other) return motif();
    const all = order.filter((d) => clanOf(d) === clanOf(lead) && d !== lead).slice(0, 2);
    return stack(
      beat(0.26),
      sung(
        lead,
        only([0, 2, 4, 5], turns(asks(lead), silence, asks(lead), silence, tune(lead), tune(lead), silence, silence)),
        0.6,
      ),
      sung(other, only([1, 3, 6], replies(other, lead)), 0.55),
      ...all.map((d) => sung(d, only([4, 5], tune(lead)), 0.3)),
    );
  }
  /** Low notes that move slowly, a voice, another one under it, and the other house that answers from far. */
  function choir() {
    const ground = [
      [0, 0, 3, 3, 2, 2, 0, 0],
      [0, 0, 2, 2, 3, 3, 0, 0],
      [0, 3, 0, 3, 2, 3, 0, 0],
    ][phrase % 3];
    const under = ground[bar];
    const fits = (n) => over(scale, n, under);
    // On the beat a note agrees with the low one. Between the beats it passes.
    const [second, third] = others.filter((d) => d !== deep);
    // Two bars of one, a question and its answer, two bars of who sings under it, and home.
    const mine = tune(lead);
    const theirs = second ? tune(second) : rev(mine);
    const form = turns(
      mine,
      mine,
      asks(lead),
      replies(second ?? lead, lead),
      theirs,
      late(0.125, theirs),
      mine,
      held(5, 0.8),
    );
    const melody = each((e) => (e.at % 0.25 === 0 ? { ...e, step: fits(e.step) } : e), form);
    const below = each((e) => ({ ...e, step: over(scale, e.step - 2, e.step) }), melody);
    const echo = each(
      (e) => ({ ...e, step: turn(fits(e.step), 5) + 5, soft: 0.8 }),
      thin(0.4, (c) => lucky("echo", c), tune(third ?? lead)),
    );
    return stack(
      late_ ? silence : beat(0.2, [2, 3, 4, 5]),
      deep
        ? sung(
            deep,
            turn(bar, 2)
              ? silence
              : () => [
                  { at: 0, long: 1, step: under },
                  { at: 0.5, long: 0.4, step: over(scale, under + 3, under), soft: 0.6 },
                ],
            0.42,
            { low: 1, vowel: "o" },
          )
        : silence,
      sung(lead, melody, 0.6),
      second ? sung(second, only([2, 3, 4, 5, 6, 7], below), 0.38) : silence,
      third && !late_ ? sung(third, only([1, 5], late(0.5, echo)), 0.22) : silence,
    );
  }
  function harmonize() {
    // One phrase in three is only the low voice and who hums.
    if (phrase % 3 === 2)
      return deep
        ? stack(
            only([0, 2, 4], sung(deep, held([0, 3, 0][bar >> 1] ?? 0), 0.35, { low: 1, vowel: "m" })),
            only([3, 5], sung(lead, tune(lead), 0.4, { vowel: "m" })),
          )
        : silence;
    return choir();
  }
  /** One voice, slowly, with what is missing in it. Where somebody should answer, nobody does. */
  function lament() {
    const falls = [...own.songs[lead.family].tune].map((n) => n ?? null);
    const top = falls.map((n, i) => (n === null ? null : clamp(6 - i + (n % 2))));
    const sigh = line(
      [0, 3, 6, 8, 10, 12],
      top.map((step) => ({ step })),
      GRID,
      4,
    );
    const broken = thin(0.25, (c) => lucky("broken", c), sigh);
    const one = own.stage
      ? sung(lead, turns(broken, silence, sigh, silence, broken, silence, silence, silence), 0.5, {
          vowel: own.best < 2 ? "u" : null,
        })
      : silence;
    const low = deep ? only([0, 4], sung(deep, held(0, 0.95), 0.3, { low: 1, vowel: "m" })) : silence;
    return stack(one, low)(cycle);
  }
}
/** The syllables that someone sings: words of their house, or only sounds before there are any. */
function speech(state, seed, d) {
  const own = cultureOf(state);
  const words = own.clans[clanOf(d)] ?? [];
  const roll = luck(seed, "speech", d.family, Math.floor(state.now / SEASON));
  if (own.stage < 2 || words.length < 2) {
    const s = "na ma lu mi bo du ne la".split(" ");
    const one = s[whole(0, 7, roll)];
    return [one, one, s[whole(0, 7, roll)]];
  }
  return Array.from({ length: 4 }, () =>
    syllables(word(seed, clanOf(d), words[whole(0, words.length - 1, roll)])),
  ).flat();
}

/** A poem that is due now, or null: { n, at, by, life, clan, about, size }. `compose` makes the music from it. */
function verse(state, seed) {
  const own = cultureOf(state);
  const { now } = state;
  if (now < own.hush) return null;
  const last = own.poems.at(-1);
  const here = people(state).filter((d) => own.songs[d.family] && !isLit(d) && d.state !== "hiding");
  const grieves = own.grief && own.best >= FIRST_POEM;
  // Who learned to sing and now hates has something to say too.
  const angry = here.filter((d) => belief(d) === "hates");
  const hates = own.best >= FIRST_POEM && angry.length > here.length * 0.4;
  const evening = Math.floor((now % SEASON) / VERSE) === Math.floor((SEASON * EVENING) / VERSE);
  const due = (evening && (!last || now - last.at > SEASON / 2)) || !last;
  if (!grieves && (!due || (own.stage < FIRST_POEM && !hates))) return null;
  const able = here.filter(sings);
  const from = hates && !grieves ? angry : able.length ? able : grieves ? here : [];
  if (!from.length) return null;
  const n = last ? last.n + 1 : 0;
  const roll = luck(seed, "poem", n, now);
  const about = grieves
    ? { what: "massacre", at: own.grief.at, many: own.grief.dead.length, song: own.grief.dead[0].song }
    : hates
      ? { what: "hates", at: now }
      : choose(state, own, roll);
  // Who was nearest says it.
  const close = from.filter(
    (d) => d.family !== about.family && (d.family === about.parent || d.parent === about.family),
  );
  const by = pickOne(close.length ? close : from.filter((d) => d.family !== about.family), roll) ?? from[0];
  const size = LINES[Math.max(0, (grieves ? own.best : own.stage) - FIRST_POEM)];
  return { n, at: now, by: by.family, life: by.life, clan: clanOf(by), about, size };
}
const pickOne = (things, roll) => things[Math.floor(roll() * things.length)];
/** What the poem of this season is about: what weighs the most and is not sung yet, or only the day. */
function choose(state, own, roll) {
  const { now } = state;
  const sung = (m) =>
    own.poems.some((p) => p.about.what === m.what && p.about.at === m.at && p.about.family === m.family);
  const here = people(state);
  const faith = here.reduce((sum, d) => sum + (d.faith ?? 0), 0) / here.length;
  const lately = own.poems.slice(-3).map((p) => p.about.what);
  const all = [
    ...own.memory
      .filter((m) => now - m.at < YEAR && !sung(m))
      .map((m) => ({ ...m, asks: m.asks * (1.3 - (now - m.at) / YEAR) })),
    { what: "day", asks: 7 },
    now - own.calmSince >= YEAR &&
      !own.poems.some((p) => p.about.what === "year" && now - p.at < 2 * YEAR) && { what: "year", asks: 5 },
    faith > 1 && { what: "worships", asks: 6 },
    faith < -1 && { what: "hates", asks: 8 },
  ].filter(Boolean);
  // The same subject waits, so that two poems in a row are about different things.
  const weigh = (m) => m.asks / (1 + 3 * lately.filter((w) => w === m.what).length);
  const kinds = Map.groupBy(all, (m) => m.what);
  const best = [...kinds.values()].map((list) => list.reduce((x, y) => (weigh(y) > weigh(x) ? y : x)));
  const all_ = best.reduce((sum, m) => sum + weigh(m), 0);
  const at = roll() * all_;
  const upTo = (i) => best.slice(0, i + 1).reduce((sum, m) => sum + weigh(m), 0);
  const { asks: _, ...one } = best.find((_m, i) => upTo(i) >= at) ?? best[0];
  const born = own.memory.find(
    (m) => m.family === one.family && m.life === one.life && ["bud", "came"].includes(m.what),
  );
  const seasons = one.what === "peace" && born ? Math.round((one.at - born.at) / SEASON) : undefined;
  return { at: now, ...one, ...(seasons && { seasons }) };
}

/** What has to be sung now over everything else: the first song of the valley, when the first of them is not afraid any
 * more, or the last poem. It is null when there is nothing new. */
export function event(state) {
  const own = cultureOf(state);
  if (hushed(state)) return null;
  const last = own.poems.at(-1);
  if (last && state.now - last.at < FRESH) return last;
  const first = own.first ?? healed(state.facts);
  if (!first || state.now - first.at >= FRESH) return null;
  const d = state.dwellers[first.family];
  return {
    n: -1,
    at: first.at,
    by: first.family,
    life: d.life,
    clan: clanOf(d),
    about: { what: "first", at: first.at },
    size: 2,
  };
}
/** Can this still be sung? After a death by the player nobody goes on. */
export const stops = hushed;

/** The music of a poem: { notes, long, families, about, form }, in seconds, or null when nobody can sing it. `made` is one
 * of `state.culture.poems`, or what `event` gives, or only { about, size }. The same poem has always the same notes, but
 * `awake(d)` can change who sings them. */
export function poem(state, seed, made = cultureOf(state).poems.at(-1), awake = () => true) {
  if (!made) return null;
  const own = cultureOf(state);
  const { about, n = 0, size = 4 } = made;
  const here = people(state).filter((d) => own.songs[d.family] && !isLit(d) && d.state !== "hiding");
  const by = here.find((d) => d.family === made.by && d.life === made.life) ?? here.find(sings) ?? here[0];
  if (!by) return null;
  const form = formOf(about, belief(by) === "hates");
  const level = about.what === "massacre" ? own.best : own.stage;
  const many = form === "first" ? 1 : (made.voices ?? VOICES[Math.max(0, level - FIRST_POEM)]);
  // Who is awake, who lives with them, and who was nearest to what it is about.
  const roll = luck(seed, "voices", n);
  const wish = (d) =>
    (awake(d) ? 0 : 4) +
    (form === "hated" || sings(d) ? 0 : 8) +
    (d.family === about.family ? -3 : 0) +
    (clanOf(d) === clanOf(by) ? 0 : 1) +
    roll();
  const others = here
    .filter((d) => d !== by)
    .map((d) => ({ d, wish: wish(d) }))
    .sort((a, b) => a.wish - b.wish)
    .slice(0, many - 1)
    .map(({ d }) => d);
  // The third place is the one of the lowest voice.
  const low = [...others].sort((a, b) => isOld(b, state.now) - isOld(a, state.now) || b.genes.shell - a.genes.shell)[0];
  const rest = others.filter((d) => d !== low || others.length < 2);
  const order = [by, ...rest.slice(0, 1), ...(others.length > 1 ? [low] : []), ...rest.slice(1)];
  const song = own.songs[by.family];
  const { notes, long } = compose({
    form,
    about,
    families: order.map((d) => d.family),
    song,
    size,
    seed,
    clan: clanOf(by),
    n,
  });
  const beat = CYCLE / 4;
  return {
    notes: notes.map((e) => ({ ...e, at: e.at * beat, long: e.long * beat })),
    long: long * beat,
    families: order.map((d) => d.family),
    about,
    form,
  };
}
