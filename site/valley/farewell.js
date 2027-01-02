// The end of the good way: the valley no longer looks up, and the god who was needed is not any more. It is told once, with
// what is true of this valley and nothing else: what each one makes of the player, who lived here, how long each age was,
// when each house was built and each stone fell, the song that they learned, and the valley without the player beside it.
// Who came here by fear sees another scene. `weigh` says which one, and has no page. `create` is the scene: genesis.js has
// the bars, the lines and the camera, and asks here what to draw.
import { AGES, SEASON, YEAR } from "../assets/valley/rules.js";
import { societyOf, ties } from "../assets/valley/society.js";
import { pattern, stage as sung, tempo } from "../assets/valley/song.js";
import { belief, calmOf, isLit, isOld, people, tally } from "../assets/valley/valley.js";
import { AGE } from "./chronicle.js";
import { still as calmFace } from "./face.js";
import { pose, still as REST } from "./pose.js";

/** The last age, when there is something to say goodbye to. */
const LAST_AGE = AGES.length - 1;
/** From this many deaths by the hand on, the stones are a part of the goodbye. Fewer are there too, but it is not about them. */
const MANY_STONES = 3;
const LOOKS_UP = ["worships", "trusts"];
const HIDES = ["hates", "doubts"];

/** Is this valley in its last age, with somebody to say goodbye to? */
export const grown = (state) => societyOf(state).age >= LAST_AGE && people(state).length > 0;

/**
 * What there is to tell: { kind, road, ages, minds, lives, slain, twin, here, sings }. `kind` is "love", "fear" or "stones": by
 * love, with deaths by the hand on the way, or with an age that came by fear. `ages`: [{ age, at, road }]. `lives`: who was
 * here and is not any more, [{ family, life, at, by }], with `by` when it was the hand, if the valley kept it. `at` of the
 * others is only an order. `slain`: how many the hand killed, also those of before the valley kept who.
 */
export function weigh(state, alone) {
  const { chronicle } = societyOf(state);
  const ages = [
    { age: AGES[0], at: 0, road: null },
    ...chronicle.filter((e) => e.what === "age").map(({ age, at, road }) => ({ age, at, road })),
  ];
  const here = people(state);
  const count = (...minds) => here.filter((d) => minds.includes(belief(d))).length;
  const minds = { up: count(...LOOKS_UP), aside: count("unaware"), hides: count(...HIDES) };
  const fallen = state.fallen ?? [];
  const lives = state.dwellers.flatMap((d) => {
    const ended = d.life - (d.state === "dead" ? 0 : 1);
    const until = d.state === "dead" ? state.now : (d.comes ?? state.now);
    return Array.from({ length: ended }, (_, i) => {
      const by = fallen.find((f) => f.family === d.family && f.life === i + 1);
      return {
        family: d.family,
        life: i + 1,
        at: by?.at ?? (Math.max(0, until) * (i + 1)) / (ended + 1),
        by: Boolean(by),
      };
    });
  });
  lives.sort((a, b) => a.at - b.at || a.family - b.family);
  const slain = state.years.reduce((sum, y) => sum + (y.slain ?? 0), tally(state).slain);
  const road = ages.at(-1).road;
  const fear = minds.hides > (road === "feared" ? 0 : minds.up);
  const scarred = slain >= MANY_STONES || ages.some((a) => a.road === "feared");
  return {
    kind: fear ? "fear" : scarred ? "stones" : "love",
    road,
    ages,
    minds,
    lives,
    slain,
    here: { all: here.length, calm: calmOf(state) },
    twin: alone ? { all: people(alone).length, calm: calmOf(alone) } : null,
    sings: !["silence", "babble"].includes(sung(state)),
    feasts: chronicle.some((e) => e.what === "feast"),
  };
}

/** What is said, one line at a time. Each one is true of the valley that `weigh` read. */
export function lines({ kind, road, minds, lives, slain, sings, feasts }) {
  const all = minds.up + minds.aside + minds.hides;
  const hide = minds.hides * 2 > all ? "Elas se escondem de você." : "Umas se escondem de você. Outras, não.";
  const last = () => {
    if (kind === "fear")
      return road === "feared"
        ? "Pararam de olhar para cima. Foi por medo."
        : `Não olham mais para cima. ${minds.up * 3 < all ? "Poucas ainda confiam" : "Nem todas confiam"} em você.`;
    if (kind === "stones")
      return slain
        ? `Elas seguem. ${slain > 1 ? `Aquelas ${slain}` : "Aquela"}, não.`
        : "Já tiveram medo de você. Seguiram assim mesmo.";
    // The feast of the age before this one was for the player. Nobody asked for one since.
    return sings && feasts ? "Elas ainda cantam. Só não é mais para você." : "Não precisam mais olhar para cima.";
  };
  return {
    knew: "Elas sabiam que você estava aí.",
    turn: kind === "fear" ? hide : "Agora olham umas para as outras.",
    lived: lives.length > 1 ? "Todas estas viveram aqui." : null,
    killed: slain > 1 ? `Estas ${slain}, a sua mão matou.` : slain ? "Esta, a sua mão matou." : null,
    out: kind === "fear" ? "Você se afasta, e elas saem." : null,
    last: last(),
  };
}

const LIGHT = { love: "#ffe9a6", stones: "#ffe9a6", fear: "#c9c3f2" };
const RING = { loved: "#ffd35c", feared: "#e0475b", null: "#fff4e2" };
const RED = "#ff5a5f";
/** What hides who stands behind it. */
const TALL = new Set(["house", "roof", "mill", "tree", "boat"]);
/** A note has the colour of its place in the scale, and a height. */
const TINTS = ["#ffd35c", "#ff9fb0", "#8fe3ff", "#b9f59a", "#ffc1f0"];
const MOUTHS = { a: "gasp", e: "beam", i: "beam", o: "o", u: "o", m: "shy" };
/** Seconds: how long a note is seen, a light takes to go up, and a name and an age are read. */
const [RINGS_ON, RISES, READS] = [2.6, 2.8, 2];
/** How far ahead the notes are given to the voices. */
const AHEAD = 0.35;
const PHRASE = 8;

const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const mix = (a, b, k) => a + (b - a) * k;
const soft = (k) => k * k * k * (k * (k * 6 - 15) + 10);
const part = (t, from, to) => soft(clamp((t - from) / (to - from)));
const scatter = (i) => Math.abs(Math.sin(i * 12.9898 + 4.1) * 43758.5453) % 1;

/** When each thing happens, in seconds. `away`: the first and the last who looks away. `back`: the valley is told again from
 * its first day, until `now`. `twin`: the other valley is seen. */
const timed = (kind, still) => {
  if (still)
    return kind === "fear"
      ? {
          looks: 0,
          hide: 3.4,
          away: [3.4, 3.4],
          turns: 3.6,
          back: 7.2,
          now: 17.2,
          out: 17.6,
          twin: 20.6,
          last: 23,
          asks: 24.5,
        }
      : {
          looks: 0,
          hide: 3.4,
          away: [3.4, 3.4],
          turns: 3.6,
          back: 8,
          now: 18,
          out: 18,
          twin: 18.4,
          last: 21,
          asks: 22.5,
        };
  return kind === "fear"
    ? {
        looks: 1.3,
        hide: 2.3,
        away: [5, 8],
        turns: 4.6,
        back: 9.4,
        now: 21.4,
        out: 22.4,
        twin: 27,
        last: 30.5,
        asks: 33,
      }
    : {
        looks: 1.3,
        hide: 2.3,
        away: [5, 11.5],
        turns: 6,
        back: 14,
        now: 26,
        out: 26.5,
        twin: 27.5,
        last: 31.5,
        asks: 34,
      };
};

/**
 * `kit` is what genesis.js lends: { still, map, stage, name, hour, between, dim, fits, dpr, room, label, say, tells, reading,
 * sings }. `reading(d)` is what the kernel says of someone, and `sings(d, tone, wait, near)` gives a note to their voice.
 */
export function create(kit) {
  const { still, map, stage, name } = kit;
  let told = null; // what `weigh` said
  let says = null; // and what `lines` made of it
  let T = null;
  let t = 0;
  let state = null;
  let alone = null;
  let where = null; // the place of someone in the other valley
  let keys = [];
  let cast = [];
  let lights = [];
  let twins = [];
  let rings = [];
  let spans = [];
  let notes = [];
  let given = -1; // the last cycle of the song that was given
  let first = 0; // and the one that it began with
  let choir = new Set(); // who sings in it
  let view = null; // the valley as its song sees it
  let house = null; // the apple tree, in the picture
  let island = null; // the middle and the size of the island, in the picture
  let wide = 1; // how far the last ring goes, in tiles
  let other = null; // where the valley without the player is, and its size
  let ember = null; // where the light of the player is
  let goes = null; // { what, at }: what the player chose
  let done = null;
  let built = { many: -1 };
  let last = null;
  let happened = new Set();
  let shine = []; // the lights of this frame

  /** Something that happens once. Who skipped what is between has not heard it. */
  function once(key, at, act) {
    if (t < at || happened.has(key)) return;
    happened.add(key);
    if (t - at < 0.7) act();
  }
  const ends = () => (T ? T.asks + 0.4 : 1e6);
  /** The time of the valley that is told: from its first day to now, and each age has the time to be read. */
  function moment() {
    if (t < T.back - 1.1 || t >= T.now) return state.now;
    // One picture for each age, for who asks for less motion.
    if (still) return t < T.back ? state.now : spans.find((s) => t < s.until).to;
    if (t < T.back) return state.now * (1 - part(t, T.back - 1.1, T.back));
    const s = spans.find((s) => t < s.until) ?? spans.at(-1);
    return mix(s.from, s.to, clamp((t - s.begins) / (s.until - s.begins)));
  }
  const reach = (at) => (wide * at) / Math.max(1, state.now);

  // --- Before it begins ---

  function begin(more) {
    ({ state, alone, where } = more);
    told = weigh(state, alone);
    says = lines(told);
    T = timed(told.kind, still);
    t = 0;
    [cast, lights, notes, twins, goes, last, given, happened, built] = [
      [],
      [],
      [],
      [],
      null,
      null,
      -1,
      new Set(),
      { many: -1 },
    ];
    done = more.done;
    const { left, right, top, bottom } = stage().bounds;
    island = { x: (left + right) / 2, y: (top + bottom) / 2, w: right - left, h: bottom - top };
    house = stage().project(map.home.x, map.home.y);
    wide = 0;
    for (let y = 0; y < 48; y++)
      for (let x = 0; x < 48; x++)
        if (map.ground(x, y)) wide = Math.max(wide, Math.hypot(x - map.home.x, y - map.home.y));
    const long = T.now - T.back;
    const least = Math.min(READS * 0.9, long / (told.ages.length + 1));
    let begins = T.back;
    spans = told.ages.map((a, i) => {
      const to = told.ages[i + 1]?.at ?? state.now;
      const until = begins + least + ((to - a.at) / Math.max(1, state.now)) * (long - least * told.ages.length);
      const span = { ...a, from: a.at, to, begins, until, n: i };
      begins = until;
      return span;
    });
    rings = spans.slice(1).map((a) => ({ ...a, points: circle(reach(a.at), 5) }));
    places();
    song();
    seats();
    lamps();
    ember = { x: house.x, y: house.y - 300 };
    keys = shots();
  }
  /** Where the other valley is: beside this one, or over it when the screen is upright. */
  function places() {
    const k = 0.34;
    const up = innerHeight > innerWidth;
    other = up
      ? { k, x: island.x, y: island.y - island.h * 0.98 }
      : { k, x: island.x + island.w * 0.84, y: island.y - island.h * 0.1 };
    twins = people(alone).map((d) => {
      const at = where(d) ?? map.home;
      const p = stage().project(at.x, at.y);
      return { x: other.x + (p.x - island.x) * k, y: other.y + (p.y - island.y) * k, fears: Boolean(d.fears) };
    });
  }
  /** The points of a circle on the ground around the apple tree, `gap` pixels from each other. */
  function circle(far, gap) {
    const many = Math.min(420, Math.ceil((far * 2 * Math.PI * 18) / gap));
    const points = [];
    for (let i = 0; i < many; i++) {
      const turn = (i / many) * 2 * Math.PI;
      const [x, y] = [map.home.x + Math.cos(turn) * far, map.home.y + Math.sin(turn) * far];
      if (map.ground(Math.round(x), Math.round(y))) points.push(stage().project(x, y));
    }
    return points;
  }
  /** Everyone around the apple tree, each one beside the one that they like most. */
  function seats() {
    // Who sings is in the middle.
    const all = people(state).filter((d) => d.genes && d.world);
    all.sort((a, b) => choir.has(b.family) - choir.has(a.family) || a.family - b.family);
    // First the places where no house stands before them.
    const houses = state.things
      .filter((k) => TALL.has(k.kind))
      .map((k) => ({ depth: k.x + k.y, ...stage().project(k.x, k.y) }));
    const seen = ({ x, y }) => {
      const p = stage().project(x, y);
      return !houses.some((k) => k.depth > x + y && Math.abs(k.x - p.x) < 24 && k.y - p.y < 46);
    };
    const tiles = kit.around(state);
    const open = [...tiles.filter(seen), ...tiles.filter((p) => !seen(p))].slice(0, all.length + 6);
    const near = (p) => {
      let best = 0;
      for (let i = 1; i < open.length; i++)
        if (Math.hypot(open[i].x - p.x, open[i].y - p.y) < Math.hypot(open[best].x - p.x, open[best].y - p.y)) best = i;
      return open.splice(best, 1)[0];
    };
    const waits = new Map(all.map((d) => [d.family, d]));
    const sits = (d, tile, mate = null) => {
      waits.delete(d.family);
      const p = stage().project(tile.x, tile.y);
      const n = cast.length;
      const x = p.x + Math.round((scatter(n) - 0.5) * 8);
      const y = p.y + Math.round((scatter(n + 40) - 0.5) * 4);
      const mind = belief(d);
      const does = LOOKS_UP.includes(mind) ? "up" : HIDES.includes(mind) ? "hides" : "aside";
      cast.push({ d, n, x, y, depth: tile.x + tile.y + 0.1, does, mate, sways: 0 });
      return cast.at(-1);
    };
    for (const d of all) {
      if (!waits.has(d.family) || !open.length) continue;
      const a = sits(d, open.shift());
      const friend = ties(d).find((k) => k.worth > 0 && waits.get(k.who)?.life === k.life);
      if (!friend || !open.length) continue;
      const tile = { x: (a.depth + (a.x - house.x) / 16) / 2, y: (a.depth - (a.x - house.x) / 16) / 2 };
      a.mate = sits(waits.get(friend.who), near(tile), a);
      a.tied = true;
    }
    for (const a of cast) {
      // Who has nobody here looks at who is nearest.
      a.mate ??= cast
        .filter((b) => b !== a)
        .sort((b, c) => Math.hypot(b.x - a.x, (b.y - a.y) * 2) - Math.hypot(c.x - a.x, (c.y - a.y) * 2))[0];
      a.away = 0;
      a.hid = T.hide + scatter(a.n * 3) * (still ? 0 : 1.3);
      a.rose = still ? T.out : T.out + scatter(a.n * 7) * 3.6;
      const feels = kit.reading(a.d);
      a.face = calmFace(feels);
      a.looks = a.mate
        ? [Math.sign(a.mate.x - a.x), Math.abs(a.mate.y - a.y) > 6 ? Math.sign(a.mate.y - a.y) : 0]
        : [0, 0];
      a.body = { old: isOld(a.d, state.now), genes: a.d.genes, knows: Boolean(a.d.knows), clan: a.d.family };
    }
    // One after the other looks away, and more and more of them, the two of a pair almost together.
    const turns = [
      ...new Set(cast.filter((a) => a.does !== "hides").map((a) => (a.mate && a.mate.n < a.n ? a.mate : a))),
    ];
    for (const [i, a] of turns.entries()) {
      const at = mix(...T.away, (i / Math.max(1, turns.length - 1)) ** 0.7);
      a.away = at;
      if (a.mate?.mate === a) a.mate.away = at + (still ? 0 : 0.35);
    }
    for (const a of cast) if (!a.away) a.away = T.away[1];
  }
  /** One light for each one who was here and is not any more. Those of the hand are red and stay on the ground. */
  function lamps() {
    const all = told.lives.map((l) => ({ ...l, who: name(l.family, l.life) }));
    // A valley from before it kept who they were only knows how many, in which year.
    let unknown = told.slain - all.filter((l) => l.by).length;
    for (const [i, y] of [...state.years, tally(state)].entries())
      for (let n = 0; n < (y.slain ?? 0); n++) {
        if (unknown-- <= 0) break;
        const at = Math.min(state.now, (i + (n + 1) / (y.slain + 1)) * YEAR);
        // She is one of those who were here, so there is not one light more.
        const ups = all.filter((l) => !l.by).sort((a, b) => Math.abs(a.at - at) - Math.abs(b.at - at));
        if (ups.length) all.splice(all.indexOf(ups[0]), 1);
        all.push({ who: null, by: true, at });
      }
    all.sort((a, b) => a.at - b.at);
    let n = 0;
    lights = all.map((l, i) => {
      let far = Math.max(1.6, reach(l.at) * (0.75 + scatter(i) * 0.25));
      const turn = i * 2.39996;
      const on = () => ({ x: map.home.x + Math.cos(turn) * far, y: map.home.y + Math.sin(turn) * far });
      while (far > 1.6 && !map.ground(Math.round(on().x), Math.round(on().y))) far -= 0.5;
      const from = stage().project(on().x, on().y);
      if (l.by) return { ...l, i, from, to: from, ...from };
      const a = n++ * 2.39996;
      const out = 1.05 + scatter(i + 11) * 0.16;
      const to = {
        x: island.x + Math.cos(a) * island.w * 0.5 * out,
        y: island.y + Math.sin(a) * island.h * 0.54 * out,
      };
      return { ...l, i, from, to, ...from };
    });
    for (const l of lights) l.on = still ? agedAt(l.at).begins : whenIs(l.at);
  }
  const agedAt = (at) => spans.findLast((s) => at >= s.from) ?? spans[0];
  /** When this moment of the valley is told. */
  function whenIs(at) {
    const s = agedAt(at);
    return s.begins + clamp((at - s.from) / Math.max(1, s.to - s.from)) * (s.until - s.begins);
  }
  /** What they sing is what the valley has learned to sing, in a season like this one and by day. */
  function song() {
    view = { ...state, now: Math.floor(state.now / SEASON) * SEASON + Math.floor(SEASON * 0.3) };
    choir = new Set();
    // Every fourth phrase is silent.
    for (let p = 0; p < 16; p += 4) {
      const who = new Set();
      for (let c = 0; c < PHRASE; c++) for (const e of pattern(view, kit.seed, p * PHRASE + c)) who.add(e.family);
      if (who.size > choir.size) [choir, first] = [who, p * PHRASE];
    }
  }
  /** Who sings at a moment: who no longer looks up, or who came out again. */
  const able = (a, at) =>
    (a.does === "hides" ? at > a.rose + 1 : told.kind !== "fear" && at > a.away + 0.3) || at > T.out + 4;
  const sounds = () => (told.kind === "fear" ? T.out + 1.4 : T.away[0] + 0.5);
  function sing() {
    const long = tempo(view);
    const from = sounds();
    const cycle = Math.floor((t + AHEAD - from) / long);
    if (cycle < 0 || cycle <= given || goes) return;
    if (given < 0) kit.tells("song", told.kind === "fear" ? 1 : 0);
    given = cycle;
    const at = from + cycle * long;
    const by = new Map(cast.map((a) => [a.d.family, a]));
    const awake = (d) => by.has(d.family) && able(by.get(d.family), at);
    for (const e of pattern(view, kit.seed, first + (cycle % (3 * PHRASE)), awake)) {
      const a = by.get(e.family);
      const note = { ...e, a, at: at + e.at * long, long: e.long * long };
      notes.push(note);
      const wait = note.at - t;
      if (wait < -0.1) continue;
      const near = { pan: clamp((a.x - house.x) / 260, -0.7, 0.7), loud: mix(1.5, 1.25, part(t, T.back, T.now)) };
      kit.sings(a.d, { note: e.note, long: note.long, vowel: e.vowel, loud: e.loud }, Math.max(0, wait), near);
    }
    notes = notes.filter((n) => n.at + n.long + RINGS_ON > t);
  }

  // --- The camera and the light ---

  function shots() {
    const up = innerHeight > innerWidth;
    const far = Math.max(...cast.map((a) => Math.abs(a.x - house.x)), 60);
    const close = [house.x, house.y - 14, Math.log(Math.max(1, kit.fits(Math.min(far * 2 + 30, up ? 190 : 420), 128)))];
    const all = [island.x, island.y, Math.log(kit.fits(island.w * 1.22, island.h * 1.24, false))];
    const box = up
      ? [island.w * 1.22, island.h * 1.86, 0, -0.31 * island.h]
      : [island.w * 1.72, island.h * 1.24, 0.24 * island.w, 0];
    const both = [island.x + box[2], island.y + box[3], Math.log(kit.fits(box[0], box[1], false))];
    if (still)
      return [
        [0, ...close],
        [T.back, ...close],
        [T.back + 0.01, ...all],
        [T.twin, ...all],
        [T.twin + 0.01, ...both],
        [T.asks, ...both],
      ];
    return [
      [0, close[0], close[1] - 40, close[2]],
      [2.4, ...close],
      [T.back - 1.2, ...close],
      [T.back + 4.2, ...all],
      [T.twin, ...all],
      [T.twin + 3.4, ...both],
    ];
  }
  /** Where the light of the player is now. It comes down, goes where the hand goes, and then it rises above everything. */
  function shines(pointer) {
    const high = { x: island.x, y: island.y - island.h * 0.5 - 70 };
    const near = pointer
      ? { x: clamp(pointer.x, house.x - 90, house.x + 90), y: clamp(pointer.y - 12, house.y - 90, house.y - 20) }
      : { x: house.x, y: house.y - 74 };
    const k = still ? (t < T.back ? 0 : 1) : part(t, T.back - 0.6, T.now);
    const to = { x: mix(near.x, high.x, k), y: mix(near.y, high.y, k) };
    if (goes) {
      const gone = still ? 1 : part(t, goes.at, goes.at + 2.4);
      if (goes.what === "go") to.y -= gone * island.h * 1.2;
      else Object.assign(to, { x: mix(to.x, house.x, gone), y: mix(to.y, house.y - 30, gone) });
    } else if (!still) {
      to.x += Math.sin(t * 0.9) * 5;
      to.y += Math.sin(t * 1.7) * 3;
    }
    const slow = still || k > 0.02 || goes ? 1 : 0.07;
    ember = { x: mix(ember.x, to.x, slow), y: mix(ember.y, to.y, slow) };
    return ember;
  }
  const power = () => {
    const leaves = goes?.what === "go" ? 1 - part(t, goes.at + (still ? 0 : 0.8), goes.at + (still ? 0.1 : 2.2)) : 1;
    return (still ? 1 : clamp(t / 1.2)) * leaves;
  };

  // --- What is drawn ---

  /** Pixels of the picture that are as wide as `n` on the screen. */
  const size = (n) => {
    const big = clamp(Math.min(innerWidth, innerHeight * 1.4) / 560, 1, 1.9);
    return Math.max(1, Math.round((n * big * kit.dpr()) / (last?.zoom ?? 1)));
  };
  function star(b, colour, x, y, n) {
    const s = size(n);
    b.dot(colour, x - s / 2, y - s / 2, s, s, "glows");
    return s;
  }
  function one(b, a) {
    const { d, n } = a;
    const feet = d.genes.feet;
    const lit = { ...a.body, flip: a.looks[0] < 0, mood: "AWAKE" };
    const sings = notes.find((e) => e.a === a && t >= e.at && t < e.at + e.long);
    const blinks = !still && (t + n * 1.3) % 3.9 < 0.13;
    let body = still ? REST : pose({ n: d.family, feet, feels: "even" }, t);
    let face = { ...a.face, gx: a.looks[0] ? 1 : 0, gy: a.looks[1] };
    const hides = a.does === "hides";
    if (hides && t > a.hid && t < a.rose) {
      const since = t - a.hid;
      const [dug, scared] = [since - 0.66, since];
      body = pose(
        { n: d.family, feet, still, scared: still ? Infinity : scared, dug: still ? 9 : dug < 0 ? Infinity : dug },
        t,
      );
      if (!still) once(`digs ${n}`, a.hid + 0.9, () => b.emit("land", { x: a.x, y: a.y }));
      once(`hides ${n}`, a.hid, () => kit.tells("hides", n));
    } else if (hides && t >= a.rose) {
      if (!still) body = t - a.rose < 1 ? pose({ n: d.family, feet, rose: t - a.rose }, t) : body;
      once(`rises ${n}`, a.rose, () => {
        if (!still) b.emit("land", { x: a.x, y: a.y });
        kit.tells("opens", n);
      });
    } else if (a.does === "up" && t > T.looks && t < a.away) {
      // The light is there, and they know whose it is.
      lit.flip = ember.x < a.x;
      const just = t - T.looks - scatter(n * 3) * 0.5;
      body = {
        ...REST,
        up: 1,
        lean: -1,
        sway: -1,
        tall: just > 0 && just < 0.18 ? 1 : (t / 2.2 + scatter(n)) % 1 > 0.5 && !still ? -1 : 0,
      };
      face = { ...a.face, gx: 0, gy: -1 };
    } else if (!still && a.does === "up" && t - a.away < 0.3)
      body = { ...REST, tall: t - a.away < 0.16 ? -1 : 1, nod: 1 };
    if (a.does === "up") once(`away ${n}`, a.away, () => kit.tells("away", n));
    if (sings) {
      face = { ...face, mouth: MOUTHS[sings.vowel] ?? "o" };
      if (!still) body = { ...body, tall: body.tall + 1 };
    }
    if (blinks) face = { ...face, left: "shut", right: "shut" };
    const half = Math.max(3, 5 - body.lift * 0.4);
    // In the ground the earth is before them, and over them when only the shoot is out.
    const sunk = (body.sunk ?? 0) > 2 && !body.lift;
    const deep = sunk && body.sunk > 9 + (feet ?? 0);
    if (!sunk) b.dot("#4a124155", a.x - half, a.y - 1, half * 2, 2);
    b.put(a.depth, () => {
      if (sunk) b.heap(d.family, deep ? "over" : "behind", a.x, a.y + 1);
      b.figure({ ...lit, face }, body, a.x, a.y + (deep ? 0 : sunk ? 4 : 1));
      if (sunk && !deep) b.heap(d.family, "front", a.x, a.y + 1);
    });
  }
  /** A thread of light between two places, from the first one on: `k` is how much of it is there. */
  function thread(b, from, to, colour, k, sag) {
    const many = Math.max(3, Math.round(Math.hypot(to.x - from.x, to.y - from.y) / 4));
    const s = size(1.6);
    for (let i = 0; i <= many * k; i++) {
      const at = i / many;
      // A light goes along it.
      const runs = still ? false : (at * 1.5 - t * 0.5 + 100) % 1 < 0.12;
      const y = mix(from.y, to.y, at) + Math.sin(at * Math.PI) * sag;
      b.dot(runs ? "#ffffff" : colour, mix(from.x, to.x, at), y, runs ? 2 * s : s, s, "glows");
    }
  }
  /** What holds them: who looks up is tied to the light, lets go of it, and stays tied to the friend beside them. */
  function threads(b) {
    const ends = 1 - part(t, T.back - 0.4, T.back + 1);
    if (!ends || (still && t >= T.back)) return;
    b.put(993, () => {
      for (const a of cast) {
        const head = { x: a.x, y: a.y - 13 };
        if (a.does === "up") {
          const on = still ? 1 : part(t, T.looks + scatter(a.n) * 0.6, T.looks + 1.1 + scatter(a.n) * 0.6);
          const k = Math.min(on, 1 - part(t, a.away, a.away + 0.7));
          if (k > 0) thread(b, t < a.away ? head : ember, t < a.away ? ember : head, "#ffe9a6d0", k, 10);
        }
        if (!a.tied || a.does === "hides" || a.mate.does === "hides") continue;
        const from = Math.max(a.away, a.mate.away) + 0.5;
        const k = still ? Number(t > from) : part(t, from, from + 0.9) * ends;
        if (k > 0) thread(b, head, { x: a.mate.x, y: a.mate.y - 13 }, "#ff9fb0", k, -7);
      }
    });
  }
  /** Each note is a light that leaves who sings it. What is high begins higher. */
  function music(b) {
    for (const e of notes) {
      const since = t - e.at;
      if (since < 0 || since > RINGS_ON) continue;
      const k = since / RINGS_ON;
      const rise = still ? 10 : 8 + since * mix(15, 9, part(t, T.back - 1, T.back + 3));
      const x = e.a.x + (still ? 0 : Math.sin(since * 2.2 + e.note) * 4);
      const y = e.a.y - 18 - (e.note - 55) * 0.6 - rise;
      const colour = TINTS[((e.note % 12) + 12) % TINTS.length] + (k > 0.75 ? "70" : k > 0.5 ? "b0" : "");
      b.put(996, () => {
        const s = size(mix(4, 1.3, part(t, T.back - 1, T.back + 3)));
        const shape = (c, o) => {
          b.dot(c, x - s + o, y + o, 2 * s, 1.5 * s, "glows");
          b.dot(c, x + s + o, y - 3 * s + o, s, 4 * s, "glows");
          if (e.long < 0.5) b.dot(c, x + 2 * s + o, y - 3 * s + o, s, s, "glows");
        };
        if (k < 0.5) shape("#3a0d22b0", s / 2);
        shape(colour, 0);
      });
    }
  }
  /** The ages as the rings of a tree: as wide as each one was long. */
  function ground(b) {
    const s = size(2);
    const at = moment();
    if (t > T.back)
      for (const r of rings) {
        if (at < r.at) continue;
        const fresh = still ? 0 : 1 - clamp((t - r.begins) / 1.4);
        for (const [i, p] of r.points.entries()) {
          if (!fresh && i % Math.max(1, Math.round(s / 2)) && s > 2) continue;
          b.dot(RING[r.road], p.x, p.y, s + Math.round(fresh * s), Math.max(1, s / 2), "glows");
        }
        once(`ring ${r.n}`, r.begins, () => kit.tells(r.road === "feared" ? "dark" : "ring", r.n));
      }
    if (still || t < T.back || t > T.now) return;
    for (const p of circle(reach(at), 9 * Math.max(1, s / 2)))
      b.dot("#ffffffb0", p.x, p.y, s, Math.max(1, s / 2), "glows");
  }
  function souls(b) {
    for (const l of lights) {
      const since = t - l.on;
      if (since < 0 || t < T.back) continue;
      const k = l.by ? 0 : still ? 1 : soft(clamp(since / RISES));
      const beats = still || l.by ? 0 : Math.sin(t * 1.6 + l.i * 2.1) * 0.5;
      l.x = mix(l.from.x, l.to.x, k) + (still ? 0 : Math.sin(since * 3 + l.i) * 9 * k * (1 - k) * 4);
      l.y = mix(l.from.y, l.to.y, k ** 0.8);
      const near = last?.pointer && Math.hypot(last.pointer.x - l.x, last.pointer.y - l.y) < size(13);
      b.put(l.by ? 994 : 995, () => {
        const colour = l.by ? RED : LIGHT[told.kind];
        const arm = size(1);
        const long = size((l.by ? 6 : 4.5) + beats * 3 + (near ? 3 : 0));
        b.dot(`${colour}90`, l.x - long, l.y - arm / 2, long * 2, arm, "glows");
        b.dot(`${colour}90`, l.x - arm / 2, l.y - long, arm, long * 2, "glows");
        const s = star(b, colour, l.x, l.y, (l.by ? 5 : 4) + (near ? 2 : 0));
        if (l.by) b.dot("#3a0d22", l.x - s, l.y + s / 2, s * 2, Math.max(1, s / 2));
      });
      if (l.by) once(`red ${l.i}`, l.on, () => kit.tells("stone", l.i));
    }
  }
  /** The same island with the same luck and without the hand, and a light for each one who is there. */
  function beside(b) {
    const k = still ? (t > T.twin ? 1 : 0) : part(t, T.twin + 0.6, T.twin + 3);
    if (!k) return;
    b.pen.globalAlpha = k * 0.8;
    b.island(other.x - island.x * other.k, other.y - island.y * other.k, other.k);
    b.pen.globalAlpha = 1;
    if (k > 0.7) for (const a of twins) star(b, a.fears ? RED : "#ffe9a6", a.x, a.y, 2.4);
  }
  /** The light of the player itself. */
  function spark(b) {
    const strong = power();
    if (strong < 0.05) return;
    const { x, y } = ember;
    b.put(999, () => {
      const s = size(1.3);
      const long = s * Math.round((4 + (still ? 0 : Math.sin(t * 5))) * strong);
      b.dot("#ffd35c", x - long, y, long * 2 + s, s, "glows");
      b.dot("#ffd35c", x, y - long, s, long * 2 + s, "glows");
      b.dot("#ffe9a6", x - 2 * s, y - s, 5 * s, 3 * s, "glows");
      b.dot("#ffe9a6", x - s, y - 2 * s, 3 * s, 5 * s, "glows");
      b.dot("#ffffff", x - s, y - s, 3 * s, 3 * s, "glows");
    });
  }

  // --- What is read ---

  /** The names over the lights that have just left the ground: never two in the same place, and never too many at once. */
  function names(screen) {
    const room = innerWidth < 500 || innerHeight < 420 ? 5 : 11;
    const shown = lights.filter((l) => l.label);
    const { h, middle } = kit.room();
    const free = (p) => Math.abs(p.y + 9 - middle) < h / 2 - 11;
    const spot = (l) => {
      const p = screen({ x: l.x, y: l.y });
      const half = Math.min(60, l.who.length * 5);
      return { x: clamp(p.x, half + 4, innerWidth - half - 4), y: p.y - 26 };
    };
    const hangs = (l) => {
      const p = spot(l);
      l.label.node.style.opacity = free(p) ? "" : 0;
      l.label.node.style.transform = `translate(${Math.round(p.x)}px, ${Math.round(p.y)}px) translate(-50%, 0)`;
    };
    for (const l of shown) {
      const touched = l === last?.touched;
      const old = t - l.label.since > READS || t < T.back || goes;
      if (old && !touched) {
        const { node } = l.label;
        l.label = null;
        node.style.opacity = 0;
        setTimeout(() => node.remove(), 600);
        continue;
      }
      hangs(l);
    }
    const write = (l) => {
      l.named = true;
      l.label = { node: kit.label(l.who, l.by ? "red" : ""), since: t };
      hangs(l);
    };
    // At the end each light says who it was to who asks.
    const p = last?.pointer;
    const near =
      t > T.now &&
      p &&
      lights
        .filter((l) => l.who && l.x !== undefined)
        .sort((a, b) => Math.hypot(a.x - p.x, a.y - p.y) - Math.hypot(b.x - p.x, b.y - p.y))[0];
    last.touched = near && Math.hypot(near.x - p.x, near.y - p.y) < size(22) ? near : null;
    if (last.touched && !last.touched.label) write(last.touched);
    if (t < T.back || t > T.twin) return;
    let many = shown.filter((l) => l.label).length;
    for (const l of lights) {
      if (many >= room) return;
      if (!l.who || l.named || t < l.on || (!still && t - l.on > 2.2)) continue;
      const at = spot(l);
      if (lights.some((o) => o.label && Math.abs(spot(o).x - at.x) < 84 && Math.abs(spot(o).y - at.y) < 19)) continue;
      if (!free(at)) continue;
      write(l);
      many += 1;
    }
  }
  let sign = null; // the age that is told now: { n, node }
  function ages() {
    const now = t > T.back && t < T.now ? spans.find((s) => t < s.until) : null;
    if (sign && sign.n !== now?.n) {
      sign.node.remove();
      sign = null;
    }
    if (!now) return;
    sign ??= {
      n: now.n,
      node: kit.label(`${AGE[now.age][0]}, ano ${Math.floor(now.at / YEAR) + 1}`, `age ${now.road ?? ""}`),
    };
  }
  let isles = [];
  const peace = ({ all, calm }) => (all ? `${calm} de ${all} em paz` : "ninguém");
  function both(screen) {
    if (t < T.twin + (still ? 0.1 : 2.6) || goes) {
      for (const { node } of isles) node.remove();
      isles = [];
      return;
    }
    if (!isles.length)
      isles = [
        { node: kit.label(`Com você: ${peace(told.here)}`, "isle"), x: island.x, y: island.y + island.h * 0.43 },
        { node: kit.label(`Sem você: ${peace(told.twin)}`, "isle"), x: other.x, y: other.y + island.h * 0.5 * other.k },
      ];
    for (const { node, x, y } of isles) {
      const p = screen({ x, y });
      const half = node.offsetWidth / 2;
      const { h, middle } = kit.room();
      p.y = Math.min(p.y, middle + h / 2 - 24);
      node.style.transform = `translate(${Math.round(clamp(p.x, half + 6, innerWidth - half - 6))}px, ${Math.round(p.y)}px) translate(-50%, 0)`;
    }
  }
  function speaks() {
    if (goes) return kit.say(null);
    if (t > T.last) {
      once("last", T.last, () => kit.tells(told.kind === "fear" ? "last" : "looks"));
      return kit.say(says.last);
    }
    const reds = told.slain ? mix(T.back, T.now, 0.62) : T.now;
    const list = [
      [0.7, Math.min(3.9, T.turns - 0.5), says.knew],
      [T.turns, T.turns + 3.4, says.turn],
      [T.back + 2.4, Math.min(reds, T.back + 6.4), says.lived],
      [reds, T.now - 0.3, says.killed],
      [T.out + 0.6, T.out + 4, says.out],
    ];
    kit.say(list.find(([from, to, text]) => text && t >= from && t < to)?.[2] ?? null);
  }

  return {
    begin,
    get told() {
      return told;
    },
    get asks() {
      return ends();
    },
    get chosen() {
      return goes;
    },
    get keys() {
      return keys;
    },
    /** The player has chosen: the light goes, or comes back to the apple tree. */
    choose(what) {
      if (goes) return;
      goes = { what, at: t };
      kit.tells(what === "go" ? "leaves" : "looks");
      for (const l of lights) {
        l.label?.node.remove();
        l.label = null;
      }
      setTimeout(() => done(what), still ? 500 : 2600);
    },
    /** The things and the marks that were already there at the moment that is told. */
    state(now) {
      const at = moment();
      const has = (list) => list.filter((k) => (k.at ?? 0) <= at);
      const [things, marks] = [has(now.things), at >= now.now ? now.marks : has(now.marks)];
      const many = things.length + marks.length * 1000;
      // The stage knows what it drew by the list, so it only changes when something does.
      if (built.many !== many || built.of !== now.things) {
        if (built.of === now.things && many > built.many && t > T.back) {
          const fresh = things.find((k) => !built.things.includes(k));
          if (fresh) built.burst = fresh;
        }
        built = { ...built, many, of: now.things, things, marks };
      }
      return { ...now, things: built.things, marks: built.marks };
    },
    sky(now) {
      const { hour, between, dim } = kit;
      const dusk = hour(told.kind === "fear" ? 0.83 : 0.8);
      const night = between(dusk, hour(0.87), part(t, T.back - 1, T.now));
      const all = between(night, hour(0.05), goes?.what === "go" ? part(t, goes.at + 0.3, goes.at + 2.4) : 0);
      // The picture changes in the dark for who asks for less motion.
      const cut = still
        ? Math.min(1, Math.min(...[T.back, T.twin].map((c) => Math.abs(t - c) / 0.45)))
        : part(t, 0, 0.8);
      const back = goes?.what === "stay" ? part(t, goes.at + 0.8, goes.at + 2.4) : 0;
      const light = between(all, now, back);
      return cut < 1 ? dim(light, cut, mix(0.3, 1, cut)) : light;
    },
    ember(pointer) {
      const { x, y } = shines(pointer);
      const near = 1 - part(t, T.back, T.now);
      return [x, y + 30 * near, mix(70, 26, near), (0.3 + 0.24 * near) * power()];
    },
    get shine() {
      return shine;
    },
    /** Is the light out in this house? Who hides puts it out, and it comes back when the player is far. */
    shut: (thing) => told.kind === "fear" && t < T.out + scatter(thing.id) * 3.4,
    get focus() {
      return 0.6 * (1 - part(t, T.back - 1, T.back + 3));
    },
    paint(brush, time, seen) {
      t = time;
      // Without a graphics card the night is laid over the picture, and the lights again over the night.
      shine = [];
      const dot = (...what) => {
        brush.dot(...what);
        if (what[5] === "glows") shine.push(what);
      };
      const b = brush.sheets ? { ...brush, dot } : brush;
      last = { ...last, ...seen };
      if (!cast.length && !lights.length) return;
      sing();
      beside(b);
      ground(b);
      const fresh = built.burst;
      if (fresh && !still) {
        built.burst = null;
        const p = stage().project(fresh.x, fresh.y);
        b.emit("land", p);
        kit.tells("builds", fresh.id);
      }
      for (const a of cast) one(b, a);
      threads(b);
      music(b);
      souls(b);
      spark(b);
    },
    read(time, screen) {
      t = time;
      last ??= {};
      speaks();
      names(screen);
      ages();
      both(screen);
    },
    clear() {
      [sign, isles] = [null, []];
    },
  };
}
/** May the goodbye come now? Nobody is in danger, nobody has died a moment ago, and the song is not broken. */
export const quiet = (state) =>
  grown(state) &&
  !state.fires.length &&
  !state.crows.some((c) => c.prey !== null && c.gone === null) &&
  sung(state) !== "silence" &&
  !state.dwellers.some((d) => isLit(d) || d.aim?.strikes);
