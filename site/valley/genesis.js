// The first half minute of the garden and its last image, both told by the valley itself: the same island, the same light and
// the same bodies, seen by a camera of their own. Nothing here changes a rule or a state. The film only gives the stage a
// valley with nobody in it, and draws the seeds of the first day, or the stones of the last one, until the game goes on.
import { belief, isOld, tally } from "../assets/valley/valley.js";
import { create as goodbye } from "./farewell.js";
import { dress } from "./ground.js";
import { remember, setting } from "./keep.js";
import { hour } from "./light.js";
import { pose, still as REST } from "./pose.js";

const KEY = "valley-genesis";
/** Who has seen the opening once never has to see it again. */
export const seen = () => setting(KEY) === "yes";
/** Has everyone died or left, with nobody on the way? */
export const over = ({ dwellers }) => dwellers.length > 0 && dwellers.every((d) => d.state === "dead");

/** When each thing happens, in seconds, and what is said: [from, to, text]. */
const LIVELY = {
  light: 3.3,
  lands: 6.6,
  clears: [6.5, 10.4],
  sprout: 10.5,
  pushes: [11.2, 11.9, 12.6],
  wave: 12.6,
  first: 14.5,
  others: 17.9,
  looks: 21,
  asks: 23.8,
  lines: [
    [0.7, 3, "Escuro e vento."],
    [3.6, 5.8, "Uma luz."],
    [7.7, 10, "Uma ilha."],
    [11.3, 13.6, "Uma macieira."],
    [15.4, 17.5, "E alguém."],
    [18.3, 20.6, "Com vontade própria."],
    [21.1, 23.6, "Elas sabem que você está aí."],
  ],
};
/** For who asks for less motion: nothing moves, and each thing comes out of the dark when it is named. */
const CALM = {
  light: 2.6,
  lands: 4.6,
  clears: [4.6, 6.4],
  sprout: 0,
  pushes: [0, 0, 0],
  wave: 0,
  first: 9,
  others: 9.4,
  looks: 13.4,
  asks: 16.2,
  lines: [
    [0.4, 2.4, "Escuro e vento."],
    [2.7, 4.5, "Uma luz."],
    [4.9, 6.7, "Uma ilha."],
    [7, 8.7, "Uma macieira."],
    [9.1, 10.9, "E alguém."],
    [11.2, 13.1, "Com vontade própria."],
    [13.5, 16, "Elas sabem que você está aí."],
  ],
};
const ASKS = "Toque em alguém.";
const SURE = "Agora elas têm certeza.";
/** The last sentence. They looked up in the first scene, and this is what became of it. */
export const LAST = {
  loved: "Elas nunca tiveram medo de olhar para cima.",
  hated: "No fim, nenhuma olhava mais para cima.",
  absent: "Olharam para cima a vida inteira. Ninguém respondeu.",
  left: "Saíram pelo portão. Nenhuma olhou para trás.",
  alone: "Depois que você foi, viveram sozinhas até o fim.",
};
/** What falls takes this long, and from how high in the apple tree. */
const FALL = 0.5;
const CROWN = 42;
/** From this many names on, each one is only read for a moment. */
const MANY = 26;
const MOST_STONES = 90;

const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const mix = (a, b, k) => a + (b - a) * k;
const soft = (k) => k * k * k * (k * (k * 6 - 15) + 10);
/** How far a time is between two others, slow at both ends. */
const part = (t, from, to) => soft(clamp((t - from) / (to - from)));
const scatter = (i) => Math.abs(Math.sin(i * 12.9898 + 4.1) * 43758.5453) % 1;
/** The row of `keys` ([time, ...numbers]) at a time. */
function along(keys, t, ease = soft) {
  const i = keys.findIndex((k) => k[0] > t);
  if (i < 1) return keys.at(i).slice(1);
  const [a, b] = [keys[i - 1], keys[i]];
  const k = ease((t - a[0]) / (b[0] - a[0]));
  return a.slice(1).map((v, j) => mix(v, b[j + 1], k));
}
/** Something that comes out of the ground: thin and too tall, then wide and too low, and then as it is. */
function pop(k) {
  if (k <= 0) return 0;
  if (k >= 1) return null;
  const high = 1 - Math.exp(-k * 5.5) * Math.cos(k * 10);
  return [clamp(k * 5) * (1 - (high - 1) * 0.7), Math.max(0.05, high)];
}

/** Two lights of `hour`, and what is between them. */
function between(a, b, k) {
  if (k <= 0) return a;
  if (k >= 1) return b;
  const list = (key) => a[key].map((v, i) => mix(v, b[key][i], k));
  const from = list("from");
  const long = Math.hypot(...from);
  return {
    ...Object.fromEntries(["all", "sun", "top", "low", "cloud"].map((key) => [key, list(key)])),
    night: mix(a.night, b.night, k),
    from: from.map((v) => v / long),
    moon: k < 0.5 ? a.moon : b.moon,
  };
}
/** The light at a part of the day. At dawn the moon becomes the sun little by little, and not at once. */
function sun(day) {
  if (day > 0.95 && day < 1.02) return between(hour(0.95), hour(0.02), (day - 0.95) / 0.07);
  return hour(day % 1);
}
const dim = (light, land, air) => ({
  ...light,
  all: light.all.map((v) => v * land),
  sun: light.sun.map((v) => v * land),
  top: light.top.map((v) => v * air),
  low: light.low.map((v) => v * air),
  cloud: light.cloud.map((v) => v * air),
});

/** How the player played, from what everyone thought when they died: "loved", "hated", "absent" or "left". */
export function verdict(state) {
  const all = state.dwellers.filter((d) => d.state === "dead");
  const left = all.filter((d) => d.cause === "left").length;
  const slain = state.years.reduce((sum, y) => sum + (y.slain ?? 0), tally(state).slain);
  const count = (...minds) => all.filter((d) => minds.includes(belief(d))).length;
  const [loves, hates] = [count("worships", "trusts"), count("hates", "doubts") + slain / 2];
  if (left * 2 > all.length) return "left";
  // Whoever they believed in, it was the player who ended them.
  if (slain * 2 > all.length) return "hated";
  if (hates > loves && hates * 4 >= all.length) return "hated";
  return loves * 4 >= all.length ? "loved" : "absent";
}

const STYLE = `
#film * { font-variant-ligatures: none !important; }
#film { position: fixed; inset: 0; z-index: 8; color: #fff4e2; touch-action: none; cursor: default; user-select: none; }
#film i { position: absolute; left: 0; right: 0; height: var(--bar); background: #12061c; transition: height 0.55s cubic-bezier(0.6, 0, 0.2, 1); }
#film i:first-child { top: 0; }
#film i + i { bottom: 0; height: calc(var(--bar) * var(--low)); }
#film { --bar: 11vh; --low: 1.55; }
#film.open { --bar: 0vh; }
#film.shut i, #film.shut i + i { height: 50.5vh; transition-duration: 0.26s; }
#film p { position: absolute; left: 0; right: 0; bottom: 0; height: calc(11vh * 1.55); display: grid; place-content: center; margin: 0;
  padding: 0 5vw env(safe-area-inset-bottom); text-align: center; text-wrap: balance; font: 500 clamp(1.7rem, 3.6vw, 3.4rem) / 1.1 "Pixelify Sans", "Bricolage Grotesque", sans-serif;
  text-shadow: 0 3px 0 #4a1241; opacity: 0; transition: opacity 0.45s steps(6); }
#film p.on { opacity: 1; }
#film p.asks { color: #ffd35c; }
#film > button { position: absolute; right: calc(14px + env(safe-area-inset-right)); top: calc(5.5vh - 22px); min-height: 44px; padding: 0 1rem;
  border: 0; background: none; box-shadow: none; color: #fff4e2; font: 500 1.125rem / 1 "Pixelify Sans", "Bricolage Grotesque", sans-serif; opacity: 0.75; }
#film > button:hover, #film > button:focus-visible { opacity: 1; background: #4a1241; }
#film div { position: absolute; left: 0; right: 0; bottom: calc(11vh * 0.3); display: flex; justify-content: center; gap: 14px; padding: 0 12px; }
#film div button { min-height: 52px; padding: 0 1.3rem; font-size: 1.125rem; color: #4a1241; }
#film.last { --low: 2.3; }
#film.last p { height: auto; bottom: calc(11vh * 0.3 + 66px); }
#film.last small { position: absolute; left: 0; right: 0; bottom: calc(11vh * 0.3 + 56px); padding: 0 12px; text-align: center; font-size: 0.875rem; }
#film.last:has(small) p { bottom: calc(11vh * 0.3 + 80px); }
#film b.age { top: 5.5vh; left: 50%; transform: translate(-50%, -50%); font-size: clamp(1rem, 2vw, 1.625rem); color: #ffe08a; }
#film b.feared { color: #ffb3ba; }
#film b.red { color: #ff9a9d; }
#film b.isle { font-size: clamp(0.9375rem, 1.5vw, 1.25rem); color: #ffe9a6; }
#film b { position: absolute; left: 0; top: 0; font: 500 clamp(0.875rem, 1.5vw, 1.25rem) / 1 "Pixelify Sans", "Bricolage Grotesque", sans-serif; white-space: nowrap;
  text-shadow: 1px 1px 0 #2a0f3a, -1px 1px 0 #2a0f3a, 1px -1px 0 #2a0f3a, -1px -1px 0 #2a0f3a, 0 2px 0 #2a0f3a; transition: opacity 0.6s steps(5); pointer-events: none; }
.film .panel, .film #tools, .film #goal, .film #age, .film #news, .film #tip, .film #toward, .film .window { visibility: hidden; opacity: 0; }
.filmed .panel, .filmed #goal { transition: opacity 0.6s steps(6), visibility 0.6s; }
@media (max-aspect-ratio: 1/1) { #film { --low: 2; } #film p { height: 22vh; } #film.last { --low: 2.75; } }
@media (min-aspect-ratio: 1/1) { #film.last p { font-size: clamp(1.4rem, 2.3vw, 2.4rem); } }
@media (max-height: 480px) { #film p { font-size: 1.5rem; } #film.last p { font-size: 1.3rem; } }
@media (max-width: 340px) and (orientation: portrait) { #film p { font-size: 1.3rem; } #film b.age { margin-top: 26px; } #film.last:has(small) p { bottom: calc(11vh * 0.3 + 100px); } }
@media (prefers-reduced-motion: reduce) { #film i { transition: none; } #film.shut i { opacity: 1; } }`;

/** The wind, and a few notes in D major. `speaker`: { air, out, done() }, where the whole valley sounds. */
function wind({ air, out: speaker, done = () => {} }) {
  const out = new GainNode(air, { gain: 1 });
  out.connect(speaker);
  const noise = air.createBuffer(1, air.sampleRate * 4, air.sampleRate);
  const wave = noise.getChannelData(0);
  let low = 0;
  for (let i = 0; i < wave.length; i++) {
    low = low * 0.97 + (Math.random() * 2 - 1) * 0.03;
    wave[i] = low * 9;
  }
  const loop = new AudioBufferSourceNode(air, { buffer: noise, loop: true });
  const blows = new GainNode(air, { gain: 0 });
  const sways = [];
  // Two bands that open and close at their own pace, so it never repeats.
  for (const [band, depth, pace, loud] of [
    [260, 120, 0.11, 0.5],
    [620, 260, 0.17, 0.16],
  ]) {
    const filter = new BiquadFilterNode(air, { type: "bandpass", frequency: band, Q: 1.6 });
    const sway = new OscillatorNode(air, { frequency: pace });
    sway.connect(new GainNode(air, { gain: depth })).connect(filter.frequency);
    sway.start();
    sways.push(sway);
    loop
      .connect(filter)
      .connect(new GainNode(air, { gain: loud }))
      .connect(blows);
  }
  blows.connect(out);
  // A little later than now: what is asked for now begins late, when the wind is already blowing, and that is a click.
  const first = air.currentTime + 0.1;
  loop.start(first);
  blows.gain.setValueAtTime(0, first);
  blows.gain.setTargetAtTime(0.27, first, 0.8); // under what happens, not over it
  const note = (frequency, after, long, loud = 0.05, to = frequency) => {
    const at = air.currentTime + after;
    const tone = new OscillatorNode(air, { type: "sine", frequency });
    if (to !== frequency) tone.frequency.exponentialRampToValueAtTime(to, at + long);
    const shape = new GainNode(air, { gain: 0 });
    shape.gain.setValueAtTime(0, at);
    shape.gain.linearRampToValueAtTime(loud * 1.7, at + Math.min(0.02, long / 4));
    shape.gain.exponentialRampToValueAtTime(0.0004, at + long);
    tone.connect(shape).connect(out);
    tone.start(at);
    tone.stop(at + long + 0.05);
  };
  const CUES = {
    light: () => [587, 880, 1175].forEach((f, i) => note(f, i * 0.35, 2.6, 0.022)),
    lands: () => {
      note(147, 0, 2.4, 0.16, 73);
      [294, 440, 587].forEach((f, i) => note(f, 0.1 + i * 0.09, 3, 0.04));
    },
    push: (i) => note([147, 185, 220][i] ?? 294, 0, 0.7, 0.11, [185, 220, 294][i] ?? 440),
    falls: (i) => note(120, 0, 0.16, 0.16 / (1 + i * 0.25), 55),
    opens: (i) => {
      const f = [740, 880, 988, 1175, 1319][i % 5];
      note(f, 0, 0.22, 0.03);
      note(f * 1.5, 0.08, 0.3, 0.02);
    },
    looks: () => [294, 440, 587, 740].forEach((f, i) => note(f, i * 0.12, 2.8, 0.035)),
    stone: () => note(196, 0, 0.3, 0.07, 110),
    // The goodbye. The wind makes room for the song. Who looks away, a ring for each age, what was built, and the light that goes.
    away: (i) => note([587, 494, 440, 370, 294][i % 5], 0, 0.9, 0.022, [587, 494, 440, 370, 294][i % 5] * 0.94),
    ring: (i) =>
      [147, 220, 294, 370].forEach((f, n) => note(f * [1, 1.122, 1.26, 1.498, 1.682][i % 5], n * 0.12, 2.4, 0.03)),
    dark: (i) =>
      [147, 175, 220].forEach((f, n) => note(f * [1, 0.944, 0.891, 0.794, 0.75][i % 5], n * 0.16, 2.6, 0.035)),
    hides: (i) => note(165, 0, 0.18, 0.05 / (1 + (i % 4) * 0.2), 82),
    builds: (i) => note([294, 330, 370, 440, 494][i % 5], 0, 0.14, 0.018),
    song: (few) => blows.gain.setTargetAtTime(few ? 0.22 : 0.11, air.currentTime, 1.2),
    leaves: () => [1175, 880, 740, 587, 440, 294].forEach((f, i) => note(f, i * 0.28, 2.4, 0.026)),
    last: () => [294, 349, 440].forEach((f, i) => note(f, i * 0.4, 4, 0.035)),
  };
  return {
    cue: (name, n = 0) => CUES[name]?.(n),
    /** It goes away slowly, and the wind of the valley comes from under it. */
    hush(long = 4) {
      out.gain.setTargetAtTime(0, air.currentTime + 0.2, long / 4);
      done();
      for (const source of [loop, ...sways]) source.stop(air.currentTime + long * 2);
      loop.onended = () => out.disconnect();
    },
  };
}

/**
 * `stage`: gives the stage of now. `name(family, life)`. `sounds()`: where it sounds, or null. `cue(name, n)`: told of each
 * moment, for other sounds: light, lands, push, falls, opens, looks, stone, last.
 */
export function create({
  canvas,
  stage,
  map,
  island = 0,
  still,
  name,
  sounds = () => null,
  cue = () => {},
  reading = () => null,
  sings = () => {},
}) {
  const T = still ? CALM : LIVELY;
  const dpr = () => window.devicePixelRatio || 1;
  let scene = null; // "opening", "ending" or "farewell", or "dark" while the first window waits over it
  let began = null;
  let t = 0;
  let cast = [];
  let keys = [];
  let home = null;
  let wide = null;
  let handed = null; // when the people of the game took the place of the ones of the film
  let pointer = null;
  let finish = null;
  let box = null;
  let said = null;
  let noise = null;
  let stones = [];
  let how = null;
  let last = null; // the camera and the size of the last frame
  let misses = 0;
  let done = new Set();
  const once = (key, act) => {
    if (done.has(key)) return;
    done.add(key);
    act();
  };
  const tells = (what, n) => {
    noise?.cue(what, n);
    cue(what, n);
  };

  /** The goodbye to a valley that does not look up any more (farewell.js), with what it needs from here. */
  const parts = goodbye({
    ...{ still, map, stage, name, seed: island, hour, between, dim, dpr, reading, sings },
    fits: (w, h, whole) => fits(w, h, whole),
    room: () => free(),
    around: (state) => around(state),
    say: (text) => say(text),
    tells: (what, n) => tells(what, n),
    label(text, kind) {
      const b = Object.assign(document.createElement("b"), { textContent: text, className: kind });
      box?.append(b);
      return b;
    },
  });
  const leaves = () => scene === "farewell";

  /** How much higher the lower bar is at the end of the goodbye: the sentence, the note and the buttons are all in it. */
  const under = { size: "", more: 0 };
  function rises() {
    if (!box?.classList.contains("last")) return under.more;
    // A new sentence is there a moment after it is said, and may have one line more.
    const size = `${innerWidth} ${innerHeight} ${box.querySelector("p").textContent}`;
    if (under.size !== size) {
      const low = (innerHeight - box.querySelector("p").getBoundingClientRect().top + 10) / (0.11 * innerHeight);
      box.style.setProperty("--low", low);
      Object.assign(under, { size, more: low - (innerHeight > innerWidth ? 2 : 1.55) });
    }
    return under.more;
  }
  /** The part of the screen that the two bars leave free, in screen pixels. */
  function free() {
    const tall = innerHeight > innerWidth;
    // At the end the lower bar grows, to have room for the last choice.
    const grows =
      scene === "ending"
        ? part(t, chooses(), chooses() + 0.6) * 0.75
        : leaves()
          ? part(t, parts.asks, parts.asks + 0.6) * rises()
          : 0;
    const low = (tall ? 2 : 1.55) + grows;
    const [top, bottom] = [0.11 * innerHeight, 0.11 * low * innerHeight];
    return { w: innerWidth, h: innerHeight - top - bottom, middle: top + (innerHeight - top - bottom) / 2 };
  }
  /** The zoom that shows this many pixels of the picture, as a whole number if it is a place to stop at. */
  function fits(w, h, whole = true) {
    const room = free();
    const zoom = Math.min(room.w / w, room.h / h) * dpr();
    return whole ? Math.max(1, Math.floor(zoom)) : zoom;
  }
  function places() {
    home = stage().project(map.home.x, map.home.y);
    const { left, right, top, bottom } = stage().bounds;
    wide = [(left + right) / 2, (top + bottom) / 2, Math.log(fits(right - left + 40, bottom - top + 50, false))];
  }

  /** The pictures of the opening: [when, x, y, the logarithm of the zoom]. */
  function opening(cam) {
    const near = Math.log(Math.max(fits(150, 96), 2));
    const [x, y] = [home.x, home.y];
    const middle = cast.length ? cast.reduce((sum, a) => sum + a.x, 0) / cast.length : x;
    const group = [mix(x, middle, 0.6), y - 7, Math.log(Math.max(fits(innerHeight > innerWidth ? 112 : 136, 80), 2))];
    if (still) return [[0, ...group]];
    const star = cast[0] ?? { x, y };
    const face = [star.x, star.y - 10, Math.log(clamp(fits(64, 42), 3, 10 * dpr()))];
    const base = Math.log(cam.zoom);
    return [
      [0, x, y - 330, base],
      [T.light, x, y - 300, base],
      [T.lands + 0.3, x, y - 30, base],
      [T.lands + 0.9, x, y - 30, base],
      [10, ...wide],
      [10.5, ...wide],
      [12.6, x, y - 24, near],
      [T.first + 0.1, x, y - 24, near],
      [T.first + 1.5, ...face],
      [T.others - 0.3, ...face],
      [T.others + 1.7, ...group],
      [T.asks, ...group],
    ];
  }
  /** Who is there on the first day, and when each one falls. The first one is the easiest to see. */
  function gather(place, state) {
    const all = state.dwellers.filter((d) => d.state === "home" && d.home === null).map((d) => ({ d, ...place(d) }));
    const things = dress(map).map((s) => stage().project(s.x, s.y));
    /** In front of the tree, near its middle, and with nothing before the feet. */
    const clear = (a) =>
      a.y -
      home.y -
      Math.abs(a.x - home.x) * 0.45 -
      things.filter((s) => Math.abs(s.x - a.x) < 24 && s.y > a.y - 12 && s.y < a.y + 26).length * 30;
    all.sort((a, b) => clear(b) - clear(a));
    cast = all.map((a, i) => {
      const drop = i ? T.others + (still ? 0 : 2.3 * ((i - 1) / Math.max(1, all.length - 1)) ** 0.85) : T.first;
      const opens = drop + (still ? 0.7 : i ? FALL + 0.8 : FALL + 1);
      const from = { x: home.x + clamp((a.x - home.x) * 0.55, -22, 22), y: home.y - CROWN + scatter(i) * 12 };
      return { ...a, n: i, drop, opens, looks: T.looks + (i ? 0.25 + scatter(i * 3) * 0.55 : 0), from };
    });
  }

  /** One seed of the first day: how it falls, sleeps, wakes up and looks up. */
  function seed(a, b) {
    const { d } = a;
    const since = t - a.drop;
    if (since < 0) return;
    const lit = { old: isOld(d, 0), genes: d.genes, knows: false, clan: d.family, flip: a.x > home.x };
    if (pointer && t > a.opens) lit.flip = pointer.x < a.x;
    const fall = still ? 1 : since / FALL;
    if (fall < 1) {
      const [x, y] = [mix(a.from.x, a.x, fall), mix(a.from.y, a.y, fall * fall) - 24 * fall * (1 - fall)];
      b.dot("#4a124155", a.x - 1 - 4 * fall, a.y - 1, 2 + 8 * fall, 2);
      const body = { ...REST, tall: 1, wide: -1, sway: 1, kick: 1 + (Math.floor(t * 12) % 2) };
      return b.put(996, () => b.figure({ ...lit, mood: "BLINK" }, body, x, y + 1));
    }
    const rest = since - FALL;
    if (!still)
      once(`lands ${a.n}`, () => {
        b.emit("land", { x: a.x, y: a.y });
        tells("falls", a.n);
      });
    const woke = t - a.opens;
    if (woke > 0) once(`opens ${a.n}`, () => tells("opens", a.n));
    const blinks = (woke > 0.3 && woke < 0.4) || (woke > 1.5 && !still && (t + a.n * 1.3) % 3.7 < 0.13);
    let body = pose({ n: d.family, feels: woke < 0 ? "asleep" : null, feet: d.genes.feet, still }, t);
    if (still) body = REST;
    else if (rest < 0.3) body = pose({ n: 0, landed: rest }, t);
    else if (rest < 0.56) {
      const v = (rest - 0.3) / 0.26;
      body = { ...REST, lift: 20 * v * (1 - v), nod: v < 0.5 ? 1 : -1 };
    } else if (rest < 0.68) body = { ...REST, tall: -1, wide: 1 };
    else if (woke > 0 && woke < 0.28) body = { ...REST, tall: 1, wide: -1, nod: -1 };
    else if (woke > 0 && t < a.looks) {
      // The first one looks around. The others look at who came before them.
      const aside = a.n
        ? woke > 0.5 && woke < 1.1
          ? 1
          : 0
        : woke > 0.7 && woke < 1.25
          ? -1
          : woke > 1.25 && woke < 1.9
            ? 1
            : 0;
      body = { ...REST, look: aside, sway: aside };
    } else if (t >= a.looks) {
      const just = t - a.looks;
      const calls = t > T.asks && body.lift > 0;
      body = {
        ...(calls ? body : REST),
        turn: false,
        up: 1,
        lean: -1,
        sway: -1,
        tall: just < 0.18 ? 1 : calls ? body.tall : 0,
      };
      if (!calls && just > 0.18 && (t / 2.2 + scatter(a.n)) % 1 > 0.5) body.tall = -1;
    }
    const mood = woke < 0 || blinks ? "BLINK" : "AWAKE";
    const wide_ = Math.max(3, 5 - body.lift * 0.4);
    b.dot("#4a124155", a.x - wide_, a.y - 1, wide_ * 2, 2);
    b.put(a.depth, () => b.figure({ ...lit, mood }, body, a.x, a.y + 1));
  }

  /** What the light is at a moment: where, how far it goes and how strong. */
  function ember() {
    if (leaves()) return parts.ember(pointer);
    if (scene !== "opening" || t < T.light) return [0, 0, 1, 0];
    if (t > T.looks) {
      // The same light is over them again when they look up, and it goes where the hand goes: it was the player all the time.
      const on = part(t, T.looks, T.looks + 1.2) * (handed === null ? 1 : 1 - part(t, handed, handed + 1.5));
      return [pointer?.x ?? home.x, (pointer?.y ?? home.y) + 2, 30, 0.34 * on];
    }
    const k = part(t, T.light, T.lands);
    const x = home.x + (still ? 0 : Math.sin(t * 2.1) * 7 * (1 - k));
    const y = mix(home.y - 275, home.y - 4, still ? 1 : k ** 1.25);
    const lives = clamp((t - T.light) / 0.9) * (1 - part(t, T.lands + 0.5, T.lands + 3));
    const hits = t > T.lands ? 1.7 * Math.exp(-(t - T.lands) * 1.6) : 0;
    const beats = still ? 1 : 1 + Math.sin(t * 7) * 0.06;
    return [x, y, 16 + hits * 46, (0.95 * lives + hits * 0.5) * beats];
  }
  function spark(b) {
    const [x, y, , power] = ember();
    if (power < 0.05 || t > T.lands) return;
    const big = Math.min(1, power);
    const long = Math.round(3 + big * 3 + (still ? 0 : Math.sin(t * 9)));
    b.put(999, () => {
      b.dot("#ffd35c", x - long, y, long * 2 + 1, 1, "glows");
      b.dot("#ffd35c", x, y - long, 1, long * 2 + 1, "glows");
      b.dot("#ffe9a6", x - 2, y - 1, 5, 3, "glows");
      b.dot("#ffe9a6", x - 1, y - 2, 3, 5, "glows");
      b.dot("#ffffff", x - 1, y - 1, 3, 3, "glows");
    });
    if (!still) once(`trail ${Math.floor(t * 5)}`, () => b.emit("pollen", { x, y: y - 2 }));
  }

  /** The tree in the middle: a sprout, a young tree, and then three pushes. */
  const push = () => T.pushes.findLastIndex((at) => t >= at);
  function young(b) {
    const i = push();
    if (still || i > 0 || t < T.sprout) return;
    once("sprout", () => {
      b.emit("land", home);
      tells("push", 0);
    });
    const size = i < 0 ? pop((t - T.sprout) / 0.6) : pop((t - T.pushes[0]) / 0.6);
    if (size !== 0)
      b.put(map.home.x + map.home.y, () =>
        b.stamp(i < 0 ? "sprout" : "orchard", home.x, home.y, { size: size ?? [1, 1] }),
      );
  }
  function grown(what, at) {
    if (scene !== "opening" || what === "gate" || still) return null;
    if (what === "apple" && at === map.home) {
      const i = push();
      if (i < 1) return 0;
      const size = pop((t - T.pushes[i]) / 0.75) ?? [1, 1];
      const part_ = i === 1 ? 0.66 : 1;
      // It shakes a moment before the first one falls, and a little each time.
      const falls = cast.some((a) => t > a.drop - 0.25 && t < a.drop + 0.12);
      const shakes = falls ? 1 + Math.sin(t * 50) * 0.02 : 1;
      return i > 1 && size[0] === 1 && shakes === 1 ? null : [size[0] * part_ * shakes, size[1] * part_ * (2 - shakes)];
    }
    if (what === "apple" || at.kind || what.startsWith("ruin")) return null;
    const far = Math.hypot(at.x - map.home.x, at.y - map.home.y);
    return pop((t - T.wave - far * 0.105 - scatter(at.x * 7 + at.y * 31) * 0.3) / 0.7);
  }

  function opens(b) {
    if (t > T.light) once("light", () => tells("light"));
    if (t > T.lands)
      once("lands", () => {
        if (!still) b.emit("crash", { x: home.x, y: home.y, power: 0.35 });
        tells("lands");
      });
    for (const i of [1, 2])
      if (!still && t > T.pushes[i])
        once(`push ${i}`, () => {
          for (let n = 0; n < 5; n++)
            b.emit("leaf", {
              x: home.x + (scatter(n + i * 9) - 0.5) * 50,
              y: home.y - 48 + n * 4,
              ground: home.y + n * 3,
            });
          tells("push", i);
        });
    if (t > T.looks) once("looks", () => tells("looks"));
    spark(b);
    young(b);
    if (!cast.length && scene === "opening") return;
    if (handed === null) for (const a of cast) seed(a, b);
  }

  // The end.
  /** Open ground around the apple tree, from near to far. */
  function around(state) {
    const taken = new Set([...dress(map), ...state.things, ...state.marks].map((s) => s.tile ?? `${s.x} ${s.y}`));
    const open = [];
    for (let y = map.home.y - 12; y <= map.home.y + 12; y++)
      for (let x = map.home.x - 12; x <= map.home.x + 12; x++) {
        const far = Math.hypot(x - map.home.x, y - map.home.y);
        if (far < 1.3 || !map.ground(x, y) || map.water(x, y) || taken.has(`${x} ${y}`)) continue;
        // What is behind the tree would be hidden by it.
        const behind = x + y < map.home.x + map.home.y && Math.abs(x - map.home.x - y + map.home.y) < 3;
        open.push({ x, y, far: far + (behind ? 3 : 0) });
      }
    return open.sort((a, b) => a.far - b.far);
  }
  /** The best places for the stones. */
  function graves(state) {
    const gone = state.dwellers.filter((d) => d.state === "dead" && d.cause !== "left").slice(-MOST_STONES);
    const open = around(state);
    const gap = clamp(5.5 / gone.length, 0.09, 0.45);
    return gone.slice(0, open.length).map((d, i) => {
      const p = stage().project(open[i].x, open[i].y);
      return {
        x: p.x + Math.round((scatter(i) - 0.5) * 6),
        y: p.y + Math.round((scatter(i + 40) - 0.5) * 3),
        depth: open[i].x + open[i].y,
        at: (still ? 1.5 : 7.4) + i * gap,
        who: name(d.family, d.life),
        label: null,
        i,
      };
    });
  }
  function ends(b) {
    for (const s of stones) {
      const size = still ? (t > s.at ? null : 0) : pop((t - s.at) / 0.5);
      if (size === 0) continue;
      once(`stone ${s.i}`, () => {
        if (!still) b.emit("land", s);
        tells("stone");
        s.label = document.createElement("b");
        s.label.textContent = s.who;
        box?.append(s.label);
      });
      const [w, h] = size ?? [1, 1];
      b.shadow("rock2", s.x, s.y);
      b.put(s.depth, () => b.stamp("rock2", s.x, s.y, { size: [w, h] }));
      // Who was loved has flowers on the stone, and who was not has only the stone.
      const grows =
        how === "loved" ? (still ? (t > s.at ? null : 0) : pop((t - calm() - scatter(s.i) * 1.2) / 0.7)) : 0;
      if (grows !== 0)
        b.put(s.depth + 0.05, () => b.stamp(`flower${s.i % 3}`, s.x + 6, s.y + 2, { size: grows ?? [1, 1] }));
    }
    if (rains()) rain(b);
  }
  const RAIN = [3, 4.2, 7, 9.5];
  const rains = () => scene === "ending" && t > RAIN[0] && t < RAIN[3];
  const pours = () => part(t, RAIN[0], RAIN[1]) * (1 - part(t, RAIN[2], RAIN[3]));
  /** When the last stone is there. */
  const calm = () => (stones.at(-1)?.at ?? (still ? 1.5 : 8)) + (still ? 0.6 : 1.2);
  /** When the camera goes away from the stones, when the sentence comes, and when there is something to choose. */
  const goes = () => calm() + (how === "loved" ? 2.4 : 1);
  const speaks = () => (still ? calm() + 0.5 : goes() + 2);
  const chooses = () => speaks() + (still ? 1 : 2.4);
  function rain({ dot, corner, size }) {
    const many = Math.min(900, Math.round((size.w * size.h) / 75)) * pours();
    for (let i = 0; i < many; i++) {
      const k = (scatter(i + 7) + (still ? 0 : t * (1.5 + scatter(i + 90) * 0.4))) % 1;
      const [x, foot] = [corner.x + scatter(i) * size.w, corner.y + scatter(i + 300) * (size.h + 60)];
      if (k < 0.86) dot(i % 3 ? "#7f7cd8" : "#c4c2fb", x, foot - (1 - k / 0.86) * 170, 1, 7);
      else {
        const open = k > 0.93 ? 2 : 1;
        dot("#dfe0ff", x - open, foot - open);
        dot("#dfe0ff", x + open, foot - open);
      }
    }
  }
  function closing(cam) {
    const near = Math.log(
      Math.max(stones.length > 30 ? fits(250, 160) : fits(innerHeight > innerWidth ? 156 : 170, 92), 1),
    );
    if (still) return [[0, home.x, home.y, near]];
    const close = [home.x, home.y - 4, near];
    return [
      [0, cam.x, cam.y, Math.log(cam.zoom)],
      // First they see who died.
      [1.5, cam.x, cam.y, Math.log(cam.zoom)],
      [4.6, ...close],
      [goes(), ...close],
      [goes() + 7.5, ...wide],
    ];
  }

  /** The light of the film. `now` is the one of the game, and the opening ends in it. */
  function sky(now) {
    if (leaves()) return parts.sky(now);
    if (scene === "ending") {
      const dusk = between(now, hour(0.72), part(t, 1, 5));
      const wet = 1 - 0.3 * pours();
      return dim(between(dusk, hour(0.88), part(t, calm() - 2, calm() + 4)), wet, wet);
    }
    if (scene === "dark") return dim(hour(0.86), 0.02, 0.2);
    if (still) {
      const k = part(t, ...T.clears);
      return dim(between(sun(0.9), now, part(t, T.first - 1, T.first + 2)), mix(0.1, 1, k), mix(0.2, 1, k));
    }
    const [day, land, air] = along(
      [
        [0, 0.86, 0.02, 0.2],
        [T.light, 0.86, 0.02, 0.26],
        [T.lands, 0.88, 0.1, 0.45],
        [T.lands + 2.6, 0.91, 1, 0.95],
        [T.pushes[2], 0.945, 1.1, 1],
        [T.first + 1.2, 0.968, 1.08, 1],
        [T.others, 1.0, 1.02, 1],
        [T.others + 2.6, 1.05, 1, 1],
      ],
      t,
      (k) => k,
    );
    return between(dim(sun(day), land, air), now, part(t, T.others + 0.6, T.asks - 1));
  }
  function veil() {
    if (leaves()) return [home.x, home.y, 900, 0];
    if (scene === "ending") {
      // Nobody answered: the mist comes back.
      const k = how === "absent" ? part(t, goes() + 2, goes() + 9) : 0;
      return [home.x, home.y, mix(900, 330, k), k];
    }
    if (scene === "dark") return [home.x, home.y, -900, 1];
    if (still) return [home.x, home.y, -900, 1 - part(t, ...T.clears)];
    const k = clamp((t - T.clears[0]) / (T.clears[1] - T.clears[0]));
    return [home.x, home.y, t < T.clears[0] ? -400 : mix(-190, 800, k ** 1.5), 1 - part(t, 10.2, 11.6)];
  }

  // What is on the screen and is not the valley: two bars, one line of text and a way out.
  function show(label, out, skip = () => leave(null)) {
    if (!document.getElementById("film-style"))
      document.head.append(Object.assign(document.createElement("style"), { id: "film-style", textContent: STYLE }));
    box = Object.assign(document.createElement("section"), { id: "film", tabIndex: -1 });
    box.setAttribute("aria-label", label);
    const line = document.createElement("p");
    line.setAttribute("aria-live", "polite");
    box.append(document.createElement("i"), document.createElement("i"), line);
    if (out) {
      const b = Object.assign(document.createElement("button"), { type: "button", textContent: out });
      b.addEventListener("click", (e) => {
        e.stopPropagation();
        skip();
      });
      b.addEventListener("pointerdown", (e) => e.stopPropagation());
      box.append(b);
    }
    box.addEventListener("pointermove", look);
    box.addEventListener("pointerdown", touch);
    box.addEventListener("contextmenu", (e) => e.preventDefault());
    addEventListener("keydown", keyed, true);
    document.body.classList.add("film", "filmed");
    document.body.append(box);
    box.focus({ preventScroll: true });
    said = null;
  }
  function hide() {
    removeEventListener("keydown", keyed, true);
    document.body.classList.remove("film");
    box?.classList.add("open");
    box?.style.setProperty("pointer-events", "none");
    const old = box;
    box = null;
    setTimeout(() => {
      old?.remove();
      if (!box) document.body.classList.remove("filmed");
    }, 1800);
  }
  let waits = 0;
  function say(text, asks = false) {
    if (said === text || !box) return;
    said = text;
    const line = box.querySelector("p");
    line.classList.remove("on");
    clearTimeout(waits);
    if (!text) return;
    waits = setTimeout(
      () => {
        line.textContent = text;
        line.classList.toggle("asks", asks);
        line.classList.add("on");
      },
      line.textContent ? 260 : 30,
    );
  }

  const point = (e) =>
    last && {
      x: last.view.x + (e.clientX * dpr()) / last.zoom,
      y: last.view.y + (e.clientY * dpr()) / last.zoom,
    };
  const screen = (p) => ({
    x: ((p.x - last.view.x) * last.zoom) / dpr(),
    y: ((p.y - last.view.y) * last.zoom) / dpr(),
  });
  /** Who is near a point of the picture. A finger is larger than a seed, so near is enough. */
  function near(p) {
    if (!p) return null;
    const reach = Math.max(13, (26 * dpr()) / last.zoom);
    const all = cast.filter((a) => t > a.opens).map((a) => ({ a, far: Math.hypot(a.x - p.x, a.y - 7 - p.y) }));
    return all.filter((o) => o.far < reach).sort((a, b) => a.far - b.far)[0]?.a ?? null;
  }
  function look(e) {
    if (e.pointerType !== "touch" || leaves()) pointer = point(e);
    if (scene === "opening") box.style.cursor = near(point(e)) ? "pointer" : "default";
  }
  function touch(e) {
    if (leaves()) pointer = point(e);
    if (e.button || scene !== "opening" || handed !== null) return;
    const who = near(point(e));
    if (who) return choose(who);
    // Before the question a press is for who wants to play now. After it, one that missed is forgiven once.
    if (t < T.asks || misses++) leave(null);
    else say("Bem em cima de alguém.", true);
  }
  function keyed(e) {
    if (["Shift", "Control", "Alt", "Meta"].includes(e.key)) return;
    if (scene === "ending") return e.stopPropagation();
    if (leaves()) {
      e.stopPropagation();
      if (e.key === "Escape") passes();
      return;
    }
    if (e.key === "Tab") return;
    e.preventDefault();
    e.stopImmediatePropagation();
    if (handed !== null) return;
    if (t > T.asks && (e.key === "Enter" || e.key === " ") && document.activeElement?.tagName !== "BUTTON")
      return cast.length ? choose(cast[0]) : leave(null);
    leave(null);
  }

  /** Who does not want to see the goodbye goes straight to its question: it is never answered by accident. */
  function passes() {
    if (began !== null && t < parts.asks) began -= (parts.asks - t) * 1000;
  }
  /** The first gesture. From here on everyone is of the game again, and only the camera still has to arrive. */
  function choose(a) {
    handed = t;
    say(SURE);
    finish?.(a.d.family);
  }
  /** The bars close over whatever there is, and open over the game. */
  function leave(family) {
    if (handed !== null) return;
    handed = Infinity;
    box?.classList.add("shut");
    say(null);
    setTimeout(() => finish?.(family, true), still ? 60 : 290);
  }
  const over_ = () => {
    noise?.hush();
    noise = null;
    scene = null;
    began = null;
    finish = null;
    hide();
  };
  function begin(what) {
    scene = what;
    [began, t, handed, misses, last, pointer] = [null, 0, null, 0, null, null];
    done = new Set();
    cast = [];
    stones = [];
    places();
    try {
      const where = sounds(what === "farewell" ? what : undefined);
      noise = where ? wind(where) : null;
    } catch {
      noise = null; // a browser without sound still has the picture
    }
  }

  const film = {
    /** Is the film on the screen, or does the first window wait over its dark? */
    get playing() {
      return scene;
    },
    get time() {
      return t;
    },
    /** The dark and the mist behind the first window, for who has not been here. */
    wait() {
      places();
      scene = "dark";
    },
    /** From the first window straight to the game. */
    cancel() {
      if (scene === "dark") scene = null;
    },
    /**
     * Tell the opening over the valley `state` and stop where the game starts, with the camera `cam` ({ x, y, zoom }) of the
     * game. `touched(family)` is called once, a frame after the people of the game are on the stage, and never when it was
     * skipped. The promise ends with who was touched, or null.
     */
    open({ cam, state, touched = () => {}, again = false }) {
      begin("opening");
      film.state = again ? state : null;
      film.cam = cam;
      film.first = state;
      show("O começo", "Pular");
      return new Promise((gone) => {
        finish = (family, cut) => {
          remember(KEY, "yes");
          finish = null;
          if (cut) {
            over_();
            return gone(null);
          }
          setTimeout(() => touched(family), 60);
          setTimeout(
            () => {
              over_();
              gone(family);
            },
            still ? 1900 : 2300,
          );
        };
      });
    },
    /** The last image. The promise ends with "again" or "stay". */
    close({ cam, state, left = false }) {
      begin("ending");
      film.state = null;
      film.cam = { ...cam };
      how = left ? "alone" : verdict(state);
      stones = graves(state);
      keys = closing(cam);
      show("O fim", null);
      return new Promise((gone) => {
        finish = (what) => {
          finish = null;
          box.classList.add("shut");
          setTimeout(
            () => {
              if (what === "stay") {
                box.classList.remove("shut");
                over_();
              }
              gone(what);
            },
            still ? 60 : 320,
          );
        };
      });
    },

    /**
     * The goodbye: `state` and `alone`, the valley with the player and without, and `where(d)` for who is in that one. The
     * promise ends with "go" or "stay".
     */
    part({ cam, state, alone, where }) {
      begin("farewell");
      film.state = null;
      film.cam = { ...cam };
      Object.assign(under, { size: "", more: 0 });
      parts.begin({ state, alone, where, done: (what) => finish?.(what) });
      keys = parts.keys;
      show("O adeus", "Pular", passes);
      box.classList.add("shut");
      setTimeout(() => box?.classList.remove("shut"), still ? 60 : 340);
      return new Promise((gone) => {
        finish = (what) => {
          finish = null;
          box.classList.add("shut");
          setTimeout(
            () => {
              parts.clear();
              box.classList.remove("shut");
              over_();
              gone(what);
            },
            still ? 60 : 320,
          );
        };
      });
    },
    /** What the goodbye says of this valley, for the tests. */
    get told() {
      return leaves() ? parts.told : null;
    },
    get shut() {
      return leaves() ? parts.shut : undefined;
    },

    // What the stage asks for while it draws.
    sky,
    grown,
    get veil() {
      return veil();
    },
    get ember() {
      return ember();
    },
    get rains() {
      return rains();
    },
    /** The blood of a game that goes on is not for the opening. */
    get clean() {
      return scene !== "ending";
    },
    paint(b) {
      if (scene === "ending") return ends(b);
      if (leaves()) return parts.paint(b, t, { zoom: last?.zoom ?? 1, pointer });
      if (scene !== "opening") return;
      if (!cast.length) {
        gather(b.place, film.first);
        keys = opening(film.cam);
      }
      opens(b);
    },

    /** What to draw instead of the game: a valley and a shot, or the same ones when there is no film. */
    frame(m, shot, now) {
      if (!scene) return [m, shot];
      began ??= now;
      t = scene === "dark" ? 0 : (film.hold ?? (now - began) / 1000);
      if (!keys.length || scene === "dark") keys = opening(film.cam ?? { zoom: shot.zoom });
      words();
      let [x, y, zoom] = along(keys, t);
      const room = free();
      let middle = room.middle * dpr();
      if (handed !== null) {
        // To the camera of the game, while the bars go away.
        const k = handed === Infinity ? 0 : still ? 0 : part(t, handed + 0.5, handed + 2.2);
        [x, y, zoom] = [mix(x, film.cam.x, k), mix(y, film.cam.y, k), mix(zoom, Math.log(film.cam.zoom), k)];
        middle = mix(middle, canvas.height / 2, k);
        if (k > 0.35) {
          say(null);
          box?.classList.add("open");
        }
      } else if (scene === "ending") middle = mix(canvas.height / 2, middle, still ? 1 : part(t, 1.5, 4.6));
      zoom = Math.exp(zoom);
      // The canvases only change their size a few times in all, and not with each step of the zoom.
      const step = 2 ** (Math.floor(Math.log2(zoom + 1e-6) * 2) / 2);
      const size = { w: Math.ceil(canvas.width / step) + 2, h: Math.ceil(canvas.height / step) + 2 };
      const view = { x: x - canvas.width / zoom / 2, y: y - middle / zoom };
      last = { view, zoom };
      labels();
      const people = handed !== null && handed !== Infinity;
      const state = leaves() ? parts.state(m.state) : (film.state ?? m.state);
      const empty = {
        ...m,
        sky: [],
        state: { ...state, fires: [], crows: [], dwellers: people ? state.dwellers : [] },
      };
      const scene_ = {
        ...shot,
        view,
        size,
        zoom,
        focus: leaves() ? parts.focus : scene === "ending" ? 0.6 : 0.9,
        film,
      };
      for (const key of ["held", "hover", "hand", "layer", "chosen", "aim", "lead"]) scene_[key] = null;
      return [empty, { ...scene_, tool: "hand", power: false, refusal: null, hints: [] }];
    },
    /** Where the one who fell in this place is on the screen, for the tests. */
    someone: (i) => cast[i] && screen({ x: cast[i].x, y: cast[i].y - 7 }),
    /** Where there is no graphics card the stage has one light for all hours: the dark and the mist go over its picture. */
    after() {
      if (scene && stage().card === false) plainly();
    },
  };

  function asks(note, choices, chosen) {
    once("choice", () => {
      box.classList.add("last");
      const row = document.createElement("div");
      for (const [what, text] of choices) {
        const b = Object.assign(document.createElement("button"), { type: "button", textContent: text });
        b.addEventListener("click", () => chosen(what));
        row.append(b);
      }
      if (note) box.querySelector(":scope > button")?.remove();
      if (note) box.append(Object.assign(document.createElement("small"), { textContent: note }));
      box.append(row);
      row.firstChild.focus({ preventScroll: true });
    });
  }
  function words() {
    if (leaves()) {
      if (t > parts.asks)
        asks(
          "Se for, você só olha. Pode voltar quando quiser.",
          [
            ["go", "Ir embora"],
            ["stay", "Ficar"],
          ],
          (what) => {
            parts.choose(what);
            for (const old of box.querySelectorAll("div, small")) old.remove();
            box.focus({ preventScroll: true });
          },
        );
      return;
    }
    if (scene === "ending") {
      if (t > speaks()) {
        say(LAST[how]);
        once("last", () => tells("last"));
      }
      if (t > chooses())
        asks(
          null,
          [
            ["again", "Começar de novo"],
            ["stay", "Ficar aqui"],
          ],
          (what) => finish?.(what),
        );
      return;
    }
    if (scene !== "opening" || handed !== null) return;
    if (t >= T.asks) return misses ? null : say(ASKS, true);
    say(T.lines.find(([from, to]) => t >= from && t < to)?.[2] ?? null);
  }
  /** The names over the stones. They stay while the stones are near enough to read them. */
  function labels() {
    if (leaves()) return parts.read(t, screen);
    const far = !still && t > goes() + 0.3;
    for (const s of stones) {
      if (!s.label) continue;
      const over = pointer && Math.hypot(pointer.x - s.x, pointer.y - s.y + 4) < 9;
      const brief = stones.length > MANY && t > s.at + 1.3;
      s.label.style.opacity = over || (!far && !brief) ? 1 : 0;
      const p = screen({ x: s.x, y: s.y - 17 });
      s.label.style.transform = `translate(${Math.round(p.x)}px, ${Math.round(p.y)}px) translate(-50%, 0)`;
    }
  }

  let fog = null;
  /** The mist as a few pictures, each with more holes than the one before it. They repeat without a seam. */
  function mist() {
    if (fog) return fog;
    const [w, h] = [256, 128];
    /** Soft noise with `nx` by `ny` hills in the picture. */
    const hills = (x, y, nx, ny) => {
      const [u, v] = [(x / w) * nx, (y / h) * ny];
      const [i, j] = [Math.floor(u), Math.floor(v)];
      const at = (a, b) => scatter((a % nx) * 7.3 + (b % ny) * 31.7 + nx);
      const [p, q] = [u - i, v - j].map((k) => k * k * (3 - 2 * k));
      return mix(mix(at(i, j), at(i + 1, j), p), mix(at(i, j + 1), at(i + 1, j + 1), p), q);
    };
    const thick = new Float32Array(w * h);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const grain = (((x ^ y) & 1) * 2 + (y & 1)) / 4 - 0.375;
        thick[y * w + x] =
          hills(x, y, 4, 4) * 0.55 + hills(x, y, 9, 9) * 0.3 + hills(x, y, 20, 20) * 0.15 + grain * 0.05;
      }
    fog = Array.from({ length: 9 }, (_, i) => {
      const one = Object.assign(document.createElement("canvas"), { width: w, height: h });
      const pen = one.getContext("2d");
      const from = 0.1 + i * 0.085;
      for (const [n, v] of thick.entries()) {
        if (i && v < from) continue;
        pen.fillStyle = v < from + 0.09 ? "#d9a9e4" : v < from + 0.24 ? "#ecc6ee" : "#fbe4f6";
        pen.fillRect(n % w, Math.floor(n / w), 1, 1);
      }
      return one;
    });
    return fog;
  }
  function plainly() {
    const pen = canvas.getContext("2d");
    const [w, h] = [canvas.width, canvas.height];
    const spot = ([x, y]) => [(x - last.view.x) * last.zoom, (y - last.view.y) * last.zoom];
    const [, , radius, thick] = veil();
    // The mist leaves in steps.
    const step = scene === "dark" ? 0 : Math.floor(clamp((radius + 190) / 700) * 8 + (1 - thick) * 8);
    pen.imageSmoothingEnabled = false;
    if (thick > 0 && step < 8 && scene !== "ending") {
      const k = Math.max(2, last.zoom);
      const move = (still ? 0 : t * 5) % 256;
      for (let y = -((last.view.y * 0.5) % 128) - 128; y * k < h; y += 128)
        for (let x = -((last.view.x * 0.5 + move) % 256) - 256; x * k < w; x += 256)
          pen.drawImage(mist()[step], Math.round(x * k), Math.round(y * k), 256 * k, 128 * k);
    }
    const light = sky(hour(0.1));
    const shade = light.all.map((v, i) => clamp((v + light.sun[i] * 0.45) / [0.94, 0.9, 0.94][i]));
    if (Math.min(...shade) < 0.97) {
      pen.globalCompositeOperation = "multiply";
      pen.fillStyle = `rgb(${shade.map((v) => Math.round(v * 255))})`;
      pen.fillRect(0, 0, w, h);
    }
    pen.globalCompositeOperation = "lighten";
    pen.fillStyle = "#0d0819";
    pen.fillRect(0, 0, w, h);
    pen.globalCompositeOperation = "source-over";
    const dark = 1 - part(t, T.lands, T.lands + 1.5);
    if (scene !== "ending" && !leaves() && dark > 0) {
      const unit = Math.max(2, Math.round(last.zoom / 2));
      pen.fillStyle = "#d9ccff";
      for (let i = 0; i < 90; i++) {
        pen.globalAlpha = dark * (0.35 + 0.6 * scatter(i + 60)) * (still ? 1 : 0.75 + 0.25 * Math.sin(t * 1.7 + i));
        const big = scatter(i + 200) > 0.85 ? 2 : 1;
        pen.fillRect(Math.round(scatter(i) * w), Math.round(scatter(i + 400) * h), unit * big, unit * big);
      }
      pen.globalAlpha = 1;
    }
    const [x, y, reach, power] = ember();
    if (power > 0.02) {
      pen.globalCompositeOperation = "lighter";
      const [px, py] = spot([x, y]);
      const far = reach * last.zoom * 3.4;
      const glow = pen.createRadialGradient(px, py, 0, px, py, far);
      for (let i = 0; i < 12; i++) {
        // Each step has its own border, as in the light of the valley.
        const now = Math.max(0, Math.min(0.9, power) * (1 / (1 + (i * 0.3) ** 2) - 0.08));
        for (const at of [i / 12, (i + 0.999) / 12]) glow.addColorStop(at, `rgba(255, 168, 77, ${now})`);
      }
      pen.fillStyle = glow;
      pen.fillRect(px - far, py - far, far * 2, far * 2);
      pen.globalCompositeOperation = "source-over";
      const unit = last.zoom;
      pen.fillStyle = "#fff6d8";
      if (t < T.lands && !leaves()) {
        pen.fillRect(px - unit, py - unit * 4, unit * 2, unit * 8);
        pen.fillRect(px - unit * 4, py - unit, unit * 8, unit * 2);
        pen.fillRect(px - unit * 2, py - unit * 2, unit * 4, unit * 4);
      }
    }
    pen.globalCompositeOperation = "source-over";
    if (!leaves()) return;
    for (const [colour, x, y, w = 1, h = 1] of parts.shine) {
      const [px, py] = spot([Math.round(x), Math.round(y)]);
      pen.fillStyle = colour;
      pen.fillRect(px, py, w * last.zoom, h * last.zoom);
    }
  }
  return film;
}
