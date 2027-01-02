// The sounds of the valley: what play.js asks for, and who makes each one. Everything goes out by one mixer (mixer.js). The
// songs are files (score.js), and everything else is made while it plays: the voices (voice.js), the hand (hand.js).
import { create as choirOf } from "./choir.js";
import { create as effectsOf } from "./hand.js";
import { remember, setting } from "./keep.js";
import { create as mixerOf, PARTS, STEPS } from "./mixer.js";
import { create as scoreOf } from "./score.js";
import { create } from "./voice.js";

const KEY = "valley-sound";
let wanted = setting(KEY) !== "off";
let air = null; // the AudioContext, from the first press on
let mixer = null;
let effects = null;
let voices = null;
let choir = null;
let score = null;

/** Which sound each thing that happens has. */
export const FOR = {
  healed: "heal",
  hurt: "hurt",
  born: "born",
  bud: "born",
  came: "came",
  grew: "grow",
  storm: "storm",
  rank: "rank",
  gift: "gift",
  answered: "heal",
  "forgave you": "heal",
  refused: "no",
  golden: "rank",
};
/** What a cry asks of the others. */
const ROOM = { burn: "terror", drown: "terror", hurt: "terror", panic: "panic", caw: "crow", startled: "startled" };

/** How much a phone can do: fewer voices, and fewer things at once. */
const small = () => matchMedia("(pointer: coarse)").matches || (navigator.hardwareConcurrency ?? 8) <= 4;

export const on = () => wanted;
/** The level of each part that the player chose, from 0 to 4: music, voices and effects. */
export const levels = Object.fromEntries(
  PARTS.map((part) => {
    const kept = setting(`${KEY}-${part}`);
    return [part, kept === null || !(Number(kept) in STEPS) ? STEPS.length - 1 : Number(kept)];
  }),
);
export function level(part, step) {
  levels[part] = step;
  remember(`${KEY}-${part}`, String(step));
  mixer?.level(part, step);
}

let resting = false;
let beat = null; // [the real time, the time of the audio] when it was last asked to go on
/** The context goes on, if the browser lets it. Some say that they run and stand still, after a call: those begin again. */
function wake() {
  const frozen = air.state === "running" && beat && performance.now() - beat[0] > 400 && air.currentTime === beat[1];
  beat = [performance.now(), air.currentTime];
  if (frozen)
    return air
      .suspend()
      .then(() => air.resume())
      .catch(() => {});
  if (air.state !== "running") air.resume().catch(() => {});
}
/** What an iPhone thinks that this page is, where it asks. "ambient": the silent switch silences it, and the music of other
 * apps goes on. "playback": the opposite. So it is a player only after someone turns the sound on here, by hand. */
function session(type) {
  const own = navigator.audioSession;
  if (own && "type" in own) own.type = type;
}
/** A call is over: the sound comes back, unless the page is not seen. */
function returns() {
  if (navigator.audioSession.state === "active" && air && wanted && !resting) wake();
}
/** The speaker, without who plays on it. Browsers only let a page sound after a press, so this is called by one. */
function open() {
  if (!air) {
    air = new AudioContext();
    navigator.audioSession?.addEventListener?.("statechange", returns);
    mixer = mixerOf(air, { levels });
    effects = effectsOf(air, { out: mixer.bus, air: mixer.air, most: small() ? 7 : 12, tell: mixer.moment });
  }
  if (resting) mixer.mute(false);
  resting = false;
  wake();
}
/** Cheap, and may be called on each press. */
export function start() {
  if (!wanted) return;
  open();
  if (voices) return;
  voices = create(air, mixer.bus("voices"), {
    most: small() ? 6 : 10,
    air: mixer.air("voices"),
    song: mixer.bus("choir"),
    songAir: mixer.air("choir"),
  });
  score = scoreOf(air, mixer.bus("music"), { world: mixer.bus("world") });
  choir = choirOf(air, mixer.bus("choir"), { voice: voices, from: score.from, sang });
}
/** The page goes to the back: nothing sounds, and nothing works. `start` brings it back from where it was. */
export function rest() {
  if (!air || resting) return;
  resting = true;
  mixer.mute(true);
  // A moment to fade. If the page stops before it, the phone has already taken the sound away.
  setTimeout(() => {
    if (resting) air.suspend().catch(() => {});
  }, 60);
}
export function toggle() {
  wanted = !wanted;
  remember(KEY, wanted ? "on" : "off");
  session(wanted ? "playback" : "ambient");
  if (wanted) start();
  else rest();
}
/** Where a film sounds, or null. Until it is done the valley makes room for it: all of it, or in the goodbye ("farewell")
 * all but those who sing. */
export function screen(name = "film") {
  if (!wanted) return null;
  open();
  mixer.hold(name, true);
  return { air, out: mixer.bus("film"), done: () => mixer.hold(name, false) };
}
/** Someone sings a note of a film, `wait` seconds from now. */
export const chant = (who, tone, wait) => wanted && voices?.sing(who, { ...tone, at: air.currentTime + wait });
/** The mixer, for who measures it. */
export const board = () => mixer;

/** Someone cries, `wait` seconds from now: the kinds are in voice.js. */
export function cry(kind, who, wait = 0) {
  if (!wanted || !voices) return 0;
  const at = air.currentTime + wait;
  const long = voices.call(kind, who, at);
  if (long && ROOM[kind] && who.near.loud > 0.25) mixer.moment(ROOM[kind], at, long * 0.85);
  return long;
}
/** One of them says no more, or none of them. */
export const hush = (family) => voices?.stop(family);
/** The song of the valley: what choir.js asks for, on each frame. */
export const sing = (now) => choir?.hear(now);
/** The notes that were given to each throat and did not end yet: { at, ends, vowel }. */
const tones = new Map();
function sang({ family }, { at, long, vowel }) {
  const left = (tones.get(family) ?? []).filter((t) => t.ends > air.currentTime);
  tones.set(family, [...left, { at, ends: at + long, vowel }]);
}
/** The vowel that someone sings now, for the mouth, or null. */
export const mouth = (family) =>
  (wanted && tones.get(family)?.find((t) => t.at <= air.currentTime && air.currentTime < t.ends)?.vowel) || null;
/** The music and the weather, on each frame: what the valley is now (see score.js). The choir asks for its room. */
export function follow(view) {
  if (!score) return;
  score.update({ ...view, choir: choir.level });
  mixer.zoom(view.near);
  mixer.hold("poem", choir.reciting !== null);
}
/** How much of the air the choir takes, from 0 to 1. */
export const room = () => choir?.level ?? 0;
/** The poem that they sing now: { families, about, form }, with who says it first, or null. */
export const reciting = () => choir?.reciting ?? null;
let next = 0;
/** Birds in the day, now and then. The crickets of the night are in score.js. */
export function around(night) {
  if (!wanted || !voices || air.currentTime < next || night > 0.6) return;
  const now = air.currentTime;
  next = now + 2.5 + Math.random() * 5;
  const base = 2300 + Math.random() * 1400;
  const many = 2 + Math.floor(Math.random() * 4);
  const side = new StereoPannerNode(air, { pan: Math.random() * 1.6 - 0.8 });
  side.connect(mixer.bus("world"));
  const away = new GainNode(air, { gain: 0.8 }); // they are in the trees, not on the glass
  side.connect(away).connect(mixer.air("effects"));
  for (let i = 0; i < many; i++) {
    const at = now + 0.02 + i * 0.11;
    const tone = new OscillatorNode(air, { frequency: base });
    tone.frequency.exponentialRampToValueAtTime(base * (i % 2 ? 0.78 : 1.25), at + 0.08);
    const shape = new GainNode(air, { gain: 0 });
    shape.gain.setValueAtTime(0, at);
    shape.gain.linearRampToValueAtTime(0.012, at + 0.024);
    shape.gain.linearRampToValueAtTime(0, at + 0.08);
    tone.connect(shape).connect(side);
    tone.start(at);
    tone.stop(at + 0.1);
  }
}
/** What they do to each other: one function for each moment of it, to be called when it is seen. `near` is where: { pan, loud },
 * and without it they are in the middle. */
export const deeds = {
  /** Somebody begins to hunt somebody. */
  alarm: (near) => play("alarm", near),
  /** A stone is dragged. Again for as long as it moves: it knows when to wait. */
  drag: (near) => play("drag", near),
  /** The stone arrives. Silence comes with it. */
  blow: (near) => play("blow", near),
  /** The earth over who died. */
  earth: (near) => play("earth", near),
  push: (near) => play("push", near),
  snatched: (near) => play("snatched", near),
  given: (near) => play("given", near),
  /** They forgive, or make peace. */
  peace: (near) => play("peace", near),
  /** Somebody goes away by the gate. */
  gate: (near) => play("gate", near),
  /** The age turns. `dark`: by fear, and not by love. */
  age: (dark = false) => play("age", undefined, { dark }),
  feast: () => play("feast"),
};
/** What the hand does, and where it does it: { pan, loud }, as `hearing` in voice.js says. `how` is for who makes it. */
export const play = (name, near, how) => (wanted && effects && !resting ? effects.play(name, near, how) : 0);
