// The choir: it asks song.js what is sung in each cycle and gives it to the voices a moment before it has to sound. The
// music keeps its own time. It stops when the game is paused or the page is hidden, and never goes faster with the game.

import { YEAR } from "../assets/valley/rules.js";
import { CYCLE, event, mourns, pattern, poem, STAGES, stage, stops, tempo } from "../assets/valley/song.js";
import { isOld } from "../assets/valley/valley.js";

/** Seconds: how far ahead notes are given to the voices, and how often this looks for more of them. */
const AHEAD = 0.35;
const LOOKS = 90;
/** How much room each stage asks of the score, and how fast that changes. */
const ROOM = [0.15, 0.3, 0.45, 0.65, 0.85, 1];
const SOFTLY = 1.2;
/** Who was born less than this long ago sounds young. */
const YOUNG = YEAR / 5;
/** A poem is heard at least this well, wherever they are, and after it there is none for this long, in seconds. */
const HEARD = 0.6;
const REST = 45;
const MIDDLE = { pan: 0, loud: 1 };

/** The body of a voice, for a page that does not have its own way to say it. */
function plain(d, state, near) {
  const since = state.culture?.songs[d.family]?.since ?? 0;
  const young = since > 0 && state.now - since < YOUNG;
  return { family: d.family, genes: d.genes, old: isOld(d, state.now), young, feels: "even", near: near(d) };
}
/** What the voices need for one cycle that begins at `at`: [[who, tone]], in the order they sound. */
export function calls(
  state,
  seed,
  cycle,
  at,
  { awake, near = () => MIDDLE, throat = (d) => plain(d, state, near) } = {},
) {
  const long = tempo(state);
  return pattern(state, seed, cycle, awake)
    .map(({ family, ...e }) => [
      throat(state.dwellers[family]),
      { note: e.note, long: e.long * long, vowel: e.vowel, loud: e.loud, at: at + e.at * long, says: e.says },
    ])
    .filter(([who]) => who.near.loud > 0.02)
    .sort((a, b) => a[1].at - b[1].at);
}
/** The same for a poem: who sings it is heard even from outside of the screen. */
export function reciting(state, made, at, { near = () => MIDDLE, throat = (d) => plain(d, state, near) } = {}) {
  return made.notes.map(({ family, part: _, ...tone }) => {
    const who = throat(state.dwellers[family]);
    const loud = Math.max(HEARD, who.near.loud);
    return [
      { ...who, feels: "even", near: { ...who.near, loud } },
      { ...tone, at: at + tone.at },
    ];
  });
}

/**
 * `voice` is what voice.js creates. `sang(who, tone)` is told of each note when it is given to the voice: a mouth can move
 * with it. `from` is the time of the audio when the score began, so that the cycles of both begin together.
 */
export function create(audio, out, { voice = hum(audio, out), from = 0, sang = () => {} } = {}) {
  let heard = null; // the last thing that the page gave to `hear`
  let cycle = 0;
  let starts = null; // when this cycle began, or null while nothing is sung
  let long = CYCLE;
  let given = 0; // notes until this time were given to the voice
  let level = 0;
  let looked = audio.currentTime;
  let said = null; // the poem that is being said: { made, starts, ends, notes, next }
  let told = null; // the number of the last poem that was said. Those from before the page opened are not news.
  let left = null; // a poem that a pause cut near its beginning: it begins again
  let rests = -Infinity; // no poem before this

  const quiet = () => !heard?.speed || audio.state !== "running" || globalThis.document?.hidden;
  /** It always begins with a bar of the score. */
  const bar = (time) => from + Math.ceil((time - from - 0.001) / CYCLE) * CYCLE;
  /** The poem to say now, or null. */
  function due(now, { state }) {
    const made = left ?? event(state);
    if (made === null || (made.n <= told && made !== left)) return null;
    const waits = made.about.what !== "massacre" && made.about.what !== "first" && now < rests;
    return waits ? null : made;
  }
  function say(made, at) {
    const { state, seed, awake, ...more } = heard;
    if (Number.isInteger(made.n)) told = made.n;
    left = null;
    const music = poem(state, seed, made, awake);
    if (!music) return false;
    said = { made, music, starts: at, ends: at + music.long, notes: reciting(state, music, at, more), next: 0 };
    rests = said.ends + REST;
    return true;
  }
  function look() {
    const now = audio.currentTime;
    const passed = now - looked;
    looked = now;
    let busy = 0;
    if (told === null && heard) told = heard.state.culture?.poems.at(-1)?.n ?? -2;
    // A death by the player, or a pause, ends a poem where it is.
    if (said && (quiet() || stops(heard.state) || now >= said.ends)) {
      left = quiet() && now < (said.starts + said.ends) / 2 ? said.made : null;
      if (left) rests = now;
      said = null;
    }
    if (left && heard && stops(heard.state)) left = null;
    if (quiet()) starts = null;
    else if (said) {
      busy = 1;
      while (said.next < said.notes.length && said.notes[said.next][1].at < now + AHEAD) {
        const [who, tone] = said.notes[said.next++];
        if (tone.at < now - 0.1) continue;
        voice.sing(who, tone);
        sang(who, tone);
      }
      // Its last bar is silent, and that is a part of it. Then the song goes on with a new phrase.
      starts = null;
    } else {
      const { state, seed, ...more } = heard;
      if (starts === null) {
        starts = bar(now + 0.05);
        given = starts;
        long = tempo(state);
      }
      const made = due(now, heard);
      // It waits for the end of this bar, and who sings holds what they have.
      const soon = made ? bar(now + 0.05) : Infinity;
      const until = Math.min(now + AHEAD, soon);
      // A page that slept for a while goes on from now, and does not sing everything at once.
      if (given < now) given = now;
      while (given < until) {
        const ends = starts + long;
        for (const [who, tone] of calls(state, seed, cycle, starts, more)) {
          if (tone.at < given || tone.at >= Math.min(until, ends)) continue;
          voice.sing(who, tone);
          sang(who, tone);
        }
        given = Math.min(until, ends);
        if (given < ends) break;
        cycle += 1;
        starts = ends;
        long = tempo(state);
      }
      const name = stage(state);
      const sings = pattern(state, seed, cycle, more.awake).length > 0;
      if (name !== "silence" && sings) busy = mourns(state) ? 0.7 : ROOM[STAGES.indexOf(name)];
      if (made && soon - now < AHEAD) say(made, soon);
    }
    level += (busy - level) * (1 - Math.exp(-passed / SOFTLY));
  }
  const timer = setInterval(look, LOOKS);
  return {
    /** Call it on each frame: { state, seed, speed, awake(d), throat(d) }. With speed 0 it is silent. `throat` gives the
     * `who` of voice.js; without it, `near(d)` is enough. */
    hear(now) {
      heard = now;
    },
    /** How much of the sound is theirs now, from 0 to 1: the score makes this much room. */
    get level() {
      return level;
    },
    get cycle() {
      return cycle;
    },
    /** Who says a poem now, the first one first, and what it is about: { families, about, form }, or null. */
    get reciting() {
      if (!said || audio.currentTime < said.starts) return null;
      const { families, about, form } = said.music;
      return { families, about, form };
    },
    /** Say one at the next bar, whatever the valley has to say: { about, size }. For the demo. */
    recite(made) {
      return heard !== null && !quiet() && say(made, bar(audio.currentTime + 0.15));
    },
    stop() {
      clearInterval(timer);
      level = 0;
    },
  };
}

/** The two strongest bands of each vowel in a small throat. */
const BANDS = { a: [900, 1500], e: [560, 2300], i: [380, 2900], o: [560, 1000], u: [400, 850], m: [280, 1100] };
/** A plain voice with the same contract as voice.js, for the demo and for when there is no other. */
export function hum(audio, out) {
  const all = new Set();
  return {
    call() {},
    sing({ genes, old, near }, { note, long, vowel, loud, at }) {
      const frequency = 440 * 2 ** ((note - 69) / 12);
      const small = 1.12 - 0.05 * (genes?.shell ?? 0) - (old ? 0.08 : 0);
      const source = new OscillatorNode(audio, { type: "sawtooth", frequency });
      const shake = new OscillatorNode(audio, { frequency: old ? 4.2 : 5.3 });
      const depth = new GainNode(audio, { gain: 0 });
      depth.gain.setValueAtTime(0, at);
      depth.gain.linearRampToValueAtTime(frequency * 0.008, at + Math.min(0.5, long));
      shake.connect(depth).connect(source.frequency);
      // It slides into the note from a little below, as a throat does.
      source.frequency.setValueAtTime(frequency * 0.97, at);
      source.frequency.exponentialRampToValueAtTime(frequency, at + 0.06);
      const shape = new GainNode(audio, { gain: 0 });
      const top = loud * near.loud * 0.24;
      const ends = at + Math.max(0.09, long);
      shape.gain.setValueAtTime(0, at);
      shape.gain.linearRampToValueAtTime(top, at + Math.min(0.05, long * 0.3));
      shape.gain.setTargetAtTime(top * 0.7, at + 0.06, 0.15);
      shape.gain.setTargetAtTime(0, ends - 0.03, 0.06);
      const side = new StereoPannerNode(audio, { pan: near.pan });
      for (const [i, band] of BANDS[vowel].entries()) {
        const formant = new BiquadFilterNode(audio, { type: "bandpass", frequency: band * small, Q: i ? 7 : 4 });
        source
          .connect(formant)
          .connect(new GainNode(audio, { gain: i ? 0.45 : 1 }))
          .connect(shape);
      }
      // The note itself, so that it is round and not only a vowel.
      const body = new OscillatorNode(audio, { type: "sine", frequency });
      body.connect(new GainNode(audio, { gain: 0.5 })).connect(shape);
      shape.connect(side).connect(out);
      for (const node of [source, shake, body]) {
        node.start(at);
        node.stop(ends + 0.35);
      }
      all.add(shape);
      source.onended = () => {
        all.delete(shape);
        side.disconnect();
      };
    },
    stop() {
      for (const shape of all) shape.gain.setTargetAtTime(0, audio.currentTime, 0.05);
    },
  };
}
