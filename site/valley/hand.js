// What the hand does, as sound: stone, leaf, clay, water and fire, made while it plays. Nothing is a file. The notes are of
// D major, so they fit in the music. Each sound has a part between 300 and 3000 Hz, because a phone plays nothing below.
// Two times the same is never the same: the pitch, the grains and the times move a little, and who repeats fast is softer.

const dB = (x) => 10 ** (x / 20);
const [D4, FS4, A4, D5, E5, FS5, A5, D6, FS6, A6] = [293.7, 370, 440, 587.3, 659.3, 740, 880, 1174.7, 1480, 1760];

/** How each one is made. `loud`: in dB. `rank`: who stays when there are too many. `rest`: seconds before the same again. */
export const EFFECTS = {
  /** A finger on a small piece of clay. */
  press: {
    loud: -9,
    rank: 0,
    rest: 0.05,
    bus: "ui",
    make(s) {
      s.thud(620, 430, 0, 0.045, 0.5);
      s.hiss(2400, 1700, 0, 0.018, 0.35);
    },
  },
  step: {
    loud: -4,
    rank: 0,
    rest: 0.05,
    make(s) {
      s.hiss(900, 500, 0, 0.06, 0.5);
      s.thud(310, 210, 0, 0.05, 0.35);
    },
  },
  /** Stones of a road, one beside the other. */
  road: {
    loud: -3,
    rank: 1,
    rest: 0.05,
    make(s) {
      for (const [at, loud] of [
        [0, 1],
        [0.055, 0.6],
        [0.1, 0.35],
      ])
        s.stone(at, loud * 0.8);
    },
  },
  /** Three knocks: two that place it and one that sets it. */
  build: {
    loud: -9,
    rank: 1,
    rest: 0.05,
    make(s) {
      for (const [at, loud, high] of [
        [0, 0.55, 1.15],
        [0.095, 0.7, 1.05],
        [0.2, 1, 0.8],
      ]) {
        s.thud(330 * high, 190 * high, at, 0.11, loud);
        s.hiss(1500 * high, 800, at, 0.03, loud * 0.7);
      }
      s.stone(0.29, 0.25);
      s.note(D4, 0.2, 0.35, 0.16);
    },
  },
  /** Earth is moved, and the leaves shake. */
  plant: {
    loud: -5,
    rank: 1,
    rest: 0.05,
    make(s) {
      s.hiss(520, 300, 0, 0.16, 0.8, { rise: 0.03 });
      s.thud(240, 150, 0.05, 0.12, 0.5);
      for (let i = 0; i < 4; i++) s.hiss(3600, 2800, 0.14 + i * 0.07 * s.about(1), 0.07, 0.22, { rise: 0.02 });
      s.note(A4, 0.2, 0.4, 0.14);
    },
  },
  /** Dew falls on someone, and two warm notes open. */
  care: {
    loud: -10,
    rank: 2,
    rest: 0.06,
    make(s) {
      s.drop(980, 0, 0.5);
      s.note(D5, 0.07, 0.7, 0.55);
      s.note(FS5, 0.2, 0.9, 0.5);
      s.drop(1320, 0.3, 0.25);
    },
  },
  /** A question: it goes up, and it does not end. */
  offer: {
    loud: -9.5,
    rank: 2,
    rest: 0.1,
    make(s) {
      s.drop(820, 0, 0.35);
      s.note(A4, 0.06, 0.5, 0.45);
      s.note(E5, 0.24, 1, 0.45);
    },
  },
  /** No: two dull knocks, the second one lower. It is calm, not an alarm. */
  no: {
    loud: -10,
    rank: 2,
    rest: 0.25,
    make(s) {
      s.thud(390, 330, 0, 0.1, 0.8);
      s.thud(310, 240, 0.13, 0.16, 0.9);
      s.hiss(700, 500, 0.13, 0.05, 0.3);
    },
  },
  /** From the ground to the hand: the leaves let go, and there is air under the feet. */
  lift: {
    loud: -7,
    rank: 2,
    rest: 0.1,
    make(s) {
      s.hiss(1800, 3600, 0, 0.16, 0.5, { rise: 0.05 });
      s.glide(250, 520, 0, 0.17, 0.5);
      s.note(A4, 0.13, 0.25, 0.2);
    },
  },
  /** Feet on the ground again. */
  left: {
    loud: -7.5,
    rank: 2,
    rest: 0.1,
    make(s) {
      s.thud(230, 120, 0, 0.13, 1);
      s.hiss(900, 420, 0, 0.09, 0.8);
      s.hiss(3200, 2400, 0.06, 0.09, 0.2, { rise: 0.02 });
    },
  },
  /** Over the edge of the island: nothing is heard at the end, because nothing is there. */
  fell: {
    loud: -7,
    rank: 4,
    rest: 0.3,
    moment: "falls",
    make(s) {
      s.glide(900, 170, 0, 1.5, 0.6, { wobble: true });
      s.hiss(2200, 260, 0, 1.4, 0.55, { rise: 0.1, Q: 1.4 });
    },
  },
  /** A body in deep water: the blow, the hole that closes, and the air that goes up, less and less. */
  splash: {
    loud: -5.5,
    rank: 4,
    rest: 0.2,
    moment: "water",
    make(s) {
      s.thud(200, 75, 0, 0.2, 0.9);
      s.hiss(1900, 700, 0, 0.3, 1, { Q: 0.5 });
      s.hiss(4200, 2400, 0.02, 0.45, 0.35, { rise: 0.03 });
      s.glide(190, 420, 0.16, 0.14, 0.9); // the water closes
      let at = 0.4;
      for (let i = 0; i < 9; i++) {
        s.drop(330 + 420 * s.luck(), at, 0.6 * 0.86 ** i, 0.07);
        at += (0.07 + 0.035 * i) * s.about(0.6);
      }
    },
  },
  /** It catches: a breath in, the whole of it at once, and the first twigs. */
  fire: {
    loud: -4.5,
    rank: 4,
    rest: 0.2,
    moment: "flame",
    make(s) {
      s.hiss(260, 1100, 0, 0.75, 1, { rise: 0.14, Q: 0.45 });
      s.thud(150, 62, 0.1, 0.32, 0.8);
      s.hiss(1600, 3200, 0.06, 0.5, 0.35, { rise: 0.12 });
      for (let i = 0; i < 11; i++)
        s.hiss(
          1400 + 3200 * s.luck(),
          1200,
          0.16 + 1.3 * s.luck() ** 1.5,
          0.008 + 0.012 * s.luck(),
          0.35 + 0.6 * s.luck() ** 2,
          { Q: 1.5 },
        );
    },
  },
  /** A rock: the air before it, the blow, what breaks, and what rolls away. `on`: someone was under it. */
  rock: {
    loud: -5,
    rank: 5,
    rest: 0.06,
    moment: "rock",
    make(s, { on = false } = {}) {
      const hits = 0.32; // stage.js: how long the rock falls
      s.hiss(520, 1500, 0, hits, 0.28, { rise: hits * 0.94, Q: 1.1 });
      s.thud(98, 36, hits, 0.5, 1.1); // for who has lows
      s.thud(330, 105, hits, 0.26, 1.5, "triangle"); // and for a phone
      s.hiss(760, 260, hits, 0.3, 2.3, { Q: 0.5 });
      s.hiss(2600, 900, hits, 0.045, 0.9, { Q: 0.5 });
      if (on) {
        // Heavy and wet, once, and under the stone: it is a weight, and not a show.
        s.hiss(360, 620, hits + 0.035, 0.12, 1, { rise: 0.04, Q: 3.2 });
        s.glide(170, 330, hits + 0.06, 0.09, 0.6);
        s.drop(420, hits + 0.15, 0.3, 0.05);
      }
      let at = hits + 0.1;
      for (let i = 0; i < (s.few ? 5 : 8); i++) {
        s.stone(at, 0.75 * 0.78 ** i);
        at += (0.05 + 0.028 * i) * s.about(0.7);
      }
    },
  },
  born: {
    loud: -11,
    rank: 2,
    rest: 0.15,
    moment: "gift",
    make(s) {
      s.drop(1100, 0, 0.25);
      s.note(A4, 0.03, 0.4, 0.4);
      s.note(D5, 0.15, 0.5, 0.45);
      s.note(FS5, 0.27, 1, 0.45);
    },
  },
  came: {
    loud: -12,
    rank: 1,
    rest: 0.15,
    make(s) {
      s.note(D4, 0, 0.35, 0.5);
      s.note(A4, 0.13, 0.6, 0.45);
    },
  },
  grow: {
    loud: -12.5,
    rank: 1,
    rest: 0.15,
    make(s) {
      s.hiss(3000, 3800, 0, 0.2, 0.2, { rise: 0.08 });
      s.note(D4, 0, 0.3, 0.4);
      s.note(FS4, 0.1, 0.3, 0.4);
      s.note(A4, 0.2, 0.6, 0.42);
    },
  },
  heal: {
    loud: -12,
    rank: 2,
    rest: 0.15,
    moment: "gift",
    make(s) {
      s.note(D4, 0, 0.9, 0.35);
      s.note(FS4, 0.11, 0.8, 0.38);
      s.note(A4, 0.22, 0.8, 0.4);
      s.note(D5, 0.36, 1.2, 0.42);
    },
  },
  hurt: {
    loud: -7.5,
    rank: 3,
    rest: 0.15,
    make(s) {
      s.hiss(800, 380, 0, 0.1, 0.8);
      s.thud(260, 130, 0, 0.16, 0.9);
      s.note(233, 0.05, 0.4, 0.25);
    },
  },
  /** Dew for the hand: drops, and the light in them. */
  gift: {
    loud: -8.5,
    rank: 2,
    rest: 0.15,
    moment: "gift",
    make(s) {
      for (const [i, f] of [D6, FS6, A6].entries()) {
        s.drop(f * 0.9, i * 0.12, 0.4);
        s.note(f / 2, i * 0.12 + 0.02, 0.5, 0.3);
      }
    },
  },
  rank: {
    loud: -12,
    rank: 3,
    rest: 0.5,
    moment: "gift",
    make(s) {
      for (const [i, f] of [D4, A4, D5, FS5, A5].entries()) s.note(f, i * 0.13, 1.5 - i * 0.1, 0.5);
      s.note(D4 / 2, 0, 1.6, 0.4);
    },
  },
  /** A cloud is moved. */
  wind: {
    loud: -8,
    rank: 1,
    rest: 0.2,
    make(s) {
      s.hiss(380, 820, 0, 0.9, 0.9, { rise: 0.3, Q: 0.8 });
      s.hiss(1400, 900, 0.1, 0.7, 0.2, { rise: 0.3 });
    },
  },
  /** The big storm is announced from far: it rolls before it is seen. */
  storm: {
    loud: -5.5,
    rank: 3,
    rest: 2,
    make(s) {
      s.hiss(160, 95, 0, 2.4, 1.5, { rise: 0.35, Q: 0.5 });
      s.hiss(420, 210, 0.1, 1.9, 0.8, { rise: 0.3, Q: 0.6 });
      s.hiss(330, 170, 0.9, 1.6, 0.6, { rise: 0.4, Q: 0.6 });
    },
  },
  /** What they do to each other, from here on. None of these is louder than a crow.
   * Somebody takes a stone and looks at somebody: low and short, twice. Once for each one who hunts. */
  alarm: {
    loud: -6.5,
    rank: 3,
    rest: 0.1,
    moment: "alarm",
    make(s) {
      for (const [at, loud] of [
        [0, 1],
        [0.17, 0.7],
      ]) {
        s.thud(165, 147, at, 0.16, loud, "triangle");
        s.thud(441, 415, at, 0.1, loud * 0.3);
        s.hiss(520, 380, at, 0.04, loud * 0.4);
      }
    },
  },
  /** A stone is pulled over the earth: it holds, and it goes. */
  drag: {
    loud: -4.5,
    rank: 1,
    rest: 0.4,

    make(s) {
      let at = 0;
      for (let i = 0; i < 4; i++) {
        s.hiss(620, 480, at, 0.13, 0.7, { rise: 0.05, Q: 1.6 });
        s.hiss(1700, 1300, at, 0.1, 0.25, { rise: 0.04, Q: 1.2 });
        at += 0.15 * s.about(0.7);
      }
    },
  },
  /** One blow, near and dull, without an echo. What comes after it is silence (MOMENTS in mixer.js). */
  blow: {
    loud: -7.5,
    rank: 5,
    rest: 0.1,
    moment: "blow",
    make(s) {
      s.thud(260, 88, 0, 0.17, 1.2, "triangle");
      s.hiss(820, 300, 0, 0.11, 1.3, { Q: 0.6 });
      s.hiss(2300, 1200, 0, 0.02, 0.5);
    },
  },
  /** Earth over the body: three handfuls, each one softer. */
  earth: {
    loud: -7,
    rank: 2,
    rest: 0.5,

    make(s) {
      for (const [at, loud] of [
        [0, 1],
        [0.34, 0.75],
        [0.72, 0.5],
      ]) {
        s.hiss(760, 340, at, 0.17, loud, { rise: 0.025, Q: 0.6 });
        s.thud(190, 120, at + 0.03, 0.12, loud * 0.5);
        s.stone(at + 0.12, loud * 0.15);
      }
    },
  },
  /** Two hands on a chest. */
  push: {
    loud: -8,
    rank: 2,
    rest: 0.15,

    make(s) {
      s.thud(250, 150, 0, 0.1, 1);
      s.hiss(900, 500, 0, 0.07, 0.7);
      s.hiss(1900, 1100, 0.07, 0.14, 0.2, { rise: 0.03 });
    },
  },
  /** A drop is taken: it goes away from who had it, and it is cut before its end. */
  snatched: {
    loud: -6.5,
    rank: 2,
    rest: 0.2,

    make(s) {
      s.drop(760, 0, 0.5);
      s.glide(900, 430, 0.05, 0.12, 0.45);
      s.hiss(2600, 1500, 0.04, 0.07, 0.35);
    },
  },
  /** A drop is given: it arrives, and it opens. */
  given: {
    loud: -5,
    rank: 2,
    rest: 0.2,

    make(s) {
      s.drop(620, 0, 0.45);
      s.drop(930, 0.13, 0.35);
      s.note(A4, 0.14, 0.5, 0.4);
    },
  },
  /** Two soft notes that end at home. */
  peace: {
    loud: -9.5,
    rank: 2,
    rest: 0.4,
    moment: "gift",
    make(s) {
      s.note(A4, 0, 0.7, 0.4);
      s.note(D5 / 2, 0.3, 1.3, 0.35);
      s.note(D5, 0.3, 1.1, 0.3);
    },
  },
  /** The gate: wood turns on stone, and it closes. */
  gate: {
    loud: -8,
    rank: 3,
    rest: 0.5,

    make(s) {
      s.glide(240, 330, 0, 0.42, 0.35, { wobble: true });
      s.hiss(900, 1300, 0, 0.4, 0.3, { rise: 0.15, Q: 4 });
      s.thud(210, 110, 0.5, 0.22, 1, "triangle");
      s.hiss(700, 350, 0.5, 0.09, 0.7);
    },
  },
  /** A new age, loved or feared: the same four steps, to the light or to the dark. */
  age: {
    loud: -12.5,
    rank: 4,
    rest: 2,
    moment: "age",
    make(s, { dark = false } = {}) {
      const steps = dark ? [D4, D4 * 0.944, D4 * 0.794, D4 / 2] : [D4, A4, D5, FS5];
      for (const [i, f] of steps.entries()) {
        s.note(f, i * 0.26, 1.9, 0.42);
        if (dark) s.thud(f * 1.5, f * 1.49, i * 0.26, 0.6, 0.12, "triangle");
        else s.drop(f * 2, i * 0.26, 0.12);
      }
      s.hiss(dark ? 300 : 1400, dark ? 180 : 2600, 0, 1.9, dark ? 0.5 : 0.14, { rise: 0.7, Q: 0.7 });
    },
  },
  /** A feast: sticks, hands and a short tune that turns. It is for a whole village, and for a moment. */
  feast: {
    loud: -8,
    rank: 3,
    rest: 2,
    moment: "gift",
    make(s) {
      const tune = [D5, A4, FS4, A4, D5, FS5, E5, D5];
      for (const [i, f] of tune.entries()) s.note(f, i * 0.179, 0.35, i % 2 ? 0.28 : 0.4);
      for (let i = 0; i < 4; i++) {
        s.thud(200, 130, i * 0.357, 0.1, 0.55);
        if (!s.few) s.hiss(1500, 1200, i * 0.357 + 0.179, 0.03, 0.4);
      }
    },
  },
  /** The light of the god: one breath of air, and a bright chord that opens from the top. */
  sign: {
    loud: -9,
    rank: 2,
    rest: 0.3,
    make(s) {
      s.glide(880, 1320, 0, 0.5, 0.18);
      s.note(FS5 * 2, 0.05, 1.6, 0.22);
      s.note(D5 * 1.5, 0.16, 1.5, 0.28);
      if (!s.few) s.note(FS5, 0.28, 1.5, 0.3);
      s.note(D5, 0.4, 1.8, 0.34);
    },
  },
  /** The valley gives its word: two knocks of wood, as a hand on a table, and a low chord that closes. */
  word: {
    loud: -7.5,
    rank: 3,
    rest: 1,
    make(s) {
      for (const at of [0, 0.2]) s.thud(150, 90, at, 0.2, 0.6);
      s.note(A4 / 2, 0.46, 1.5, 0.45);
      s.note(D5 / 2, 0.48, 1.6, 0.45);
      if (!s.few) s.note(FS5 / 2, 0.5, 1.7, 0.4);
    },
  },
  /** Someone is called back: the same four notes as a goodbye, from the bottom to the top, and a breath at the end. */
  called: {
    loud: -7,
    rank: 3,
    rest: 1,
    make(s) {
      [D4, FS4, A4, D5].forEach((note, i) => {
        s.note(note, 0.24 * i, 1.6 - 0.2 * i, 0.4);
        if (!s.few) s.note(note * 2, 0.24 * i + 0.05, 1.1, 0.14);
      });
      s.glide(587, 880, 1, 0.9, 0.16);
      s.note(FS5, 1.15, 1.8, 0.3);
    },
  },
  /** Dew goes into the pantry: drops in a hollow, each one higher, because it fills. */
  fills: {
    loud: -7,
    rank: 2,
    rest: 0.2,
    make(s) {
      s.thud(190, 120, 0, 0.16, 0.5);
      let at = 0.04;
      for (let i = 0; i < (s.few ? 6 : 9); i++) {
        s.drop(420 + 85 * i, at, 0.55, 0.08);
        s.glide(260 + 40 * i, 300 + 48 * i, at + 0.01, 0.07, 0.2);
        at += 0.075 * s.about(0.8);
      }
      s.note(D5, at, 0.8, 0.3);
    },
  },
  /** The valley has a question: somebody knocks twice on wood, and two notes go up and wait. */
  asks: {
    loud: -9,
    rank: 3,
    rest: 2,
    make(s) {
      s.thud(420, 260, 0, 0.09, 0.8, "triangle");
      s.thud(420, 260, 0.17, 0.11, 1, "triangle");
      s.note(D5, 0.4, 0.6, 0.4);
      s.note(A5, 0.62, 1.2, 0.34);
    },
  },
};
const AGAIN = { within: 1.2, down: -2.2, most: -9 }; // who taps fast hears each one softer
const MIDDLE = { pan: 0, loud: 1 };

/** `out(bus)` and `air(bus)`: where they sound (mixer.js). `most`: how many at once. `tell(moment, at)`: what makes room. */
export function create(audio, { out, air, most = 10, tell = () => {} }) {
  const rate = audio.sampleRate;
  const noise = audio.createBuffer(1, rate * 2, rate);
  const wave = noise.getChannelData(0);
  for (let i = 0; i < wave.length; i++) wave[i] = Math.random() * 2 - 1;
  const luck = Math.random;
  const about = (x) => x * (1 + 0.5 * luck());
  const few = most < 10;
  let playing = []; // { name, rank, until, stop }
  const heard = new Map(); // name → { at, again }

  /** The tools to make one sound: each one is a source, its shape, and nothing more. */
  function kit(at, to, turn) {
    const shaped = (source, from, long, loud, rise = 0.002) => {
      const start = at + from;
      const shape = new GainNode(audio, { gain: 0 });
      shape.gain.setValueAtTime(0, start);
      shape.gain.linearRampToValueAtTime(loud, start + Math.min(rise, long * 0.95));
      shape.gain.setTargetAtTime(0, start + Math.min(rise, long * 0.95), long / 4);
      source.connect(shape).connect(to);
      return start;
    };
    let last = 0;
    let final = null; // the source that ends last
    const sources = [];
    const run = (source, start, long, offset) => {
      const end = start + long * 1.6 + 0.02;
      if (offset === undefined) source.start(start);
      else source.start(start, offset);
      source.stop(end);
      sources.push(source);
      if (end > last) [last, final] = [end, source];
    };
    const tone = (type, high, low, from, long, loud, rise) => {
      const source = new OscillatorNode(audio, { type, frequency: high * turn });
      const start = shaped(source, from, long, loud, rise);
      if (high !== low) {
        source.frequency.setValueAtTime(high * turn, start);
        source.frequency.exponentialRampToValueAtTime(low * turn, start + long);
      }
      run(source, start, long);
      return source;
    };
    return {
      few,
      luck,
      about: (x) => about(x),
      sources,
      ends: () => [last, final],
      /** Skin, wood or earth that is struck. */
      thud: (high, low, from, long, loud, type = "sine") => tone(type, high, low, from, long, loud, 0.0025),
      glide(high, low, from, long, loud, { wobble = false } = {}) {
        const source = tone("sine", high, low, from, long, loud, Math.min(0.05, long * 0.3));
        if (!wobble) return;
        const sway = new OscillatorNode(audio, { frequency: 6.5 });
        sway.connect(new GainNode(audio, { gain: 45 })).connect(source.detune);
        run(sway, at + from, long);
      },
      /** A bar of wood with a hole under it: one note, and one that is gone at once. */
      note(frequency, from, long, loud) {
        const fine = 2 ** (((luck() - 0.5) * 10) / 1200);
        for (const [times, much, lasts] of [
          [1, 1, 1],
          [3.93, 0.28, 0.12],
        ]) {
          const source = new OscillatorNode(audio, { frequency: frequency * times * fine });
          run(source, shaped(source, from, long * lasts, loud * much, 0.004), long * lasts);
        }
      },
      /** A drop is a bubble: it goes up while it dies. */
      drop: (high, from, loud, long = 0.055) => tone("sine", high * 0.8, high * 1.45, from, long, loud, 0.004),
      hiss(high, low, from, long, loud, { rise = 0.0015, Q = 0.8 } = {}) {
        const source = new AudioBufferSourceNode(audio, { buffer: noise, loop: true });
        const band = new BiquadFilterNode(audio, { type: "bandpass", frequency: high * turn, Q });
        source.connect(band);
        const start = shaped(band, from, long, loud * 1.6, rise);
        band.frequency.setValueAtTime(high * turn, start);
        band.frequency.exponentialRampToValueAtTime(low * turn, start + long);
        run(source, start, long, luck() * 1.9);
      },
      /** A small stone on another one. */
      stone(from, loud) {
        const high = 1100 + 1500 * luck();
        this.hiss(high * 1.4, high, from, 0.022, loud * 0.9, { Q: 1.2 });
        tone("sine", high, high * 0.82, from, 0.03, loud * 0.35, 0.001);
        tone("sine", 260 + 160 * luck(), 190, from, 0.045, loud * 0.5, 0.002);
      },
    };
  }

  /** One sound at a place: { pan, loud }. It gives how long it lasts, or 0. `how` goes to who makes it. */
  function play(name, near = MIDDLE, how) {
    const { loud, rank, rest, bus = "effects", moment, make } = EFFECTS[name];
    const now = audio.currentTime + 0.005;
    const was = heard.get(name) ?? { at: Number.NEGATIVE_INFINITY, again: 0 };
    if (now - was.at < rest) return 0;
    playing = playing.filter((p) => p.until > now);
    if (playing.length >= most) {
      const least = playing.reduce((a, b) => (b.rank < a.rank ? b : a));
      if (least.rank > rank) return 0;
      least.stop(now);
      playing.splice(playing.indexOf(least), 1);
    }
    const again = now - was.at < AGAIN.within ? was.again + 1 : 0;
    heard.set(name, { at: now, again });
    const soft = Math.max(AGAIN.most, AGAIN.down * again) + (luck() - 0.5) * 1.2;
    const place = Math.max(0.15, near.loud);
    const spot = new GainNode(audio, { gain: dB(loud + soft) * (0.25 + 0.75 * place) });
    const side = new StereoPannerNode(audio, { pan: Math.max(-1, Math.min(1, near.pan)) * 0.7 });
    // The air takes the high part of what is far.
    if (place < 0.75)
      spot
        .connect(new BiquadFilterNode(audio, { type: "lowpass", frequency: 900 + 14000 * place ** 2, Q: 0 }))
        .connect(side);
    else spot.connect(side);
    side.connect(out(bus));
    const away = air(bus);
    const sent = new GainNode(audio, { gain: 0.5 + 1.1 * (1 - place) });
    if (away) side.connect(sent).connect(away);
    const s = kit(now, spot, 2 ** (((luck() - 0.5) * 2.4) / 12));
    make(s, how);
    const [until, final] = s.ends();
    final.onended = () => {
      for (const node of [spot, side, sent]) node.disconnect();
    };
    playing.push({
      rank,
      until,
      stop(when) {
        spot.gain.setTargetAtTime(0, when, 0.015);
        for (const source of s.sources) source.stop(when + 0.1);
      },
    });
    if (moment) tell(moment, now);
    return until - now;
  }
  return { play };
}
