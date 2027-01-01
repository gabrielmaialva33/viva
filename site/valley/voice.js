// The voice of each seed, made while it plays: a throat (an oscillator with many harmonics), breath (noise) and a mouth
// (filters that ring, one for each formant). The body decides the timbre, and what happens decides the cry. A scream is
// what people hear as one: high, sudden, with leaps, and rough, that is, louder and softer 45 to 90 times a second.
// It knows nothing about the valley. play.js says who cries and where, and choir.js sings with `sing`.
import { luck } from "../assets/village/luck.js";
import { openAir } from "./mixer.js";

const MOST = 10; // voices at once
const POEM = 7; // for a poem there is always place for so many
const SONG = 7; // of them, how many may be of a song, when it is not a poem
const SONGS_AS_LOUD = 1.19; // what the compressor of the cries does to who is below it
const HALL = { long: 2.8, loud: 0.8 }; // the valley, when everyone is silent: seconds of its echo, and how loud it is
const CALM = 1.5; // nobody murmurs for this long after a note of a poem, in seconds
const STEP = 1 / 160; // how far apart the points of a curve are, in seconds
const THROATS = { soft: 1.75, plain: 1.25, pressed: 0.85 }; // how fast the harmonics fade: less is harsher
const HARMONICS = 40;
const THIN = 900; // below this the breath fades, in Hz
const SLOW = 4; // how many points of the throat for each one of the mouth
/** Where the mouth rings for each vowel in a grown person, in Hz. A seed is much smaller. `m` is a closed mouth. */
const VOWELS = {
  a: [820, 1280, 2650],
  e: [500, 1950, 2700],
  i: [310, 2350, 3100],
  o: [490, 880, 2550],
  u: [340, 760, 2400],
  m: [270, 1050, 2250],
};
const OPEN = { a: 1, e: 0.95, i: 0.9, o: 0.6, u: 0.42, m: 0.2 }; // how much of the brightness each one lets out
const RINGS = [15, 21, 16]; // how much the mouth rings at each place, in dB
/** What a feeling changes: breath, tremble, speed, range of the melody, pitch in semitones and loudness in dB. */
const FEELS = {
  even: { breath: 0, tremble: 0, speed: 1, range: 1, pitch: 0, loud: 0 },
  fine: { breath: -0.04, tremble: 0, speed: 1.1, range: 1.25, pitch: 1, loud: 1 },
  hungry: { breath: 0.03, tremble: 0.15, speed: 0.95, range: 1.1, pitch: 0.5, loud: 0 },
  low: { breath: 0.14, tremble: 0.35, speed: 0.82, range: 0.65, pitch: -1.5, loud: -2 },
  remembers: { breath: 0.1, tremble: 0.8, speed: 0.95, range: 0.8, pitch: 0.5, loud: -1 },
  asleep: { breath: 0.2, tremble: 0, speed: 0.75, range: 0.5, pitch: -2, loud: -4 },
};
/** How loud each kind is (LUFS, before the room), its rank when there is no place for all, and its rests: how many
 * seconds before the same one does it again, and before anyone does. `hush`: for how long after it nobody is calm or
 * sings. The music of the valley is at -26. */
export const KINDS = {
  burn: { loud: -19.5, rank: 5, rest: [2.5, 0.3], hush: 6 },
  drown: { loud: -20.5, rank: 5, rest: [3, 0.3], hush: 6 },
  hurt: { loud: -21, rank: 4, rest: [0.8, 0.12], hush: 1.5 },
  panic: { loud: -19.5, rank: 3, rest: [2.5, 0], hush: 5 },
  caw: { loud: -20, rank: 3, rest: [2, 1], hush: 3 },
  startled: { loud: -24, rank: 2, rest: [1.5, 0.1] },
  curse: { loud: -28, rank: 1, rest: [40, 12] },
  laugh: { loud: -28.5, rank: 0, rest: [45, 14] },
  babble: { loud: -29.5, rank: 0, rest: [30, 9] },
  pray: { loud: -30, rank: 0, rest: [60, 20] },
  coo: { loud: -30, rank: 0, rest: [40, 12] },
  hum: { loud: -30.5, rank: 0, rest: [60, 18] },
  sigh: { loud: -31, rank: 0, rest: [40, 12] },
  snore: { loud: -36, rank: 0, rest: [9, 5] },
};
const PEACE = [9, 22]; // how long the valley is silent after someone calm, from least to most, in seconds
const SUNG = { loud: -27, rank: 1 };

const clamp = (x, least = 0, most = 1) => Math.min(most, Math.max(least, x));
const ease = (x) => clamp(x) ** 2 * (3 - 2 * clamp(x));
const blend = (a, b, x) => a + (b - a) * x;
const hertz = (note) => 440 * 2 ** ((note - 69) / 12);
const pick = (things, roll) => things[Math.floor(roll() * things.length)];
const times = (many, make) => Array.from({ length: many }, (_, i) => make(i));
const PENTATONIC = [-5, -3, 0, 2, 4, 7, 9];

/**
 * The cries. Each gives its throat and its parts, one after the other: `long` and `after` (the silence before it) in
 * seconds, `notes` in semitones from the voice of the body, `say` the vowels that it passes by, `hit` and `fade` how
 * long it takes to begin and to end, `loud` from 0 to 1, `breath` the part that is air, `rough` how much it is rough and
 * `rate` how fast, `leap` a sudden jump of the pitch ({ at, by, long }), `shake` a wobble in semitones, `stairs` notes
 * that hold instead of sliding, `rush` (below 1) how much sooner the first notes pass, and `shut` how far a hand, water or sleep closes the mouth.
 */
const CRIES = {
  panic(roll) {
    const top = 11 + roll() * 5;
    const scream = {
      long: 0.5 + roll() * 0.32,
      notes: [top - 7, top, top + 1.5, top + roll(), top - 1, top - 7],
      rush: 0.62,
      say: pick(["iaaa", "eaaa", "aaae", "iaea"], roll),
      hit: 0.014,
      fade: 0.13,
      breath: 0.1,
      rough: 0.75,
      rate: 52 + roll() * 30,
      leap: { at: 0.35 + roll() * 0.35, by: pick([-5, 4, -7, 5], roll), long: 0.05 + roll() * 0.07 },
      shake: 0.5,
    };
    const yelps = times(1 + Math.floor(roll() * 3), (i) => ({
      after: 0.06 + roll() * 0.07,
      long: 0.1 + roll() * 0.07,
      notes: [top - 5 - i, top - 1 - i * 1.5, top - 8 - i],
      say: "ia",
      hit: 0.01,
      fade: 0.06,
      loud: 0.55 - i * 0.14,
      breath: 0.22,
      rough: 0.35,
      rate: 60,
    }));
    return { throat: "pressed", parts: [scream, ...yelps] };
  },
  burn(roll) {
    const top = 12 + roll() * 3;
    const howl = (i, many) => ({
      after: i ? 0.05 + roll() * 0.05 : 0,
      long: 0.3 + roll() * 0.25,
      notes: [top - 6, top + 1 - i, top + roll() * 3 - i, top - 3 - i * 2],
      rush: 0.7,
      say: pick(["aea", "iae", "aaa"], roll),
      hit: 0.016,
      fade: 0.07,
      loud: 1 - (i / many) * 0.35,
      breath: 0.2 + i * 0.06,
      rough: 0.95,
      rate: 62 + roll() * 26,
      leap: { at: 0.3 + roll() * 0.4, by: pick([-8, 6, -5], roll), long: 0.07 },
      shake: 1.3,
    });
    const end = {
      after: 0.09,
      long: 0.5,
      notes: [4, 2, -3, -9],
      say: "aeu",
      hit: 0.05,
      fade: 0.3,
      loud: 0.34,
      breath: 0.5,
      rough: 0.7,
      rate: 34,
      shake: 0.9,
    };
    return { throat: "pressed", parts: [...times(3, (i) => howl(i, 3)), end] };
  },
  hurt(roll) {
    const top = 10 + roll() * 4;
    const ow = {
      long: 0.2 + roll() * 0.1,
      notes: [top - 5, top, top - 2, top - 11],
      say: pick(["aai", "aau", "eai"], roll),
      hit: 0.008,
      fade: 0.1,
      breath: 0.1,
      rough: 0.38,
      rate: 70,
    };
    const whimper = (i) => ({
      after: 0.07,
      long: 0.13 + roll() * 0.06,
      notes: [4 - i, 6 - i, 1 - i],
      say: "mu",
      hit: 0.03,
      fade: 0.08,
      loud: 0.36 - i * 0.1,
      breath: 0.3,
      shake: 0.6,
    });
    return { throat: "plain", parts: [ow, ...times(1 + Math.floor(roll() * 2), whimper)] };
  },
  startled(roll) {
    const top = 11 + roll() * 5;
    return {
      throat: "plain",
      parts: [
        { long: 0.1, notes: [3, 5], say: "ei", hit: 0.07, fade: 0.02, loud: 0.45, breath: 1 },
        {
          after: 0.015,
          long: 0.1 + roll() * 0.05,
          notes: [top - 9, top, top + 1],
          say: pick(["i", "ui", "e"], roll),
          hit: 0.008,
          fade: 0.07,
          breath: 0.15,
          rough: 0.2,
          rate: 75,
        },
      ],
    };
  },
  drown(roll) {
    const many = 5 + Math.floor(roll() * 3);
    const cry = {
      long: 0.22,
      notes: [4, 11, 10, 7],
      say: "aao",
      hit: 0.012,
      fade: 0.03,
      breath: 0.15,
      rough: 0.5,
      rate: 55,
    };
    const bubble = (i) => ({
      after: 0.03 + i * 0.022 + roll() * 0.03,
      long: 0.06 + roll() * 0.05,
      notes: [-5 + roll() * 3 - i, 1 - i, 8 + roll() * 5 - i],
      say: "uo",
      hit: 0.012,
      fade: 0.03,
      loud: 0.85 - (i / many) * 0.6,
      breath: 0.12,
      rough: 0.55,
      rate: 31,
      shut: 0.68,
    });
    return { throat: "plain", parts: [cry, ...times(many, bubble)] };
  },
  caw(roll) {
    return {
      throat: "pressed",
      parts: times(2 + Math.floor(roll() * 2), (i) => ({
        after: i ? 0.1 + roll() * 0.07 : 0,
        long: 0.24 + roll() * 0.1,
        notes: [-2, 4 - i * 0.5, 3, 1, -4],
        say: pick(["eaa", "aae"], roll),
        hit: 0.018,
        fade: 0.08,
        loud: 1 - i * 0.14,
        breath: 0.3,
        rough: 0.9,
        rate: 50 + roll() * 12,
      })),
    };
  },
  sigh(roll) {
    return {
      throat: "soft",
      parts: [
        { long: 0.28, notes: [2, 4], say: "u", hit: 0.2, fade: 0.05, loud: 0.3, breath: 1 },
        {
          after: 0.06,
          long: 0.75 + roll() * 0.35,
          notes: [4 + roll() * 2, 3, -1, -5],
          say: pick(["aou", "aam", "eou"], roll),
          hit: 0.07,
          fade: 0.5,
          breath: 0.42,
        },
      ],
    };
  },
  hum(roll) {
    const start = 1 + Math.floor(roll() * 3);
    let at = start;
    const walk = times(3 + Math.floor(roll() * 3), () => {
      at = clamp(at + pick([-1, 1, 1, 2, -2], roll), 0, PENTATONIC.length - 1);
      return PENTATONIC[at];
    });
    const notes = [PENTATONIC[start], ...walk, PENTATONIC[start]];
    return {
      throat: "soft",
      parts: [
        {
          long: notes.length * 0.34,
          notes,
          stairs: true,
          say: "mmm",
          hit: 0.09,
          fade: 0.35,
          breath: 0.012,
          swing: 0.25,
        },
      ],
    };
  },
  laugh(roll) {
    const top = 6 + roll() * 4;
    const vowel = pick(["e", "i", "a"], roll);
    return {
      throat: "plain",
      parts: times(4 + Math.floor(roll() * 4), (i) => ({
        after: i ? 0.05 + i * 0.006 : 0,
        long: 0.07 + roll() * 0.02,
        notes: [top + 2 - i * 1.1, top + 3 - i * 1.1, top - 1 - i * 1.1],
        say: vowel,
        hit: 0.018,
        fade: 0.04,
        loud: (i ? 1 : 0.7) - i * 0.09,
        breath: 0.26,
      })),
    };
  },
  snore(roll) {
    return {
      throat: "plain",
      parts: [
        {
          long: 0.75 + roll() * 0.2,
          notes: [-17, -15, -16],
          say: "oo",
          hit: 0.35,
          fade: 0.12,
          breath: 0.55,
          rough: 0.85,
          rate: 23 + roll() * 5,
          shut: 0.3,
        },
        {
          after: 0.3,
          long: 0.6,
          notes: [9, 7 + roll() * 2, 3],
          say: "u",
          hit: 0.15,
          fade: 0.35,
          loud: 0.45,
          breath: 0.45,
        },
      ],
    };
  },
  babble(roll) {
    return {
      throat: "plain",
      parts: times(3 + Math.floor(roll() * 4), (i) => {
        const note = roll() * 8 - 5;
        return {
          after: i ? 0.02 + roll() * 0.05 : 0,
          long: 0.09 + roll() * 0.08,
          notes: [note, note + roll() * 5 - 1, note + roll() * 4 - 2],
          say: pick(["ma", "ia", "ua", "mi", "ue", "mo", "ui", "a"], roll),
          hit: 0.02,
          fade: 0.04,
          loud: 0.75 + roll() * 0.25,
          breath: 0.08,
        };
      }),
    };
  },
  coo(roll) {
    const up = 3 + Math.floor(roll() * 3);
    return {
      throat: "soft",
      parts: [
        { long: 0.17, notes: [-1, up - 1], say: "u", hit: 0.04, fade: 0.06, loud: 0.65, breath: 0.05 },
        {
          after: 0.05,
          long: 0.42 + roll() * 0.2,
          notes: [up, up + 3, up + 2, up - 2],
          say: pick(["uou", "uo", "ouu"], roll),
          hit: 0.05,
          fade: 0.24,
          breath: 0.04,
          swing: 0.3,
        },
      ],
    };
  },
  pray(roll) {
    const close = pick([-5, -3, -1], roll);
    const line = (notes, say, after = 0) => ({
      after,
      long: notes.length * 0.3,
      notes,
      stairs: true,
      say,
      hit: 0.12,
      fade: 0.3,
      breath: 0.05,
      swing: 0.2,
    });
    return {
      throat: "soft",
      parts: [
        line([-5, -5, -3, -5], "moaom"),
        line([-5, -3, close - 2, close - 5], pick(["moaum", "muoam"], roll), 0.16),
      ],
    };
  },
  curse(roll) {
    const many = 2 + Math.floor(roll() * 3);
    return {
      throat: "pressed",
      parts: times(many + 1, (i) => ({
        after: i ? 0.035 + roll() * 0.04 : 0,
        long: i === many ? 0.38 : 0.08 + roll() * 0.07,
        notes: i === many ? [-7, -6, -11, -14] : [-6 + roll() * 4, -5 + roll() * 3, -10],
        say: i === many ? "aou" : pick(["ua", "ma", "o", "ue"], roll),
        hit: 0.014,
        fade: i === many ? 0.2 : 0.03,
        loud: i === many ? 0.8 : 0.9,
        breath: 0.16,
        rough: 0.8,
        rate: 29 + roll() * 9,
      })),
    };
  },
};

/** The voice that a body has. It is the same every time. `note`: where it speaks, `small`: how much shorter than a
 * person its mouth is, `clear`: the highest sound that gets out. */
function throat({ family = 0, genes, old = false, young = false }) {
  const { shell = 0, wax = 0, feet = 0, cork = 0, shoot = 0 } = genes ?? {};
  const roll = luck("voice", family);
  return {
    note:
      71.5 - 1.4 * shell - 0.9 * cork + 0.7 * shoot + 0.3 * feet + roll() * 5 - 2.5 + (young ? 5 : 0) - (old ? 4 : 0),
    small:
      1.66 *
      (1 - 0.045 * shell - 0.035 * cork + 0.03 * shoot) *
      (0.94 + roll() * 0.12) *
      (young ? 1.17 : old ? 0.94 : 1),
    clear: 6800 * 0.72 ** shell * 1.1 ** shoot * (old ? 0.8 : 1),
    knock: shell, // a shell rings low, like a nut
    round: cork / 3,
    smooth: wax / 3,
    shine: shoot,
    quick: (1 + 0.09 * feet) * (young ? 1.1 : old ? 0.84 : 1),
    swing: 5.2 + roll() * 2 + (young ? 0.8 : 0), // how fast it trembles when it sings
    old: old ? 1 : 0,
  };
}
/** A crow has a throat of its own: lower and longer. */
const crow = (family = 0) => ({
  ...throat({ family }),
  note: 63 + (luck("crow", family)() * 3 - 1.5),
  small: 1.12,
  clear: 5200,
});

/** A slow line without corners between -1 and 1. */
function drift(roll, rate) {
  const points = times(64, () => roll() * 2 - 1);
  return (t) => {
    const at = t * rate;
    const i = Math.floor(at);
    return blend(points[i % 64], points[(i + 1) % 64], ease(at - i));
  };
}
/** The point `x` (from 0 to 1) of a line that passes by `points`. With `stairs` it stays at each one and slides late. */
function along(points, x, stairs = false) {
  if (points.length === 1) return points[0];
  if (stairs) {
    const at = clamp(x) * points.length;
    const i = Math.min(points.length - 1, Math.floor(at));
    return blend(points[i], points[Math.min(points.length - 1, i + 1)], ease((at - i - 0.72) / 0.28));
  }
  const at = clamp(x) * (points.length - 1);
  const i = Math.min(points.length - 2, Math.floor(at));
  return blend(points[i], points[i + 1], ease(at - i));
}

/** How much a place where the mouth rings changes a sound of `f` Hz, as a power (the peaking filter of the browser). */
function ringing(f, middle, q, a) {
  const w = f / middle;
  const [off, wide] = [(1 - w * w) ** 2, (w / q) ** 2];
  return (off + wide * a * a) / (off + wide / (a * a));
}
/** About how much of the power of a sound of `f` Hz the ear takes (the K curve of BS.1770): more above 2 kHz. */
const ear = (f) => (1 + 1.51 / (1 + (1700 / f) ** 4)) / (1 + (55 / f) ** 4);

/** The voices of the valley. `out` is where they sound, `air` where their echo is made, and `room` how much of it they ask.
 * `song` and `songAir`: the same for who sings. */
export function create(audio, out, { room = 0.8, most = MOST, air: airOut, song: songOut, songAir: songAirOut } = {}) {
  const rate = audio.sampleRate;
  const roll = luck("voice", "air");
  const thin = 1 - Math.exp((-2 * Math.PI * THIN) / rate);
  const air = audio.createBuffer(1, rate * 2, rate);
  const hiss = air.getChannelData(0);
  for (let i = 0, was = 0; i < hiss.length; i++) {
    // Air that blows is thin: nothing of it is low.
    const now = roll() * 2 - 1;
    hiss[i] = now - was;
    was += (now - was) * thin;
  }
  const waves = Object.fromEntries(
    Object.entries(THROATS).map(([name, fade]) => {
      const sines = Float32Array.from({ length: HARMONICS + 1 }, (_, n) => (n ? n ** -fade : 0));
      return [name, audio.createPeriodicWave(new Float32Array(sines.length), sines, { disableNormalization: true })];
    }),
  );
  // The open air is the same for everybody, and for the hand too: mixer.js has it. A page with only the voices has its own.
  const wet = new GainNode(audio, { gain: room });
  const tame = new DynamicsCompressorNode(audio, { threshold: -19, knee: 8, ratio: 5, attack: 0.004, release: 0.2 });
  const level = new GainNode(audio, { gain: 0.5 }); // the compressor makes all louder, and this takes it back
  const own = airOut ?? openAir(audio);
  wet.connect(own);
  if (!airOut) own.connect(out);
  tame.connect(level).connect(out);
  // Who sings is not held by a cry: the song has its own way out, as loud as the one of the cries.
  const chorus = new GainNode(audio, { gain: SONGS_AS_LOUD });
  chorus.connect(songOut ?? out);
  const sungAir = new GainNode(audio, { gain: room });
  sungAir.connect(songAirOut ?? own);
  /** A long and soft echo for who says a poem, made the first time that someone does. */
  let hall = null;
  function wide() {
    if (hall) return hall;
    const far = audio.createBuffer(2, Math.round(rate * HALL.long), rate);
    for (const side of [0, 1]) {
      const wave = far.getChannelData(side);
      let [dark, thinner] = [0, 0];
      let seed = 52 + side * 977; // `luck` is too slow for so many
      for (let n = Math.round(rate * 0.024); n < wave.length; n++) {
        const t = n / wave.length;
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        dark += (seed / 2 ** 31 - 1 - dark) * (0.34 * (1 - t) ** 2 + 0.1);
        thinner += (dark - thinner) * 0.012; // the low part would be mud
        wave[n] = (dark - thinner) * Math.exp(-3.89 * t) * ease((1 - t) * 3) * ease(n / (rate * 0.07));
      }
    }
    const walls_ = new ConvolverNode(audio, { buffer: far, channelCount: 1, channelCountMode: "explicit" });
    walls_.connect(new GainNode(audio, { gain: HALL.loud })).connect(chorus);
    hall = walls_;
    return hall;
  }

  let voices = []; // { from, until, rank, song, loud, end }
  const counts = new Map();
  const rests = new Map(); // when each kind may sound again, for everybody and for each one
  let quiet = -Infinity; // until when nobody is calm or sings
  let peace = -Infinity; // until when nobody else murmurs

  /** A place for one more voice, or false. The lowest and quietest goes away. */
  function place(from, until, rank, loud, song) {
    voices = voices.filter((v) => v.until > audio.currentTime);
    const now = voices.filter((v) => v.from < until && v.until > from);
    if (song && now.filter((v) => v.song).length >= song) return false;
    // Who says a poem says all of it: it is written for so many voices.
    if (now.length < (song > SONG ? Math.max(POEM, most) : most)) return true;
    const least = now.reduce((a, b) => (b.rank < a.rank || (b.rank === a.rank && b.loud < a.loud) ? b : a));
    if (least.rank > rank || (least.rank === rank && least.loud >= loud)) return false;
    least.end();
    return true;
  }

  /** Make one voice say all its parts. It gives how long it lasts. */
  function utter(body, cry, { at, loud, near, feels, dice, rank, id, song = 0, echoes = 0 }) {
    const how = FEELS[feels] ?? FEELS.even;
    const speed = body.quick * how.speed;
    let end = 0;
    const parts = cry.parts.map((p) => {
      const from = end + (p.after ?? 0) / speed;
      end = from + p.long / (p.exact ? 1 : speed);
      const vowels = [...p.say];
      const said = {
        mouth: [0, 1, 2].map((n) => vowels.map((v) => blend(VOWELS[v][n], VOWELS.o[n], body.round * 0.45))),
        open: vowels.map((v) => OPEN[v]),
      };
      return { loud: 1, breath: 0, rough: 0, shake: 0, swing: 0, shut: 0, rate: 60, ...p, from, to: end, ...said };
    });
    if (!place(at, at + end, rank, loud, song)) return 0;

    // The throat moves fast, and the mouth slowly: it has one point for each four of the throat.
    const few = Math.ceil(end / STEP / SLOW) + 1;
    const many = (few - 1) * SLOW + 1;
    const step = end / (many - 1);
    const line = (size) => () => new Float32Array(size);
    const [pitch, tone, breath, rasp, flutter] = times(5, line(many));
    const [low, middle, high, lips, sung, blown] = times(6, line(few));
    const mouth = [low, middle, high];
    const [slow, fast, wobble] = [drift(dice, 3.1), drift(dice, 38), drift(dice, 8.5)];
    const loudest = 10 ** ((loud + how.loud + 0.7) / 20) * near.loud;
    const calm = 1 - 0.7 * body.smooth;
    const dark = 0.5 + 0.5 * clamp(near.loud * 1.4); // the air takes the high part of who is far
    const tremble = how.tremble + body.old * 0.6;
    const q = [4, 5.5, 6].map((v) => v * (1 - 0.35 * body.round));
    const gains = RINGS.map((dB, n) => dB + (n === 2 ? body.shine * 2.5 : 0));
    const tops = gains.map((dB) => 10 ** (dB / 40));
    const shelled = 10 ** ((body.knock * 2.5) / 40);
    const fades = times(HARMONICS, (n) => (n + 1) ** (-2 * THROATS[cry.throat]) / 2);
    let p = 0;
    for (let i = 0; i < many; i++) {
      const t = i * step;
      while (p < parts.length - 1 && t >= parts[p + 1].from) p++;
      const part = parts[p];
      const [since, long] = [t - part.from, part.to - part.from];
      const x = clamp(since / long) ** (part.rush ?? 1);
      let note = along(part.notes, x, part.stairs) * (part.exact ? 1 : how.range);
      const leapt = part.leap ? since - part.leap.at * long : -1;
      if (leapt > 0 && leapt < part.leap.long) note += part.leap.by;
      if (!part.exact) note += how.pitch + slow(t) * 0.35;
      note += fast(t) * (0.06 + part.rough * 0.45) * calm;
      note += wobble(t) * (part.shake + tremble * (part.exact ? 0.25 : 0.5)) * calm;
      note += Math.sin(2 * Math.PI * body.swing * t) * part.swing * ease((since - 0.18) / 0.3);
      pitch[i] = clamp(hertz((part.base ?? body.note) + note), 40, 2100);

      const shape = ease(since / (part.hit * (1 + body.smooth * 0.8))) * ease((part.to - t) / part.fade);
      const size = since < 0 ? 0 : shape * part.loud * (1 + fast(t + 1) * 0.12 * calm);
      const airy = clamp(part.breath + how.breath * (1 - 0.5 * body.smooth) + body.old * 0.06);
      tone[i] = size * Math.sqrt(1 - airy);
      breath[i] = size * Math.sqrt(airy) * (1 - 0.35 * body.smooth);
      rasp[i] = clamp(part.rough * (1 - 0.35 * body.smooth) * ease(since / 0.05)) / 2;
      flutter[i] = part.rate * (1 + slow(t + 5) * 0.14);

      if (i % SLOW) continue;
      const j = i / SLOW;
      for (let n = 0; n < 3; n++) mouth[n][j] = Math.min(along(part.mouth[n], x) * body.small, rate * 0.4);
      // A mouth that sings higher than its first ring opens until they meet: it is what singers do.
      low[j] = Math.max(low[j], pitch[i] * 1.03);
      const open = dark * along(part.open, x) * (1 - part.shut) * (1 - 0.25 * body.round) * (0.55 + 0.45 * shape);
      lips[j] = Math.max(500, pitch[i] * 1.25, body.clear * open);
      // All the bodies are as loud as each other: how loud the ear finds the throat and the breath out of this mouth.
      const passes = (f) => {
        let much = ear(f) / (1 + (f / lips[j]) ** 4);
        for (let n = 0; n < 3; n++) much *= ringing(f, mouth[n][j], q[n], tops[n]);
        return body.knock ? much * ringing(f, 430, 2.5, shelled) : much;
      };
      let [hum, wind] = [0, 0];
      for (let n = 1; n <= HARMONICS && n * pitch[i] < 9000; n++) hum += fades[n - 1] * passes(n * pitch[i]);
      for (let f = 300; f < 9000; f += 600) wind += (passes(f) * 1200) / rate / 3 / (1 + (THIN / f) ** 2);
      const want = loudest * (0.7 + 0.3 * along(part.open, x));
      sung[j] = want / Math.sqrt(hum);
      blown[j] = want / Math.sqrt(wind);
    }
    for (let i = 0; i < many; i++) {
      const [j, x] = [Math.floor(i / SLOW), (i % SLOW) / SLOW];
      tone[i] *= blend(sung[j], sung[j + 1] ?? 0, x);
      breath[i] *= blend(blown[j], blown[j + 1] ?? 0, x);
    }
    const draw = (param, curve) => param.setValueCurveAtTime(curve, at, end);
    // What changes at each block of 128 samples, and not at each sample, costs up to six times less, and sounds the same.
    const thrifty = (node, names) => {
      for (const name of names) if ("automationRate" in node[name]) node[name].automationRate = "k-rate";
      return node;
    };
    const ring = (type, options) =>
      thrifty(new BiquadFilterNode(audio, { type, ...options }), ["frequency", "Q", "gain", "detune"]);
    const tuned = (options) => thrifty(new OscillatorNode(audio, options), ["frequency", "detune"]);
    const voice = tuned({ periodicWave: waves[cry.throat] });
    const blow = new AudioBufferSourceNode(audio, { buffer: air, loop: true });
    const [sound, wind2] = [new GainNode(audio, { gain: 0 }), new GainNode(audio, { gain: 0 })];
    draw(voice.frequency, pitch);
    draw(sound.gain, tone);
    draw(wind2.gain, breath);
    let last = ring("lowpass", { Q: 0 });
    draw(last.frequency, lips);
    voice.connect(sound).connect(last);
    blow.connect(wind2).connect(last);
    for (let n = 0; n < 3; n++) {
      const filter = ring("peaking", { Q: q[n], gain: gains[n] });
      draw(filter.frequency, mouth[n]);
      last = last.connect(filter);
    }
    if (body.knock) last = last.connect(ring("peaking", { frequency: 430, Q: 2.5, gain: body.knock * 2.5 }));
    const sources = [voice, blow];
    if (parts.some((p) => p.rough)) {
      const beat = tuned({ type: "triangle" });
      const deep = new GainNode(audio, { gain: 0 });
      const shaken = new GainNode(audio, { gain: 1 });
      draw(beat.frequency, flutter);
      draw(deep.gain, rasp);
      draw(
        shaken.gain,
        rasp.map((v) => 1 - v),
      );
      beat.connect(deep).connect(shaken.gain);
      deep.connect(new GainNode(audio, { gain: 90 })).connect(voice.detune); // what is rough in a throat is its pitch too
      last = last.connect(shaken);
      sources.push(beat);
    }
    const door = new GainNode(audio);
    const side = new StereoPannerNode(audio, { pan: clamp(near.pan, -1, 1) * 0.8 });
    const far = new GainNode(audio, { gain: 0.35 + 0.65 * (1 - near.loud) });
    last
      .connect(door)
      .connect(side)
      .connect(song ? chorus : tame);
    side.connect(far).connect(song ? sungAir : wet);
    const away = new GainNode(audio, { gain: echoes });
    if (echoes) side.connect(away).connect(wide());
    for (const s of sources) {
      if (s === blow) s.start(at, dice() * 1.5);
      else s.start(at);
      s.stop(at + end + 0.01);
    }
    voice.onended = () => {
      for (const node of [door, side, far, away]) node.disconnect();
    };
    voices.push({
      from: at,
      until: at + end,
      rank,
      id,
      song,
      loud: near.loud,
      end(when = audio.currentTime) {
        this.until = Math.max(when, audio.currentTime);
        door.gain.setTargetAtTime(0, this.until, 0.03);
        for (const s of sources) s.stop(this.until + 0.2);
      },
    });
    return end;
  }

  const ready = () => audio.state === "running" || "startRendering" in audio;
  const placed = (near) => ({ pan: near?.pan ?? 0, loud: clamp(near?.loud ?? 1) });

  return {
    /** Someone cries. It gives how many seconds it lasts, or 0 when it is not heard: too far, too soon after the last one,
     * or too many at once. `free`: without the rests, to hear them one by one. */
    call(kind, who, at = audio.currentTime, { free = false } = {}) {
      const { loud, rank, rest, hush = 0 } = KINDS[kind];
      const near = placed(who.near);
      const start = Math.max(at, audio.currentTime);
      if (!ready() || near.loud < 0.02) return 0;
      const [own, all] = [`${kind} ${who.family}`, kind];
      if (!free && (start < (rests.get(own) ?? 0) || start < (rests.get(all) ?? 0))) return 0;
      if (!free && rank < 2 && start < Math.max(quiet, peace)) return 0;
      // Each one has one throat: a worse cry cuts what it was saying, and a lesser one waits.
      const id = kind === "caw" ? `crow ${who.family}` : who.family;
      const mine = voices.filter((v) => v.id === id && v.until > start);
      if (mine.some((v) => v.rank > rank)) return 0;
      for (const v of mine) v.end(start);

      const count = counts.get(own) ?? 0;
      counts.set(own, count + 1);
      const dice = luck("cry", kind, who.family, count);
      const cry = CRIES[kind](dice);
      let [when, down] = [start, 0];
      if (kind === "panic") {
        // A crowd does not scream at once: who is far hears of it later. Each one more is softer and less rough.
        const crowd = voices.filter((v) => v.panic && v.until > start - 0.2).length;
        when += crowd * 0.09 + (1 - near.loud) * 0.5 + dice() * 0.08;
        down = -10 * Math.log10(1 + crowd * 0.75);
        for (const p of cry.parts) p.rough *= Math.max(0.4, 1 - crowd * 0.12);
        if (crowd > 2) cry.parts.length = Math.min(2, cry.parts.length);
      }
      if (hush) for (const v of voices) if (v.rank < 2 && v.until > start) v.end(start);
      const body = kind === "caw" ? crow(who.family) : throat(who);
      const long = utter(body, cry, { at: when, loud: loud + down, near, feels: who.feels, dice, rank, id });
      if (!long) return 0;
      voices.at(-1).panic = kind === "panic";
      if (hush) quiet = Math.max(quiet, when + long + hush);
      if (rank < 2) peace = when + long + blend(...PEACE, dice());
      rests.set(own, when + long + rest[0]);
      rests.set(all, start + rest[1]);
      return when - start + long;
    },
    /** One note of a song: `note` in MIDI, `long` in seconds, `loud` from 0 to 1. It gives how long it lasts, or 0. A poem
     * asks for more: `hit` and `fade` are how long it takes to come and to go, `begins` the sound that opens the mouth, and
     * `hall` (0 to 1) how much of the valley answers. While there is a `hall` nobody murmurs. */
    sing(who, { note, long = 0.5, vowel = "a", loud = 1, at = audio.currentTime, hit, fade, begins = "", hall = 0 }) {
      const near = placed(who.near);
      const start = Math.max(at, audio.currentTime);
      if (!ready() || near.loud * loud < 0.02 || start < quiet) return 0;
      const own = `sing ${who.family}`;
      const count = counts.get(own) ?? 0;
      counts.set(own, count + 1);
      const part = {
        exact: true,
        base: note,
        long: Math.max(0.08, long),
        notes: long > 0.2 ? [-0.5, 0, 0, 0, 0, 0, 0, 0] : [0],
        // The mouth opens in about a tenth of a second, however long the note is.
        say: begins + vowel.repeat(begins ? Math.min(14, Math.max(2, Math.round(long / 0.11))) : 1),
        hit: Math.min(hit ?? 0.045, long / (hit ? 2 : 3)),
        fade: Math.min(fade ?? 0.16, long / (fade ? 1.6 : 2.5)),
        breath: vowel === "m" || vowel === "u" ? 0.012 : 0.03,
        swing: 0.22,
      };
      const lasts = utter(
        throat(who),
        { throat: vowel === "m" || vowel === "u" ? "soft" : "plain", parts: [part] },
        {
          at: start,
          loud: SUNG.loud + 20 * Math.log10(loud),
          near,
          feels: who.feels,
          dice: luck(own, count),
          rank: SUNG.rank,
          id: who.family,
          song: hall ? Number.POSITIVE_INFINITY : SONG,
          echoes: hall,
        },
      );
      if (lasts && hall) peace = Math.max(peace, start + lasts + CALM);
      return lasts;
    },
    /** Everyone goes quiet now, or only one of them: who dies says no more. */
    stop(family = null) {
      for (const v of voices) if (family === null || v.id === family) v.end();
    },
    /** How many sound at this moment. */
    get many() {
      return voices.filter((v) => v.from <= audio.currentTime && v.until > audio.currentTime).length;
    },
  };
}

/** How a voice at a point of the screen (or out of it) is heard: in the middle it is near, at the edge it is half. */
export function hearing(x, y, wide, high) {
  const [across, down] = [(x / wide) * 2 - 1, (y / high) * 2 - 1];
  return { pan: clamp(across, -1, 1), loud: 1 / (1 + across ** 2 + down ** 2) };
}
/**
 * What someone who is calm may sound like now, or null. Nothing here invents a feeling: each sound is what the kernel or
 * the memory of deeds already says. `belief`: what they think of the player. `together`: someone else is beside them.
 */
export function murmur({ feels = "even", belief = "unaware", old = false, young = false, together = false }, roll) {
  if (feels === "dead") return null;
  if (feels === "asleep") return "snore";
  if (belief === "hates") return roll() < 0.5 ? "curse" : "sigh";
  if (feels === "low" || feels === "remembers") return "sigh";
  if (belief === "worships" && roll() < 0.4) return "pray";
  if (young && roll() < 0.6) return "babble";
  if (feels === "fine" && roll() < 0.35) return "laugh";
  if (together && roll() < 0.5) return "coo";
  return old && roll() < 0.3 ? "sigh" : "hum";
}
