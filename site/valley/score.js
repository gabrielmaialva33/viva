// The music and the weather of the valley: they tell how the valley sees its god. Loved, the instruments come one by one.
// Feared, they go away one by one, until there is a drone and a heart. Under the crow there is another song. After a
// violent death there is silence first. The songs are files (score/*.ogg), and the weather is made here while it plays.
// Every song is at 84 beats a minute in D, on one grid of bars that begins at `from`, so the choir can sing over it.
import { luck } from "../assets/village/luck.js";

export const BEAT = 60 / 84;
export const BAR = 4 * BEAT;
const PAD = 0.5; // each file has this much of its other end before and after the loop (music/loop.py)
const STEP = 0.1; // seconds between two looks at the valley
const AHEAD = 0.3; // how long before a bar it is decided what happens in it

/** The songs: how many bars the files have, how many bars one turn of the song has, and how loud each layer is. */
const SONGS = {
  day: { bars: 16, turn: 16, turns: [1, 2], layers: { ground: 0.5, kalimba: 0.62, flute: 0.34, night: 0.55 } },
  dread: { bars: 12, turn: 16, turns: [1, 2], layers: { dread: 0.42 } },
  crow: { bars: 8, turn: 8, turns: null, layers: { crow: 0.85 } },
  lament: { bars: 16, turn: 16, turns: [1, 1], layers: { lament: 0.62 } },
};
/** The layers of the day do not all enter together. Three ways to open, in turns: the bar in which each one enters. */
const ENTERS = [
  { ground: 0, night: 0, kalimba: 4, flute: 2 },
  { kalimba: 0, night: 0, ground: 4, flute: 8 },
  { ground: 0, night: 0, flute: 0, kalimba: 8 },
];
const DREAD_ENTERS = 4; // first only the drone and the heart
/** Trust goes from -1 (everybody hates) to 1 (everybody worships). Below its number, an instrument goes away. */
const NEEDS = { flute: 0.12, kalimba: -0.12, ground: -0.35 };
const DRONE = [-0.05, -0.4]; // where the drone begins, and where it is whole
const HEART = [-0.2, -0.5];
const RACING = -0.75; // from here on the heart beats on every beat
const WAVERS = 0.04; // trust must pass its number by this much, so nothing comes and goes
const TRUST_SLOW = 3; // seconds
const NIGHT_SLOW = 2;

/** Silence. The pause after a song is this part of how long it was, so about a third of the time has no music. */
const PAUSE = [0.45, 0.65];
const LONGEST = 42; // seconds
const FEAR_WAITS = 5; // fear does not wait for the end of a pause
const FIRST_PAUSE = 4;
const HUSH_ONE = 5; // after one violent death
const HUSH_MANY = 11; // after a massacre
const MASSACRE = { dead: 3, part: 0.25, within: 12 }; // so many, or this part of them (and 2 at least), in these seconds
const MOURN_AGAIN = 150; // one death does not bring a lament sooner than this after the last one
const AFTER_CROW = 3;
const LOADS = 6; // the files of the next song are asked for so long before it
const CROWS_FROM = 2; // crows come from this season on: their song is asked for in time
const CUT = 0.25; // how fast the music stops when someone dies
const HOLDS = 0.3; // how much of the weather is left while the valley holds its breath

/** Room for the choir: where it is this loud, this layer is gone. At `full` the song ends, and a pedal of D and A stays. */
const ROOM = { ground: 0.75, kalimba: 0.5, flute: 0.45, night: 0.6, dread: 0.7, crow: 2, lament: 0.6 };
const CHOIR = { full: 0.75, after: 5, pedal: 0.5 };
const PEDAL = 0.036;
const DRONES = 0.06;
const HEARTS = 0.22;
const HUNT = 0.6; // a crow is in the sky for this long before its song
const PAUSED = { music: 0.5, world: 0.35, tone: 750 };
const OPEN = 18000; // the tone of the music when nothing covers it
const UNDER_STORM = 0.6;
const FROM_NEAR = { music: -0.15, world: 0.35 }; // from near, more of the valley and less music

/** The weather: what it is made of, the filter, how much it comes and goes and how slowly, and how loud it is at most. */
const BEDS = {
  wind: { of: "air", filter: ["bandpass", 300, 0.5], sways: [0.65, 0.071], loud: 0.11 },
  whistle: { of: "air", filter: ["bandpass", 640, 7], sways: [0.8, 0.113], loud: 0.22 },
  leaves: { of: "hiss", filter: ["bandpass", 4200, 0.6], sways: [0.7, 0.19], loud: 0.018 },
  rain: { of: "hiss", filter: ["bandpass", 2100, 0.45], sways: [0.12, 0.09], loud: 0.035 },
  drops: { of: "drops", filter: ["highpass", 180, 0.5], sways: [0.25, 0.07], loud: 0.45 },
  rumble: { of: "air", filter: ["lowpass", 170, 0.5], sways: [0.5, 0.13], loud: 0.16 },
  river: { of: "brook", filter: ["lowpass", 2600, 0.5], sways: [0.15, 0.17], loud: 0.5 },
  crickets: { of: "crickets", filter: ["highpass", 2000, 0.5], sways: [0.4, 0.05], loud: 0.17 },
  roar: { of: "air", filter: ["lowpass", 420, 0.5], sways: [0.35, 0.9], loud: 0.16 },
  crackle: { of: "crackle", filter: ["highpass", 700, 0.5], sways: [0, 0.1], loud: 0.5 },
};
/** By season, from spring: wind, whistle, leaves and crickets. */
const SEASONS = [
  { wind: 0.5, whistle: 0, leaves: 0.55, crickets: 0.5 },
  { wind: 0.3, whistle: 0, leaves: 0.45, crickets: 1 },
  { wind: 0.85, whistle: 0.3, leaves: 1, crickets: 0.3 },
  { wind: 1, whistle: 1, leaves: 0, crickets: 0 },
];
const MANY_CLOUDS = 2; // with so many clouds raining, the rain is whole
const MANY_FIRES = 8;
/** The light of a storm comes once in `every` seconds (stage.js), and the thunder some time after it. */
const THUNDER = { every: 6.5, after: [0.35, 1.5], loud: 1.1, skips: 0.25 };
const WINGS = { strokes: [4, 7], apart: 0.17, rests: [0.9, 2.2], loud: 1.3 };
const LONG = { air: 7, hiss: 5, drops: 11, brook: 7, crickets: 8, crackle: 9 }; // seconds of each noise before it repeats

const clamp = (x, least = 0, most = 1) => Math.min(most, Math.max(least, x));
const between = ([least, most], roll) => least + (most - least) * roll();
/** How far `x` is from the first number to the second. */
const along = ([from, to], x) => clamp((x - from) / (to - from));

/** The sound has its own thread, and goes on while the page draws: what is asked for this very moment comes late, and jumps. */
const SOON = 0.05;
/** A volume that knows where it is, so a new fade goes on from the middle of the last one without a click. */
export function fader(param, clock) {
  let [from, to, start, end] = [0, 0, 0, 0];
  const at = (t) => (t >= end ? to : t <= start ? from : from + ((to - from) * (t - start)) / (end - start));
  param.value = 0;
  param.setValueAtTime(0, 0);
  return {
    at,
    get to() {
      return to;
    },
    get end() {
      return end;
    },
    move(level, asked, long) {
      if (Math.abs(level - to) < 0.004 && (level > 0 || to === 0)) return;
      // It begins a little later, and ends when it was asked to: who stops a song counts on it.
      const t = Math.max(asked, clock.currentTime + SOON);
      const ends = Math.max(asked + long, t + 0.01);
      const was = at(t);
      param.cancelScheduledValues(t);
      param.linearRampToValueAtTime(was, t);
      param.linearRampToValueAtTime(level, ends);
      [from, to, start, end] = [was, level, t, ends];
    },
  };
}

/** Noises of a few seconds that repeat without a join: what begins near the end goes on at the beginning. */
const NOISES = {
  hiss(wave, _, roll) {
    for (let i = 0; i < wave.length; i++) wave[i] = roll() * 2 - 1;
  },
  /** Wind has more low than high: three slow followers of the same noise. */
  air(wave, rate, roll) {
    const join = Math.round(rate * 0.4);
    const first = new Float32Array(join);
    let [a, b, c] = [0, 0, 0];
    for (let i = -join; i < wave.length; i++) {
      const now = roll() * 2 - 1;
      a += (now - a) * 0.5;
      b += (now - b) * 0.09;
      c += (now - c) * 0.012;
      const x = a * 0.25 + b * 0.8 + c * 2.4;
      if (i < 0) first[i + join] = x;
      else wave[i] = x;
    }
    for (let i = 0; i < join; i++) {
      const k = i / join;
      const at = wave.length - join + i;
      wave[at] = wave[at] * Math.sqrt(1 - k) + first[i] * Math.sqrt(k);
    }
  },
  /** Rain on earth and puddles: dull pats that are no note, and now and then a low round drop. */
  drops(wave, rate, roll) {
    // Noise without its highs, from dull to less dull. The pats are pieces of it: to make each one anew is slow on a phone.
    const soils = [0.06, 0.1, 0.15].map((soft) => {
      let low = 0;
      return Float32Array.from({ length: 8192 }, () => {
        low += (roll() * 2 - 1 - low) * soft;
        return low / Math.sqrt(soft);
      });
    });
    for (let n = 0; n < (wave.length / rate) * 80; n++) {
      const soil = soils[Math.floor(roll() * soils.length)];
      const from = Math.floor(roll() * soil.length);
      ring(
        wave,
        roll() * wave.length,
        rate * (0.002 + 0.004 * roll()),
        0.05 + 0.25 * roll() ** 3,
        (i) => soil[(from + i) % 8192],
      );
    }
    for (let n = 0; n < (wave.length / rate) * 5; n++) {
      const tone = (2 * Math.PI * (320 + 480 * roll())) / rate;
      const long = rate * (0.01 + 0.012 * roll());
      ring(wave, roll() * wave.length, long, 0.02 + 0.04 * roll(), (i) => Math.sin(tone * i * (1 + (0.1 * i) / long)));
    }
  },
  /** A river is many bubbles: each one is a short note that goes up. */
  brook(wave, rate, roll) {
    for (let n = 0; n < (wave.length / rate) * 55; n++) {
      const tone = (2 * Math.PI * (260 + 900 * roll() ** 1.6)) / rate;
      const rise = (0.2 + roll()) / (rate * 0.09);
      const long = rate * (0.012 + 0.03 * roll());
      ring(wave, roll() * wave.length, long, 0.03 + 0.12 * roll() ** 3, (i) =>
        Math.sin(tone * i * (1 + rise * i * 0.5)),
      );
    }
  },
  crickets(wave, rate, roll, side) {
    const [tone, every] = side ? [4480, 1.0] : [4050, 0.8];
    for (let chirp = 0; chirp * every < wave.length / rate - 0.01; chirp++) {
      const loud = 0.25 + 0.25 * roll();
      if (roll() < 0.18) continue;
      for (let i = 0; i < 3; i++)
        ring(wave, (chirp * every + 0.1 * side + i * 0.042) * rate, rate * 0.008, loud, (j) =>
          Math.sin((2 * Math.PI * tone * j) / rate),
        );
    }
  },
  crackle(wave, rate, roll) {
    for (let n = 0; n < (wave.length / rate) * 13; n++)
      ring(
        wave,
        roll() * wave.length,
        rate * (0.0006 + 0.003 * roll() ** 2),
        0.04 + 0.6 * roll() ** 6,
        () => roll() * 2 - 1,
      );
  },
};
/** Something struck at `start` that dies away in about three times `long`. Both are in samples. */
function ring(wave, start, long, loud, sound) {
  const first = Math.floor(start);
  const soft = long * 0.25;
  for (let i = 0; i < long * 5; i++)
    wave[(first + i) % wave.length] += loud * Math.min(1, i / soft) * Math.exp(-i / long) * sound(i);
}

/**
 * `audio` is the AudioContext, already started by a press, and `out` is where this sounds. Call `update(view)` on each
 * frame. `world` is where the weather sounds, if it is not the same place. What is not in the view counts as nothing:
 * now: the seconds that the picture uses, for the light of the storm. season: 0 to 3, from spring. night: 0 to 1.
 * rain: how many clouds rain. storm: true while the big one rains. fires: how many tiles burn.
 * water: 0 to 1, how near the river is to the middle of the screen. near: 0 to 1, how near the eye is.
 * crows: how many crows hunt. people, worship, hate: how many live, and how many of them worship and hate.
 * dead: real seconds since the last violent death. choir: 0 to 1, how much of the sound is the choir's now. paused.
 */
export function create(audio, out, { files = new URL("score/", import.meta.url).href, world: outside = out } = {}) {
  const roll = luck("score", "valley");
  const offline = "startRendering" in audio;
  const from = audio.currentTime;
  const gain = (value, to) => {
    const node = new GainNode(audio, { gain: value });
    node.connect(to);
    return node;
  };
  const master = gain(0, out);
  const volume = fader(master.gain, audio);
  const sky = gain(0, outside);
  const skyVolume = fader(sky.gain, audio);
  // Always two channels: when the last instrument leaves and only the drone is there, which has one, the filter would begin
  // again from nothing, and that is a click.
  const two = { channelCount: 2, channelCountMode: "explicit" };
  const tone = new BiquadFilterNode(audio, { type: "lowpass", frequency: OPEN, Q: 0.3, ...two });
  tone.connect(master);
  const music = gain(0, tone);
  const musicLevel = fader(music.gain, audio);
  const world = gain(0, sky);
  const worldLevel = fader(world.gain, audio);

  // The files: each one is asked for when it is needed. Here: a buffer, null while it comes, or false if it never will.
  const buffers = new Map();
  function load(name) {
    if (!buffers.has(name)) {
      buffers.set(name, null);
      const found = fetch(`${files}${name}.ogg`)
        .then((answer) => (answer.ok ? answer.arrayBuffer() : Promise.reject(new Error(answer.status))))
        .then((data) => audio.decodeAudioData(data))
        .then((buffer) => buffers.set(name, buffer))
        .catch((error) => {
          buffers.set(name, false);
          console.warn(`The valley has no ${name}.ogg: ${error.message}`);
        });
      loading.set(name, found);
    }
    return buffers.get(name);
  }
  const loading = new Map();

  // What it makes of the valley.
  let trust = 0;
  let night = 0;
  let choir = 0;
  let looked = from;
  let next = from; // when it looks again
  let crowd = []; // [when, how many lived]
  let dead = Number.POSITIVE_INFINITY;
  let quiet = 0; // silence until this time
  let grief = false;
  let mourned = Number.NEGATIVE_INFINITY;
  let hunted = null; // since when
  const lit = { flute: false, kalimba: true, ground: true };

  // The song that plays: { name, zero (the bar where it begins), bar (the last one decided), last, layers, over }.
  let song = null;
  let rest = from + FIRST_PAUSE;
  let turns = 0;
  let wanted = null;
  const gone = []; // songs that fade away

  const barAfter = (t) => Math.ceil((t - from) / BAR - 1e-6);
  function begin(name, at) {
    const { turn, turns: many, layers } = SONGS[name];
    const last = many ? turn * (many[0] + Math.floor(roll() * (many[1] - many[0] + 1))) : Number.POSITIVE_INFINITY;
    const zero = from + Math.floor((at - from) / BAR + 1e-6) * BAR;
    song = { name, at, zero, bar: -1, last, turns, layers: new Map(), over: null };
    turns += name === "day" ? 1 : 0;
    for (const layer of Object.keys(layers)) song.layers.set(layer, { source: null, level: null, node: null });
  }
  /** From `at` on, this layer is this loud. It always sounds where it would be if it had played since the first bar. */
  function play(one, name, level, at, long) {
    const layer = one.layers.get(name);
    if (level > 0 && !layer.source) {
      const buffer = load(name);
      if (!buffer) return;
      const { bars } = SONGS[one.name];
      layer.node = gain(0, music);
      layer.level = fader(layer.node.gain, audio);
      layer.source = new AudioBufferSourceNode(audio, {
        buffer,
        loop: one.name !== "lament",
        loopStart: PAD,
        loopEnd: PAD + bars * BAR,
      });
      layer.source.connect(layer.node);
      const begins = Math.max(at, audio.currentTime + 0.01);
      layer.source.start(begins, PAD + ((begins - one.zero) % (bars * BAR)));
    }
    layer.level?.move(level, Math.max(at, audio.currentTime), long);
  }
  function drop(layer) {
    layer.source?.stop();
    layer.node?.disconnect();
    Object.assign(layer, { source: null, node: null, level: null });
  }
  /** The song goes away, in `long` seconds from `at`. */
  function leave(at, long) {
    for (const name of song.layers.keys()) play(song, name, 0, at, long);
    gone.push({ layers: song.layers, over: at + long });
    song = null;
  }

  /** How loud each layer is in the bar `n` of the song. */
  function part(one, name, n) {
    const room = clamp(1 - choir / ROOM[name]);
    const loud = SONGS[one.name].layers[name] * room;
    if (one.name === "dread") return n % SONGS.dread.turn >= DREAD_ENTERS ? loud : 0;
    if (one.name !== "day") return loud;
    // Only the first bars of a song have few instruments: after that they are all there.
    if (n < ENTERS[one.turns % ENTERS.length][name]) return 0;
    if (name === "night") return lit.kalimba ? loud * night : 0;
    return lit[name] ? loud * (name === "ground" ? 1 - 0.45 * night : 1 - night) : 0;
  }
  function decide(now) {
    if (!song || song.over !== null) return;
    const bar = Math.round((from + barAfter(now) * BAR - song.zero) / BAR);
    const at = song.zero + bar * BAR;
    if (at - now > AHEAD || bar <= song.bar) return;
    song.bar = bar;
    // The last bar of the last turn: the loop would begin again, so everything fades over it.
    if (bar >= song.last - 1) {
      for (const name of song.layers.keys()) play(song, name, 0, at, BAR * 0.95);
      song.over = at + BAR;
      return;
    }
    for (const [name, layer] of song.layers) {
      const level = part(song, name, bar);
      const rises = level > (layer.level?.to ?? 0);
      play(song, name, level, at, rises && !layer.level?.to ? BEAT / 4 : BAR);
    }
  }

  /** What the valley asks for now. */
  function wish(now, people) {
    if (now < quiet || people === 0) return null;
    if (hunted !== null && now - hunted > HUNT) return "crow";
    if (choir > CHOIR.full) return null;
    if (grief) return "lament";
    return lit.ground ? "day" : "dread";
  }
  function songs(now, people) {
    for (const one of gone.filter((g) => g.over < now)) {
      for (const layer of one.layers.values()) drop(layer);
      gone.splice(gone.indexOf(one), 1);
    }
    if (song?.over && now >= song.over) {
      const long = song.over - song.at;
      if (song.name === "lament") grief = false;
      rest = song.over + Math.min(LONGEST, long * between(PAUSE, roll));
      leave(now, 0.02);
    }
    const wants = wish(now, people);
    if (wants === "dread" && wanted === "day") rest = Math.min(rest, now + FEAR_WAITS);
    wanted = wants;
    if (choir > CHOIR.full) rest = Math.max(rest, now + CHOIR.after);
    if (song && song.name !== wants) {
      const beat = from + Math.ceil((now + 0.05 - from) / BEAT) * BEAT;
      if (now < quiet || people === 0) leave(now, CUT);
      else if (wants === "crow") leave(beat, BEAT);
      else if (song.name === "crow") {
        leave(from + barAfter(now + 0.05) * BAR, BAR);
        rest = now + BAR + AFTER_CROW;
      } else if (wants === null) leave(from + barAfter(now + 0.05) * BAR, BAR);
      else if (song.over === null) {
        // Between love and fear the new song comes in under the old one, on the same bar.
        const at = from + barAfter(now + 0.05) * BAR;
        leave(at, BAR * 2);
        begin(wants, at);
      }
    }
    const hurries = wants === "crow" || wants === "lament";
    if (!song && wants && (hurries || now >= rest - LOADS)) {
      const names = Object.keys(SONGS[wants].layers).filter(
        (name) => lit[name] !== false && (name !== "night" || night > 0.1),
      );
      for (const name of names) load(name);
      // It waits for its files, but not for a file that never comes: fear has a drone and a heart without them.
      const ready = names.some((name) => buffers.get(name)) || names.every((name) => buffers.get(name) === false);
      if (ready && (hurries || now >= rest)) {
        if (wants === "crow") {
          const beat = from + Math.ceil((now + 0.05 - from) / BEAT) * BEAT;
          begin(wants, beat);
          play(song, "crow", SONGS.crow.layers.crow, beat, 0.03);
        } else begin(wants, from + barAfter(now + 0.05) * BAR);
      }
    }
    decide(now);
  }

  // The drone (also the pedal under the choir) and the heart are made here, so fear is heard even without files.
  let hum = null;
  let beaten = from;
  function drone(level, at, long) {
    if (!hum) {
      if (!level) return;
      const node = gain(0, music);
      const dark = new BiquadFilterNode(audio, { type: "lowpass", frequency: 620, Q: 0.4 });
      dark.connect(node);
      // D and A, without a third. The two lowest beat against each other slowly.
      const tones = [
        ["triangle", 73.42, 0.6],
        ["triangle", 73.55, 0.25],
        ["triangle", 110.0, 0.4],
        ["sawtooth", 146.9, 0.12],
        ["sine", 220.1, 0.16],
        // For a phone: the same D and A, two octaves up, and soft. Without them fear has no sound there.
        ["triangle", 293.9, 0.13],
        ["sine", 440.3, 0.06],
      ].map(([type, frequency, loud]) => {
        const voice = new OscillatorNode(audio, { type, frequency });
        voice.connect(gain(loud, dark));
        voice.start();
        return voice;
      });
      hum = { node, tones, level: fader(node.gain, audio) };
    }
    hum.level.move(level, at, long);
    if (level || hum.level.to || at < hum.level.end + 1) return;
    for (const voice of hum.tones) voice.stop();
    hum.node.disconnect();
    hum = null;
  }
  function thump(at, loud, high) {
    for (const [times, much] of [
      [1, 1],
      // A small speaker has no lows. From these, which a skin has too, the ear finds the low one again.
      [3.05, 0.3],
      [5.2, 0.17],
    ]) {
      const skin = new OscillatorNode(audio, { frequency: high * times });
      skin.frequency.setValueAtTime(high * times, at);
      skin.frequency.exponentialRampToValueAtTime(high * times * 0.55, at + 0.12);
      const shape = gain(0, music);
      shape.gain.setValueAtTime(0, at);
      shape.gain.linearRampToValueAtTime(loud * much, at + 0.012);
      shape.gain.exponentialRampToValueAtTime(0.0005, at + 0.26);
      skin.connect(shape);
      skin.start(at);
      skin.stop(at + 0.3);
      skin.onended = () => shape.disconnect();
    }
  }
  function fear(now, people) {
    const still = now < quiet || people === 0 || song?.name === "crow";
    const plays = song && song.over === null && (song.name === "day" || song.name === "dread");
    const pedal = choir > CHOIR.pedal ? PEDAL * along([CHOIR.pedal, CHOIR.full], choir) : 0;
    const level = still ? 0 : Math.max(plays && !pedal ? DRONES * along(DRONE, trust) : 0, pedal);
    if (Math.abs(level - (hum?.level.to ?? 0)) > 0.02 || (level === 0 && hum))
      drone(level, now + 0.02, now < quiet ? CUT : level ? 1.5 : BAR);
    const loud = still || !plays || pedal ? 0 : HEARTS * along(HEART, trust);
    const every = trust < RACING ? BEAT : 2 * BEAT;
    if (beaten < now) beaten = now;
    for (;;) {
      const at = from + Math.ceil((beaten - from) / every + 1e-6) * every;
      if (at > now + AHEAD) break;
      beaten = at + 0.01;
      if (loud < 0.02) continue;
      thump(at, loud, 88);
      thump(at + 0.24, loud * 0.6, 72);
    }
  }

  // The weather.
  const noises = new Map(); // name → { buffer, sides: how many of its sides are made }
  let made = 0; // one side of one noise at a time: a slow phone must not stop for them
  function noise(name) {
    const rate = audio.sampleRate;
    if (!noises.has(name)) {
      const sides = name === "crickets" || name === "drops" ? 2 : 1;
      noises.set(name, { buffer: audio.createBuffer(sides, Math.round(LONG[name] * rate), rate), sides: 0 });
    }
    const one = noises.get(name);
    if (one.sides < one.buffer.numberOfChannels && made === 0) {
      made += 1;
      NOISES[name](one.buffer.getChannelData(one.sides), rate, luck("score", name, one.sides), one.sides);
      one.sides += 1;
    }
    return one.sides === one.buffer.numberOfChannels ? one.buffer : undefined;
  }
  const beds = new Map();
  function bed(name, level, now, long = 0.8) {
    const { of, filter, sways, loud } = BEDS[name];
    let one = beds.get(name);
    if (!one) {
      if (level < 0.01) return;
      const buffer = noise(of);
      if (!buffer) return;
      const source = new AudioBufferSourceNode(audio, { buffer, loop: true });
      const node = gain(0, world);
      const sway = gain(1 - sways[0] / 2, node);
      const [type, frequency, Q] = filter;
      source.connect(new BiquadFilterNode(audio, { type, frequency, Q })).connect(sway);
      const slow = new OscillatorNode(audio, { frequency: sways[1] });
      slow.connect(gain(sways[0] / 2, sway.gain));
      slow.start();
      source.start(now, roll() * LONG[of]);
      one = { node, stop: () => [source, slow].forEach((s) => s.stop()), level: fader(node.gain, audio) };
      beds.set(name, one);
    }
    const to = Math.round(level * 25) / 25;
    one.level.move(to * loud, now, long);
    if (to > 0 || now < one.level.end + 0.5) return;
    one.stop();
    one.node.disconnect();
    beds.delete(name);
  }
  /** A gust of noise: where its band goes, how loud, when and for how long. */
  function gust(at, { band, loud, rise, fall, pan = 0, Q = 0.7, type = "bandpass" }) {
    const buffer = noise(type === "highpass" ? "hiss" : "air");
    if (!buffer) return;
    const source = new AudioBufferSourceNode(audio, { buffer });
    const filter = new BiquadFilterNode(audio, { type, frequency: band[0], Q });
    filter.frequency.setValueAtTime(band[0], at);
    filter.frequency.exponentialRampToValueAtTime(band[1], at + rise + fall);
    const side = new StereoPannerNode(audio, { pan });
    side.connect(world);
    const shape = gain(0, side);
    shape.gain.setValueAtTime(0, at);
    shape.gain.linearRampToValueAtTime(loud, at + rise);
    shape.gain.exponentialRampToValueAtTime(0.0005, at + rise + fall);
    source.connect(filter).connect(shape);
    source.start(at, roll() * 2, rise + fall + 0.05);
    source.onended = () => side.disconnect();
  }
  let flash = null;
  let flaps = 0;
  function weather(now, view) {
    made = 0;
    const { rain = 0, fires = 0, water = 0, storm = false, crows = 0 } = view;
    const year = SEASONS[(view.season ?? 0) % 4];
    const wet = clamp(rain / MANY_CLOUDS);
    bed("wind", Math.max(year.wind, storm ? 1 : 0), now, 1.5);
    bed("whistle", Math.max(year.whistle, storm ? 0.8 : 0), now, 1.5);
    bed("leaves", clamp(year.leaves * (storm ? 1.5 : 1)), now, 1.5);
    bed("rain", storm ? 1.8 : wet * 0.65, now); // a storm is more than many clouds
    bed("drops", storm ? 1.4 : wet * 0.8, now);
    bed("rumble", storm ? 1 : 0, now, 2);
    bed("river", clamp(water) ** 1.5, now);
    bed("crickets", year.crickets * along([0.35, 0.8], view.night ?? 0) * (1 - wet) * (storm ? 0 : 1), now, 1.5);
    bed("roar", clamp(fires / MANY_FIRES) ** 0.6, now, 0.5);
    bed("crackle", clamp(fires / MANY_FIRES) ** 0.5, now, 0.3);

    const light = storm && !view.paused ? Math.floor((view.now ?? now) / THUNDER.every) : null;
    if (light !== null && light !== flash && roll() > THUNDER.skips) {
      const after = between(THUNDER.after, roll);
      const loud = THUNDER.loud * (1.2 - after / 2);
      const pan = roll() * 1.2 - 0.6;
      if (after < 0.8)
        gust(now + after, { band: [3000, 900], loud: loud * 0.12, rise: 0.01, fall: 0.3, pan, type: "highpass" });
      gust(now + after, { band: [420, 90], loud: loud * 2, rise: 0.04, fall: 2.6, pan });
      for (let i = 1; i < 4; i++)
        gust(now + after + i * (0.35 + 0.3 * roll()), {
          band: [200, 60],
          loud: loud * 1.6,
          rise: 0.15,
          fall: 1.9,
          pan: -pan,
        });
    }
    flash = light;

    if (crows > 0 && !view.paused && now >= quiet && now > flaps) {
      const many = Math.round(between(WINGS.strokes, roll));
      const pan = roll() * 1.4 - 0.7;
      for (let i = 0; i < many; i++) {
        // Down is strong, and up is only air.
        const at = now + 0.05 + i * WINGS.apart;
        const loud = WINGS.loud * (1 - (i / many) * 0.5);
        gust(at, { band: [760, 260], loud, rise: 0.03, fall: 0.1, pan: pan + i * 0.05, Q: 0.9 });
        gust(at + 0.09, { band: [1300, 1700], loud: loud * 0.3, rise: 0.03, fall: 0.05, pan: pan + i * 0.05, Q: 0.9 });
      }
      flaps = now + many * WINGS.apart + between(WINGS.rests, roll) / Math.min(2, crows);
    }
  }

  function feel(now, passed, view) {
    const people = view.people ?? null;
    const sees = people ? clamp(((view.worship ?? 0) - (view.hate ?? 0)) / people, -1, 1) : 0;
    trust += (sees - trust) * (1 - Math.exp(-passed / TRUST_SLOW));
    night += (clamp(view.night ?? 0) - night) * (1 - Math.exp(-passed / NIGHT_SLOW));
    choir = clamp(view.choir ?? 0);
    for (const [name, needs] of Object.entries(NEEDS)) if (Math.abs(trust - needs) > WAVERS) lit[name] = trust > needs;
    hunted = (view.crows ?? 0) > 0 ? (hunted ?? now) : null;

    const since = view.dead ?? Number.POSITIVE_INFINITY;
    if (people !== null) crowd = [...crowd.filter(([when]) => now - when < MASSACRE.within), [now, people]];
    if (since < dead && since < HUSH_ONE) {
      const lost = Math.max(0, ...crowd.map(([, many]) => many)) - (people ?? 0);
      const all = lost + (people ?? 0);
      const massacre = lost >= MASSACRE.dead || (lost >= 2 && lost / all >= MASSACRE.part);
      quiet = Math.max(quiet, now - since + (massacre ? HUSH_MANY : HUSH_ONE));
      load("lament");
      if (massacre || now - mourned > MOURN_AGAIN) grief = true;
      if (grief) mourned = now;
    }
    dead = since;
    if ((view.season ?? 0) % 4 >= CROWS_FROM) load("crow");
    return people;
  }

  let cover = OPEN;
  let asked = 1; // the volume that the page asked for
  let hidden = false;
  const hears = () => {
    for (const one of [volume, skyVolume]) one.move(hidden ? 0 : asked, audio.currentTime, 0.4);
  };
  const seen = () => {
    hidden = document.hidden;
    hears();
  };
  if (!offline) globalThis.document?.addEventListener("visibilitychange", seen);
  hears();

  return {
    /** The time of the first bar. The choir takes it as its `from`. */
    from,
    /** How the score is now, for tests and for the choir. */
    get now() {
      return { song: song?.name ?? null, trust, night, hush: audio.currentTime < quiet, rest };
    },
    update(view) {
      const now = audio.currentTime;
      // Before the first press there is no sound, and nothing is asked from the network.
      if (now < next || (!offline && audio.state !== "running")) return;
      const passed = Math.min(1, now - looked);
      looked = now;
      next = now + STEP * 0.9;
      const people = feel(now, passed, view);
      const near = clamp(view.near ?? 0);
      const held = now < quiet - 1;
      const loudWorld = (view.paused ? PAUSED.world : 1) * (1 - FROM_NEAR.world * (1 - near)) * (held ? HOLDS : 1);
      worldLevel.move(Math.round(loudWorld * 20) / 20, now, held ? CUT : 1.5);
      const loudMusic =
        (view.paused ? PAUSED.music : 1) * (view.storm ? UNDER_STORM : 1) * (1 + FROM_NEAR.music * near);
      musicLevel.move(Math.round(loudMusic * 20) / 20, now, 0.6);
      const covered = view.paused ? PAUSED.tone : OPEN;
      if (covered !== cover) tone.frequency.setTargetAtTime(covered, now, 0.25);
      cover = covered;
      weather(now, view);
      songs(now, people);
      fear(now, people);
    },
    /** How loud it is, from 0 (mute) to 1. */
    level(to) {
      asked = clamp(to);
      hears();
    },
    /** Asks for files before they are needed, and waits for them. */
    load(...names) {
      for (const name of names) load(name);
      return Promise.all(names.map((name) => loading.get(name)));
    },
    stop() {
      globalThis.document?.removeEventListener("visibilitychange", seen);
      if (song) leave(audio.currentTime, 0.02);
      for (const one of gone) for (const layer of one.layers.values()) drop(layer);
      for (const one of beds.values()) one.stop();
      for (const voice of hum?.tones ?? []) voice.stop();
      master.disconnect();
      sky.disconnect();
    },
  };
}
