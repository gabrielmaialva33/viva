// The mixer: everything that sounds goes through here, and only this goes to the speaker. Each part has a bus with its level,
// its filters and its place. When something matters, the others make room for it: the most of what is asked, never the sum.
// Why each number is what it is: SOUND.md. What it measures: tools/mix.mjs.
import { luck } from "../assets/village/luck.js";

const dB = (x) => 10 ** (x / 20);
const clamp = (x, least = 0, most = 1) => Math.min(most, Math.max(least, x));

/**
 * The buses. `loud`: the fader, in dB. `of`: the setting of the player that moves it. `cut`: what it does not need, taken away
 * so that the others can be heard: [filter, Hz, Q, dB]. `air`: how much of it goes to the open air, in dB.
 */
export const BUSES = {
  ui: { loud: 0, of: "effects", cut: [] },
  effects: { loud: 0, of: "effects", cut: [], air: -6 },
  voices: { loud: 6.5, of: "voices", cut: [["highpass", 130, 0.6]], air: 1 },
  choir: { loud: 8.5, of: "voices", cut: [["highpass", 120, 0.6]], air: 0 },
  music: {
    loud: 4.5,
    of: "music",
    cut: [
      ["lowshelf", 120, 0, -4], // it is most of its energy, no phone plays it, and it pushes the limiter
      ["peaking", 2300, 0.7, -3.5], // where a cry and a word are
    ],
  },
  world: {
    loud: 7,
    of: "effects",
    cut: [["highpass", 60, 0.5]],
  },
  film: { loud: 0.5, of: "effects", cut: [] },
};
/**
 * What makes room for what: how many dB each bus goes down while it lasts, how fast it goes (`in`) and comes back (`out`), in
 * seconds. `before` and `long`: when it begins and how long it lasts, if who asks does not say.
 */
export const MOMENTS = {
  rock: { cut: { music: -12, choir: -12, world: -8, ui: -8 }, in: 0.03, out: 0.5, after: 0.28, long: 0.85 },
  terror: { cut: { music: -10, choir: -10, world: -7, ui: -6, effects: -2 }, in: 0.04, out: 0.7 },
  panic: { cut: { music: -8, choir: -8, world: -6, ui: -6, effects: -2 }, in: 0.05, out: 0.7 },
  crow: { cut: { music: -4, choir: -6, world: -4, ui: -3 }, in: 0.05, out: 0.5 },
  startled: { cut: { music: -3, choir: -3, world: -2 }, in: 0.05, out: 0.4 },
  water: { cut: { music: -8, choir: -8, world: -4, ui: -4 }, in: 0.03, out: 0.6, long: 1.2 },
  flame: { cut: { music: -7, choir: -7, world: -3, ui: -4 }, in: 0.04, out: 0.6, long: 0.7 },
  falls: { cut: { music: -7, choir: -7, world: -3, ui: -4 }, in: 0.05, out: 0.6, long: 1 },
  gift: { cut: { music: -3, choir: -3, world: -2 }, in: 0.06, out: 0.5, long: 0.8 },
  alarm: { cut: { music: -6, choir: -6, world: -3, ui: -3 }, in: 0.03, out: 0.6, long: 0.5 },
  // A blow between two of them: there is silence after it, for as long as they do not move (FROZEN in drama.js).
  blow: { cut: { music: -22, choir: -22, world: -14, ui: -8 }, in: 0.02, out: 1.1, long: 1.3 },
  age: { cut: { music: -8, choir: -8, world: -5, ui: -3 }, in: 0.15, out: 1.2, long: 2.4 },
  poem: { cut: { music: -2, world: -7, effects: -4, ui: -4 }, in: 0.5, out: 1.2 },
  film: { cut: { music: -60, choir: -60, voices: -60, world: -60, effects: -12 }, in: 0.3, out: 1.4 },
  // In the goodbye only the wind, a few notes and what the valley has learned to sing.
  farewell: { cut: { music: -60, voices: -60, world: -60, effects: -12 }, in: 0.6, out: 2.4 },
};
/** What the player may choose, and the loudness of each one of the steps. */
export const PARTS = ["music", "voices", "effects"];
export const STEPS = [Number.NEGATIVE_INFINITY, -15, -9, -4, 0];

/** The master. One compressor does two things, as a phone pays for each one: with its wide knee it holds the whole together
 * from -10 dBFS on, a little, and near the top it is a wall. Browsers add a gain of their own to it (it is in their
 * specification): `EVEN` takes it back, as it was measured, in dB. */
const LOUD = 2; // of the whole, in dB
const WALL = { threshold: -10, knee: 10, ratio: 12, attack: 0.003, release: 0.18 };
const EVEN = -3.36;
const CEILING = -1.4; // dBFS: between two samples a wave may be higher
const LOWS = 130; // below this there is no left and right
/**
 * The open air of an island: nothing like a room. First a few answers of far things, apart from each other, and under them
 * a low and thin tail. What is high dies first. It is different in each ear.
 */
export function openAir(audio) {
  const rate = audio.sampleRate;
  const roll = luck("island", "air");
  const answer = audio.createBuffer(2, Math.round(rate * 0.65), rate);
  for (const side of [0, 1]) {
    const wave = answer.getChannelData(side);
    let [dark, low] = [0, 0];
    const from = Math.round(rate * (0.019 + side * 0.003));
    for (let i = from; i < wave.length; i++) {
      const t = (i - from) / rate;
      dark += (roll() * 2 - 1 - dark) * (0.42 * Math.exp(-2.6 * t) + 0.07);
      low += (dark - low) * 0.016; // the low part would be mud
      wave[i] =
        (dark - low) * 0.62 * Math.exp(-4.6 * t) * Math.min(1, t / 0.03) * clamp((wave.length - i) / (rate * 0.12));
    }
    // Trees, stones and the hill.
    for (let n = 0; n < 9; n++) {
      const after = 0.021 + 0.03 * n * (0.8 + 0.4 * roll());
      const start = Math.round(after * rate);
      const loud = 1.5 * Math.exp(-7 * after) * (0.6 + 0.4 * roll()) * (roll() < 0.5 ? -1 : 1);
      const wide = Math.round(rate * (0.0003 + after * 0.0016)); // the later, the darker
      for (let i = 0; i < wide * 2; i++) wave[start + i] += (loud * (1 - Math.abs(i / wide - 1))) / Math.sqrt(wide);
    }
  }
  return new ConvolverNode(audio, { buffer: answer, channelCount: 1, channelCountMode: "explicit" });
}

/** `levels`: { music, voices, effects }, each one a step (see STEPS). */
export function create(audio, { levels = {} } = {}) {
  const gain = (value, to) => {
    const node = new GainNode(audio, { gain: value });
    if (to) node.connect(to);
    return node;
  };
  // The master: the lows in the middle, the wall, and a curve that never passes the ceiling.
  // Two channels always: with one, half of it would be lost on the way to the middle.
  const sum = new GainNode(audio, { channelCount: 2, channelCountMode: "explicit" });
  const ears = new ChannelSplitterNode(audio, { numberOfOutputs: 2 });
  const both = new ChannelMergerNode(audio, { numberOfInputs: 2 });
  sum.connect(ears);
  const middle = new GainNode(audio, { gain: 0.5, channelCount: 1, channelCountMode: "explicit" });
  const aside = new BiquadFilterNode(audio, {
    type: "highpass",
    frequency: LOWS,
    Q: 0.6,
    channelCount: 1,
    channelCountMode: "explicit",
  });
  const turned = gain(-1);
  ears.connect(middle, 0);
  ears.connect(middle, 1);
  ears.connect(gain(0.5, aside), 0);
  ears.connect(gain(-0.5, aside), 1);
  aside.connect(turned);
  for (const side of [0, 1]) {
    middle.connect(both, 0, side);
    (side ? turned : aside).connect(both, 0, side);
  }
  const wall = new DynamicsCompressorNode(audio, WALL);
  const top = dB(CEILING);
  const bend = top * 0.8; // from here on the curve bends
  const curve = Float32Array.from({ length: 4097 }, (_, i) => {
    const x = (i / 2048 - 1) * 2; // it knows waves up to twice the most
    const size = Math.abs(x);
    return Math.sign(x) * (size < bend ? size : bend + (top - bend) * Math.tanh((size - bend) / (top - bend)));
  });
  const roof = new WaveShaperNode(audio, { curve });
  const master = gain(1, audio.destination);
  both.connect(gain(dB(LOUD), wall));
  wall.connect(gain(dB(EVEN) / 2, roof));
  roof.connect(master);

  const air = openAir(audio);
  const far = gain(1, sum);
  air.connect(far);

  const steps = { music: 4, voices: 4, effects: 4, ...levels };
  const buses = {};
  for (const [name, { cut, air: sends }] of Object.entries(BUSES)) {
    // Two channels always: a filter that goes from two to one begins again from nothing, and that is a click.
    const input = new GainNode(audio, { channelCount: 2, channelCountMode: "explicit" });
    const fader = gain(0, sum);
    let last = input;
    for (const [type, frequency, Q, much = 0] of cut)
      last = last.connect(new BiquadFilterNode(audio, { type, frequency, Q, gain: much }));
    last.connect(fader);
    // What goes to the air is taken from before the fader, and has one like it, so that a voice may be far and still be dry.
    const away = sends === undefined ? null : gain(0, air);
    buses[name] = {
      input,
      fader,
      send: away && gain(dB(sends), away),
      faders: away ? [fader, away] : [fader],
      at: null,
    };
  }

  let moments = []; // { from, until, cut, in, out, name }
  let near = 0.5;
  /** How loud a bus is at the time `t`, and how fast it goes there. */
  function wanted(name, t) {
    const { loud, of } = BUSES[name];
    let least = 0;
    let quick = null;
    let slow = 0.3;
    for (const m of moments) {
      const cut = m.cut[name] ?? 0;
      if (!cut) continue;
      if (t >= m.from && t < m.until) {
        if (cut < least) [least, quick] = [cut, m.in];
      } else if (t >= m.until) slow = Math.max(slow, m.out);
    }
    const place = name === "voices" || name === "choir" ? -2.5 * (1 - near) : 0;
    return { level: dB(loud + least + place + STEPS[steps[of]]), long: quick ?? slow };
  }
  /** Writes what each fader does from now on. The audio keeps the time: nothing here runs on each frame. */
  function plan() {
    const now = audio.currentTime;
    moments = moments.filter((m) => m.until > now - 3);
    const edges = [...new Set(moments.flatMap((m) => [m.from, m.until]))]
      .filter((t) => t > now && t < 1e9)
      .sort((a, b) => a - b);
    for (const name of Object.keys(BUSES)) {
      const bus = buses[name];
      const first = bus.at === null;
      const list = [];
      let was = bus.at;
      for (const t of [now, ...edges]) {
        const { level, long } = wanted(name, t);
        if (level === was && t !== now) continue;
        list.push([level, t, long / 3]);
        was = level;
      }
      // A plan that is the same as the last one is not written again.
      const key = JSON.stringify(list.map(([level, t], i) => (i ? [level, t] : level)));
      if (key === bus.key) continue;
      bus.key = key;
      for (const { gain: param } of bus.faders) {
        param.cancelScheduledValues(now);
        for (const [level, t, long] of list) {
          if (first && t === now) param.setValueAtTime(level, now);
          else param.setTargetAtTime(level, t, long);
        }
      }
      bus.at = was;
    }
  }
  plan();

  return {
    audio,
    /** Where each part sounds, and where it goes to the air: bus("voices"), air("voices"). */
    bus: (name) => buses[name].input,
    air: (name) => buses[name].send,
    /** Each bus after its fader, and the air, for who measures them. */
    stems: { ...Object.fromEntries(Object.entries(buses).map(([name, { fader }]) => [name, fader])), echo: far },
    /** Something happens at `at` that the others make room for. */
    moment(name, at = audio.currentTime, long = MOMENTS[name].long) {
      const how = MOMENTS[name];
      const from = at + (how.after ?? 0);
      moments.push({ ...how, name, from, until: from + long });
      plan();
    },
    /** The same, until it is said that it is over. */
    hold(name, on) {
      const held = moments.find((m) => m.name === name && m.until === Number.POSITIVE_INFINITY);
      if (Boolean(held) === on) return;
      const now = audio.currentTime;
      if (held) held.until = now;
      else moments.push({ ...MOMENTS[name], name, from: now, until: Number.POSITIVE_INFINITY });
      plan();
    },
    /** From near (1) the valley is dry, and from far (0) there is more air between it and the ear. */
    zoom(to) {
      const now = Math.round(clamp(to) * 8) / 8;
      if (now === near) return;
      near = now;
      far.gain.setTargetAtTime(1.3 - 0.6 * near, audio.currentTime, 0.2);
      plan();
    },
    /** What the player chose: one of PARTS, and a step. */
    level(part, step) {
      steps[part] = clamp(Math.round(step), 0, STEPS.length - 1);
      plan();
    },
    /** Everything fades in a moment, or comes back. */
    mute(on) {
      const now = audio.currentTime;
      master.gain.cancelScheduledValues(now);
      master.gain.setTargetAtTime(on ? 0 : 1, now, 0.012);
    },
  };
}
