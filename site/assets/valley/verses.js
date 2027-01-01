// The poems of the seeds. Nobody reads them: a poem is a short piece of music for two to six small voices, in lines of
// equal length, each one with the same rhythm, the same last vowel and a fall at its end, and a breath after it. The
// second and the last line are a refrain, made from the song of who sings. What the poem is about decides its form: a
// canon with a missing voice, a hand that comes down by step, a river under a long line. song.js decides when there is
// one and who sings. Here are their words, which give the vowels, the few rules of counterpoint, and the pieces.
import { luck } from "../village/luck.js";

/** What they have words for. */
export const CONCEPTS =
  "not we hand stone rain cloud crow roof river water apple house earth sky night sun day fire sleep sing name go come stay fear dew foot head shell sprout leaf wind wing many hole eat look wait hear cold know ask small big good other time way end".split(
    " ",
  );
/** What nobody has to live through to have a word for it. */
export const PLAIN_WORDS = "we apple water house earth sun night sleep day river foot eat look come go stay".split(" ");

const SOUNDS = ["m", "n", "l", "r", "v", "b", "d", "t", "k", "p", "j", "nh"];
const VOWELS = ["a", "e", "i", "o", "u"];
/** How the speech of a house moves away from the one of the apple tree. */
const SHIFTS = [
  ["b", "v"],
  ["l", "r"],
  ["d", "t"],
  ["k", "g"],
  ["p", "b"],
  ["o", "u"],
  ["e", "i"],
  ["t", "d"],
  ["v", "m"],
];
/** What would make a Brazilian laugh in the wrong place, or read a word of ours. */
const AVOID =
  /^(puta|pika|piru|kaka|koko|kuku|teta|pedo|peda|pipi|toba|raba|mija|boba|bobo|buro|vaka|doida|mama|kona|pau|rola|rolo|bika|pinto|tara|kago|kaga|nabo|jeba|jiba|pito|peru|viado|vida|morte|boka|bota|bola|bala|pena|mato|rato|gato|pato|pele|lama|lata|mudo|nada|nome|rabo|roda|rola|tudo|toda|todo|cada|nhonho|pupu|bubu|pum|kago)$/;
const rude = (made) => AVOID.test(made) || /ku|^pu$/.test(made);
const pick = (things, roll) => things[Math.floor(roll() * things.length)];

const lexicons = new Map();
/** The words of a valley, as they are said under the apple tree. */
function lexicon(seed) {
  if (lexicons.has(seed)) return lexicons.get(seed);
  const roll = luck(seed, "words");
  const taken = new Set();
  const coin = (concept) => {
    const syllable = () => pick(SOUNDS, roll) + pick(VOWELS, roll);
    for (;;) {
      const shape = roll();
      const made =
        concept === "not" || concept === "we"
          ? syllable()
          : shape < 0.14
            ? pick(VOWELS, roll) + syllable()
            : shape < 0.3
              ? syllable() + syllable() + syllable()
              : syllable() + syllable();
      if (rude(made) || taken.has(made)) continue;
      taken.add(made);
      return made;
    }
  };
  const made = Object.fromEntries(CONCEPTS.map((c) => [c, coin(c)]));
  if (lexicons.size > 20) lexicons.clear();
  lexicons.set(seed, made);
  return made;
}
/** The word of a house for something. Under the apple tree (`tree`) it is the oldest one. */
export function word(seed, clan, concept) {
  const old = lexicon(seed)[concept];
  if (clan === "tree" || !old) return old;
  const roll = luck(seed, "speech", clan);
  const shifts = [pick(SHIFTS, roll), pick(SHIFTS, roll)];
  const said = shifts.reduce((all, [from, to]) => all.replaceAll(from, to), old);
  return rude(said) ? old : said;
}
/** The syllables of a word of theirs, and the vowel of each one. */
export const syllables = (text) => text.match(/[^aeiou]*[aeiou]/g) ?? [];
export const vowelOf = (syllable) => syllable.at(-1);

// The rules. Time is in beats, four to a bar. A note is a degree of a mode: 0 is D, 7 is the D above it.
const HOME = 62;
/** From light to dark: each one has one more flat note. The first two hold the five notes that the valley sings all day. */
const MODES = {
  lydian: [0, 2, 4, 6, 7, 9, 11],
  ionian: [0, 2, 4, 5, 7, 9, 11],
  dorian: [0, 2, 3, 5, 7, 9, 10],
  phrygian: [0, 1, 3, 5, 7, 8, 10],
};
const turn = (n, of) => ((n % of) + of) % of;
const pitch = (mode, d) => HOME + 12 * Math.floor(d / 7) + MODES[mode][turn(d, 7)];
/** The five notes of the valley, one after the other: 0 is D. */
const five = (step) => HOME + 12 * Math.floor(step / 5) + [0, 2, 4, 7, 9][turn(step, 5)];
/** Beats of a line: five notes that fill seven of them, and a breath. Each rhythm is the same from its end to its
 * beginning. */
export const LINE = 8;
const RHYTHMS = [
  [1, 1, 3, 1, 1],
  [1.5, 1, 2, 1, 1.5],
  [2, 1, 1, 1, 2],
  [1, 1.5, 2, 1.5, 1],
  [1.5, 1.5, 1, 1.5, 1.5],
];
const starts = (longs) => longs.map((_, i) => longs.slice(0, i).reduce((sum, n) => sum + n, 0));
/** The rhythm that is the most like the beat of a song. */
function rhythm({ beat }) {
  const wide = (beat[4] - beat[0] || 1) / 5.5;
  const far = (longs) => starts(longs).reduce((sum, t, i) => sum + Math.abs(t - (beat[i] - beat[0]) / wide), 0);
  return RHYTHMS.reduce((best, r) => (far(r) < far(best) ? r : best));
}
/** What it costs to sing each leap, in steps of the mode: the same note, a step, a third, a fourth, a fifth. */
const LEAPS = [2.2, 0, 0.6, 1.4, 1.8];
/**
 * Five notes that are good to sing and remember the song of who sings them. `from` are the notes where it can begin, `to`
 * the last one, which comes by a step from above, `top` the only highest one and `topAt` its places. `chord` are the
 * notes that can be long or begin a bar, `avoid` the ones that are never sung, and `down` is for a line that only falls.
 */
function melody(wish) {
  return (
    solve(wish) ??
    solve({ ...wish, from: Array.from({ length: wish.top - wish.to + 1 }, (_, i) => wish.to + i), topAt: [0, 1, 2, 3] })
  );
}
/** One of these: each song has its own taste, and keeps it. */
const likes = ({ tune }, list, i = 0) => list[((tune[i] ?? 0) + i) % list.length];
/** Where the highest note of a line is: early or late, as in their song. */
const peak = ({ tune }) => [tune.indexOf(Math.max(...tune.map((n) => n ?? 0))) < 3 ? 1 : 2];
function solve({ song, roll, from, to, top, topAt = [1, 2], chord = null, avoid = [], down = false }) {
  const own = song.tune.filter((n) => n !== null);
  const wants = Array.from({ length: 3 }, (_, i) => (own[i + 1] ?? own[0]) - own[i % own.length]);
  const taste = Array.from({ length: 4 }, () => Array.from({ length: 24 }, () => roll() * 1.6));
  const fits = (list, d) => list.includes(turn(d, 7));
  let [best, least] = [null, Infinity];
  const go = (line, cost) => {
    if (cost >= least) return;
    const i = line.length;
    const last = line.at(-1);
    if (i === 4) {
      if (last !== to + 1 || line.filter((d) => d === top).length !== 1) return;
      [best, least] = [[...line, to], cost];
      return;
    }
    for (let d = Math.max(to - 3, last - 4); d <= Math.min(top, last + 4); d++) {
      if (fits(avoid, d) || (d === top && !topAt.includes(i))) continue;
      const by = d - last;
      const before = i > 1 ? last - line[i - 2] : 0;
      let more = LEAPS[Math.abs(by)] + taste[i][turn(d, 24)];
      // After a leap the voice comes back by a step.
      if (Math.abs(before) > 2 && by * before >= 0) more += 1.6;
      if (Math.abs(before) > 2 && Math.abs(by) > 2) more += 1.2;
      if (Math.abs(before) > 1 && Math.abs(by) > 1 && by * before > 0) more += 1.2;
      if (chord && i === 2 && !fits(chord, d)) more += 2.5;
      if (down && by > 0 && d !== top) more += 2.5;
      more += 0.7 * Math.min(4, Math.abs(by - wants[i - 1]));
      go([...line, d], cost + more);
    }
  };
  for (const d of from)
    if (d <= top && !fits(avoid, d) && (d !== top || topAt.includes(0))) go([d], taste[0][turn(d, 24)]);
  return best;
}
/** The bell of a voice: the nearest note of the chord of D above it, or below it, that does not rub against it, and is
 * not the one that a voice a third under it has. */
const bell = (d, by) => {
  let t = d + 2 * by;
  while (![0, 2, 4].includes(turn(t, 7)) || turn(t - d, 7) === 5) t += by;
  return t;
};
/** A voice a third under another one, and late. When that one goes down by a step the two are a second from each other,
 * until this one gives way. Every clash is prepared, and falls into a third. */
function under(line, at, longs, last = 0) {
  const t = starts(longs);
  const moves = line.map((d, i) => at + t[i] + (i && d === line[i - 1] - 1 ? longs[i] / 2 : 0));
  // Under the note before home it is the one that leads there, and it arrives together with the other.
  if (line[4] === 0) moves[4] = at + t[4];
  return line.map((d, i) => ({
    d: i === 4 && d === 0 ? 0 : d - 2,
    at: moves[i],
    long: (moves[i + 1] ?? at + 7 + last) - moves[i],
  }));
}

// The pieces. Each one gives its lines, what is left when they end, and which lines are sung when there is only time for
// one or for two. `say(part, role, at, long, note, more)` is how a voice sings: roles are 0 who says it, 1 who answers, 2
// the low one, and then whoever else there is.
const FAR = { hit: 0.5, fade: 0.9 }; // a tone that comes and goes, as if from far
const held = (say, at, long, notes, loud = 0.34) => {
  for (const [role, note] of notes) say("chord", role, at, long, note, { ...FAR, loud, vowel: role === 2 ? "o" : "u" });
};

/** A hand that comes down by step. Who loves it arrives at home with it, over a low voice that moves and a bell that never
 * leaves the chord. Who hates it sings the same steps with the second one flat, over a low note that does not move, and
 * the last one is never sung. */
function hand({ song, roll, say, verse, alone }, loved) {
  const mode = loved ? "ionian" : "phrygian";
  const p = (d) => pitch(mode, d);
  const longs = rhythm(song);
  const refrain = melody({ song, roll, from: [likes(song, [3, 4], 1)], to: 1, top: 4, topAt: [0, 1], down: true });
  const lines = [
    melody({ song, roll, from: [likes(song, [4, 5, 7])], to: 4, top: 7, topAt: [0, 1], down: true }),
    refrain,
    melody({
      song,
      roll,
      from: [likes(song, [6, 7, 9], 2)],
      to: 8,
      top: 11,
      topAt: peak(song),
      chord: [0, 2, 4],
      down: true,
    }),
    [4, 3, 2, 1, 0], // what the refrain wanted to be
  ];
  const lows = loved ? [[-7], [-7, -3], [-5, -4], [-7, -3]] : [[-7], [-7], [-7], [-7]];
  return {
    small: [3],
    some: [2, 3],
    line(k, at) {
      const t = starts(longs);
      const line = loved || k < 3 ? lines[k] : lines[k].slice(0, 4);
      const answers = k === 1 && !alone;
      verse(answers ? 1 : 0, at, longs, line.map(p), {
        k,
        loud: [0.72, 0.62, 0.9, 0.8][k],
        last: k === 3 && loved ? 4 : 0,
      });
      if (k)
        for (const [i, d] of line.entries())
          say(
            "bell",
            answers ? 0 : 1,
            at + t[i],
            k === 3 && i === 4 ? 11 - t[4] : longs[i] + 0.3,
            p(bell(d, k === 2 ? -1 : 1)),
            {
              loud: 0.36,
              hit: 0.03,
              fade: 0.8,
              vowel: loved ? "o" : "u",
            },
          );
      if (k > 1)
        for (const n of under(line, at, longs, k === 3 && loved ? 3.5 : 0))
          say("under", 3, n.at, n.long, p(n.d), { loud: 0.4, vowel: "o" });
      for (const [i, d] of lows[k].entries()) {
        const long = LINE / lows[k].length;
        const ends = k === 3 && loved;
        say("low", 2, at + i * long, ends && i ? t[4] - 4 : long - (i === lows[k].length - 1 ? 0.8 : 0), p(d), {
          loud: 0.42,
          vowel: loved ? "o" : "u",
          ...FAR,
        });
      }
      if (k === 3 && loved) {
        const left = 11 - t[4];
        held(say, at + t[4], left, [
          [2, p(-7)],
          [4, p(4)],
          [5, p(7)],
        ]);
      }
    },
    end() {},
  };
}

/** Someone is gone. Their own song goes around the house, one voice after the other, and when it is the turn of the one
 * who is missing nobody sings, and the place is kept. The last time someone sings it for them, softly. After a massacre
 * two places are empty, and stay so. */
function gone({ about, song, say, voices }) {
  const theirs = about.song?.tune?.some((n) => n !== null) ? about.song : song;
  const own = theirs.tune.filter((n) => n !== null);
  // How their song begins, in any place: a note, another one, and a step down.
  const by = Math.max(-2, Math.min(3, own[0] - (own[2] ?? own[0]))) || 2;
  const at_ = theirs.beat[1] - theirs.beat[0] <= theirs.beat[2] - theirs.beat[1] ? [0, 0.5, 1] : [0, 1, 1.5];
  const all = about.what === "massacre";
  const p = (d) => pitch("dorian", d);
  const roots = [0, -1, 3, 0]; // the fourth chord is major, and that is the light of this mode
  const who = [0, 1, null, voices.length > 3 ? 3 : 0];
  const motif = (role, at, to, until, more) => {
    let start = to + (to > 6 ? Math.max(by, 2) : by);
    // Three whole tones are not a leap for a voice.
    if (Math.abs(p(start) - p(to + 1)) === 6) start += Math.sign(start - to);
    const notes = [start, to + 1, to];
    for (const [i, d] of notes.entries()) {
      const ends = i < 2 ? at_[i + 1] : until - at;
      say("verse", role, at + at_[i], ends - at_[i], p(d), {
        vowel: ["a", "o", "o"][i],
        begins: "m",
        fade: i < 2 ? 0.15 : 0.5,
        hit: 0.07,
        loud: 0.66,
        ...more,
      });
    }
  };
  return {
    small: [0],
    some: [0, 3],
    line(k, at) {
      const r = roots[k];
      const soft = [0.9, 0.9, 1.15, 0.85][k];
      // What they hold ends where the place of the missing one begins, so that it can be heard.
      const hole = at + (all ? 2 : 4);
      motif(who[0], at, 4 + r, hole, { loud: 0.68 * soft });
      if (!all) motif(who[1] in voices ? who[1] : 0, at + 2, 2 + r, hole, { loud: 0.6 * soft });
      if (k === 3 && !all)
        motif(voices.length > 4 ? 4 : voices.length > 1 ? 1 : 0, at + 4, 7, at + 7.4, {
          loud: 0.34,
          vowel: "u",
          hit: 0.16,
        });
      motif(who[3], at + 6, r, at + 7.6, { loud: 0.58 * soft });
      say("low", 2, at, hole - at, p(r - 7), { loud: 0.36, vowel: "m", ...FAR });
      say("low", 2, at + 6, 1.8, p(r - 7), { loud: 0.36, vowel: "m", hit: 0.3, fade: 0.5 });
    },
    end(at) {
      // Who died in peace is let go in major.
      const third = all ? [] : [[1, about.what === "peace" ? pitch("ionian", 2) : p(2)]];
      held(say, at, 4, [[2, p(-7)], [3, p(-3)], [0, p(0)], ...third, [4, p(4)]], 0.3);
    },
  };
}

/** Water that goes: two voices share a wave of six short notes under bars of eight, so it never falls in the same place,
 * and over it there is the song of who sings, twice as slow. */
function river({ song, roll, say, verse, voices }) {
  const p = (d) => pitch("ionian", d);
  const longs = rhythm(song);
  const roots = [0, -2, 3, 0];
  const refrain = melody({
    song,
    roll,
    from: [likes(song, [2, 4, 0], 1)],
    to: 2,
    top: 5,
    topAt: peak(song),
    chord: [5, 0, 2],
  });
  const lines = [
    melody({
      song,
      roll,
      from: [likes(song, [2, 4, 5])],
      to: 4,
      top: 7,
      topAt: peak(song),
      chord: [0, 2, 4],
      avoid: [6],
    }),
    refrain,
    melody({ song, roll, from: [likes(song, [7, 8, 9], 2)], to: 7, top: 12, topAt: peak(song), chord: [3, 5, 0] }),
    [...refrain.slice(0, 3), 1, 0],
  ];
  const wave = (r) => {
    const tones = Array.from({ length: 12 }, (_, i) => i - 4).filter((d) => [0, 2, 4].includes(turn(d - r, 7)));
    return [0, 1, 2, 3, 2, 1].map((i) => tones[i]);
  };
  const flow = (k, at, many, soft = 1) => {
    for (let i = 0; i < many; i++) {
      // The two of them have every second note, so that each one can breathe.
      const role = i % 2 && voices.length > 3 ? 3 : 1;
      const d = wave(roots[k])[(k * LINE * 2 + i + k) % 6];
      const loud = (0.26 + 0.07 * Math.sin((i / many) * Math.PI)) * soft * (1 - (0.5 * i) / many) ** (soft < 1 ? 1 : 0);
      say("flow", role, at + i / 2, 0.85, p(d), { loud, hit: 0.05, fade: 0.32, vowel: i % 3 ? "u" : "o", hall: 0.5 });
    }
  };
  return {
    small: [3],
    some: [2, 3],
    line(k, at) {
      flow(k, at, LINE * 2);
      verse(0, at, longs, lines[k].map(p), { k, loud: [0.68, 0.64, 0.92, 0.74][k], last: k === 3 ? 3 : 0 });
      // With more of them, the refrain comes back with a voice a third under it.
      if (k === 3)
        verse(4, at, longs, [...lines[k].slice(0, 4).map((d) => p(d - 2)), p(-3)], {
          k,
          loud: 0.4,
          last: 3,
          part: "third",
        });
      const low = roots[k] === -2 ? -9 : roots[k] - 7;
      say("low", 2, at, LINE - 0.3, p(low), { loud: 0.4, vowel: "o", ...FAR });
    },
    end(at) {
      flow(0, at, 5, 0.9);
      held(say, at, 3.6, [[2, p(-7)]]);
    },
  };
}

/** The night: four voices far from each other, only fourths, fifths, octaves and ninths between neighbours, so slow that it has no
 * beat. When the high one goes up the low one goes down, and the other way. */
function night({ song, roll, say }) {
  // The high voice, in steps of the five notes: two for each line, which falls, and the third line is the highest. Under
  // these the other three can move without two of them going together. The song of who sings chooses one.
  const highs = [
    [4, 3, 5, 3, 7, 6, 5, 3],
    [5, 3, 4, 3, 8, 7, 4, 3],
    [5, 4, 5, 3, 7, 6, 5, 3],
    [4, 3, 4, 3, 8, 7, 4, 3],
    [5, 3, 5, 3, 7, 5, 5, 3],
  ];
  const tops = highs[song.tune.reduce((sum, n) => sum + (n ?? 0), 0) % highs.length];
  const chords = spread([...tops.map(five), five(3)], roll);
  const sing = (i, at, long) => {
    for (const [role, note] of [
      [0, chords[i][3]],
      [1, chords[i][2]],
      [3, chords[i][1]],
      [2, chords[i][0]],
    ])
      say(role ? "chord" : "verse", role, at, long, note, {
        loud: (role ? 0.36 : 0.5) * (i === 4 ? 1.3 : 1),
        vowel: role === 2 ? "m" : i % 2 ? "u" : "o",
        hit: 1.1,
        fade: 1.5,
        hall: 1,
      });
  };
  return {
    small: [2],
    some: [2, 3],
    line(k, at) {
      sing(k * 2, at, 4.4);
      sing(k * 2 + 1, at + 4, 3.9);
    },
    end(at) {
      sing(8, at, 4);
    },
  };
}
/** Four voices under each note of a high one: the cheapest way from one chord to the next with no two voices that go
 * together from one fifth or octave to another. */
function spread(high, roll) {
  const OPEN = [5, 7, 12];
  const MIDDLE = [...OPEN, 2, 14]; // two fifths one over the other are a ninth
  const scale = Array.from({ length: 16 }, (_, i) => five(i - 7));
  const between = (a, b) => scale.filter((n) => n >= a && n <= b);
  const all = high.map((top) => {
    const list = [];
    for (const low of between(45, 59))
      for (const tenor of between(54, 66))
        for (const alto of between(57, 76)) {
          const chord = [low, tenor, alto, top];
          if ([0, 1, 2].every((i) => (i === 1 ? MIDDLE : OPEN).includes(chord[i + 1] - chord[i])))
            list.push({ chord, taste: roll() + chord.filter((n, i) => i && n - chord[i - 1] === 5).length });
        }
    return list;
  });
  const cost = (a, b) => {
    let sum = 0;
    for (let i = 0; i < 4; i++) {
      const by = Math.abs(a[i] - b[i]);
      sum += i < 3 ? (by > 5 ? 6 : by > 3 ? 2 : by ? 0.3 : 0.5) : 0;
      for (let j = 0; j < i; j++) {
        const same = (b[i] - a[i]) * (b[j] - a[j]) > 0;
        const wide = turn(b[i] - b[j], 12);
        if (same && (wide === 0 || wide === 7) && turn(a[i] - a[j], 12) === wide) sum += 20;
      }
    }
    return sum + ((b[3] - a[3]) * (b[0] - a[0]) > 0 ? 4 : 0) + (b[0] === a[0] ? 4 : 0);
  };
  let ways = all[0].map(({ chord, taste }) => ({ sum: taste + (chord[0] === 50 ? 0 : 3), way: [chord] }));
  for (const [i, next] of all.entries()) {
    if (!i) continue;
    ways = next.map(({ chord, taste }) => {
      const from = ways.reduce(
        (best, w) => {
          const sum = w.sum + cost(w.way.at(-1), chord) + taste;
          return sum < best.sum ? { sum, way: w.way } : best;
        },
        { sum: Infinity, way: [] },
      );
      // Home is D and A, and nothing else.
      const end =
        i === all.length - 1
          ? 8 * chord.filter((n) => turn(n - HOME, 12) % 7).length + (turn(chord[0] - HOME, 12) ? 8 : 0)
          : 0;
      return { sum: from.sum + end, way: [...from.way, chord] };
    });
  }
  return ways.reduce((best, w) => (w.sum < best.sum ? w : best)).way;
}

/** Rain: the song of who sings, high and in drops, and the others after them with the same, always nearer, until all of
 * the air is full. Then the drops find each other and are a line. */
function rain({ song, roll, say, verse, voices }) {
  const longs = rhythm(song);
  const row = song.tune.map((n, i) => ({ step: 5 + ((n ?? 2) % 6), at: Math.round(song.beat[i] / 2) / 2 }));
  const shifts = [0, 2, 4, 1];
  const roles = [0, 1, 3, 4].filter((r) => r < voices.length);
  const line = melody({
    song,
    roll,
    from: [likes(song, [7, 8, 9])],
    to: 7,
    top: likes(song, [11, 12], 1),
    topAt: peak(song),
    avoid: [3, 6],
  });
  const p = (d) => pitch("ionian", d);
  const drop = (role, at, note, loud) =>
    say("drop", role, at, 0.24, note, {
      loud,
      hit: 0.012,
      fade: 0.11,
      vowel: ["i", "e", "i"][Math.round(at * 2) % 3],
      hall: 0.9,
    });
  const sweet = (a, b) => ![1, 2, 10, 11].includes(turn(a - b, 12));
  return {
    small: [1],
    some: [2, 3],
    line(k, at) {
      if (k === 3) {
        verse(0, at, longs, line.map(p), { k, loud: 0.76, last: 3 });
        verse(
          1,
          at,
          longs,
          line.map((d, i) => p(i === 4 ? d - 3 : d - 2)),
          { k, loud: 0.42, last: 3, part: "third" },
        );
        say("bell", 3, at, 10, p(2), { loud: 0.3, vowel: "u", ...FAR });
        say("low", 2, at, 4, p(-4), { loud: 0.36, vowel: "o", ...FAR });
        say("low", 2, at + 4, 6, p(-7), { loud: 0.36, vowel: "o", ...FAR });
        return;
      }
      for (const bar of [0, 1]) {
        const b = k * 2 + bar;
        const late = [2, 2, 1, 1, 0.5, 0.5][b];
        const sounds = new Map();
        for (const [v, role] of roles.slice(0, 1 + b).entries()) {
          for (const { step, at: t } of row) {
            const when = bar * 4 + ((t + v * late) % 4);
            if (when > 7 || roll() > 0.45 + b * 0.11) continue;
            const high = 9 + Math.floor(b * 0.6); // the highest drops come last
            let note = five(Math.min(high, step + shifts[v]));
            const others = sounds.get(when) ?? [];
            if (!others.every((n) => sweet(n, note))) note = five(Math.min(high, step + shifts[v] + 1));
            if (!others.every((n) => sweet(n, note)) || others.includes(note)) continue;
            sounds.set(when, [...others, note]);
            drop(role, at + when, note, (0.34 + b * 0.05) * (0.8 + 0.2 * roll()));
          }
        }
      }
      if (k) say("low", 2, at, LINE - 0.6, p(k === 1 ? -7 : -3), { loud: 0.28, vowel: "m", ...FAR });
    },
    end(at) {
      for (const [i, t] of [1, 2, 3.5].entries())
        drop(i % Math.min(2, voices.length), at + t, five([8, 7, 10][i]), 0.34 - i * 0.07);
    },
  };
}

/** A rock: a round and sweet refrain in thirds, then one low note, and nothing. After that the refrain comes back, and the
 * voice that made it sweet does not. */
function rock({ song, roll, say, verse, voices }) {
  const p = (d) => pitch("ionian", d);
  const longs = rhythm(song);
  const refrain = melody({ song, roll, from: [likes(song, [3, 4])], to: 0, top: 5, topAt: peak(song), avoid: [2, 6] });
  const second = melody({ song, roll, from: [5], to: 4, top: 7, topAt: peak(song), avoid: [6], chord: [0, 5, 3] });
  // A third above or below: near home it is always the third of the chord, and that is what the rock takes away.
  const sweet = (k, at, line, loud) =>
    verse(
      1,
      at,
      longs,
      line.map((d) => p(d < 3 ? d + 2 : d - 2)),
      { k, loud, part: "third" },
    );
  const low = (at, long, d, loud = 0.4) => say("low", 2, at, long, p(d), { loud, vowel: "o", ...FAR });
  return {
    small: [2],
    some: [2, 3],
    line(k, at) {
      if (k === 2) {
        for (const [i, d] of [4, 7, 8].entries()) {
          say("verse", 0, at + [0, 1, 2][i], [1, 1, 1.4][i], p(d), {
            loud: 0.7 + i * 0.1,
            vowel: "a",
            begins: "m",
            fade: i < 2 ? 0.12 : 0.05,
          });
          say("third", 1, at + [0, 1, 2][i], [1, 1, 1.4][i], p(d + 2), {
            loud: 0.5 + i * 0.06,
            vowel: "a",
            begins: "m",
            fade: i < 2 ? 0.12 : 0.05,
          });
        }
        // It waits for home, and home comes as one note.
        low(at, 3.3, -3);
        for (const role of voices.length > 3 ? [2, 3] : [voices.length > 2 ? 2 : 0])
          say("rock", role, at + 4, 3, p(-7), { loud: 1, vowel: "o", hit: 0.01, fade: 1.9, hall: 1 });
        return;
      }
      const line = k === 1 ? second : refrain;
      verse(0, at, longs, line.map(p), { k, loud: [0.7, 0.72, 0, 0.5][k], last: k === 3 ? 2 : 0 });
      if (k < 3) sweet(k, at, line, [0.5, 0.5][k]);
      low(at, 4, k === 1 ? -4 : -7, k === 3 ? 0.3 : 0.4);
      low(at + 4, 3.3, -7, k === 3 ? 0.3 : 0.4);
      if (k !== 1) say("chord", 3, at, 7.3, p(-3), { loud: k === 3 ? 0.22 : 0.3, vowel: "u", ...FAR });
    },
    end(at) {
      held(
        say,
        at,
        3.6,
        [
          [2, p(-7)],
          [3, p(-3)],
        ],
        0.3,
      );
    },
  };
}

/** Someone new, or an apple. Each one has one note and no more, and only together are they a melody. It has an empty place, until the
 * new one finds it. */
function birth({ about, song, say, voices, families }) {
  const p = (d) => pitch("lydian", d);
  const low = voices.length > 2 ? 2 : null;
  const olds = voices.map((_, i) => i).filter((i) => i !== low);
  const at_ = families.indexOf(about.family);
  const fresh = at_ > 0 && at_ !== low ? at_ : olds.at(-1);
  const old = olds.filter((i) => i !== fresh);
  if (!old.length) old.push(0);
  const tones = [7, 4, 2, 8];
  // Who sings at each half beat: the song of who sings, with one place for the new one in each bar.
  const order = Array.from({ length: 14 }, (_, i) =>
    i % 8 === 3
      ? null
      : i > 11
        ? [0, Math.min(1, old.length - 1)][i - 12]
        : ((song.tune[i % 6] ?? 0) + i) % Math.max(2, Math.min(4, old.length)),
  );
  return {
    small: [2],
    some: [0, 2],
    line(k, at) {
      for (const [i, v] of order.entries()) {
        if (v === null) {
          if (k > 1)
            say("verse", fresh, at + i / 2, 1.6, p([11, 10, 9, 9][(k - 2) * 2 + (i > 8 ? 1 : 0)]), {
              loud: 0.85,
              vowel: "i",
              begins: "m",
              hit: 0.05,
              fade: 0.7,
            });
          continue;
        }
        if (k === 0 && i % 2 && v > 0) continue;
        const role = old[v % old.length];
        say("hocket", role, at + i / 2, i === 13 ? 1.2 : 0.8, p(tones[v]), {
          loud: [0.42, 0.48, 0.52, 0.5][k],
          vowel: ["a", "o", "e", "i"][v],
          hit: 0.02,
          fade: 0.3,
          hall: 0.7,
        });
      }
      say("low", 2, at, LINE - 0.5, p(-7), { loud: 0.36, vowel: "m", ...FAR });
    },
    end(at) {
      held(say, at, 4, [[2, p(-7)], [fresh, p(9)], ...old.map((r, i) => [r, p([4, 7, 2, 4][i])])], 0.36);
    },
  };
}

/** The first one who is not afraid any more: one voice, alone, with the song that it was born with. */
function first({ song, roll, verse }) {
  const longs = rhythm(song);
  const only = { song, roll, avoid: [3, 6], topAt: peak(song) };
  // The first line stays open, and the second one goes higher and comes home.
  const to = likes(song, [1, 1, 4], 1);
  const top = to === 4 ? 7 : likes(song, [5, 7], 2);
  const lines = [
    melody({ ...only, from: [likes(song, [0, 2, 4])], to, top }),
    melody({ ...only, from: [likes(song, [2, 4, 5], 3)], to: 0, top: likes(song, top === 7 ? [8, 9] : [7, 8, 9], 4) }),
  ];
  return {
    small: [0, 1],
    some: [0, 1],
    line: (k, at) =>
      verse(
        0,
        at,
        longs,
        lines[k].map((d) => pitch("ionian", d)),
        { k, loud: [0.86, 1][k], last: k ? 3 : 0, hall: 1 },
      ),
    end() {},
  };
}

/** The form of each subject, and the words whose vowels are sung in it. */
const PIECES = {
  first: [first, "we sing"],
  loved: [(c) => hand(c, true), "hand sky come apple"],
  hated: [(c) => hand(c, false), "hand stone fear end"],
  gone: [gone, "name hole wait stay"],
  river: [river, "river water time way"],
  night: [night, "night sleep sky dew"],
  rain: [rain, "rain cloud water roof"],
  rock: [rock, "house stone hole stay"],
  birth: [birth, "sprout name small come"],
};
export const FORMS = Object.keys(PIECES);
/** The form that a memory takes. `hates`: who sings it hates the player. */
export function formOf({ what, at = 0 }, hates = false) {
  if (["worships", "hates", "care", "saved"].includes(what)) return hates || what === "hates" ? "hated" : "loved";
  if (what === "hurt") return "rain";
  if (["year", "healed"].includes(what)) return "river";
  if (what === "day") return at % 2 ? "river" : "night";
  if (["dodged", "shot", "house", "cracked"].includes(what)) return "rock";
  if (["bud", "came", "ate"].includes(what)) return "birth";
  return FORMS.includes(what) ? what : "gone";
}

/**
 * A poem as music: { notes, long }, in beats. A note is { part, family, at, long, note, loud, vowel, begins, hit, fade,
 * hall }. `families` sing it: first who says it, then who answers, then the lowest, then the others. `song` is the one of
 * who says it, and `size` is how many lines there is time for: 1, 2 or 4.
 */
export function compose({ form, about = {}, families, song, size = 4, seed, clan = "tree", n = 0 }) {
  const [make, about_] = PIECES[form];
  // The same hand for who loves it and for who hates it.
  const roll = luck(seed, "piece", form === "hated" ? "loved" : form, families[0], n);
  const concepts = about_.split(" ");
  const vowels = (k) => syllables(word(seed, clan, concepts[k % concepts.length])).map(vowelOf);
  const rhyme = vowels(1).at(-1);
  // One sound begins every note of a line.
  const begins = ["m", "u", "m", "i"].map((b) => (b === rhyme ? "m" : b));
  const notes = [];
  const say = (part, role, at, long, note, more = {}) => {
    const family = families[role];
    if (family === undefined) return;
    notes.push({ part, family, at, long, note, loud: 0.5, vowel: "o", hall: 0.8, ...more });
  };
  /** A line: five notes that swell to the highest one, the same vowel at the end of each line, and a breath. */
  const verse = (role, at, longs, line, { k, loud, last = 0, part = "verse", hall = 0.8 }) => {
    const t = starts(longs);
    const top = Math.max(...line);
    const said = vowels(k);
    for (const [i, note] of line.entries()) {
      const end = i === 4;
      say(part, role, at + t[i], longs[i] + (end ? last : 0.06), note, {
        loud: loud * (note === top ? 1 : end ? 0.78 : 0.88),
        vowel: end ? rhyme : said[i % said.length],
        begins: begins[k],
        hit: 0.08,
        fade: end ? 0.55 : 0.14,
        hall,
      });
    }
  };
  const piece = make({ about, song, roll, say, verse, voices: families, families, alone: families.length < 2 });
  const lines = size >= 4 && form !== "first" ? [0, 1, 2, 3] : size >= 2 ? piece.some : piece.small;
  for (const [i, k] of lines.entries()) piece.line(k, i * LINE);
  const ends = lines.length * LINE;
  piece.end(ends);
  notes.sort((a, b) => a.at - b.at || a.note - b.note);
  // A bar for what still sounds, and a bar of silence, which is a part of it.
  return { notes, long: ends + 8 };
}
