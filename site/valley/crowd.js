// The great moments of the valley, seen: a feast around the tree, the ones who are tired of how they live, and the half
// ring around who is sent away. society.js says what happened and to how many. This says only where they stand meanwhile and
// what they do with the body: the state does not change, and each one goes back to where the rules have them.
import { FRIEND, RIVAL, SEASON, SEASONS } from "../assets/valley/rules.js";
import { still as REST } from "./pose.js";

const scatter = (i) => Math.abs(Math.sin(i * 12.9898 + 4.1) * 43758.5453) % 1;
const P = (more) => ({ ...REST, ...more });
const beat = (time, every, n = 2) => Math.floor(time / every) % n;
/** The ground is seen from above and from the side: a ring is half as high as it is wide. */
const FLAT = 0.52;
/** Seconds of the screen that each one lasts. */
export const LASTS = { feast: 9, murmur: 6, exile: 5, offering: 5, pushed: 5, pardon: 5 };
/** How far one stands from the other, in pixels. */
const [WIDE, DEEP] = [17, 10];
/** How near to its middle each crowd begins, how far it goes, and how many have room in it. */
const SPREADS = {
  feast: { near: 0, far: 118, most: 36 },
  murmur: { near: 0, far: 112, most: 30 },
  ring: { near: 36, far: 92, most: 16 },
};
/** A village is full of houses: the middle of a crowd goes at most this far from the tree, to where there is more room. */
const [ASIDE, BEFORE] = [90, 70];
/** From here on someone looks at it from where they are. */
const SEES = 300;
const FLAGS = ["#e0567a", "#ffd35c", "#3fa7c4", "#fff4e2", "#8a5fc0"];
/** The poles with lights, one in each part of the ring, as near as possible to this far from the tree. */
const POLES = 6;
const FENCE = 112;
const POLE = 40;
const WARM = [1, 0.72, 0.36];
/** What is on the boards of who is tired: an empty drop, a hand that takes, a load, and the gate. */
const grid = (text) => text.trim().split(/\s+/);
const EMPTY = grid("...o... ..o.o.. ..o.o.. .o...o. .o...o. .o...o. ..ooo..");
const BOARD = {
  poor: EMPTY,
  hungry: EMPTY,
  theft: grid("..o.o.. o.o.o.. o.o.o.o ooooo.o ooooooo .ooooo. ..ooo.."),
  carried: grid(".ooooo. .ooooo. .ooooo. ...o... .ooooo. ...o... ..o.o.."),
  pushed: grid("oooo... o...... o..o... o.ooooo o..o... o...... oooo..."),
};

/** Who is tired of how they live: the ones that society.js counts in the winter. */
export const isTired = (d, now) => Boolean(d.tired) && Math.floor(now / SEASON) - d.tired.turn < SEASONS;
/** What each one of them is to who is sent away: 1 a friend, -1 who is against them, or 0. */
export function sides({ dwellers }, e) {
  const found = new Map();
  for (const d of dwellers) {
    const t = d.ties?.find((t) => t.who === e.family && t.life === e.life);
    if (t) found.set(d.family, t.worth >= FRIEND ? 1 : t.worth <= RIVAL ? -1 : 0);
  }
  return found;
}

/**
 * Who comes to it, the first ones to the best places. `able(d)`: can this one come? `minds`: see `sides`.
 * In a feast, who loves the god. Of the ones who are tired, all. Around who goes away, who has something to do with them.
 */
export function cast(e, state, able, minds = new Map()) {
  const all = state.dwellers.filter((d) => d.family !== e.family && able(d));
  if (e.what === "feast") return all.filter((d) => (d.faith ?? 0) >= 0.5).sort((a, b) => b.faith - a.faith);
  if (e.what === "murmur") return all.filter((d) => isTired(d, state.now));
  const weight = (d) => Math.abs(minds.get(d.family) ?? 0) + (e.what === "offering" && (d.faith ?? 0) <= -0.5 ? 2 : 0);
  return all.sort((a, b) => weight(b) - weight(a));
}

/**
 * The places of a crowd, from its middle, the nearest first: [x, y]. `bare(x, y)`: can someone be seen there? `away`: to what
 * side who is sent away goes, which stays open.
 */
export function places(what, bare, away = null) {
  const { near, far, most } = SPREADS[what] ?? SPREADS.ring;
  const found = [];
  for (let j = -Math.ceil((far * FLAT) / DEEP); j * DEEP <= far * FLAT; j++)
    for (let i = -Math.ceil(far / WIDE); i * WIDE <= far; i++) {
      // Each row stands between the ones of the row before it, and nobody stands in a line.
      const x = (i + (j % 2 ? 0.5 : 0)) * WIDE + Math.round(scatter(i * 7 + j * 31) * 4 - 2);
      const y = j * DEEP + Math.round(scatter(i * 5 + j * 17) * 4 - 2);
      const long = Math.hypot(x, y / FLAT);
      if (long < near || long > far) continue;
      if (away !== null && Math.cos(Math.atan2(y / FLAT, x) - away) > 0.75) continue;
      found.push([x, y, long]);
    }
  const free = [];
  for (const [x, y] of found.sort((a, b) => a[2] - b[2])) if (free.length < most && bare(x, y)) free.push([x, y]);
  return free;
}
/** The best middle for a crowd, from the tree: [x, y]. It is where most of them are seen, and not far. In a ring someone
 * stands in the middle of it, so this one has to be seen too: from where they are, to the nearest good place. */
export function centre(what, bare) {
  const ring = !SPREADS[what];
  const { far } = SPREADS[what] ?? SPREADS.ring;
  // How much of the one in the middle is hidden. The whole of it is worth more than any room around.
  const hides = (x, y) => [-15, 0, 15].reduce((n, by) => n + !bare(x + by, y) + !bare(x + by, y - 9), 0);
  const [aside, before] = ring ? [ASIDE * 1.8, BEFORE * 1.6] : [ASIDE, BEFORE];
  const [dx, dy] = [22, 14];
  const open = [];
  for (let y = -56; y <= before + far * FLAT; y += dy)
    for (let x = -aside - far; x <= aside + far; x += dx) if (bare(x, y)) open.push([x, y]);
  let best = [0, 0, Number.NEGATIVE_INFINITY];
  for (let y = ring ? -before : 0; y <= before; y += dy)
    for (let x = -aside; x <= aside; x += 18) {
      const room = open.filter(([a, b]) => Math.hypot(a - x, (b - y) / FLAT) < far).length;
      const good = room - Math.hypot(x, y * 1.2) / 6 - (ring ? hides(x, y) * 15 : 0);
      if (good > best[2]) best = [x, y, good];
    }
  return best.slice(0, 2);
}
/** Where the lights of a feast stand: [x, y], from the tree. */
export function poles(bare) {
  const found = [];
  for (let n = 0; n < POLES; n++)
    for (const [turn, far] of [0, 0.25, -0.25].flatMap((t) => [0, 16, -16, 32, -32].map((f) => [t, FENCE + f]))) {
      const angle = ((n + 0.25 + turn) / POLES) * Math.PI * 2;
      const p = [Math.cos(angle) * far, Math.sin(angle) * far * FLAT];
      if (!bare(...p)) continue;
      found.push(p);
      break;
    }
  return found;
}

/**
 * `middle` and `gate`: where these are in the picture. `bare(m, x, y)`: is there nothing in front of this place?
 * `dust(x, y, time)` and `glow(x, y, time)`: a little earth, and a little gold in the air. `pose`: the gestures of drama.js.
 */
export function create({ middle, gate, still, bare, dust, glow, pose }) {
  const { hop, face, back, gaze } = pose;
  let now = null; // { e, alone, at, from, until, who: Map(family -> { x, y, turn, n }), minds, lights }

  /** It begins, or begins again. `able(d)`: can this one come? Nobody is made to wake up. Gives the middle of it. */
  function begin(e, m, feet, time, able) {
    const alone = e.what !== "feast" && e.what !== "murmur";
    const from = alone ? feet.get(e.family) : middle;
    now = null;
    if (!from || !LASTS[e.what]) return null;
    const minds = alone ? sides(m.state, e) : new Map();
    const all = cast(e, m.state, able, minds);
    const near = (x, y) => bare(m, from.x + x, from.y + y);
    const [dx, dy] = centre(e.what, near);
    const at = { x: from.x + dx, y: from.y + dy };
    const open = (x, y) => near(x + dx, y + dy);
    const away = alone ? Math.atan2((gate.y - at.y) / FLAT, gate.x - at.x) : null;
    const free = places(e.what, open, away).map(([x, y]) => ({ x: at.x + x, y: at.y + y, turn: Math.atan2(y, x) }));
    const who = new Map();
    for (const [n, p] of free.entries()) {
      // Of the next ones, the one who is nearer: so they do not cross the whole valley to change places.
      const next = all.slice(0, 8);
      if (!next.length) break;
      const far = (d) => Math.hypot(feet.get(d.family).x - p.x, feet.get(d.family).y - p.y);
      const d = next.reduce((a, b) => (far(b) < far(a) ? b : a));
      all.splice(all.indexOf(d), 1);
      who.set(d.family, { ...p, n });
    }
    const lights = e.what === "feast" ? poles(near).map(([x, y]) => ({ x: from.x + x, y: from.y + y })) : [];
    now = {
      e,
      alone,
      at: alone ? at : { x: from.x, y: from.y },
      from: time,
      until: time + LASTS[e.what],
      who,
      minds,
      lights,
    };
    return at;
  }

  const DOES = {
    /** One hop after the other all around the tree, and they sing. */
    feast(act, d, place, time) {
      const k = (time / 0.62 + place.turn / Math.PI) % 1;
      act.body = still ? P({ up: 1, tall: 1 }) : { ...hop(k, 6), sway: d.family % 2 ? 1 : -1 };
      act.mouth = still ? "beam" : ["gasp", "o", "beam", "o"][(beat(time, 0.31, 4) + place.n) % 4];
      const turn = Math.floor(time / 1.1 + scatter(d.family));
      if (!still && turn !== place.glows && scatter(turn * 3.1 + d.family) < 0.3) glow(place.x, place.y - 14, time);
      place.glows = turn;
    },
    /** A foot on the ground, all at the same time. */
    murmur(act, _, place, time) {
      const down = still ? 1 : beat(time, 0.42);
      act.body = P({ tall: down ? -2 : 1, wide: down ? 2 : 0, lean: 1, lift: down || still ? 0 : 2, nod: down });
      act.mouth = down ? "gasp" : "flat";
      const step = Math.floor(time / 0.84);
      if (down && !still && step !== place.step && place.n % 2 === step % 2) dust(place.x, place.y, time);
      place.step = step;
      if (place.n % 3 === 1) act.carries = "board";
    },
    /** Who is against them shows the back after a moment, who is a friend leans to them, and who fears bows to the sky. */
    exile(act, d, _, __, at, t) {
      const mind = now.minds.get(d.family) ?? 0;
      if (now.e.what === "offering" && (d.faith ?? 0) <= -0.5) {
        act.body = P({ tall: -3, wide: 2, lean: 2, nod: 3 });
        gaze(0, 1);
      } else if (mind > 0) act.body = P({ tall: 1, lean: 2, wide: -1 });
      else if (mind < 0 && t > 0.9 + scatter(d.family) * 0.9) {
        back(at, now.at);
        act.body = P({ tall: 1, lean: 1 });
      }
    },
  };
  /** The arrow over who it is about. */
  function points(put, dot, time) {
    const [x, y] = [Math.round(now.at.x), Math.round(now.at.y) - 27 - (still ? 0 : beat(time, 0.4) * 2)];
    put(997, () => {
      for (const [j, wide] of [13, 13, 13, 9, 5, 1].entries()) dot("#4a1241", x - (wide >> 1), y + j, wide, 2);
      for (const [j, wide] of [11, 11, 7, 3].entries()) dot("#ffd35c", x - (wide >> 1), y + 1 + j, wide, 1);
    });
  }
  DOES.offering = DOES.pushed = DOES.pardon = DOES.exile;

  return {
    begin,
    end() {
      now = null;
    },
    /** What is on now, or null. */
    get on() {
      return now?.e.what ?? null;
    },
    /** How many came. */
    get many() {
      return now?.who.size ?? 0;
    },
    step(time) {
      if (now && time > now.until) now = null;
      return now !== null;
    },
    has: (family) => now?.who.has(family) ?? false,
    about: (family) => now !== null && now.e.family === family,
    /** Who it is about comes to the middle, where the camera sees them. */
    leads(act, at, time) {
      const far = Math.hypot(now.at.x - at.x, now.at.y - at.y);
      at.late = time + 2.5;
      Object.assign(act, { x: now.at.x, y: now.at.y, speed: Math.max(120, far * 3.6), far: true, stays: false });
      act.still = far <= 4;
    },
    /** What someone does in it: fills `act`, and says if there was something to do. See `of` in drama.js. */
    of(act, d, at, time, resting) {
      const place = now.who.get(d.family);
      if (!place) {
        // The others look, from where they are. Who hates the god does not look at a feast.
        if (!resting || Math.hypot(at.x - now.at.x, at.y - now.at.y) > SEES) return false;
        act.stays = true;
        if (now.e.what === "feast" && (d.faith ?? 0) <= -0.5) back(at, now.at);
        else face(at, now.at);
        return true;
      }
      const wait = still ? 0 : (place.n % 7) * 0.06;
      const t = time - now.from - wait;
      if (t < 0) {
        act.stays = true;
        return true;
      }
      const far = Math.hypot(place.x - at.x, place.y - at.y);
      at.late = time + 2.5; // and when it ends they hurry back
      Object.assign(act, { x: place.x, y: place.y, speed: Math.max(120, far * 3.6), far: true });
      if (far > 4) return true;
      act.still = true;
      face(at, now.at);
      DOES[now.e.what](act, d, place, time, at, t);
      return true;
    },
    /** A board on a stick, with what they are tired of. */
    board({ put, dot }, at, depth, up) {
      const rows = BOARD[now?.e.cause];
      if (!rows) return;
      const [x, y] = [Math.round(at.x) + 7, Math.round(at.y) - 31 - up];
      put(depth + 0.05, () => {
        dot("#4a1241", x, y + 10, 2, 16);
        dot("#4a1241", x - 6, y - 1, 13, 12);
        dot("#fff4e2", x - 5, y, 11, 10);
        for (const [j, row] of rows.entries())
          for (let i = 0; i < 7; i++) if (row[i] === "o") dot("#a81c3a", x - 3 + i, y + 2 + j);
      });
    },
    /** The poles of a feast, with lights, and the flags between them and the tree. */
    draw({ put, dot, lamp, depthAt }, time) {
      if (now?.alone) points(put, dot, time);
      if (!now?.lights.length) return;
      const grows = still ? 1 : Math.max(0, Math.min(1, (time - now.from) / 0.45, (now.until - time) / 0.3));
      if (grows === 0) return;
      const top = { x: middle.x - 2, y: middle.y - 52 };
      for (const [n, p] of now.lights.entries()) {
        const high = Math.round(POLE * grows);
        const head = { x: Math.round(p.x), y: Math.round(p.y) - high };
        put(depthAt(p.x, p.y) ?? 0, () => {
          dot("#4a1241", head.x - 1, head.y, 3, high);
          dot("#b07a4a", head.x, head.y, 1, high - 1);
          dot("#4a1241", head.x - 3, head.y - 7, 7, 8);
          dot("#ffdc76", head.x - 2, head.y - 6, 5, 6, "glows");
          dot("#ffffd9", head.x - 1, head.y - 5, 2, 3, "glows");
        });
        lamp(head.x, head.y - 3, 70, WARM, 1, 16);
        // The string hangs, and each flag moves a little by itself.
        put(994, () => {
          const long = Math.round(Math.hypot(top.x - head.x, top.y - head.y) / 3);
          for (let i = 0; i <= long; i++) {
            const k = i / long;
            if (k > grows) break;
            const x = head.x + (top.x - head.x) * k;
            const y = head.y + (top.y - head.y) * k + Math.sin(k * Math.PI) * 13;
            dot("#4a1241", x, y, 3, 1);
            if (i % 4 !== 2) continue;
            const blows = still ? 0 : Math.round(Math.sin(time * 3 + i + n));
            const colour = FLAGS[((i / 2 + n * 2) % FLAGS.length) | 0];
            dot(colour, x - 1, y + 1, 5, 2);
            dot(colour, x + (blows > 0 ? 1 : 0), y + 3, 3, 2);
            dot(colour, x + 1 + blows, y + 5, 1, 1);
          }
        });
      }
    },
  };
}
