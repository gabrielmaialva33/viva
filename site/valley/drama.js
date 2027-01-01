// What they do to each other, in the body: who broods, who strikes, who shares, who is sent away. society.js says what
// happened, and this only says where they stand, how, and where they look. No feeling is added here: the face is still the
// one that the kernel gives. While nothing happens between them this does nothing, and makes nothing.
// stage.js calls it at a few places, marked "society".
import { bond, intent } from "../assets/valley/society.js";
import { still as REST } from "./pose.js";

const scatter = (i) => Math.abs(Math.sin(i * 12.9898 + 4.1) * 43758.5453) % 1;
const P = (more) => ({ ...REST, ...more });
const beat = (time, every, n = 2) => Math.floor(time / every) % n;

/** What is heard when the two of them are together. */
const HEARD = { quarrel: "push", theft: "snatched", fed: "given", forgave: "peace", pardon: "peace" };

/** How near they stand, in pixels: to hurt, to push and to share. */
const ARM = 21;
const CHEST = 15;
const CLOSE = 13;
/** Seconds of the screen. When the stone arrives, from the moment that the two are together, and what comes after it. */
const BLOW = 0.42;
const FROZEN = 1.1;
const LOOKS = 2.3;
const BURIES = 3.9;
const FLEES = 1.9;
/** How long a body stays there, in seconds of the valley. */
const LIES = 420;
/** A fact older than this, in seconds of the valley, is not played: the page was closed meanwhile. */
const FRESH = 40;
/** How long each scene is, after the two are together, and if the first one goes to the other. */
const SCENES = {
  quarrel: { long: 2.9, near: CHEST },
  theft: { long: 2.1, near: CHEST },
  fed: { long: 2.6, near: CLOSE },
  forgave: { long: 3.6, near: CLOSE },
  murder: { long: BURIES, near: ARM },
  attack: { long: 1.9, near: ARM },
  envy: { long: 3.2 },
  swears: { long: 3.4 },
  "let go": { long: 2.2 },
  stopped: { long: 2.2 },
  suspects: { long: 4.6, wait: BURIES },
  blamed: { long: 2.8, wait: 1.6 },
  exile: { long: Number.POSITIVE_INFINITY },
  offering: { long: Number.POSITIVE_INFINITY },
  pardon: { long: 3.2 },
  marked: { long: 2 },
  refused: { long: 2 },
};
/** How long the valley stops for a new age, and for a feast. The wave goes this many pixels each second. */
const AGE = 5;
const WAVE = 105;
const FEAST = 9;
/** How often they look for who they like, and how many pairs are seen at once. */
const MEETS = 9;
const PAIRS = 4;
/** A dead face. Nothing is felt there. */
const GONE = { left: "shut", right: "shut", brows: ["", ""], mouth: "flat", blush: 0, tear: 0, sweat: 0, gx: 0, gy: 0 };
const TIES = { grudge: "#a81c3a", rival: "#b06a9a", debt: "#3f8fb8", friend: "#1f8f4d", love: "#e0567a" };

const far = (a, b) => Math.hypot(a.x - b.x, (a.y - b.y) * 1.6);

/** A small stone that rolls: eight pictures of it, in colours and in relief. */
const WIDE = 11;
const ROCK = ["#4a1241", "#6f5483", "#9a80ab", "#cdb9da", "#f3e9f7"];
function stones(density) {
  const size = WIDE * density;
  return Array.from({ length: 8 }, (_, turn) => {
    const made = [0, 1].map(() => Object.assign(document.createElement("canvas"), { width: size, height: size }));
    const pens = made.map((c) => c.getContext("2d"));
    const angle = (turn * Math.PI) / 4;
    for (let j = 0; j < size; j++)
      for (let i = 0; i < size; i++) {
        const [x, y] = [((i + 0.5) / size) * 2 - 1, ((j + 0.5) / size) * 2 - 1];
        // It is not round: that is how one sees that it turns.
        const side = Math.atan2(y, x) - angle;
        const edge = 0.93 + Math.cos(side * 3) * 0.07;
        const r = Math.hypot(x, y) / edge;
        if (r > 1) continue;
        const [u, v] = [x * Math.cos(angle) + y * Math.sin(angle), y * Math.cos(angle) - x * Math.sin(angle)];
        const crack = Math.abs(u - 0.3 * v) < 0.11 && v > -0.55 && v < 0.3;
        const light = 2.5 - x * 1.2 - y * 1.4 - (crack ? 1.4 : 0) + (u > 0.4 && v > 0.2 ? 0.5 : 0);
        const rim = r > 1 - 2.1 / WIDE;
        pens[0].fillStyle = rim ? ROCK[0] : ROCK[Math.max(1, Math.min(4, Math.round(light)))];
        const up = [x * 0.7, -y * 0.7].map((n) => Math.round((n + 1) * 127.5));
        pens[1].fillStyle = `rgb(${up[0]} ${up[1]} 0)`;
        for (const pen of pens) pen.fillRect(i, j, 1, 1);
      }
    return made;
  });
}

/** Where else they can stand, from where the other one is. */
const PLACES = Array.from({ length: 99 }, (_, i) => [((i % 11) - 5) * 11, (Math.floor(i / 11) - 4) * 9]).sort(
  (a, b) => Math.hypot(...a) - Math.hypot(...b),
);
/** How long a stone needs to be all green, in seconds of the valley. */
const MOSSY = 1500;
const GREENS = ["#1f8f4d", "#6cc24a", "#a8e05f"];
/** The size of someone who lies on the ground. */
const [LONG, HIGH] = [48, 24];

/**
 * `hear(what, at)`: something makes a sound now, one of `deeds` in sound.js.
 * `lost(body, time)`: the stone arrived, and this one dies now. `dust(x, y, time)`: a little earth from a foot.
 * `middle` and `gate`: where these are in the picture. `paint(to, up, who, body, x, y)`: a body on two canvases, in colours
 * and in relief. `bare(m, x, y)`: is there nothing in front of this place?
 */
export function create({ density, still, lost, dust, glow, middle, gate, paint, bare, hear = () => {} }) {
  /** Who is in a scene: family -> { what, a, b, time, met, ... }. Two of them share the same one. */
  const scenes = new Map();
  /** Who was killed by another one, from the blow until the earth takes them. */
  const bodies = [];
  /** Who has just gone through the gate. */
  const walkers = [];
  /** What the others look at: { kind, x, y }, for the eyes. */
  const sights = [];
  /** Two who like each other and have nothing to do: family -> { who, side, moves, loves }. */
  const pairs = new Map();
  const act = {};
  let seen = null;
  let feast = Number.NEGATIVE_INFINITY;
  let age = null; // { time, road }
  let paired = Number.NEGATIVE_INFINITY;
  let out = 0; // of how many the valley has just said if they stay
  let hunts = 0; // how many stand beside someone with a stone
  let rock = null;
  let now = 0;

  /** A body on its side: turned a quarter, and the light comes from where it has to. It is made once for each one. */
  function lying(o, way) {
    const made = [0, 1].map(() =>
      Object.assign(document.createElement("canvas"), { width: LONG * density, height: HIGH * density }),
    );
    const pens = made.map((c) => c.getContext("2d"));
    for (const pen of pens) {
      pen.imageSmoothingEnabled = false;
      pen.setTransform(0, way * density, -way * density, 0, (LONG / 2 - way * 7) * density, (HIGH - 9) * density);
    }
    paint(pens[0], pens[1], { ...o, mood: "AWAKE", flip: false, face: GONE }, P({ sway: -1, nod: 1 }), 0, 0);
    const up = pens[1].getImageData(0, 0, made[1].width, made[1].height);
    for (let i = 0; i < up.data.length; i += 4) {
      const [right, high] = [up.data[i], up.data[i + 1]];
      up.data[i] = way > 0 ? 255 - high : high;
      up.data[i + 1] = way > 0 ? right : 255 - right;
    }
    pens[1].putImageData(up, 0, 0);
    return made;
  }
  const side = (from, to) => (from.x < to.x ? -1 : 1);
  /** Where the two of them can be seen: { x, y, way }, as near as possible to where the other one is, with nothing in front
   * of them and nobody in between. `way`: at which side the first one stands. */
  function choose(m, from, p, near, feet) {
    const first = Math.abs(from.x - p.x) < 60 && Math.abs(from.x - p.x) > 7 ? side(from, p) : p.x < middle.x ? -1 : 1;
    let best = null;
    for (const [i, [dx, dy]] of PLACES.entries())
      for (const way of [first, -first]) {
        const [x, y] = [p.x + dx, p.y + dy];
        let bad = i * 0.5 + (way === first ? 0 : 0.6);
        if (best && bad >= best.bad) continue;
        for (const q of [x, x + way * near]) if (!bare(m, q, y)) bad += 40;
        for (const o of feet.values())
          if (o !== from && o !== p && Math.abs(o.x - x - (way * near) / 2) < near / 2 + 9 && Math.abs(o.y - y) < 8)
            bad += 4;
        if (!best || bad < best.bad) best = { x, y, way, bad };
      }
    return best;
  }
  /** The place for what one has in mind with another one: it is looked for only once. */
  function placed(m, d, at, p, feet) {
    const { who, n } = d.aim;
    if (at.beside?.who !== who || at.beside.n !== n) at.beside = { ...choose(m, at, p, ARM, feet), who, n };
    return at.beside;
  }

  function start(f, m, feet) {
    const { state } = m;
    const plan = SCENES[f.what];
    if (!plan) return;
    const { what, family: a, with: b } = f;
    const s = { what, a, b, time: now, met: null, fact: f, long: plan.long, near: plan.near, wait: plan.wait ?? 0 };
    if (what === "suspects") {
      // They look for who is missing, if the body is somewhere near.
      const at = feet.get(a);
      s.body = at && bodies.find((o) => o.family === f.of && far(o, at) < 170);
      s.wait = s.body ? s.body.time - now + BURIES : 0.3;
    }
    if (what === "blamed") s.wait = Math.max(0.3, lands() - now + 1.2);
    if (what === "exile" || what === "offering" || what === "pardon") {
      // Each one turns to them or away from them, as they already were to each other.
      s.minds = new Map();
      for (const d of state.dwellers) {
        const t = d.ties?.find((t) => t.who === a);
        if (t) s.minds.set(d.family, Math.sign(Math.trunc(t.worth)));
      }
    }
    if (what === "murder") {
      const at = feet.get(b);
      if (!at) return;
      s.victim = fall(b, at, state);
    }
    if (s.near) {
      const [p, q] = [feet.get(a), s.victim ?? feet.get(b)];
      if (!p || !q) return;
      const known = p.beside?.who === b ? p.beside : null;
      // Who was struck is already where they are.
      s.spot = s.victim ? { x: q.x, y: q.y, way: known?.way ?? side(p, q) } : (known ?? choose(m, p, q, s.near, feet));
      s.side = s.spot.way;
    }
    scenes.set(a, s);
    if (b !== undefined && s.near && !s.victim) scenes.set(b, s);
  }

  /** Reads what is new, once in each picture, before anyone is drawn. */
  function read(m, time, feet) {
    const { state } = m;
    now = time;
    sights.length = 0;
    out = 0;
    hunts = 0;
    // A plain loop: it makes nothing, and this runs in each picture.
    for (let i = 0; i < state.dwellers.length; i++) if (state.dwellers[i].aim?.strikes) hunts += 1;
    if (seen === null || state.told < seen) seen = state.told;
    if (state.told > seen) {
      for (const f of state.facts) {
        if (f.n < seen || state.now - f.at > FRESH) continue;
        if (f.what === "feast") {
          feast = time;
          hear("feast");
        } else if (f.what === "age") age = { time, road: f.road };
        else start(f, m, feet);
      }
      seen = state.told;
    }
    if (scenes.size)
      for (const [family, s] of scenes) {
        meet(s, feet);
        if (s.minds) out += 1;
        if (s.met === null ? time - s.time > 9 + s.wait : time - s.met > s.long) {
          scenes.delete(family);
          const at = feet.get(family);
          if (at && s.near) at.late = time + 2.5;
        } else if (s.what === "quarrel" && s.met !== null && family === s.a) {
          const at = feet.get(s.b);
          if (at) sights.push({ kind: "fight", x: at.x, y: at.y });
        }
      }
    if (bodies.length) {
      for (const o of bodies) {
        if (o.time === Number.POSITIVE_INFINITY) {
          // Nobody is there to strike: it happened while the page looked at something else.
          if (time - o.fell > 2.5) Object.assign(o, { time, kind: "body" });
          else continue;
        }
        if (time >= o.time && !o.told) {
          o.told = true;
          lost(o, time);
          hear("blow", o);
        }
        if (time >= o.time && !o.hidden) sights.push(o);
      }
      const left = bodies.filter((o) => state.now - o.at < LIES && state.now >= o.at);
      if (left.length < bodies.length) bodies.splice(0, bodies.length, ...left);
    }
    if (walkers.length && time - walkers[0].time > 3) walkers.shift();
    if (age && time - age.time > AGE) age = null;
    if (time - paired > MEETS) {
      paired = time;
      pair(m, feet);
    }
    return sights;
  }
  function meet(s, feet) {
    if (s.met !== null) return;
    if (now - s.time < s.wait) return;
    if (!s.near || still) {
      s.met = now;
      return blow(s, feet);
    }
    const [p, q] = [feet.get(s.a), s.victim ?? feet.get(s.b)];
    // It does not wait for ever: a second and a half is enough for a seed that hurries.
    if (!p || !q || Math.abs(p.x - s.spot.x - s.side * s.near) + Math.abs(p.y - s.spot.y) < 3 || now - s.time > 1.5) {
      s.met = now;
      blow(s, feet);
    }
  }
  /** The two are together: when does the stone arrive? */
  function blow(s, feet) {
    const at = feet.get(s.a);
    if (at && HEARD[s.what]) hear(HEARD[s.what], at);
    if (!s.victim) return;
    Object.assign(s.victim, { time: now + (still ? 0 : BLOW), side: -s.side, by: s.a, unseen: !s.fact.seen });
  }
  /** Someone who was killed stands there until the stone arrives. */
  function fall(family, at, state) {
    const time = Number.POSITIVE_INFINITY;
    const body = { ...at, family, cause: "murdered", kind: "body", at: state.now, fell: now, time, side: 1 };
    bodies.push(body);
    return body;
  }
  const lands = () =>
    bodies.reduce((last, o) => (o.time < Number.POSITIVE_INFINITY ? Math.max(last, o.time) : last), 0);

  /** Two who are friends and at home stand side by side, when there is room for it. */
  function pair(m, feet) {
    const { state } = m;
    pairs.clear();
    for (const d of state.dwellers) {
      if (pairs.size >= PAIRS * 2) break;
      if (!d.ties?.length || pairs.has(d.family) || !rests(d)) continue;
      const t = d.ties.reduce((a, b) => (b.worth > a.worth ? b : a));
      const kind = bond(t);
      if (kind !== "friend" && kind !== "love" && kind !== "debt") continue;
      const o = state.dwellers[t.who];
      if (!o || o.life !== t.life || pairs.has(o.family) || !rests(o)) continue;
      const [p, q] = [feet.get(d.family), feet.get(o.family)];
      if (!p || !q || p.dug !== undefined || q.dug !== undefined || far(p, q) > 70) continue;
      const free = [side(p, q), -side(p, q)].find((way) => {
        const [x, y] = [q.x + way * CLOSE, q.y];
        if (!bare(m, x, y)) return false;
        for (const [family, r] of feet)
          if (family !== d.family && Math.abs(r.x - x) < 10 && Math.abs(r.y - y) < 7) return false;
        return true;
      });
      if (free === undefined) continue;
      pairs.set(d.family, { who: o.family, side: free, moves: true, loves: kind === "love" });
      pairs.set(o.family, { who: d.family, side: -free, moves: false, loves: kind === "love" });
    }
  }
  const rests = (d) => d.state === "home" && !d.path.length && !d.fire && !d.aim && !d.offer && !d.waits;

  /** To turn to a point, and to look at it. */
  const face = (at, p) => {
    if (Math.abs(p.x - at.x) > 1) act.flip = p.x < at.x;
    act.eyes = p;
  };
  const back = (at, p) => {
    act.flip = p.x > at.x;
    act.eyes = null;
    act.gaze = true;
    act.gy = 1;
    act.gx = 0;
  };
  const gaze = (gx, gy) => Object.assign(act, { eyes: null, gaze: true, gx, gy });

  /**
   * What someone does now because of another one, or null. It is always the same object, so read it at once:
   * { x, y, speed } where to stand, `stays` to stand still, `flip`, `body` for the pose, `carries` "stone" or "drop".
   * `calm` is false for who sleeps, burns, hides or hangs from the hand.
   */
  function of(d, at, m, time, { feet, held, calm, asleep }) {
    const scene = scenes.size ? scenes.get(d.family) : undefined;
    const busy = scene || d.aim || d.offer || d.waits || age || out || hunts || time - feast < FEAST || pairs.size;
    if (!busy) return null;
    Object.assign(act, { x: null, y: null, speed: 90, stays: false, flip: null, body: null, eyes: null, gaze: false });
    Object.assign(act, { carries: null, stone: 0, drop: 0, rank: null });
    act.still = false;
    if (held) {
      if (scene && !scene.victim) scenes.delete(d.family);
      return null;
    }
    if (scene && (scene.met !== null || scene.near)) {
      play(scene, d, at, time, feet, asleep);
      return act;
    }
    if (d.aim && mind(d, at, m, time, feet, asleep)) return act;
    if (!calm || asleep) return null;
    const hunted = hunts ? threat(d, m, feet) : null;
    if (hunted) {
      // Someone stands there with a stone. They see it only in the last part of it.
      const { beside: spot } = hunted.at;
      if (spot?.who === d.family) Object.assign(act, { x: spot.x, y: spot.y, speed: 30 });
      else act.stays = true;
      if (hunted.k > 0.35) face(at, hunted.at);
      if (hunted.k > 0.35) act.body = P({ lean: -2, tall: -1, dx: still ? 0 : beat(time, 0.07) });
      return act;
    }
    if (age && wave(d, at, time)) return act;
    if (out && parts(d, at, time, feet)) return act;
    if (d.state !== "home" || d.path.length) return null;
    if (time - feast < FEAST) return dance(d, at, time);
    if (d.offer) return thinks(d, time);
    if (d.waits) return begs(d, at, time);
    const two = pairs.get(d.family);
    return two && beside(two, d, at, time, feet) ? act : null;
  }

  /** Who is about to be struck, and by whom. */
  function threat(d, m, feet) {
    for (const o of m.state.dwellers) {
      if (!o.aim?.strikes || o.aim.who !== d.family || o.aim.what !== "kill") continue;
      const from = feet.get(o.family);
      if (from && far(from, at0(feet, d)) < 60) return { at: from, k: wound(o, m) };
    }
    return null;
  }
  const at0 = (feet, d) => feet.get(d.family) ?? middle;
  /** How much of the last moment is over, from 0 to 1. */
  const LAST = 72;
  const wound = (o, m) => Math.max(0, Math.min(1, 1 - (o.aim.strikes - m.state.now) / LAST));

  /** What someone has in mind, before it happens. */
  function mind(d, at, m, time, feet, asleep) {
    const i = intent(m, d);
    if (!i || asleep) return false;
    const to = feet.get(i.who);
    const n = d.family;
    const kills = i.what === "kill";
    if (i.does === "goes") {
      if (kills) {
        // Low, without a hop, and the stone rolls in front of them.
        act.carries = "stone";
        act.body = P({
          tall: -1,
          wide: 1,
          lean: 3,
          nod: 1,
          sway: -1,
          kick: still ? 0 : 1 + beat(time, 0.19),
          lift: still ? 0 : beat(time, 0.19),
        });
        if (to) act.eyes = to;
      } else if (i.what === "steal") {
        // On the tip of the feet, and the eyes go to every side but that one.
        act.body = P({ tall: 1, wide: -2, lift: still ? 0 : beat(time, 0.14), kick: still ? 0 : 1 + beat(time, 0.14) });
        gaze([-1, 1, 1, -1][beat(time, 0.45, 4)], 0);
      } else if (i.what === "feed") act.carries = "drop";
      else if (i.what === "forgive") {
        gaze(0, 1);
      } else if (to) act.eyes = to;
      return true;
    }
    if (!to) return false;
    if (i.does === "strikes") {
      const k = wound(d, m);
      const spot = placed(m, d, at, to, feet);
      const { way } = spot;
      Object.assign(act, { x: spot.x + way * ARM, y: spot.y + 1, rank: 0.06, carries: "stone" });
      act.still = Math.abs(at.x - act.x) + Math.abs(at.y - act.y) < 4;
      face(at, to);
      // Back and forth, slowly and then fast: everyone can see what comes next.
      const fast = 1.3 - k * 0.85;
      const s = still ? -1 : Math.sin((time / fast) * Math.PI * 2);
      act.body = P({
        tall: s < 0 ? -2 : -1,
        wide: s < 0 ? 2 : 1,
        lean: s < -0.3 ? -2 : s > 0.3 ? 3 : 0,
        nod: 1,
        sway: s < 0 ? -1 : 0,
        kick: s < -0.3 ? 1 + beat(time, 0.13) : 0,
      });
      act.body.dx = (at.flip ? 1 : -1) * -Math.round(s * 2);
      act.stone = still ? 0 : Math.round(s * 2);
      if (!still && s < -0.9 && at.scraped !== Math.floor(time / fast)) {
        at.scraped = Math.floor(time / fast);
        dust(at.x + way * 4, at.y, time);
      }
      return true;
    }
    if (i.does === "stares") {
      if (far(at, to) > 130) return false;
      face(at, to);
      act.stays = true;
      if (kills || i.what === "quarrel") act.body = scrape(time, n, 1.5, at);
      return true;
    }
    // Who broods goes on with life. At rest they stay low, turned to the other one, and now and then a foot digs the ground.
    if (d.state !== "home" || d.path.length || far(at, to) > 190) return false;
    face(at, to);
    act.stays = true;
    act.body = scrape(time, n, 2.6, at);
    return true;
  }
  /** As a bull does: low, forward, and a foot that digs. */
  function scrape(time, n, every, at) {
    const t = still ? 9 : (time + scatter(n) * every) % every;
    const digs = t < 0.8;
    const turn = Math.floor((time + scatter(n) * every) / every);
    if (digs && t > 0.2 && at.scraped !== turn) {
      at.scraped = turn;
      dust(at.x + (at.flip ? 5 : -5), at.y, time);
    }
    return P({
      tall: -2,
      wide: 2,
      lean: digs ? 3 : 2,
      nod: 2,
      sway: -1,
      kick: digs ? beat(t, 0.13) * 2 : 0,
      dx: digs ? beat(t, 0.13) : 0,
    });
  }

  /** The scenes of two. `a` did it, and `b` is the other one. */
  function play(s, d, at, time, feet, asleep) {
    const first = d.family === s.a;
    const other = first ? (s.victim ?? (s.b === undefined ? null : feet.get(s.b))) : feet.get(s.a);
    const t = s.met === null ? -1 : time - s.met;
    act.stays = true;
    if (other && s.near) {
      if (!asleep) face(at, other);
      if (first) Object.assign(act, { x: s.spot.x + s.side * s.near, y: s.spot.y + 1, rank: 0.06, stays: false });
      else if (!asleep && d.state === "home" && !d.path.length)
        Object.assign(act, { x: s.spot.x, y: s.spot.y, stays: false });
    } else if (other && !asleep) face(at, other);
    if (t < 0) {
      if (s.what === "fed" && first) act.carries = "drop";
      if ((s.what === "murder" || s.what === "attack") && first) act.carries = "stone";
      return;
    }
    act.still = true;
    (first ? DOES : TAKES)[s.what]?.(t, s, d, at, other, time, asleep);
  }
  const forward = (at, by) => (at.flip ? -by : by);

  const DOES = {
    /** Back, and then with the whole body. And then nobody gives way. */
    quarrel(t, s, d, at, _, time) {
      if (still) act.body = P({ lean: 3, tall: -1 });
      else if (t < 0.28) act.body = P({ tall: -2, wide: 2, lean: -2, dx: forward(at, -3), nod: 1 });
      else if (t < 0.42) act.body = P({ tall: 1, wide: -1, lean: 3, dx: forward(at, 7), nod: -2, sway: -2, lift: 1 });
      else if (t < 0.62) act.body = P({ lean: 3, dx: forward(at, 5), wide: 1 });
      else if (t > 1.2 && t < 1.5)
        act.body = P({ lean: -3, dx: forward(at, -5), wide: 1, lift: 2, kick: 1 + beat(time, 0.06) });
      else if (t < 2.4) act.body = P({ tall: 1, lean: 1, dx: beat(time, 0.08) });
      else back(at, { x: at.flip ? -1e4 : 1e4 });
      if (t > 0.34 && !s.dust) {
        s.dust = true;
        dust(at.x - s.side * 9, at.y, time);
      }
      if (t > 1.2 && s.dust === true) {
        s.dust = 2;
        dust(at.x + s.side * 4, at.y, time);
      }
      if (d.state !== "home" && t > 2.4) act.body = null;
    },
    /** The dew goes to their head. They look to both sides, and go. */
    theft(t, s, _, at, __, time) {
      if (t < 0.35) act.body = P({ tall: -2, wide: 1, lean: 3, nod: 2 });
      else act.body = P({ tall: -1, wide: 1, sway: still ? 0 : beat(time, 0.1) });
      if (t > 0.5) {
        act.flip = beat(t - 0.5, 0.5) === 0 ? at.flip : !at.flip;
        if (t < 1.5) act.flip = t < 1 === s.side < 0;
        gaze(t < 1 ? -1 : 1, 0);
      }
      if (!s.fact.many) {
        // Someone was on guard: back, with nothing.
        act.body = P({ tall: -1, lean: -3, wide: 1, dx: still ? 0 : beat(time, 0.07) });
        gaze(0, 1);
      } else if (t > 0.35) {
        act.carries = "drop";
        act.drop = t < 0.75 && !still ? 1 - (t - 0.35) / 0.4 : 0;
        act.from = { x: -s.side * CHEST, y: 4 };
        at.loot = time + 7;
      }
    },
    /** The drop goes from one head to the other. */
    fed(t, s) {
      act.carries = t < 1.5 ? "drop" : null;
      if (t > 0.5 && t < 1.5) {
        act.body = P({ lean: 3, tall: t < 1.2 ? 0 : -1 });
        act.drop = Math.min(1, (t - 0.5) / 0.9);
        act.from = { x: -s.side * (CLOSE - 2), y: -Math.sin(act.drop * Math.PI) * 7 };
      } else if (t > 1.7 && t < 2.1 && !still) act.body = hop((t - 1.7) / 0.4, 4);
    },
    /** Down to the ground, and then their heads are together. */
    forgave(t, _, __, ___, ____, time) {
      if (t < 1.5) {
        act.body = P(
          t < 0.3 || t > 1.2 ? { tall: -1, lean: 1, wide: 1 } : { tall: -2, lean: 3, wide: 2, sway: 2, nod: 3 },
        );
        gaze(0, 1);
      } else act.body = P({ lean: 3, sway: 2, nod: still ? 0 : beat(time, 0.9) });
    },
    /** One blow. After it they do not move, and look at what they did. If nobody saw, they cover it with earth. */
    murder(t, s, _, at, other, time) {
      act.carries = t < BLOW ? "stone" : null;
      if (t < BLOW && !still) {
        const back_ = t < 0.24;
        act.body = back_
          ? P({ tall: -2, wide: 3, lean: -3, dx: forward(at, -4), nod: 2 })
          : P({ tall: 1, wide: -1, lean: 3, dx: forward(at, 6), nod: -3, sway: -3, lift: 2 });
        act.stone = back_ ? -3 : Math.round(((t - 0.24) / (BLOW - 0.24)) * (ARM - 8));
        act.fast = !back_;
        return;
      }
      act.eyes = { x: other.x, y: other.y + 40 };
      if (t < BLOW + 0.16) act.body = P({ lean: 3, dx: forward(at, 5), tall: -1, wide: 2 });
      else if (t < FROZEN + BLOW) act.body = P({ tall: 1, wide: -1, lean: -1, nod: -1 });
      else if (!other.unseen) {
        // They were seen: the eyes go round, and then they run.
        act.flip = beat(t - FROZEN - BLOW, 0.34) === 0 ? !at.flip : at.flip;
        gaze(beat(t, 0.34) ? 1 : -1, 0);
        act.body = P({ tall: -1, wide: 1, dx: still ? 0 : beat(time, 0.06) });
        if (t > FLEES) s.long = 0;
      } else if (t < LOOKS + BLOW) {
        const turn = beat(t - FROZEN - BLOW, 0.6);
        act.flip = turn === 0;
        gaze(turn === 0 ? -1 : 1, 0);
        act.body = P({ tall: -1, wide: 1 });
      } else {
        act.x = other.x + s.side * 9;
        const k = beat(time, 0.11);
        act.body = P({
          tall: -1,
          wide: 1,
          lean: 3,
          kick: still ? 0 : 1 + k,
          dx: still ? 0 : k,
          sway: k ? -1 : 1,
          nod: 1,
        });
        if (other.hides === undefined) hear("earth", other);
        other.hides ??= time;
        other.hidden = t > LOOKS + BLOW + 0.6;
      }
      // Someone who pushes earth or stands over a body has to be seen whole.
      act.rank = 0.1;
    },
    attack(t, _, __, at, ___, time) {
      act.carries = "stone";
      if (t < 0.24) {
        act.body = P({ tall: -2, wide: 3, lean: -3, dx: forward(at, -4), nod: 2 });
        act.stone = -3;
      } else if (t < BLOW) {
        act.body = P({ tall: 1, lean: 3, dx: forward(at, 6), nod: -3, sway: -3, lift: 2 });
        act.stone = Math.round(((t - 0.24) / (BLOW - 0.24)) * (ARM - 10));
      } else {
        // The shell held, and the stone comes back.
        const k = Math.min(1, (t - BLOW) / 0.5);
        act.stone = Math.round((ARM - 10) * (1 - k));
        act.body = P({ tall: t < 1 ? 1 : -1, lean: -2, dx: t < 1 && !still ? beat(time, 0.06) : 0 });
      }
    },
    /** They saw where the gift went. Their own head is empty. */
    envy(t, _, __, at, other) {
      if (!other) return gaze(0, 1);
      if (t < 1.5) act.body = P({ tall: 1, lean: 2, wide: -1 });
      else if (t < 1.9) act.body = P({ tall: -1, wide: 1, nod: 1 });
      else {
        back(at, other);
        act.body = P({ tall: -1, wide: 1, nod: 2, sway: 1 });
      }
    },
    swears(_, __, d, at, ___, time) {
      act.body = scrape(time, 0, 1.1, at);
      if (d.path.length) act.stays = false;
    },
    /** It goes out of the body, and the back turns. */
    "let go"(t, _, __, at, other) {
      if (t < 0.5) act.body = P({ tall: 2, wide: -1, nod: -1 });
      else if (t < 1.2) act.body = P({ tall: -1, wide: 1, nod: 2 });
      else if (other) back(at, other);
    },
    /** They are at the place, and then they look for who did it. */
    suspects(t, s, _, at, other, time) {
      if (s.body && t < 3) {
        Object.assign(act, { x: s.body.x + side(at, s.body) * 15, y: s.body.y + 1, speed: 70, stays: false });
        face(at, s.body);
        act.eyes = { x: s.body.x, y: s.body.y + 40 };
        if (Math.abs(at.x - act.x) > 2) {
          act.still = false;
          if (!s.found) s.met += Math.min(0.1, time - (s.last ?? time));
          s.last = time;
          if (now - s.time > 14) s.found = true;
          return;
        }
        s.found ??= time;
        s.body.hidden = false;
        s.body.hides = undefined;
        if (t < 0.5 && !still) act.body = P({ tall: 2, wide: -1, nod: -2, lift: 12 * t * (0.5 - t) * 4, lean: -1 });
        else act.body = P({ tall: -2, wide: 2, lean: 2, nod: 3, sway: 1 });
        return;
      }
      if (!other) return;
      face(at, other);
      act.body = P({ tall: 1, lean: 2, wide: -1 });
    },
    /** They look at whoever gave the first apple. */
    blamed(t) {
      act.body = P({ up: 1, tall: 1, lean: -1, sway: -1, nod: t > 1.9 ? 2 : 0 });
      gaze(0, t > 1.9 ? 1 : -1);
    },
    exile(t, _, d, at, __, time) {
      if (d.state !== "leaving") {
        act.stays = false;
        scenes.delete(d.family);
        return;
      }
      if (t < 2.2) {
        act.flip = beat(t, 0.75) === 0;
        gaze(beat(t, 0.75) === 0 ? -1 : 1, 0);
        act.body = P({ tall: -1, wide: 1, nod: 2 });
        return;
      }
      act.stays = false;
      // Small steps, and the eyes on the ground.
      act.still = false;
      act.body = P({
        tall: -1,
        nod: 2,
        sway: 1,
        lift: still ? 0 : beat(time, 0.24),
        kick: still ? 0 : 1 + beat(time, 0.24),
      });
      at.exiled = true;
      gaze(0, 1);
    },
    offering: (...all) => DOES.exile(...all),
    pardon(t) {
      act.body = P(
        t < 0.4 || t > 2.2 ? { tall: -1, lean: 1, wide: 1 } : { tall: -2, lean: 3, wide: 2, sway: 2, nod: 3 },
      );
      gaze(0, 1);
    },
    marked(t, _, __, ___, ____, time) {
      act.body = P({ up: 1, tall: t < 0.5 ? 1 : -1, dx: still || t > 1 ? 0 : beat(time, 0.07) });
      gaze(0, -1);
    },
    /** No. The head says it, and then the body says why. */
    refused(t, s, d, at, _, time) {
      const { why, power } = s.fact;
      const under = at.dug !== undefined;
      const low = under ? 4 + d.genes.feet : 0;
      if (t < 1 && !still) {
        const turn = beat(t, 0.16);
        act.body = P({ look: turn ? 1 : -1, sway: turn ? 2 : -2, turn: Boolean(turn) && !under, sunk: low });
        return;
      }
      if (why === "fear")
        act.body = P({
          tall: -1,
          lean: under ? 0 : -3,
          wide: 1,
          dx: still ? 0 : beat(time, 0.07),
          sunk: under ? 8 : 0,
        });
      else if (why === "hate") {
        // The back, and a foot on the ground.
        act.flip = !at.turned;
        act.body = P({
          tall: 1,
          lean: under ? 0 : 1,
          kick: !under && !still && t < 1.5 ? beat(t, 0.12) * 2 : 0,
          sunk: under ? 9 : 0,
        });
      } else if (why === "hunger") act.body = P({ tall: -2, wide: 1, nod: 2, sunk: low });
      else if (why === "room") gaze(t < 1.5 ? -1 : 1, -1);
      else act.body = P({ tall: -1, nod: 2, sway: 1, sunk: low });
      if (why === "fear" || why === "hunger" || why === "mood") gaze(0, 1);
      if (power === "hand" && t > 1.2) act.stays = false;
    },
  };
  DOES.stopped = DOES["let go"];

  const TAKES = {
    quarrel(t, s, _, at, __, time, asleep) {
      if (still) act.body = P({ lean: -2 });
      else if (t < 0.34) act.body = asleep ? null : P({ tall: 1, lean: -1, wide: -1 });
      else if (t < 0.72) {
        // Off the feet, and back.
        const k = (t - 0.34) / 0.38;
        act.body = P({
          lift: 26 * k * (1 - k),
          dx: -s.side * Math.round(10 * k),
          lean: -3,
          sway: 2,
          nod: -2,
          kick: 1 + beat(time, 0.06),
        });
      } else if (t < 0.9) act.body = P({ tall: -3, wide: 4, dx: -s.side * 10, nod: 3 });
      else if (t < 1.2) act.body = P({ lean: 2, tall: -1, dx: -s.side * Math.round(10 * (1 - (t - 0.9) / 0.3)) });
      else if (t < 1.38) act.body = P({ lean: 3, tall: 1, dx: s.side * 6, nod: -2, sway: -2 });
      else if (t < 2.4) act.body = P({ tall: 1, lean: 1, dx: beat(time + 0.04, 0.08) });
      else back(at, { x: at.flip ? -1e4 : 1e4 });
    },
    theft(t, s, _, at, other, time, asleep) {
      // Who sleeps knows nothing of it.
      if (asleep || !s.fact.seen) {
        act.flip = null;
        act.eyes = null;
        return;
      }
      if (!s.fact.many) act.body = P({ tall: 2, lean: 3, wide: -1 });
      else if (t > 0.5 && t < 0.9 && !still) act.body = hop((t - 0.5) / 0.4, 6);
      else if (t >= 0.9) act.body = P({ tall: 1, lean: 3, dx: still ? 0 : beat(time, 0.07) });
      if (other) face(at, other);
    },
    fed(t) {
      if (t > 1.4) {
        act.carries = "drop";
        if (t < 1.9 && !still) act.body = hop((t - 1.4) / 0.5, 5);
      } else act.body = P({ tall: t > 0.8 ? 1 : -1, lean: 1 });
    },
    forgave(t, _, __, ___, ____, time, asleep) {
      if (asleep) return;
      if (t < 1.5) act.body = P({ tall: 0, lean: t > 0.9 ? 1 : -1 });
      else act.body = P({ lean: 3, sway: 2, nod: still ? 0 : beat(time + 0.45, 0.9) });
    },
    attack(t, s, _, __, ___, time) {
      if (t < BLOW) act.body = P({ tall: -1, lean: -2 });
      else if (t < 0.9)
        act.body = P({ tall: -2, wide: 3, dx: -s.side * 5, kick: still ? 0 : beat(time, 0.07) * 2, nod: 2 });
      else act.body = P({ lean: -2, dx: -s.side * 3 });
    },
  };

  /** One hop: crouch, up, land. */
  function hop(k, high) {
    if (k < 0.14 || k > 0.9) return P({ tall: -1, wide: 1, nod: 1 });
    if (k > 0.76) return P({ tall: -2, wide: 2, nod: 1 });
    const v = (k - 0.14) / 0.62;
    return P({ lift: 4 * high * v * (1 - v), tall: v < 0.45 ? 1 : 0, wide: v < 0.45 ? -1 : 0, nod: v < 0.45 ? 1 : -2 });
  }

  /** A new age goes out from the tree, and reaches each one a moment later: who is loved by them sees them jump to the sky,
   * and who is feared sees them go down. */
  function wave(_, at, time) {
    const t = time - age.time - 0.5 - Math.hypot(at.x - middle.x, (at.y - middle.y) * 2) / WAVE;
    if (t < -0.5 || t > 2.4) return false;
    act.stays = true;
    act.still = true;
    if (age.road === "feared") {
      if (t > 0) act.body = P({ tall: -3, wide: 3, nod: 3, lean: 1, dx: still || t > 0.5 ? 0 : beat(time, 0.06) });
      gaze(0, t > 0 ? 1 : -1);
    } else {
      act.body = still
        ? P({ up: 1, tall: 1 })
        : t > 0 && t < 1.5
          ? { ...hop((t / 0.5) % 1, t < 0.5 ? 9 : 5), up: 1 }
          : P({ up: 1 });
      if (t > 0 && age.time !== at.aged) {
        at.aged = age.time;
        glow(at.x, at.y - 12, time);
      }
    }
    return true;
  }
  /** Two lines around the tree, one up while the other is down. */
  function dance(d, at, time) {
    face(at, middle);
    act.stays = true;
    act.still = true;
    const t = time - feast;
    const k = (time / 0.62 + (d.family % 2) / 2) % 1;
    act.body = still
      ? P({ up: 1, tall: 1 })
      : t > FEAST - 1.4
        ? P({ up: 1, sway: -1, nod: 1 })
        : { ...hop(k, 5.5), sway: d.family % 2 ? 1 : -1 };
    const turn = Math.floor(time / 1.6 + scatter(d.family));
    if (!still && turn !== at.glows && scatter(turn * 3.1 + d.family) < 0.25) glow(at.x, at.y - 12, time);
    at.glows = turn;
    return act;
  }
  /** Someone walks to the gate because the valley said so. Who was hurt by them shows the back, and who was a friend goes on
   * looking until they are out of sight. */
  function parts(d, at, _, feet) {
    for (const s of scenes.values()) {
      if (!s.minds || s.a === d.family || d.state !== "home" || d.path.length) continue;
      const p = feet.get(s.a);
      if (!p) continue;
      const near = far(p, at);
      const mind = s.minds.get(d.family) ?? 0;
      if (near > (mind > 0 ? 260 : 150)) continue;
      act.stays = true;
      if (s.what === "pardon") {
        face(at, p);
        return true;
      }
      if (mind < 0 && s.met !== null && now - s.met > 0.6 + scatter(d.family) * 1.2) {
        back(at, p);
        act.body = P({ tall: 1, lean: 1 });
      } else {
        face(at, p);
        if (mind > 0) act.body = P({ tall: 1, lean: 2, wide: -1 });
      }
      return true;
    }
    return false;
  }
  /** A drop on the ground beside them. They look at it, at the sky, and at it again. */
  function thinks(d, time) {
    act.stays = true;
    act.still = true;
    act.carries = "offer";
    act.flip = false;
    const t = (time / 1.3 + scatter(d.family) * 4) % 4;
    if (t < 1.6) {
      gaze(1, 1);
      act.body = P({ lean: 1, nod: still ? 0 : beat(time, 0.65) });
    } else if (t < 2.8) {
      gaze(-1, -1);
      act.body = P({ up: 1, sway: -1 });
    } else {
      gaze(0, 1);
      act.body = P({ tall: -1, wide: 1, sway: still ? 0 : beat(time, 0.33) ? 1 : -1 });
    }
    return act;
  }
  /** They do not go out any more. They sit, and look at where the apple comes from. */
  function begs(d, at, time) {
    const t = (time + scatter(d.family * 3) * 6) % 6;
    act.stays = true;
    act.still = true;
    act.body = P({
      sunk: 2,
      wide: 2,
      tall: t > 4.4 && t < 5 && !still ? 1 : -1,
      up: 1,
      look: 0,
      sway: -1,
      nod: t > 4.4 && t < 5 ? -1 : 1,
    });
    act.flip = at.flip;
    gaze(0, -1);
    return act;
  }
  /** Side by side, and now and then one hop, one after the other. */
  function beside(two, d, at, time, feet) {
    const o = feet.get(two.who);
    if (!o || o.dug !== undefined || far(o, at) > 90) return false;
    if (two.moves) Object.assign(act, { x: o.x + two.side * CLOSE, y: o.y, speed: 30, rank: 0.01 });
    else act.stays = true;
    if (Math.abs(o.x - at.x) > CLOSE + 2) return true;
    const t = ((time + scatter(Math.min(d.family, two.who)) * 8) % 8) - (two.moves ? 0.45 : 0);
    act.still = true;
    if (t < 3.4) face(at, o);
    else act.flip = two.side > 0 ? two.moves : two.moves;
    if (t > 0 && t < 0.45 && !still) act.body = hop(t / 0.45, 4);
    else if (two.loves && t < 3.4) act.body = P({ lean: 2, sway: 2 });
    else if (!two.loves) act.still = false;
    return true;
  }

  return {
    read,
    of,
    lands,
    /** Did someone with a shell get the blow already? Until then nothing flies. */
    early(family) {
      const s = scenes.size ? scenes.get(family) : undefined;
      return s?.what === "attack" && s.b === family && (s.met === null || now - s.met < BLOW);
    },
    /** Someone is not alive any more. Is it told here? */
    takes(d, at, state) {
      scenes.delete(d.family);
      if (d.cause === "murdered") {
        if (!bodies.some((o) => o.family === d.family && state.now - o.at < 9)) fall(d.family, at, state);
        return true;
      }
      if (d.cause === "left") {
        if (Math.hypot(at.x - gate.x, at.y - gate.y) < 60) {
          walkers.push({ ...at, time: now });
          hear("gate", at);
        }
      }
      return false;
    },
    /** What is in front of someone or on their head, and how they look at things. */
    eyes(face_, at, body) {
      if (!act.eyes && !act.gaze) return face_;
      if (face_.left === "rest" || face_.left === "squeeze") return face_;
      let [gx, gy] = [act.gx ?? 0, act.gy ?? 0];
      if (act.eyes) {
        const [dx, dy] = [act.eyes.x - at.x, (act.eyes.y - at.y) * 1.4];
        gx = Math.abs(dx) > Math.abs(dy) * 0.5 ? Math.sign(dx) : 0;
        gy = Math.abs(dy) > Math.abs(dx) * 0.5 ? Math.sign(dy) : 0;
      }
      return { ...face_, gx: Boolean(at.flip) !== Boolean(body.turn) ? -gx : gx, gy };
    },
    /** The thing that someone has with them. */
    prop({ put, pen, deep, stamp }, at, depth, body, time) {
      if (act.carries === "stone") {
        rock ??= stones(density);
        const way = at.flip ? -1 : 1;
        const moved = Math.abs(at.x - (at.was ?? at.x)) + Math.abs(at.y - (at.wasY ?? at.y));
        at.rolled = (at.rolled ?? 0) + (moved < 30 ? moved : 0);
        if (moved > 0.05 && moved < 30) hear("drag", at);
        [at.was, at.wasY] = [at.x, at.y];
        const turn = Math.floor((at.rolled + act.stone * way * 1.5) / 4) * way;
        const picture = rock[((turn % 8) + 8) % 8];
        const x = Math.round((at.x + way * (11 + act.stone) - WIDE / 2) * density) / density;
        const y = Math.round((at.y - WIDE + 2 - (act.fast ? 3 : 0)) * density) / density;
        put(depth + 0.03, () => {
          pen.fillStyle = "#4a124155";
          pen.fillRect(x + 1, y + WIDE - 2, WIDE - 1, 3);
          pen.drawImage(picture[0], x, y, WIDE, WIDE);
          deep.drawImage(picture[1], x, y, WIDE, WIDE);
        });
      } else if (act.carries === "drop") {
        const up = body.lift - body.tall;
        const k = act.drop;
        const [x, y] = [
          at.x + (k ? act.from.x * k : 0),
          at.y - 11 - up + (k ? act.from.y * (act.from.y > 0 ? k * 2 : 1) : 0),
        ];
        put(depth + 0.04, () => stamp("drop", x, y));
      } else if (act.carries === "offer") {
        const [x, y] = [at.x + 13, at.y + 1 - (still ? 0 : beat(time, 0.7))];
        put(depth + 0.02, () => stamp("drop", x, y));
      }
      if (at.loot > time && act.carries !== "drop")
        put(depth + 0.04, () => stamp("drop", at.x, at.y - 11 - body.lift + body.tall));
    },
    /** Who stole goes home with it on their head, although nothing else is played. */
    /** What is there without being someone: the dead, who went out, and the lines of `bonds`. */
    draw({ put, pen, deep, mark, figure, heap, clods, seen: inSight }, time, { state, feet, bonds, chosen }) {
      for (const o of bodies) {
        if (!inSight(o)) continue;
        const { x, y } = o;
        if (time < o.time) {
          // Still standing, for a moment: they see it come.
          const late = o.time < Number.POSITIVE_INFINITY;
          const body = P(late ? { tall: -1, lean: -2, wide: 1 } : {});
          put(o.depth + 0.1, () =>
            figure({ ...o, flip: late ? o.side < 0 : o.flip, mood: "AWAKE", face: o.face }, body, x, y + 1),
          );
          continue;
        }
        const t = time - o.time;
        const left = Math.min(1, (LIES - (state.now - o.at)) / 40);
        const way = o.side;
        // Up and back, and down on the side.
        const k = still ? 1 : Math.min(1, t / 0.3);
        const [fx, fy] = [x + way * 7 * k, y - 16 * k * (1 - k)];
        put(o.depth + 0.04, () => {
          const px = Math.round(fx * density) / density;
          const py = Math.round(fy * density) / density;
          if (k < 0.4) return figure({ ...o, flip: way < 0, mood: "AWAKE", face: GONE }, P({ nod: -1 }), px, py, left);
          o.pictures ??= lying(o, way);
          pen.globalAlpha = left;
          pen.drawImage(o.pictures[0], px - LONG / 2, py - HIGH + 2, LONG, HIGH);
          pen.globalAlpha = 1;
          if (left > 0.6) deep.drawImage(o.pictures[1], px - LONG / 2, py - HIGH + 2, LONG, HIGH);
        });
        if (o.hides !== undefined) {
          const over = still ? 1 : Math.min(1, (time - o.hides) / 1);
          put(o.depth + 0.06, () => heap(o.family, "over", fx, y - 3, over * left));
          if (time - o.hides < 1.6) put(o.depth + 0.12, () => clods(o.family, fx, y, time - o.hides, 1.3));
        }
      }
      for (const w of walkers) {
        const t = time - w.time;
        const out_ = { x: gate.x + (gate.x - middle.x > 0 ? 34 : -34), y: gate.y + (gate.y - middle.y > 0 ? 17 : -17) };
        const k = Math.max(0, t - 1.3) / 1.6;
        const [x, y] = [w.x + (out_.x - w.x) * k, w.y + (out_.y - w.y) * k];
        const looks = t < 1.3;
        const flip = looks ? middle.x < w.x : out_.x < w.x;
        const body =
          looks || still
            ? P({ tall: -1, nod: 1 })
            : P({ tall: -1, nod: 2, lift: beat(time, 0.24), kick: 1 + beat(time, 0.24) });
        if (k < 1)
          put(w.depth + 0.1, () =>
            figure(
              { ...w, flip, mood: "AWAKE", face: { ...w.face, gx: looks ? 1 : 0, gy: looks ? 0 : 1 } },
              body,
              x,
              y + 1,
              Math.min(1, (1 - k) * 2.5),
            ),
          );
      }
      const from = chosen !== null && bonds?.length ? feet.get(chosen) : null;
      if (from) for (const b of bonds) tie(mark, from, feet.get(b.who), TIES[b.bond], time);
    },
    /** What is left of what was done: green on the ground that burned, and moss on a stone that nobody moved. */
    grows({ dot, diamond, stamp, put, project, seen: inSight }, state, time) {
      for (const t of state.deeds) {
        if (t.what === "fire" && state.now >= t.from) {
          const green = Math.min(1, (state.now - t.from) / 160) * Math.min(1, (t.until - state.now) / 120);
          for (const q of t.tiles) {
            const p = project(q.x, q.y);
            if (inSight(p)) meadow(dot, diamond, stamp, put, q, p, Math.max(0, green), time);
          }
        } else if (t.what === "rock") {
          const p = project(t.x, t.y);
          const old = Math.min(1, (state.now - Number(t.id.split(" ")[1]) - 90) / MOSSY);
          if (old > 0 && inSight(p)) put(t.x + t.y - 0.04, () => moss(dot, t, p, old));
        }
      }
    },
    /** A mark over who is about to kill, as the one over who the crow chose. */
    warns: (d) => d.aim?.what === "kill" && (d.state === "seeking" || Boolean(d.aim.strikes)),
    forget() {
      scenes.clear();
      pairs.clear();
      for (const list of [bodies, walkers, sights]) list.length = 0;
      [seen, age, out, feast, paired] = [null, null, 0, Number.NEGATIVE_INFINITY, Number.NEGATIVE_INFINITY];
    },
  };

  function meadow(dot, diamond, stamp, put, q, p, green, time) {
    // The black goes away little by little, under what is born in it.
    diamond(p.x, p.y, green < 0.5 ? "#2b123455" : "#2b12342e");
    for (let i = 0; i < 26 * green; i++) {
      const [u, v] = [scatter(q.x * 7 + i * 1.7) - 0.5, scatter(q.y * 5 + i * 3.1) - 0.5];
      const [x, y] = [p.x + (u - v) * 15, p.y + (u + v) * 7.5];
      const high = 1 + Math.round(green * 2 * scatter(i + q.x));
      const bends = still ? 0 : beat(time + i * 0.37, 1.1);
      dot("#136b48", x, y - 1, 2, 1);
      dot(GREENS[i % 3], x + (high > 1 ? bends : 0), y - 1 - high, 1, high);
      if (i % 9 === 4 && green > 0.7) dot(i % 2 ? "#fff4e2" : "#ffd75e", x, y - 2 - high, 1, 1);
    }
    if (green > 0.35) put(q.x + q.y + 0.02, () => stamp(`grass${(q.x + q.y) % 2}`, p.x + (q.x % 2 ? 4 : -4), p.y + 1));
  }
  /** It begins at the top, and comes down. At the foot of an old stone there is grass. */
  function moss(dot, t, p, old) {
    for (let i = 0; i < 46 * old; i++) {
      const k = i / 46;
      const turn = scatter(t.x * 3 + i * 2.3) * Math.PI * 2;
      const x = p.x + Math.cos(turn) * (3 + k * 8) + (scatter(i + t.y) - 0.5) * 3;
      const y = p.y - 17 + k * 10 + Math.sin(turn) * (2 + k * 3);
      if (i % 3 === 0) dot("#136b48", x, y + 1, 2, 1);
      dot(GREENS[i % 3], x, y, i % 4 ? 2 : 3, i % 5 ? 1 : 2);
    }
    if (old > 0.5)
      for (const i of [-11, -8, 8, 11, 12]) dot(GREENS[(i + 12) % 3], p.x + i, p.y + 1 - (i % 2 ? 1 : 0), 1, 3);
  }

  /** A line of small points between two of them, that go from one to the other. */
  function tie(mark, a, b, colour, time) {
    if (!b) return;
    const [dx, dy] = [b.x - a.x, b.y - a.y];
    const long = Math.hypot(dx, dy);
    const step = 5;
    const shift = still ? 0 : (time * 7) % step;
    for (let i = 9 + shift; i < long - 9; i += step) {
      const [x, y] = [a.x + (dx * i) / long, a.y - 5 + (dy * i) / long];
      mark("#fff4e2", x - 0.5, y - 0.5, 2 + 1 / density, 1 + 1 / density);
      mark(colour, x, y, 2, 1);
    }
  }
}
