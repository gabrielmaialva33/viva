// How a body moves: a few steps of squash and stretch, and a shoot that arrives a moment later. It only says what can be
// seen from outside: who walks, sleeps, burns or hangs from the hand. Lengths are in original pixels.
const scatter = (i) => Math.abs(Math.sin(i * 12.9898 + 4.1) * 43758.5453) % 1;
const REST = {
  lift: 0,
  tall: 0,
  wide: 0,
  nod: 0,
  sway: 0,
  dx: 0,
  kick: 0,
  turn: false,
  sunk: 0,
  lean: 0,
  look: 0,
  up: 0,
};
/** How long the jump of who saw a horror takes, and the steps into the ground, out of it, and of thanks to the player. */
export const STARTLE = 0.66;
export const DIG = 0.9;
export const RISE = 1;
export const BOWS = 5.6;
/** How deep a body is when only the shoot is out, and when the eyes are out too, without its feet. */
const UNDER = 11;
const EYES = 4;

/** One hop: crouch, rise, fall, land. `k` from 0 to 1. */
function hop(k, high) {
  if (k < 0.14) return { ...REST, tall: -1, wide: 1, nod: 1 };
  if (k < 0.72) {
    const v = (k - 0.14) / 0.58;
    const rises = v < 0.45;
    return {
      ...REST,
      lift: 4 * high * v * (1 - v),
      tall: rises ? 1 : 0,
      wide: rises ? -1 : 0,
      nod: rises ? 1 : -1,
      sway: rises ? -1 : 0,
    };
  }
  if (k < 0.84) return { ...REST, tall: -2, wide: 2, nod: 1 };
  if (k < 0.92) return { ...REST, tall: -1, wide: 1, nod: -1 };
  return REST;
}

/** What someone at rest does now and then. None of these is a feeling: they look around, hop, or shake. */
function idle(time, n) {
  const slot = Math.floor(time / 5 + scatter(n) * 5);
  const t = (time / 5 + scatter(n) * 5 - slot) * 5;
  const dice = scatter(slot * 7.3 + n * 13.1);
  if (dice < 0.14 && t < 1.4) return { ...REST, turn: true, sway: t < 0.12 ? 1 : 0 };
  if (dice > 0.14 && dice < 0.22 && t < 0.42) return hop(t / 0.42, 3);
  if (dice > 0.22 && dice < 0.3 && t < 0.9) return { ...REST, sway: Math.floor(t * 9) % 2 ? 1 : -1 };
  if (dice > 0.3 && dice < 0.35 && t < 0.35) return { ...REST, dx: Math.floor(t * 22) % 2 ? 1 : -1, nod: 1 };
  return null;
}

/** Breathing: the body goes down, and the shoot only a moment after it. */
function breath(time, n, long, low = 0) {
  const u = (time / long + scatter(n * 3)) % 1;
  const down = u > 0.45 && u < 0.9;
  const late = (u > 0.45 && u < 0.5) || (u > 0.9 && u < 0.95);
  return { ...REST, tall: low - (down ? 1 : 0), wide: low < 0 && down ? 1 : 0, nod: late ? (down ? -1 : 1) : 0 };
}

/** Something terrible: a jump with the shoot straight up, and then they stand as stone, before the legs answer. */
function scared(t) {
  if (t < 0) return REST;
  if (t < 0.07) return { ...REST, tall: -2, wide: 3, nod: 2 };
  if (t < 0.32) {
    const v = (t - 0.07) / 0.25;
    return {
      ...REST,
      lift: 40 * v * (1 - v),
      tall: 3,
      wide: -2,
      nod: v < 0.5 ? 1 : -2,
      kick: 1 + (Math.floor(t * 24) % 2),
    };
  }
  if (t < 0.38) return { ...REST, tall: -2, wide: 4, nod: 2 };
  return { ...REST, tall: 1, wide: -1, nod: -1, dx: Math.floor(t * 26) % 2 };
}

/** Into the ground: a small jump, and then they go down a little with each push. */
function digs(t, feet) {
  if (t < 0.16) return { ...REST, lift: 24 * (t / 0.16) * (1 - t / 0.16), tall: 1, wide: -1 };
  const push = Math.min(1, Math.floor(((t - 0.16) / (DIG - 0.16)) * 6 + 1) / 6);
  const side = Math.floor(t * 20) % 2 ? 1 : -1;
  return { ...REST, sunk: (UNDER + feet) * push, dx: side, sway: -side, wide: 1 };
}

/** In the ground. Now and then the eyes come up, look to both sides, and go down. Nobody looks while there is danger. */
function buried(who, time) {
  const { n, feet, guard, scared } = who;
  const down = { ...REST, sunk: UNDER + feet };
  if (guard > 0.4) return { ...down, sway: Math.floor(time * 13 + n) % 2 ? 1 : 0 };
  if (who.peeks) {
    // Is it over? They look to one side, to the other and up, and come out a little more each time that nothing is there.
    const t = (time * 0.8 + scatter(n * 5)) % 3;
    const seen = { ...REST, sunk: EYES + feet - (t > 1.9 && t < 2.8 ? 1 : 0) };
    return t < 1 ? { ...seen, look: -1, sway: -1 } : t < 1.9 ? { ...seen, look: 1, sway: 1 } : { ...seen, up: 1 };
  }
  if (scared < 3) return down;
  const turn = time / 5.2 + scatter(n * 5);
  const slot = Math.floor(turn);
  const t = (turn - slot) * 5.2;
  if (scatter(slot * 3.7 + n * 1.9) > 0.72 || t > 2.5) return { ...down, sway: t > 3.6 && t < 3.9 ? 1 : 0 };
  const sunk = EYES + feet + (t < 0.12 || t > 2.4 ? 4 : t < 0.24 ? 2 : 0);
  const look = t < 0.5 ? 0 : t < 1.15 ? -1 : t < 1.8 ? 1 : 0;
  return { ...REST, sunk, look, sway: look };
}

/** Out of the ground: a jump, and they shake the earth off. Who comes out of a door only jumps. */
function rises(t, feet, door) {
  if (t < 0.12)
    return door ? { ...REST, tall: -1, wide: 1 } : { ...REST, sunk: (UNDER + feet) * (1 - t / 0.12), tall: 1 };
  if (t < 0.42) {
    const v = (t - 0.12) / 0.3;
    return {
      ...REST,
      lift: (door ? 16 : 36) * v * (1 - v),
      tall: v < 0.5 ? 2 : 0,
      wide: v < 0.5 ? -1 : 0,
      nod: v < 0.5 ? 1 : -2,
    };
  }
  if (t < 0.5) return { ...REST, tall: -2, wide: 3, nod: 2 };
  const side = Math.floor(t * 18) % 2 ? 1 : -1;
  return t < 0.86 && !door ? { ...REST, dx: side, sway: -side, wide: 1 } : REST;
}

/**
 * The body before the hand that did harm, as someone saw or was told. It comes from a memory of deeds and not from a feeling, so
 * the face does not change: some go half into the ground, others lean away, and both may tremble.
 */
function cowers({ n, feet, guard, ducks, tremor, harm }, time) {
  const shakes = tremor && guard > 0.5 ? Math.floor(time * 14 + n) % 2 : 0;
  if (ducks) return { ...REST, sunk: (EYES + feet + (harm ? 2 : 0)) * guard, wide: 1, nod: 1, dx: shakes, look: 1 };
  return { ...REST, tall: -guard, lean: -3 * guard, sway: guard, dx: shakes, look: 1 };
}

/** The body before the hand that took care of them, also from memory: eyes on it and hops, or bows when it holds a stone. */
function greeting({ n, harm }, time) {
  const t = (time * 1.15 + scatter(n * 9) * 3) % 3;
  if (harm) return { ...bow((t / 1.5) % 1), look: 1 };
  return { ...(t < 2 ? hop(t % 1, 4.5) : REST), look: 1 };
}

/** Who asks the player for something looks up, and the shoot falls back. */
function asking(time, n) {
  const u = (time / 2.2 + scatter(n * 3)) % 1;
  return { ...REST, up: 1, sway: -1, nod: u > 0.5 ? 1 : 0 };
}

/** One bow: the body folds over its feet, and the shoot touches the ground before it. */
function bow(k) {
  if (k > 0.78) return REST;
  if (k < 0.16 || k > 0.64) return { ...REST, tall: -1, lean: 1, wide: 1 };
  return { ...REST, tall: -2, lean: 3, wide: 2, sway: 2, nod: 3 };
}

/** For who asks for less motion: the same facts, and nothing that moves. */
function calm(who) {
  const { n, feet = 0, dug = Infinity, bows = Infinity, guard = 0, greets } = who;
  if (dug < Infinity) return { ...REST, sunk: (n % 3 && !who.peeks ? UNDER : EYES) + feet };
  if (guard > 0.4) return cowers({ ...who, tremor: false, guard: 1 }, 0);
  if (bows >= 0 && bows < BOWS) return bow(0.4);
  if (who.asks) return { ...REST, up: 1, sway: -1 };
  return greets ? { ...REST, look: 1 } : REST;
}

/**
 * `who`: { n, walks, lit, feels, held, swing, feet, landed, born, scared, dug, rose, bows } with the seconds since the last
 * six, or Infinity, `panics` when they run for their life, `door` when they hide behind one, `guard` from 0 to 1 for who
 * keeps away from the hand ({ ducks, tremor }), `greets` for who worships, and `harm` when it carries fire or a stone.
 * `peeks` is for who looks before coming out of the ground, and `asks` for who asks the player for something.
 * It also gives `step`, a number that changes each time that the feet touch the ground.
 */
export function pose(who, time) {
  const { n, walks, lit, feels, held, swing = 0, feet = 0, landed = Infinity, born = Infinity } = who;
  const { scared: saw = Infinity, dug = Infinity, rose = Infinity, bows = Infinity, guard = 0 } = who;
  if (who.still) return held || lit ? REST : calm(who);
  if (held)
    return { ...REST, tall: 1, wide: -1, sway: -Math.sign(swing), dx: 0, kick: 1 + (Math.floor(time * 7 + n) % 2) };
  if (born < 0.7) {
    const k = born / 0.7;
    return { ...REST, sunk: 13 * (1 - k) ** 2, tall: k > 0.6 ? 1 : 0, wide: k > 0.6 ? -1 : 0, nod: k < 0.8 ? -1 : 1 };
  }
  if (landed < 0.3) {
    if (landed < 0.09) return { ...REST, tall: -2, wide: 4, nod: 2 };
    return landed < 0.19 ? { ...REST, tall: 1, wide: -1, nod: -2 } : { ...REST, tall: -1, wide: 1 };
  }
  if (lit) return { ...hop((time * 4.2 + scatter(n)) % 1, 5), dx: Math.floor(time * 17) % 2 ? 1 : -1 };
  if (dug < DIG) return digs(dug, feet);
  if (dug < Infinity) return buried({ n, feet, guard, scared: saw, peeks: who.peeks }, time);
  if (saw < STARTLE) return scared(saw);
  if (rose < RISE) return rises(rose, feet, who.door);
  if (walks && who.panics) {
    const beat = time / 0.24 + scatter(n) * 9;
    const hops = hop(beat % 1, 2.4);
    return { ...hops, lean: 3, sway: -2, kick: 1 + (Math.floor(beat) % 2), step: Math.floor(beat + 0.28) };
  }
  if (walks) {
    const beat = time / (0.46 - feet * 0.03) + scatter(n) * 9;
    return { ...hop(beat % 1, 3.4 + feet), step: Math.floor(beat + 0.28) };
  }
  if (bows >= 0 && bows < BOWS) return bow(((bows / BOWS) * 5) % 1);
  if (guard > 0.1) return cowers({ ...who, feet }, time);
  if (who.greets) return greeting(who, time);
  if (who.asks) return asking(time, n);
  if (feels === "asleep") return { ...breath(time, n, 4.6, -1), sway: 1, nod: 1 };
  if (feels === "low" || feels === "remembers") return { ...breath(time, n, 3.8), nod: 1, sway: 1 };
  return idle(time, n) ?? breath(time, n, 2.4 + scatter(n + 50) * 1.2);
}
export const still = REST;
