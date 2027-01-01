// Every number of the village. Times are seconds of their lives: five of them go by in each of ours.
/** Change it when a rule changes: a match recorded with other rules can't be lived again. */
export const VERSION = 1;

const REAL = 5;
const MINUTE = 60 * REAL;

/** How long a match takes, and when the last rain is over. */
export const LENGTH = 15 * MINUTE;
export const LAST_RAIN = 12 * MINUTE;

export const FAMILIES = 12;
export const SHELTERS = 3;
/** Lives that can end in peace: twelve, and the heirs of the four old ones. */
export const LIVES = 16;

// Who is who, by the number of the family.
export const fearsThorns = (family) => family % 2 === 0;
export const isHeir = (family) => family % 3 === 0;
export const isOld = (family) => family % 3 === 1;
export const comesLate = (family) => family >= 8;

/** When each of the four that come by the road arrives, from the first to the last. */
export const ROAD = [
  [120 * REAL, 200 * REAL],
  [220 * REAL, 300 * REAL],
  [320 * REAL, 400 * REAL],
  [420 * REAL, 500 * REAL],
];
/** When the old ones die. Who comes by the road has some time here first. */
export const OLD_AGE = [5 * MINUTE, 11 * MINUTE];
export const TIME_HERE = 3 * MINUTE;

/** Before the match: time in peace at a place, then this many blows. */
export const PEACE = [0, 140 * REAL];
export const BLOWS = [2, 5];
/** A fear that asks for less or more calm than this is drawn again. */
export const FEAR = [1 * MINUTE, 10 * MINUTE];

/** From home to a place, or back. */
export const WALK = 5 * REAL;
export const FIRST_RAIN = [30 * REAL, 140 * REAL];
export const RAIN = [30 * REAL, 50 * REAL];
export const DRY = [50 * REAL, 140 * REAL];

/** In the thorns nothing grows, so they eat from the basket when they are this hungry. */
export const HUNGRY = 0.45;
