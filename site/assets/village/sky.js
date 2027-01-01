// The rain of a match. It is decided before it begins, and the player sees all of it.
import { BRAMBLES, THORNS } from "../places.js";
import { between, luck } from "./luck.js";
import { DRY, FIRST_RAIN, LAST_RAIN, RAIN, WALK } from "./rules.js";

/** The rains of each dangerous place, as [first second, first dry second]. */
export function forecast(seed) {
  const rainsAt = (place) => {
    const roll = luck(seed, "rain", place);
    const rains = [];
    for (let from = between(FIRST_RAIN, roll); from + RAIN[0] <= LAST_RAIN; ) {
      const to = Math.min(LAST_RAIN, from + between(RAIN, roll));
      rains.push([from, to]);
      from = to + between(DRY, roll);
    }
    return rains;
  };
  return { [THORNS]: rainsAt(THORNS), [BRAMBLES]: rainsAt(BRAMBLES) };
}

/** Seconds until it rains: 0 if it is raining, Infinity if it won't rain again. */
export function dryFor(rains, now) {
  const next = rains.find(([, to]) => to > now);
  return next ? Math.max(0, next[0] - now) : Infinity;
}

/** The first second, from `now` on, when whoever sets out arrives before the rain. */
export function openFrom(rains, now) {
  for (const [from, to] of rains) if (now < to && now + WALK >= from) now = to;
  return now;
}
