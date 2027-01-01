// What the calm of a shelter would give someone, if nothing changes. It is the same count that village.js does, done
// ahead, so that the player weighs people and not sums. It gives no advice.
import { LENGTH, WALK } from "./rules.js";
import { openFrom } from "./sky.js";

/**
 * For someone at home who sets out now, or who already has a shelter. Null if they fear nothing or can't be there.
 *   heals   seconds until the fear is over, or null if something ends before it
 *   ends    what ends before it: "life" or "match", or null
 *   left    calm still missing then
 *   frees   seconds until the shelter is empty again, or null if it won't be. The rain can hold it
 */
export function ahead({ now, sky }, { state, fears, goal, walk, old }) {
  if (!fears || !["home", "going", "inside"].includes(state)) return null;
  // The second of the arrival is already lived there.
  const before = state === "inside" ? 0 : (state === "going" ? walk : WALK) - 1;
  const needs = before + fears.left;
  const rest = LENGTH - now;
  // Every old one dies before the match is over (OLD_AGE), so only one of the two can come first.
  const most = old ?? rest;
  const gone = old === null ? Infinity : old + 1;
  if (needs > most) {
    const left = fears.left - Math.max(0, most - before);
    return { heals: null, ends: old === null ? "match" : "life", left, frees: old === null ? null : gone };
  }
  // They leave in the second that heals them, or in the first one with a dry way home.
  const out = openFrom(sky[goal ?? fears.place], now + needs - 1) + 1 - now;
  const frees = Math.min(out, gone);
  return { heals: needs, ends: null, left: 0, frees: frees <= rest ? frees : null };
}
