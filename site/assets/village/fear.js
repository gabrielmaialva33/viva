// What a dweller still fears, read from the soul. It is the rule of trust (src/viva/memory/safety.gleam) the other way
// round: not "how much does she trust?" but "how much calm is missing?".
import { calmNeeded } from "../game/notebook.js";
import { hostile } from "../places.js";

/** { place, left }, with the seconds of calm she still needs there, or null if she fears no place. `counts` says which
 * places can be feared. */
export function fearOf(soul, world, counts = hostile) {
  for (const { place, harms, lived, calm } of soul.places(world).toArray()) {
    const left = harms > 0 && counts(place) ? Math.ceil(calmNeeded(lived - calm, harms) - calm) : 0;
    if (left > 0) return { place, left };
  }
  return null;
}
