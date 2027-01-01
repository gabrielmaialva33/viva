// Who is who in a village. The twelve parts are always the same, so that no village is harder than another, and the seed
// deals them, so that nobody learns who comes next by the road.
import { BRAMBLES, THORNS } from "../places.js";
import { luck, shuffled } from "./luck.js";
import { FAMILIES, ROAD } from "./rules.js";

/**
 * { place, heir, old } for each family: the place they fear, whether it was the life before that got hurt there, and
 * whether they are old. The last families come by the road, in this order. Half fear each place, here and on the road.
 */
export function cast(seed) {
  const roll = luck(seed, "cast");
  const places = shuffled([THORNS, BRAMBLES], roll);
  const parts = Array.from({ length: FAMILIES }, (_, i) => ({
    place: places[i % 2],
    heir: i % 3 === 0,
    old: i % 3 === 1,
  }));
  const here = FAMILIES - ROAD.length;
  return [...shuffled(parts.slice(0, here), roll), ...shuffled(parts.slice(here), roll)];
}
