// What happened to her, as facts. Compares what the page saw before and after; keeps nothing and changes nothing.
import { lacking } from "./body.js";
import { atRisk } from "./pace.js";

/** Trust above this counts as trusting again. */
export const TRUSTS = 0.95;
export const hurtHere = (view) => view.harms_here + view.harms_before;

/**
 * Entries for one step, oldest first. `by` is who acted: "world" for a second of her life, or the visitor's deed. The
 * soul calls a storm and the visitor's hand by the same name, "hurt", and keeps it until the next second, so only `by`
 * tells them apart. The page turns the entries into sentences.
 */
export function happened(before, after, by) {
  const lines = [];
  const add = (kind, values = {}) => lines.push({ kind, age: after.age, place: after.place, ...values });
  if (by === "feed") add("fed", { satiety: after.satiety });
  if (by === "carry" && after.place !== before.place) add("carried");
  // She moves first and is hurt after, where she arrived. The chance is the one the draw used.
  if (by === "world" && after.place !== before.place) {
    add("left", { from: before.place, gap: before.habit - before.pleasure, chance: before.leaving });
  }
  if (by === "world" && after.event === "hurt") add("storm", { pleasure: after.pleasure });
  if (by === "hurt" && !before.dead) add("hand", { pleasure: after.pleasure });
  if (atRisk(after) && !atRisk(before)) {
    const [need] = lacking(after);
    need ? add("stress", { need, level: after[need] }) : add("stress_blow");
  }
  if (
    by === "world" &&
    !after.dead &&
    after.place === before.place &&
    hurtHere(after) > 0 &&
    before.trust <= TRUSTS &&
    after.trust > TRUSTS
  ) {
    add("trust", { calm: after.calm_here });
  }
  return lines;
}
