// The body of a seed: five parts, each with a number of steps. It passes to the next body with small mistakes, and nobody
// chooses them. What each step is worth is in rules.js, and what the valley does with them is in valley.js.
import { luck } from "../village/luck.js";
import { COPY, FEET_FAST, GENES, KNOWS_SLIP, SHELL_SLOW, SLIP, STRONG, TOP } from "./rules.js";

/** The body of someone who did not grow here. Most have nothing special. */
export function found(seed, family) {
  const roll = luck(seed, "body", family);
  return Object.fromEntries(GENES.map((gene) => [gene, roll() < 0.35 ? 1 : 0]));
}
/** A copy of a body. `knows`: the one who is copied ate the fruit. */
export function copied(genes, roll, knows = false) {
  const slip = SLIP * (knows ? KNOWS_SLIP : 1);
  return Object.fromEntries(
    GENES.map((gene) => {
      const [dice, way] = [roll(), roll()];
      const to = genes[gene] + (dice < slip ? (way < 0.5 ? -1 : 1) : 0);
      return [gene, Math.min(TOP, Math.max(0, to))];
    }),
  );
}
export const strong = (genes, gene) => genes[gene] >= STRONG;
/** How many steps a body has: what it costs to copy it. */
export const size = (genes) => GENES.reduce((sum, gene) => sum + genes[gene], 0);
export const effort = (genes) => 1 + COPY * size(genes);
/** How much longer a tile takes to this body. */
export const slowness = (genes) => (1 + SHELL_SLOW * genes.shell) * (1 - FEET_FAST * genes.feet);
/** The mean of each part among some people. */
export const mean = (dwellers) =>
  Object.fromEntries(GENES.map((g) => [g, dwellers.reduce((sum, d) => sum + d.genes[g], 0) / (dwellers.length || 1)]));
