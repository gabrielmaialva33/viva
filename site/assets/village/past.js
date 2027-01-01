// What a dweller lived before the match: some time in peace at a place, and then the blows that made it a place to fear.
import { APPLE_TREE, BRAMBLES, THORNS } from "../places.js";
import { fearOf } from "./fear.js";
import { between, luck } from "./luck.js";
import { BLOWS, FEAR, fearsThorns, HUNGRY, isHeir, PEACE } from "./rules.js";

/** Twelve families, each with room for twenty tries, and a thousand numbers for each village: no two souls meet. */
const TRIES = 20;
const soulSeed = (seed, family, attempt) => 20_000_000 + seed * 1000 + family * TRIES + attempt;

/** A soul that fears one place, back at the apple tree. The same seed and family always give the same one. */
export function past(soul, seed, family) {
  for (let attempt = 0; attempt < TRIES; attempt++) {
    const roll = luck(seed, "past", family, attempt);
    let world = soul.carry(soul.new$(soulSeed(seed, family, attempt)), fearsThorns(family) ? THORNS : BRAMBLES);
    const live = (calm) => {
      if (soul.look(world).satiety < HUNGRY) world = soul.feed(world);
      world = soul.second(world, true, calm);
      return soul.look(world);
    };
    for (let peace = between(PEACE, roll); peace > 0; peace--) live(true);
    for (let blows = between(BLOWS, roll); blows > 0; ) {
      const { event, dead } = live(false);
      if (dead) break;
      if (event === "hurt") blows--;
    }
    const fear = soul.look(world).dead ? null : fearOf(soul, world);
    if (!fear || fear.left < FEAR[0] || fear.left > FEAR[1]) continue;
    return soul.carry(isHeir(family) ? soul.next_life(world) : world, APPLE_TREE);
  }
  throw new Error(`no past for family ${family} of village ${seed}`);
}
