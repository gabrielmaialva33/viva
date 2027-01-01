// The four places, by their number in the experiments. What each one does is decided in site/live/src/viva_live.gleam
// (`happen` and `move_to`); site/test/game.mjs checks that this file says the same.
export const FLOWERS = 0;
export const APPLE_TREE = 1;
export const THORNS = 2;
export const BRAMBLES = 3;

/** From left to right, in every picture. */
export const ORDER = [APPLE_TREE, FLOWERS, BRAMBLES, THORNS];

/** Storms hurt her there. */
export const hostile = (place) => place === THORNS || place === BRAMBLES;
/** There is something to eat there. */
export const hasFood = (place) => place === APPLE_TREE || place === BRAMBLES;
