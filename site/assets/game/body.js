// The limits of the simulation that the page talks about. They are copied, not decided here: `is_suffering` and
// `tick_for` in src/viva/embodied/embodiment.gleam, `despair` in site/live/src/viva_live.gleam. site/test/game.mjs
// checks them against her real deaths.
export const STRESS_LIMIT = 0.7;
export const WELLBEING_LIMIT = 0.3;
export const DESPAIR = -0.7;
/** Under this, an unmet need builds stress. */
export const NEED_LIMIT = 0.3;

/** The needs that are building stress now, the worst first. */
export const lacking = (view) =>
  ["satiety", "energy", "rest"].filter((need) => view[need] < NEED_LIMIT).sort((a, b) => view[a] - view[b]);

export const lowest = (view) => ["satiety", "energy", "rest"].reduce((a, b) => (view[b] < view[a] ? b : a));
