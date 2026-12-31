// Time slows down when she is in danger, so there is time to help. It changes how fast her seconds go by on the screen,
// never what happens in them.

/** Simulated seconds per real second in a crisis. */
export const SLOW = 5;
export const FAST = 30;

/**
 * The clock of the page. Call it on every frame: it answers null when it is too soon to draw, or the real seconds since
 * the last drawing, never more than a quarter of one. `redraw` asks for a drawing now, and does not invent time.
 */
export function clock(every = 80, most = 250) {
  let last = null;
  return (now, redraw = false) => {
    if (!redraw && last !== null && now - last < every) return null;
    const passed = last === null ? 0 : Math.min(most, now - last) / 1000;
    last = now;
    return passed;
  };
}

/** Stress from here on is a crisis. The body gives out above 0.7; from 0.1, 9 in 10 of those deaths leave 10 real seconds. */
export const RISK = 0.1;
export const atRisk = (view) => !view.dead && view.stress >= RISK;

/**
 * The speed to show. A crisis is a storm waiting for an answer in the notebook, or her stress. It only ever slows: a
 * pause stays a pause, and the chosen speed comes back by itself. `boost` is the fast-forward of the notebook.
 */
export function speed(chosen, { crisis, boost }) {
  const wanted = boost ? FAST : chosen;
  return crisis ? Math.min(wanted, SLOW) : wanted;
}
