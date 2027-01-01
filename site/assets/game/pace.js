// Time slows down when she is in danger, so there is time to help. It changes how fast her seconds go by on the screen,
// never what happens in them.
import { hostile } from "../places.js";
import { lacking } from "./body.js";

/** Simulated seconds per real second: the speeds the visitor can choose, and the one of a crisis. */
export const NORMAL = 5;
export const FAST = 30;
export const PACES = [0, NORMAL, FAST];
export const SLOW = 5;

/** Stress from here on is a crisis: the body gives out above 0.7. */
export const RISK = 0.05;
export const atRisk = (view) => !view.dead && view.stress >= RISK;
/** Each need under 30% raises stress by the same amount, so two of them leave half the time. By how many there are. */
const BODY = [SLOW, SLOW, 2, 1];

/** Pleasure under this can pass −0.70, where a life ends, with a single blow of a storm. */
export const LOW = -0.35;
const RELIEF = 0.1; // it has to rise this much for the warning to end, or it would come and go with her mood
/** The first second after the warning takes ten of the visitor's, because the next blow can be the last one. */
const HOLD = 0.1;
const ALERT = 1;
/** Can a storm hurt her in the next second? From a safe place too, if she can leave: she walks and is hit in one step. */
export const exposed = (view, { stay, calm }) => !calm && (hostile(view.place) || !stay);
export const sinks = (view, ways, already) =>
  !view.dead && exposed(view, ways) && view.pleasure < (already ? LOW + RELIEF : LOW);

/** The fastest she may go by now. `sunk`: seconds since she began to sink, or null. `urgent`: a storm waits for an answer. */
export function limit(view, { sunk, urgent }) {
  if (sunk !== null) return sunk === 0 ? HOLD : ALERT;
  if (atRisk(view)) return BODY[lacking(view).length];
  return urgent ? SLOW : Infinity;
}

/**
 * The speed to show. A crisis only ever slows: a pause stays a pause, and the chosen speed comes back by itself.
 * `boost` is the fast-forward of the notebook.
 */
export const speed = (chosen, { most, boost }) => Math.min(boost ? FAST : chosen, most);

/**
 * The clock of the page. Call it on every frame: it answers null when it is too soon to draw, or the real seconds since
 * the last drawing, never more than a quarter of one. `redraw` asks for a drawing now, and does not invent time.
 */
export function clock(every = 15, most = 250) {
  let last = null;
  return (now, redraw = false) => {
    if (!redraw && last !== null && now - last < every) return null;
    const passed = last === null ? 0 : Math.min(most, now - last) / 1000;
    last = now;
    return passed;
  };
}
