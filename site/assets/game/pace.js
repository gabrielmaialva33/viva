// Time slows down when she is in danger, so there is time to help. It changes how fast her seconds go by on the screen,
// never what happens in them.
import { lacking } from "./body.js";

/** Simulated seconds per real second in a crisis. From the first warning a body has 11 real seconds in 9 of 10 deaths. */
export const SLOW = 5;
const STRESS = 0.1;
const LOW_MOOD = -0.45;
const BETTER_MOOD = -0.3;

/** What the danger is: "body", "mood" or "". `before` keeps it from flickering at the edge. */
export function danger(view, before = "") {
  if (view.dead) return "";
  if (view.stress > STRESS && lacking(view).length > 0) return "body";
  if (view.pleasure < (before === "mood" ? BETTER_MOOD : LOW_MOOD)) return "mood";
  return "";
}

/**
 * The speed to show. Asking a question stops time; a crisis slows it down, unless the visitor chose a speed after the
 * crisis began.
 */
export function speed(chosen, { asking, danger, insisted }) {
  if (asking) return 0;
  return danger && !insisted ? Math.min(chosen, SLOW) : chosen;
}
