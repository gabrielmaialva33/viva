// One page of the notebook: "does she trust again?". It watches her, takes a guess and compares it with what happened.
// Every function takes a page and returns the next one. None of them can reach her: that is what life.js is for.
import { hurtHere, TRUSTS } from "./journal.js";

/** Minutes of her time that divide the three guesses. */
export const MARKS = [10, 15];
export const bandOf = (seconds) => MARKS.filter((minutes) => seconds >= minutes * 60).length;

// Trust passes 0.95 after ln(1000 * 19) blows that should have come and did not. See src/viva/memory/safety.gleam.
export const MISSED = Math.log(1000 * (TRUSTS / (1 - TRUSTS)));
const PRIOR = 60;
/** The rule of the page: calm seconds she needs, from the time she had lived there when the last blow came. */
export const calmNeeded = (livedBefore, blows) => (MISSED * (livedBefore + PRIOR)) / Math.max(blows, 1);

/** Blows that should have come here since the last one, at the pace this place used to hurt. */
export const missedBlows = (view) => (view.calm_here * Math.max(hurtHere(view), 1)) / (view.lived_here - view.calm_here + PRIOR);

/**
 * Phases: "waiting" for a storm, "asking", "watching", "answered". `stopped` holds time from the blow until the storm is
 * dealt with, so reading costs her nothing. `lapsed`: she died before the answer.
 */
export const blank = (kept = {}) => ({ phase: "waiting", place: null, guess: null, stopped: false, lapsed: false, answer: null, ...kept });

/** Something was seen. `by` as in journal.js: only a storm opens the page, never the visitor's hand. */
export function see(page, before, after, by) {
  if (page.phase === "asking" || page.phase === "watching") {
    if (after.dead) return blank({ lapsed: true });
    if (after.place !== page.place) return page;
    if (after.trust > TRUSTS) {
      // Nobody guessed and she healed anyway: the page waits for the next storm.
      if (page.phase === "asking") return blank();
      const blows = hurtHere(after);
      const lived = after.lived_here - after.calm_here;
      return {
        ...page,
        phase: "answered",
        answer: { place: page.place, guess: page.guess, calm: Math.round(after.calm_here), blows, lived: Math.round(lived) },
      };
    }
    return page;
  }
  if (page.phase === "waiting" && by === "world" && after.event === "hurt" && !after.dead) {
    return { ...blank(), phase: "asking", place: after.place, stopped: true };
  }
  return page;
}

/** Let time run, whatever is still open. */
export const later = (page) => (page.stopped ? { ...page, stopped: false } : page);

export const guess = (page, band) =>
  page.phase === "asking" && [0, 1, 2].includes(band) ? { ...page, phase: "watching", guess: band } : page;

export const again = (page) => (page.phase === "answered" ? blank() : page);

/** What still has to be true for calm time to count: "", "elsewhere", "storm" or "loose". */
export function missing(page, view, { stay, calm }) {
  if (view.place !== page.place) return "elsewhere";
  if (!calm) return "storm";
  return stay ? "" : "loose";
}

const KEY = "viva.notebook";
const VERSION = 1;

/** The page as it was left, or a blank one. Storage can be missing, blocked, old or broken. */
export function load(storage) {
  try {
    const saved = JSON.parse(storage.getItem(KEY));
    if (saved?.version !== VERSION || !sound(saved.answer)) return blank();
    const { place, guess, calm, blows, lived } = saved.answer;
    return blank({ phase: "answered", place, guess, answer: { place, guess, calm, blows, lived } });
  } catch {
    return blank();
  }
}

const sound = (answer) =>
  [0, 1, 2].includes(answer?.guess) && [2, 3].includes(answer.place) &&
  [answer.calm, answer.lived].every((x) => Number.isFinite(x) && x >= 0) && Number.isInteger(answer.blows) && answer.blows > 0;

/** Keep the answer. Her life is not kept: closing the tab ends the visit, not a race. */
export function save(storage, page) {
  if (page.phase !== "answered") return;
  try {
    storage.setItem(KEY, JSON.stringify({ version: VERSION, answer: page.answer }));
  } catch {
    // Private windows and full disks: the page still works, it just isn't kept.
  }
}
