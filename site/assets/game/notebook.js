// One page of the notebook: "does she trust again?". It watches her, takes a guess and compares it with what happened.
// Every function takes a page and returns the next one. None of them can reach her: that is what life.js is for.
import { hurtHere, TRUSTS } from "./journal.js";

const APPLE_TREE = 1;
const THORNS = 2;
/** The page is lived at the brambles: storms, but also food, so she can stay until she trusts. */
export const BRAMBLES = 3;
/** Where the thorns' answer takes her: food, and no storms. */
export const REFUGE = APPLE_TREE;

/** Minutes of her time that divide the three guesses. */
export const MARKS = [10, 15];
/** "10 to 15 min" has both ends in it. */
export const bandOf = (seconds) => (seconds < MARKS[0] * 60 ? 0 : seconds <= MARKS[1] * 60 ? 1 : 2);

// Trust passes 0.95 after ln(1000 * 19) blows that should have come and did not. See src/viva/memory/safety.gleam.
export const MISSED = Math.log(1000 * (TRUSTS / (1 - TRUSTS)));
const PRIOR = 60;
/** The rule of the page: calm seconds she needs, from the time she had lived there when the last blow came. */
export const calmNeeded = (livedBefore, blows) => (MISSED * (livedBefore + PRIOR)) / Math.max(blows, 1);
const livedBefore = (view) => view.lived_here - view.calm_here;
/** Blows that should have come here since the last one, at the pace this place used to hurt. */
export const missedBlows = (view) => (view.calm_here * Math.max(hurtHere(view), 1)) / (livedBefore(view) + PRIOR);

/** Her seconds, from the blow, to answer in. After that a guess would be a reading. */
export const WINDOW = 120;
/** A place she lived in for long takes hours to forgive. Those storms don't open a page nobody could finish. */
export const LONGEST = 30 * 60;

/**
 * Phases: "waiting" for a storm; "rescue", hurt where she can't stay; "asking"; "watching"; "answered".
 * `at`: her age at the blow. `urgent`: the answer to the storm is still open, so time is slow.
 * `ignored`: a storm went unanswered and the visitor did nothing since, so the next ones don't slow time for nobody.
 * `marked`: the visitor hurt her at the brambles, so the pace of the blows there is not the storm's any more.
 */
export const blank = (kept = {}) => ({
  phase: "waiting", at: 0, urgent: false, guess: null, retry: false, answer: null, note: "", ignored: false, marked: false, quiet: false, ...kept,
});
const close = (page, note = "") => blank({ ignored: page.ignored, marked: page.marked, quiet: page.quiet, note });
const open = (page) => ["rescue", "asking", "watching"].includes(page.phase);

/** What still has to be true for calm time to be safe there: "", "elsewhere", "storm" or "loose". */
export function missing(view, { stay, calm }) {
  if (view.place !== BRAMBLES) return "elsewhere";
  if (!calm) return "storm";
  return stay ? "" : "loose";
}

/** A storm hurt her: the page it opens, or the same one if this storm opens none. */
function opened(page, after) {
  if (page.quiet) return page;
  if (after.place === THORNS) return { ...close(page), phase: "rescue", at: after.age, urgent: !page.ignored };
  if (page.marked) return page;
  if (calmNeeded(livedBefore(after), hurtHere(after)) > LONGEST) return close(page, "long");
  return { ...close(page), phase: "asking", at: after.age, urgent: !page.ignored };
}

/** Something was seen. `by` as in journal.js; `ways` are the two switches, `stay` and `calm`. */
export function see(page, before, after, by, ways) {
  // Somebody is there again, so a question on the screen waits for them.
  if (by !== "world" && page.ignored) page = { ...page, ignored: false, urgent: ["rescue", "asking"].includes(page.phase) };
  // Before anything else, even her death: she inherits the blow, so the mark has to outlive her too.
  if (by === "hurt" && !before.dead && after.place === BRAMBLES) {
    const marked = { ...page, marked: true };
    return open(page) ? close(marked, after.dead ? "died" : "") : marked;
  }
  if (after.dead) return open(page) ? close(page, "died") : page;
  const storm = by === "world" && after.event === "hurt";
  if (page.phase === "waiting") return storm ? opened(page, after) : page;
  const late = after.age - page.at > WINDOW;
  if (page.phase === "rescue") {
    if (after.place === THORNS) return late ? close({ ...page, ignored: true }) : page;
    // She can leave and be hurt where she arrives, in the same second.
    if (storm) return opened(close(page), after);
    return close(page, by === "carry" && after.place === REFUGE ? "rescued" : "");
  }
  if (page.phase !== "asking" && page.phase !== "watching") return page;
  if (after.place === BRAMBLES && storm) {
    // The blow changes the answer, so a guess made before it is void. A question still in time keeps its first deadline.
    const next = opened(page, after);
    if (next.phase !== "asking" || page.phase === "watching" || late) return { ...next, retry: page.guess !== null };
    return { ...next, at: page.at, urgent: page.urgent, retry: page.retry };
  }
  if (after.place === BRAMBLES && after.trust > TRUSTS) {
    return {
      ...page, phase: "answered", urgent: false, note: "healed",
      answer: { guess: page.guess, calm: Math.round(after.calm_here), blows: hurtHere(after), lived: Math.round(livedBefore(after)) },
    };
  }
  const safe = missing(after, ways) === "";
  if (page.phase === "asking" && late) return safe ? { ...page, phase: "watching", urgent: false } : close({ ...page, ignored: true });
  const urgent = page.urgent && !late && !(safe && page.phase === "watching");
  return urgent === page.urgent ? page : { ...page, urgent };
}

export const guess = (page, band) =>
  page.phase === "asking" && [0, 1, 2].includes(band) ? { ...page, phase: "watching", ignored: false, urgent: true, guess: band, retry: false } : page;

/** Not now: the page closes and does not come back in this life. */
export const later = (page) => (open(page) ? close({ ...page, quiet: true }) : page);

export const again = (page) => (page.phase === "answered" ? close(page) : page);

/** A new life starts quiet pages over. A mark stays, because she inherits the blows. */
export const reborn = (page) => (page.phase === "answered" ? { ...page, note: "" } : close({ ...page, ignored: false, quiet: false }));

const KEY = "viva.notebook";
const VERSION = 1;

/** The page as it was left, or a blank one. Storage can be missing, blocked, old or broken. */
export function load(storage) {
  try {
    const saved = JSON.parse(storage.getItem(KEY));
    if (saved?.version !== VERSION || !sound(saved.answer)) return blank();
    const { guess, calm, blows, lived } = saved.answer;
    return blank({ phase: "answered", guess, answer: { guess, calm, blows, lived } });
  } catch {
    return blank();
  }
}

// Numbers she could not have lived are not an answer: she trusts again at the first second past the rule.
const sound = (answer) =>
  [0, 1, 2].includes(answer?.guess) && Number.isSafeInteger(answer.blows) && answer.blows > 0 &&
  [answer.calm, answer.lived].every((x) => Number.isSafeInteger(x) && x >= 0) &&
  answer.calm === Math.floor(calmNeeded(answer.lived, answer.blows)) + 1 && answer.calm <= LONGEST + 1;

/** Keep an answered guess. Her life is not kept: closing the tab ends the visit. */
export function save(storage, page) {
  if (page.phase !== "answered" || page.guess === null) return;
  try {
    storage.setItem(KEY, JSON.stringify({ version: VERSION, answer: page.answer }));
  } catch {
    // Private windows and full disks: the page still works, it just isn't kept.
  }
}
