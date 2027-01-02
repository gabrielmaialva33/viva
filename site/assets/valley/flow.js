// The rest between two peaks, which is the flow of the game. Tension is what really happened in the last while: who died,
// who was hurt and who saw it. It is read from the facts, and nobody writes it by hand. What gives the rest is the flock:
// a crow that ate is not hungry, and crows keep away from a place where there was noise and smoke. So the valley has
// time to heal, for a reason that can be seen in the sky. And a flock that found nothing for long comes when nobody expects it.
// Only how often they come changes, never how many or how hard. The same facts always give the same flow.
import { HUNGRY_SEASONS, SEASON } from "./rules.js";

/** How often the flow moves, in seconds of their lives. A year has a whole number of these. */
export const BEAT = 10;
/** How much each thing weighs, for each one that it touches. */
export const SHAKES = {
  lost: 2,
  hurt: 1,
  saw: 1,
  cracked: 1,
  dodged: 1,
  attack: 1,
  quarrel: 0.5,
  wrecked: 1,
  crows: 1,
};
/** The smallest village that tension is shared by: one death is not the end of the world for four of them. */
export const FEW = 12;
/** Half of it is gone after this long. */
export const CALMS = SEASON / 2;
/** When this part of the village was touched it is a peak, and below this one it is over. */
export const PEAK = 0.2;
export const OVER = 0.05;
/** How long the flock stays away after one of them ate, and after a peak that it had nothing to do with. */
export const FULL = 2 * SEASON;
export const SHY = SEASON;
/** A flock that ate nothing for this long comes at dusk in any season. */
export const STARVED = 5 * SEASON;

const FIRST = {
  heard: 0,
  tension: 0,
  phase: "quiet",
  since: 0,
  ate: 0,
  away: 0,
  shook: null,
  saw: [],
  fought: null,
  why: null,
};
export const flowOf = (state) => state.flow ?? FIRST;
const here = ({ dwellers }) => dwellers.reduce((n, d) => n + (d.state !== "dead" && d.state !== "coming" ? 1 : 0), 0);

/** The flow after the facts that it has not heard yet. Call it each BEAT, before the year clears its facts. */
export function flow(state) {
  const was = flowOf(state);
  const { now, facts, told } = state;
  const fade = Math.max(0, 1 - (0.7 * BEAT) / CALMS);
  const saw = was.saw.filter((w) => now < w.at + MOURNS);
  let [shaken, ate, fought] = [0, false, was.fought];
  for (let i = facts.length - 1; i >= 0 && facts[i].n >= was.heard; i--) {
    const f = facts[i];
    // Who goes out by the gate is missed, and nothing is torn apart.
    if (f.what === "lost" && f.cause === "left") continue;
    shaken += (SHAKES[f.what] ?? 0) * (f.what === "saw" ? f.families.length : 1);
    if (f.what === "lost" && f.cause === "eaten") ate = true;
    if (f.what === "quarrel") fought = Math.max(fought ?? 0, f.at);
    if (f.what === "saw")
      for (const family of f.families) saw.push({ family, life: state.dwellers[family].life, at: f.at, peak: false });
  }
  const tension = was.tension * fade + shaken / Math.max(FEW, here(state));
  const phase =
    tension >= PEAK
      ? "peak"
      : was.phase === "peak" && tension >= OVER
        ? "peak"
        : now < was.away
          ? "rest"
          : tension >= OVER
            ? "rising"
            : "quiet";
  const next = {
    ...was,
    heard: told,
    tension,
    phase,
    since: phase === was.phase ? was.since : now,
    fought,
    shook: phase === "peak" ? now : was.shook,
    saw: phase === "peak" ? saw.map((w) => (w.peak ? w : { ...w, peak: true })) : saw,
  };
  if (ate) return { ...next, ate: now, away: Math.max(was.away, now + FULL), why: "fed" };
  if (phase === "peak" && was.phase !== "peak" && now + SHY > was.away)
    return { ...next, away: now + SHY, why: "noise" };
  return next;
}

/** At dusk: does the flock come? "hunger" in the seasons when it always did, "starved" when it found nothing for long, or null
 * while it keeps away. */
export function flies(state, season) {
  const { away, ate } = flowOf(state);
  if (state.now < away) return null;
  if (HUNGRY_SEASONS.includes(season)) return "hunger";
  return state.now - ate >= STARVED ? "starved" : null;
}

/** Nobody starts a new quarrel for this long after one, and neither does who saw a peak. What had begun before goes on: an
 * oath, a revenge, and a theft from hunger. */
export const MOURNS = 0.5 * SEASON;
export function rests(state, d) {
  const { fought, saw } = flowOf(state);
  if (fought !== null && state.now < fought + MOURNS) return true;
  return saw.some((w) => w.peak && w.family === d.family && w.life === d.life && state.now < w.at + MOURNS);
}
