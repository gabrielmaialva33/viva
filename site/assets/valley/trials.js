// What each age asks of the god: one problem at a time, always in its own season, and seen before it hurts. The rules of each
// problem are in a file of its own, and this is only the frame: when a question opens, what can be answered, and when it ends.
// An answer never commands anybody. The valley without the player has the same questions, and nobody answers them.
// valley.js calls it at a few places, marked "trials".

import { altar } from "./altar.js";
import { feud } from "./feud.js";
import { plague } from "./plague.js";
import { revolt } from "./revolt.js";
import { AGES, GOALS, LISTEN, SEASON, SEASONS } from "./rules.js";
import { goal, societyOf } from "./society.js";
import { winter } from "./winter.js";
import { word } from "./word.js";

/** A valley that was never asked anything. An older save opens with this. */
const NEW = { open: null };
export const trialsOf = (state) => state.trials ?? NEW;

/** The problems, each with the age that brings it: what -> (m, t) => { age, in, from, asks, tells, answers, goes, ends }.
 * `t` is what the frame gives: own(), set(more) and turn().
 * - `in`: 0 to 3, the season when it opens; `from`: the first season of all when it can, and `age`: the first age.
 * - `asks()`: what to keep of the question, or null when nothing is wrong: then no question comes.
 * - `tells(open)`: the same with the numbers of now, or null when it is solved.
 * - `answers`: id -> { cost(open), forbids(open), tool(open), does(open) }. `does` gives more to keep.
 * - `goes(open)`: once in LISTEN seconds while it is open. `ends(open)`: its season is over.
 * - `in: null`: it never asks anything, and only looks at each season.
 * - `once`: it is over with its answer, or after half of the season, and then another one may open.
 * - `second()`: each second, open or not. `season()`: at each season, after the last question ended and before the next one. */
const KINDS = { altar, winter, word, plague, feud, revolt };

export function trials(m, kinds = KINDS) {
  const own = () => trialsOf(m.state);
  const set = (more) => {
    m.state.trials = { ...own(), ...more };
  };
  const turn = () => Math.floor(m.state.now / SEASON);
  const all = Object.fromEntries(Object.entries(kinds).map(([what, make]) => [what, make(m, { own, set, turn })]));

  /** A season has begun: the question of the last one ends, and another one may open. */
  function season() {
    const { open } = own();
    if (open) closes();
    for (const kind of Object.values(all)) kind.season?.();
    opens();
  }
  function closes() {
    const { open } = own();
    set({ open: null });
    all[open.what]?.ends?.(open);
  }
  /** The first question that there is in this season, of those that come after `last`. */
  function opens(last) {
    const order = Object.entries(all);
    for (const [what, kind] of order.slice(order.findIndex(([name]) => name === last) + 1)) {
      if (turn() % SEASONS !== kind.in || turn() < kind.from) continue;
      if (societyOf(m.state).age < AGES.indexOf(kind.age)) continue;
      const asks = kind.asks();
      if (asks) return set({ open: { what, turn: turn(), answer: null, ...asks } });
    }
  }
  function second() {
    for (const kind of Object.values(all)) kind.second?.();
    const { open } = own();
    if (!open) return;
    if (m.state.now % LISTEN === 0) all[open.what]?.goes?.(open);
    // In the middle of the season it makes room for the next one.
    if (all[open.what]?.once && m.state.now >= (open.turn + 0.5) * SEASON) next();
  }
  function next() {
    const { what } = own().open;
    closes();
    opens(what);
  }
  /** The question of now, or null: { what, turn, answer, ..., answers: [{ id, cost, no, tool }] }. `no`: why it can't be
   * given. `tool`: what goes to the hand first, when the answer needs it. */
  function question() {
    const { open } = own();
    const kind = open && all[open.what];
    const tells = kind?.tells(open);
    if (!tells) return null;
    const can = Object.entries(kind.answers).filter(([, a]) => a.when?.(open) ?? true);
    const answers = can.map(([id, a]) => ({
      id,
      cost: a.cost?.(open) ?? 0,
      no: a.forbids?.(open) ?? null,
      tool: a.tool?.(open) ?? null,
    }));
    return { ...open, ...tells, answers };
  }
  /** Why an answer can't be given now, or null. */
  function forbids(id) {
    const q = question();
    const a = q?.answers.find((a) => a.id === id);
    return a ? a.no : "unknown";
  }
  /** `of`: what is answered about, when there is more than one. */
  function answer(id, of) {
    const { open } = own();
    const more = all[open.what].answers[id].does?.(open, of);
    // What it did may have changed the question.
    set({ open: { ...own().open, answer: id, ...more } });
    if (all[open.what].once && own().open.answer) next();
  }
  return { season, second, question, forbids, answer, of: all };
}

/** What keeps the goal of this age out of reach, whatever the god gives: more of them are needed than there is food or beds
 * for. { what: "mill" | "grinds" | "house", thing? } or null. */
export function blocked(m) {
  const g = goal(m);
  const need = g && GOALS[AGES.indexOf(g.age)][g.road];
  if (!g || g.road === "peace" || g.have >= g.need || m.living() >= need) return null;
  if (m.food() <= m.living()) {
    const mill = m.state.things.find((t) => t.kind === "mill");
    return { what: mill.fixed ? "grinds" : "mill", thing: mill.id };
  }
  return m.beds() <= 0 ? { what: "house" } : null;
}
