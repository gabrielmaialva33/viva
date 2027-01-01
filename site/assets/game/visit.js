// The game: her life on one side, the diary, the notebook and the clock on the other. No screen in here, so
// site/test/game.mjs runs exactly what the page runs.
import { BRAMBLES } from "../places.js";
import { happened } from "./journal.js";
import { begin } from "./life.js";
import * as notebook from "./notebook.js";
import { atRisk, limit, NORMAL, sinks, speed } from "./pace.js";

const DIARY = 30; // entries kept, for this life only
/** Her seconds without storms after she heals. It only holds the storms off a little longer: anything else can still happen. */
export const TRUCE = 60;

/** `told` hears about every step: {before, after, by, lines, was, page}. */
export function visit(soul, seed, { page = notebook.blank(), told = () => {} } = {}) {
  const life = begin(soul, seed);
  let diary = [];
  let chosen = NORMAL; // the speed the visitor asked for
  let boost = false;
  let owed = 0; // simulated seconds not lived yet
  let sunk = null; // her seconds since one more storm could end her life
  let truce = null; // her age when the storms come back

  function watch(before, after, by) {
    const lines = happened(before, after, by);
    // The fence is not a cage: it opens by itself when her stress rises.
    if (life.stay && atRisk(after) && !atRisk(before)) {
      life.act("stay", false);
      lines.push({ kind: "opened", age: after.age, place: after.place });
    }
    diary = [...diary, ...lines].slice(-DIARY);
    const was = page;
    page = notebook.see(page, before, after, by, life);
    if (page.phase !== "watching") boost = false;
    const answered = page.phase === "answered" && was.phase !== "answered";
    const over = after.dead || answered || lines.some((line) => line.kind === "trust");
    const dropped = by === "hurt" && was.phase !== "waiting" && page.phase === "waiting";
    if (answered && was.phase === "watching" && !life.calm) life.act("calm", true); // healed under the storms: the truce holds too
    if (over || dropped) release(!after.dead && !dropped);
    else if (truce !== null && after.age > truce - 0.5) {
      truce = null;
      life.act("calm", false);
    }
    if (!sinks(after, life, sunk !== null)) sunk = null;
    else if (sunk === null) {
      sunk = 0;
      owed = 0; // the held second is a whole one, whoever began it
    } else if (by === "world") sunk++;
    told({ before, after, by, lines, was, page });
  }
  function act(deed, value) {
    if (deed === "calm") truce = null; // the visitor decides about the storms again
    const before = life.view;
    watch(before, life.act(deed, value), deed);
  }
  // Healed or dead, nothing the page asked for outlives its reason: the fence opens, the storms come back and the
  // fast-forward ends. After healing the storms stay away for a truce, if they had been stopped.
  function release(healed = false) {
    boost = false;
    if (life.stay) life.act("stay", false);
    if (healed && life.calm) truce = life.view.age + TRUCE;
    else {
      truce = null;
      if (life.calm) life.act("calm", false);
    }
  }

  const game = {
    get view() {
      return life.view;
    },
    get world() {
      return life.world;
    },
    get stay() {
      return life.stay;
    },
    get calm() {
      return life.calm;
    },
    get page() {
      return page;
    },
    get diary() {
      return diary;
    },
    get chosen() {
      return chosen;
    },
    get boost() {
      return boost;
    },
    get truce() {
      return truce !== null;
    },
    get sinking() {
      return sunk !== null;
    },
    get most() {
      return limit(life.view, { sunk, urgent: page.urgent });
    },
    get pace() {
      return speed(chosen, { most: game.most, boost });
    },
    record: life.record,

    second() {
      const before = life.view;
      watch(before, life.second(), "world");
    },
    /** Live what `real` seconds are worth now. It stops at the second a crisis begins: the rest belongs to the slower clock. */
    pass(real) {
      const { pace } = game;
      owed += real * pace;
      while (owed >= 1 && !life.view.dead && game.pace >= pace) {
        owed -= 1;
        game.second();
      }
      if (life.view.dead || game.pace < pace) owed = 0;
    },
    act,
    rebirth() {
      if (!life.view.dead) return;
      release();
      life.act("next");
      sunk = null;
      diary = [];
      page = notebook.reborn(page);
    },
    choose(pace) {
      chosen = pace;
      boost = false;
    },
    hasten() {
      if (page.phase === "watching") boost = true;
    },
    guess(band) {
      page = notebook.guess(page, band);
      page = notebook.see(page, life.view, life.view, "guess", life);
    },
    later() {
      page = notebook.later(page);
    },
    again() {
      page = notebook.again(page);
    },
    /** End the threat with what the world already offers. She can't live on thorns, so there it means leaving. */
    shelter() {
      if (page.phase === "rescue") return act("carry", notebook.REFUGE);
      if (page.phase !== "asking" && page.phase !== "watching") return;
      if (!life.calm) act("calm", true);
      if (!life.stay) act("stay", true);
      if (life.view.place !== BRAMBLES) act("carry", BRAMBLES);
    },
  };
  return game;
}
