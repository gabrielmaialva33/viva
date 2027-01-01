// What she is and what happened, in the words of the page's language. Nothing here keeps anything or touches the page:
// the same life always gives the same sentence.
import { lacking } from "../game/body.js";
import { hurtHere, TRUSTS } from "../game/journal.js";
import * as notebook from "../game/notebook.js";
import { hasFood } from "../places.js";

export const text = JSON.parse(document.getElementById("text").textContent);
export const words = text.game;

export const fill = (sentence, values) => sentence.replace(/\{(\w+)\}/g, (_, key) => values[key]);
export const join = (...parts) => parts.filter(Boolean).join(text.space);

export const point = document.documentElement.lang.startsWith("pt") ? "," : ".";
const decimal = (x, digits) => x.toFixed(digits).replace(".", point);
export const signed = (x) => (Math.abs(x) < 0.005 ? decimal(0, 2) : `${x < 0 ? "−" : "+"}${decimal(Math.abs(x), 2)}`);
export const percent = (x) => Math.round(x * 100);
export const span = (seconds) =>
  seconds < 60 ? fill(text.seconds, { n: Math.round(seconds) }) : fill(text.minutes, { n: Math.floor(seconds / 60) });
export const exact = (seconds) =>
  seconds < 60 ? span(seconds) : fill(words.exact, { m: Math.floor(seconds / 60), s: Math.round(seconds) % 60 });

export function feeling(view) {
  if (view.dead) return ending(view);
  if (view.activity === "sleeping") return text.sleeping;
  if (view.activity === "foraging") return hasFood(view.place) ? text.eating : text.starving;
  if (view.pleasure < -0.25) return text.low;
  if (view.pleasure > 0.35) return text.high;
  return text.awake;
}

/** What she lived in the place where she is. */
export function history(view) {
  if (view.dead) return "";
  if (hurtHere(view) === 0) return view.dread > 0.03 ? text.inherited : text.unhurt;
  const taken = [];
  if (view.harms_here > 0) taken.push(fill(text.blows, { n: view.harms_here }));
  if (view.harms_before > 0) taken.push(fill(text.blows_before, { n: view.harms_before }));
  const trust = view.trust > TRUSTS ? text.trusts : view.trust > 0.3 ? text.softens : text.fears;
  return [...taken, fill(text.calm_time, { ago: span(view.calm_here) }), trust].join(text.space);
}

// The needs under 30%, which are what makes stress grow. Rounded down: "food at 30%" would not look like a danger that
// starts under 30%.
const lack = (view) =>
  lacking(view)
    .map((need) => fill(words.short, { need: words.needs[need], level: Math.floor(view[need] * 100) }))
    .join(words.and);

/** `danger` is one of those in voice.js. */
export const warning = (danger, view, brief = false) =>
  fill((brief ? words.alarm_short : words.alarm)[danger], {
    stress: percent(view.stress),
    lack: lack(view),
    pleasure: signed(view.pleasure),
  });

export const ending = (view) => fill(words.ended, { life: view.life, age: span(view.age) });

// She dies right past a limit, so these round away from it: "70.0%, over 70%" would explain nothing.
export function cause({ view, diary }) {
  // Stress falls slowly, so it can end her after every need is back above 30%.
  const told = view.cause === "body" && lacking(view).length === 0 ? "body_late" : view.cause;
  const last_blow = view.cause === "body" && diary.at(-1)?.kind === "storm" && text.died.blow; // a blow by hand adds no stress
  return join(
    fill(text.died[told], {
      pleasure: `−${decimal(Math.ceil(-view.pleasure * 1000) / 1000, 3)}`,
      stress: decimal(Math.ceil(view.stress * 1000) / 10, 1),
      wellbeing: decimal(Math.floor(view.wellbeing * 1000) / 10, 1),
      lack: lack(view),
      age: span(view.age),
    }),
    last_blow,
  );
}

/** The open page of the notebook. `brief`: the short question, for a phone. */
export function pageText(game, brief = false) {
  const { page } = game;
  const named = page.guess === null ? words.no_guess : words.guesses[page.guess];
  switch (page.phase) {
    case "rescue":
      return words.rescue;
    case "asking":
      return page.retry ? join(words.retry, words.question_short) : brief ? words.question_short : words.question;
    case "watching":
      return fill(words.task[notebook.missing(game.view, game)], { guess: named });
    case "answered": {
      const { guess, calm } = page.answer;
      const told = guess === null ? words.unguessed : guess === notebook.bandOf(calm) ? words.right : words.wrong;
      const free = page.note === "healed" && !game.stay && (game.truce ? words.truce : !game.calm && words.freed);
      return join(fill(told, { time: exact(calm), guess: named }), free);
    }
    default:
      if (page.note === "rescued") return words.rescued;
      if (page.marked) return words.waiting_marked;
      if (page.quiet) return words.waiting_quiet;
      if (page.note === "long") return words.waiting_long;
      return game.calm ? words.waiting_calm : words.waiting;
  }
}

/** One entry of the diary. */
export function sentence({ kind, place, from, gap, chance, pleasure, need, level, satiety, calm }) {
  const line = kind === "left" && gap < 0.005 ? "left_level" : kind;
  return fill(words.diary[line], {
    at: words.at[place],
    to: words.to[place],
    from: words.from[from ?? place],
    gap: gap !== undefined && decimal(gap, 2),
    chance: chance && percent(chance),
    pleasure: pleasure !== undefined && signed(pleasure),
    need: words.needs[need],
    level: level !== undefined && percent(level),
    satiety: satiety && percent(satiety),
    calm: calm && exact(calm),
  });
}
