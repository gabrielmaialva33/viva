// The vivas that the player goes along with: at most three, chosen on the card. A star over them on the map and in the list
// of hearts, news first when something happens to them, and when one dies a child of theirs can take the place.
// This is only for the eyes of the player. The vivas do not know, no rule reads it, and it is not the mark that the god puts
// on someone ("Marcar", see `mark` in society.js). It is kept beside the valley, in the same copy.
import { isLit } from "../assets/valley/valley.js";
import { HUNGRY } from "../assets/village/rules.js";
import { tells } from "./chronicle.js";

export const MOST = 3;
/** Under this the hunger wears the body out (the same as in hearts.js). It is told again only after they have eaten well. */
const UNMET = 0.3;
/** Milliseconds between two looks at how they are. */
const OFTEN = 400;
/** How long a child is offered. */
const OFFERS = 25_000;
/** How many children are offered at once: the youngest. */
const HEIRS = 2;
/** What the chronicle tells of them that is news here: the smaller things stay in their card. */
const TOLD = ["couple", "two", "murder", "attack", "swears", "stopped", "pardon", "forgave"];

export const WORDS = {
  follow: "Acompanhar",
  follows: "Acompanho",
  first: (who) => `Você acompanha ${who}. Só você sabe disso: nada muda para ela.`,
  more: (who) => `Você acompanha ${who}.`,
  stops: (who) => `Você não acompanha mais ${who}.`,
  full: (who) => `Você já acompanha três: ${who}. Solte uma estrela antes.`,
  died: (who) => `${who} morreu.`,
  left: (who) => `${who} foi embora.`,
  asks: "Acompanhar quem brotou dela?",
  no: "Agora não",
};
const list = (names) => new Intl.ListFormat("pt-BR", { type: "conjunction" }).format(names);

/** Is this life in the valley? */
const lives = (state, [family, life]) => {
  const d = state.dwellers[family];
  return Boolean(d) && d.life === life && d.state !== "dead" && d.state !== "coming";
};
/** What was kept, if it makes sense: it may come from a file of somebody else. */
export function admit(kept, state) {
  if (!Array.isArray(kept)) return [];
  const good = kept.filter((p) => Array.isArray(p) && p.length === 2 && p.every(Number.isInteger) && lives(state, p));
  const once = good.filter(([family], i) => good.findIndex((p) => p[0] === family) === i);
  return once.slice(0, MOST).map(([family, life]) => [family, life]);
}
/** The children of a life who are here, the youngest first. */
export function children(state, [family, life]) {
  return state.dwellers
    .filter(
      (d) =>
        d.life === 1 &&
        ((d.parent === family && (d.parentLife ?? life) === life) ||
          (d.otherParent?.who === family && d.otherParent.life === life)) &&
        lives(state, [d.family, d.life]) &&
        d.state !== "leaving",
    )
    .sort((a, b) => b.comes - a.comes)
    .map((d) => [d.family, d.life]);
}

/** What presses on someone now: [key, text] of each thing. `view`: what the kernel says of them. */
export function perils(state, d, view, name) {
  const who = name(d.family, d.life);
  const found = [];
  if (isLit(d)) found.push(["fire", `${who} está pegando fogo!`]);
  if (state.crows.some((c) => c.prey === d.family && c.gone === null)) found.push(["crow", `O corvo escolheu ${who}!`]);
  const hunter = state.dwellers.find(
    (o) =>
      o.aim?.what === "kill" &&
      o.aim.who === d.family &&
      o.aim.life === d.life &&
      o.state !== "dead" &&
      (o.state === "seeking" || o.aim.strikes),
  );
  if (hunter) found.push(["hunt", `${name(hunter.family, hunter.life)} vai matar ${who}!`]);
  if (view.satiety < UNMET) found.push(["hunger", `${who} passa fome.`]);
  return found;
}
/** What the chronicle says of them in these facts, or "". */
export function happened(facts, has, name) {
  for (const f of facts) {
    if (!TOLD.includes(f.what) || (f.what === "forgave" && f.deep === false)) continue;
    const who = [
      [f.family, f.life],
      [f.with, f.withLife],
      [f.other, f.otherLife],
    ].find(([family, life]) => family !== undefined && has(family, life));
    if (who) return { text: tells(f, name), family: f.what === "two" ? f.family : who[0] };
  }
  return null;
}

/**
 * `name(family, life)`, `reading(d)`: what the kernel says. `tell(text, family)`: news that comes before the others.
 * `say(text)`: one line for a gesture. `go(family)`: the camera goes there. `changed()`: it has to be kept.
 */
export function create({ $, name, reading, tell, say, changed, icon }) {
  let all = []; // [[family, life]]: who died stays here until another one is chosen, so that an undo brings them back
  let known = new Set(); // what was told of them and is still so
  let seen = null;
  let looked = 0;
  let asks = null; // { of, until }: whose children are offered
  const gone = new Set(); // whose end was told
  const button = $("card-follow");
  const label = button.querySelector("span");
  button.prepend(icon());

  const has = (family, life) => all.some((p) => p[0] === family && p[1] === life);
  const here = (state) => all.filter((p) => lives(state, p));

  function close() {
    asks = null;
    $("heirs").hidden = true;
  }
  function add(state, family, life) {
    const living = here(state);
    if (living.length >= MOST) {
      say(WORDS.full(list(living.map((p) => name(...p)))));
      return false;
    }
    all = [...living, [family, life]];
    say((living.length ? WORDS.more : WORDS.first)(name(family, life)));
    changed();
    return true;
  }
  function toggle(state, family) {
    const { life } = state.dwellers[family];
    if (!has(family, life)) return add(state, family, life);
    all = all.filter((p) => p[0] !== family);
    say(WORDS.stops(name(family, life)));
    changed();
    return true;
  }
  /** Somebody else of the same blood, when one ends. */
  function offer(state, of, left) {
    const heirs = children(state, of).filter((p) => !has(...p));
    if (!heirs.length) return;
    asks = { of, until: performance.now() + OFFERS };
    $("heirs-text").textContent = `${(left ? WORDS.left : WORDS.died)(name(...of))} ${WORDS.asks}`;
    const row = heirs.slice(0, HEIRS).map((p) => {
      const b = Object.assign(document.createElement("button"), { type: "button", textContent: name(...p) });
      b.prepend(icon());
      b.addEventListener("click", () => {
        close();
        add(state, ...p);
      });
      return b;
    });
    const no = Object.assign(document.createElement("button"), { type: "button", textContent: WORDS.no });
    no.addEventListener("click", close);
    $("heirs-row").replaceChildren(...row, no);
    $("heirs").hidden = false;
  }

  return {
    has,
    /** What is kept with the valley. */
    get kept() {
      return all;
    },
    /** From the copy of the valley, or nothing for a new one. */
    load(kept, state) {
      all = admit(kept, state);
      this.forget();
    },
    /** The valley went back to another moment. */
    forget() {
      seen = null;
      known = new Set();
      gone.clear();
      close();
    },
    toggle,
    /** Once in each picture. `hides`: the news has no place now. */
    update(state, now, hides) {
      if (asks && (hides || now > asks.until)) close();
      if (seen === null || state.told < seen) seen = state.told;
      const fresh = state.told > seen ? state.facts.filter((f) => f.n >= seen) : [];
      seen = state.told;
      if (!all.length) return;
      const found = fresh.length ? happened(fresh, has, name) : null;
      if (found?.text) tell(found.text, found.family);
      if (!fresh.length && now - looked < OFTEN) return;
      looked = now;
      for (const p of all) {
        const [family, life] = p;
        const key = `${family} ${life}`;
        const d = state.dwellers[family];
        if (!lives(state, p)) {
          if (!gone.has(key) && !hides) {
            gone.add(key);
            offer(state, p, d?.life === life && d.cause === "left");
          }
          continue;
        }
        const view = reading(d);
        const now = perils(state, d, view, name);
        for (const [what, text] of now) {
          if (known.has(`${key} ${what}`)) continue;
          known.add(`${key} ${what}`);
          tell(text, family);
        }
        for (const what of ["fire", "crow", "hunt", "hunger"]) {
          if (now.some((n) => n[0] === what) || (what === "hunger" && view.satiety < HUNGRY)) continue;
          known.delete(`${key} ${what}`);
        }
      }
    },
    /** The star in the card of `d`, or nowhere when it is null. */
    card(d) {
      const on = Boolean(d) && has(d.family, d.life);
      button.hidden = !d || (d.state === "dead" && !on);
      if (button.hidden) return;
      const text = on ? WORDS.follows : WORDS.follow;
      if (label.textContent !== text) label.textContent = text;
      button.setAttribute("aria-pressed", String(on));
    },
  };
}
