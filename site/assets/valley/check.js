// Is a saved valley whole? One that is not would stop the game later, far from its cause, so it is never let in.
import { FAITH } from "./rules.js";

const number = (...all) => all.every(Number.isFinite);
const whole = (n) => Number.isSafeInteger(n) && n >= 0;
const LISTS = ["dwellers", "things", "clouds", "facts", "years", "fires", "marks", "deeds", "crows"];
const AWAY = ["dead", "coming"];

/** What is wrong with a state, or null. */
export function broken(state) {
  if (!state || typeof state !== "object") return "state";
  const list = LISTS.find(
    (name) => !Array.isArray(state[name]) || !state[name].every((t) => t && typeof t === "object"),
  );
  if (list) return list;
  const { now, seeds, told, dwellers, things, clouds, crows, deeds, fires, marks } = state;
  if (!whole(now) || now + 1e9 > Number.MAX_SAFE_INTEGER) return "now";
  if (!number(seeds, told) || seeds < 0) return "seeds";
  if (!things.every((t, i) => t.id === i && typeof t.kind === "string" && number(t.x, t.y))) return "things";
  const pantries = things.filter((t) => t.kind === "pantry"); // trials
  if (pantries.length > 1 || !pantries.every((t) => whole(t.stock))) return "pantry";
  if (["mill", "boat"].some((kind) => things.filter((t) => t.kind === kind).length !== 1)) return "ruins";
  if (!clouds.length || !clouds.every((c) => number(c.id, c.x, c.y, c.from, c.to, c.wide))) return "clouds";
  if (![...fires, ...marks].every((t) => number(t.x, t.y, t.at))) return "marks";
  const { fallen = [] } = state;
  if (!Array.isArray(fallen) || !fallen.every((f) => number(f?.family, f?.life, f?.at))) return "fallen";
  if (!deeds.every((t) => (t.what === "fire" ? Array.isArray(t.tiles) : number(t.x, t.y)))) return "deeds";
  if (!crows.every((c) => (c.prey ?? null) === null || dwellers[c.prey])) return "crows";
  // The places left under the apple tree, and when somebody last moved. An older save has neither.
  if (![state.places, state.moved].every((n) => (n ?? null) === null || whole(n))) return "places";
  // The last apples from the hand. An older save has none.
  if (!(state.gifts ?? []).every((g) => number(g.at, g.x, g.y))) return "gifts";
  // Those that the player goes along with. An older save has none.
  const { dear = [] } = state;
  if (!Array.isArray(dear) || !dear.every((p) => Array.isArray(p) && p.length === 2 && p.every(whole))) return "dear";
  const { given } = state;
  if (given !== undefined && !(whole(given?.season) && whole(given.many))) return "given";
  const { society } = state;
  if (society && !Array.isArray(society.chronicle)) return "society";
  if (!asked(state.trials)) return "trials";
  const wrong = dwellers.findIndex((d, i) => !fits(d, i, things));
  return wrong < 0 ? null : `dweller ${wrong}`;
}
function fits(d, i, things) {
  if (!bonded(d) || !scarred(d)) return false;
  const is = (id, kind) => (id ?? null) === null || things[id]?.kind === kind;
  if (d.family !== i || !whole(d.life) || d.life < 1 || typeof d.state !== "string") return false;
  if (d.state === "dead") return missed(d.gone);
  if (!is(d.home, "house") || !is(d.roof, "roof") || !Array.isArray(d.path) || !d.path.every((p) => number(p.x, p.y)))
    return false;
  if (!AWAY.includes(d.state) && (!d.world || !d.genes)) return false;
  if (!lived(d)) return false;
  if (d.state === "inside" && !d.path.length && (d.roof ?? null) === null) return false;
  return d.state !== "hiding" || Boolean(d.lair && number(d.lair.x, d.lair.y));
}
/** What the god did and they keep (scars.js). An older save has none of it. */
function scarred({ scar }) {
  const one = (n) => (n ?? null) === null || whole(n);
  return (
    (scar ?? null) === null ||
    (scar.deep > 0 && scar.deep <= FAITH && [scar.family, scar.life, scar.many, scar.mended].every(one))
  );
}
const GOES_ON = ["gathering", "bringing", "out"];
/** Their day, and what they learned of gathering (routine.js). An older save has none of it. */
function lived({ state, day, craft }) {
  if (state === "out" && !number(day?.x, day?.y)) return false;
  if (day && !(number(day.until, day.sleep) && Array.isArray(day.habits) && day.needs)) return false;
  // Who waits under the leaves for the rain to end goes on to somewhere.
  if (state === "out" && day.does === "shelters" && !(GOES_ON.includes(day.after) && number(day.to?.x, day.to?.y)))
    return false;
  return (
    !craft ||
    (craft.at >= 0 &&
      craft.at <= 1 &&
      number(craft.went) &&
      [craft.hungry, craft.caught].every((n) => (n ?? null) === null || whole(n)))
  );
}
/** What is kept of who died, for the altar (altar.js). An older save has none of it. */
const missed = (gone) => !gone || (number(gone.at) && [gone.by, gone.ties].every(Array.isArray));
/** What the valley asks of the player (trials.js). An older save has none of it. */
function asked(trials) {
  if (!trials) return true;
  const { open, winter, shunned, sign, law, calls, plots, feuds, ill } = trials;
  if ((shunned ?? null) !== null && !number(shunned)) return false;
  if (winter && !(whole(winter.turn) && Array.isArray(winter.ate))) return false;
  if (sign && !(number(sign.x, sign.y, sign.at, sign.until) && Array.isArray(sign.saw))) return false;
  if (law && !(["go", "stay"].includes(law.says) && whole(law.at))) return false;
  if (calls && !(whole(calls.many) && Number.isInteger(calls.year))) return false;
  if ((plots ?? null) !== null && !whole(plots)) return false;
  if ((ill ?? null) !== null && !whole(ill)) return false;
  if (feuds && !(Array.isArray(feuds) && feuds.every(whole))) return false;
  if ((open ?? null) === null) return true;
  if (open.what === "plague" && !(number(open.x, open.y) && Array.isArray(open.said))) return false;
  if (
    open.what === "feud" &&
    !(number(open.x, open.y) && whole(open.who) && whole(open.with) && Array.isArray(open.refused))
  )
    return false;
  if (open.what === "altar" && ![open.givers, open.refused].every(Array.isArray)) return false;
  if (open.what === "word" && !(Array.isArray(open.saw) && whole(open.who) && whole(open.with))) return false;
  return typeof open.what === "string" && whole(open.turn) && (open.what !== "winter" || Array.isArray(open.said));
}
/** What they are to each other (bonds.js). An older save has none of it. */
function bonded({ heart, doors, otherParent }) {
  const one = (t) => (t ?? null) === null || (whole(t.who) && whole(t.life));
  const side = (t) => (t ?? null) === null || (number(t.risk) && whole(t.of) && whole(t.to));
  const watch = doors?.watch ?? null;
  return (
    one(otherParent) &&
    [heart?.partner, heart?.grief, heart?.helped].every(one) &&
    [doors?.west, doors?.east].every(side) &&
    (watch === null || number(watch.until))
  );
}
