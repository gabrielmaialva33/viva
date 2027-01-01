// Is a saved valley whole? One that is not would stop the game later, far from its cause, so it is never let in.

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
  if (["mill", "boat"].some((kind) => things.filter((t) => t.kind === kind).length !== 1)) return "ruins";
  if (!clouds.length || !clouds.every((c) => number(c.id, c.x, c.y, c.from, c.to, c.wide))) return "clouds";
  if (![...fires, ...marks].every((t) => number(t.x, t.y, t.at))) return "marks";
  if (!deeds.every((t) => (t.what === "fire" ? Array.isArray(t.tiles) : number(t.x, t.y)))) return "deeds";
  if (!crows.every((c) => (c.prey ?? null) === null || dwellers[c.prey])) return "crows";
  const { society } = state;
  if (society && !Array.isArray(society.chronicle)) return "society";
  const wrong = dwellers.findIndex((d, i) => !fits(d, i, things));
  return wrong < 0 ? null : `dweller ${wrong}`;
}
function fits(d, i, things) {
  if (!bonded(d)) return false;
  const is = (id, kind) => (id ?? null) === null || things[id]?.kind === kind;
  if (d.family !== i || !whole(d.life) || d.life < 1 || typeof d.state !== "string") return false;
  if (d.state === "dead") return true;
  if (!is(d.home, "house") || !is(d.roof, "roof") || !Array.isArray(d.path) || !d.path.every((p) => number(p.x, p.y)))
    return false;
  if (!AWAY.includes(d.state) && (!d.world || !d.genes)) return false;
  if (d.state === "inside" && !d.path.length && (d.roof ?? null) === null) return false;
  return d.state !== "hiding" || Boolean(d.lair && number(d.lair.x, d.lair.y));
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
