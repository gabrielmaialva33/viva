// What the valley asks for: each one has one vote, for the first thing that they lack now. It is a count and not chance, so
// the player can check it. It reads a valley and changes nothing.
import { isLit, people } from "./valley.js";

/** From what cannot wait to what only time heals. It is the order between two lacks of as many people. */
const ORDER = ["danger", "rain", "sun", "roof", "apple", "you", "hides"];
/** How many lacks are told at once. */
const MOST = 3;

/** The vote of someone: { what, side? }, or null. `you`: what they fear is what the player did. */
function vote(m, d) {
  const hunted = m.outside(d) && m.state.crows.some((c) => c.prey === d.family && c.gone === null);
  if (isLit(d) || hunted) return { what: "danger" };
  const lack = m.lacks(d);
  if (lack) return lack;
  if (d.state === "hiding") return { what: "hides" };
  return d.fears && d.wronged ? { what: "you" } : null;
}

/** The lacks of the most people: [{ what, side?, count, families }]. */
export function asks(m) {
  const groups = new Map();
  for (const d of people(m.state)) {
    const lack = vote(m, d);
    if (!lack) continue;
    const key = `${lack.what} ${lack.side}`;
    if (!groups.has(key)) groups.set(key, { ...lack, count: 0, families: [] });
    const group = groups.get(key);
    group.count += 1;
    group.families.push(d.family);
  }
  const rank = ({ what, side = 0 }) => ORDER.indexOf(what) * 10 + side;
  return [...groups.values()].sort((a, b) => b.count - a.count || rank(a) - rank(b)).slice(0, MOST);
}
