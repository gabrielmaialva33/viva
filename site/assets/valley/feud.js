// Two houses eat from the same apple tree, and in winter each one says that it is theirs. Dew does not settle it: the god may
// give the tree to one of them, or an apple to each, which they may refuse, or leave it to them. trials.js is the frame.
import { AGREES, FEUD, SEASONS, TRUSTS } from "./rules.js";
import { belief } from "./valley.js";

const WINTER = 3;
const far = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

export function feud(m, { own, set }) {
  const lives = (house) =>
    m.state.dwellers.filter((d) => d.home === house.id && m.isHere(d) && d.state !== "leaving" && !d.fears);
  const find = (who, life) =>
    m.state.dwellers.find((d) => d.family === who && d.life === life && m.isHere(d) && d.state !== "leaving") ?? null;
  const mates = (d) => m.state.dwellers.filter((o) => o.home === d.home && m.isHere(o) && o.state !== "leaving");
  const pair = (open) => [find(open.who, open.life), find(open.with, open.withLife)];
  /** What one house thinks of the other one from now on. */
  const think = (d, o, by, n) => {
    for (const a of mates(d)) m.feel(a, o, by, by < 0 ? "claim" : "shares", { n });
  };

  /** Two houses with the same nearest tree, which did not fight for it before. */
  function asks() {
    const trees = m.state.things.filter((t) => t.kind === "tree" && t.grown);
    const houses = m.state.things.filter((t) => t.kind === "house" && lives(t).length);
    const done = own().feuds ?? [];
    for (const tree of trees) {
      const mine = houses.filter((h) => trees.every((t) => t === tree || far(t, h) > far(tree, h)));
      const [a, b] = mine.sort((p, q) => far(p, tree) - far(q, tree) || p.id - q.id);
      if (!b || done.includes(tree.id)) continue;
      const [d, o] = [lives(a)[0], lives(b)[0]];
      set({ feuds: [...done, tree.id] });
      return { who: d.family, life: d.life, with: o.family, withLife: o.life, x: tree.x, y: tree.y, refused: [] };
    }
    return null;
  }
  /** Why someone does not take half of a tree, or null. */
  function refuses(d) {
    if (belief(d) === "hates") return "hate";
    if ((d.faith ?? 0) < TRUSTS) return "trust";
    const day = m.soul.look(d.world);
    return day.activity === "awake" && day.pleasure < day.habit ? "mood" : null;
  }
  const close = (open, says, more) => {
    const [d, o] = pair(open);
    return m.record("feud", d, o, { says, x: open.x, y: open.y, ...more });
  };

  return {
    age: "houses",
    in: WINTER,
    from: 3 * SEASONS + WINTER,
    asks,
    tells(open) {
      const [d, o] = pair(open);
      if (!d || !o || !m.at(open.x, open.y)) return null;
      return { sizes: [mates(d).length, mates(o).length], apples: m.apples().left };
    },
    answers: {
      give: {
        does(open, of) {
          const [d, o] = pair(open);
          const [wins, loses] = of.who === d.family ? [d, o] : [o, d];
          const n = close(open, "gave", { to: wins.family, toLife: wins.life });
          m.judge(wins, AGREES, { what: "tree given", family: loses.family, life: loses.life });
          m.judge(loses, -AGREES, { what: "tree taken", family: wins.family, life: wins.life });
          think(loses, wins, FEUD.taken, n);
        },
      },
      share: {
        forbids: () => (m.apples().left < 2 ? "apples" : null),
        does(open) {
          const both = pair(open);
          const no = both.map((d) => [d, refuses(d)]).filter(([, why]) => why);
          // Nobody is given half of a tree that they do not want.
          if (no.length) return { answer: null, refused: no.map(([d, why]) => ({ who: d.family, life: d.life, why })) };
          m.gives(2);
          const [d, o] = both;
          const n = close(open, "shared");
          think(d, o, FEUD.shared, n);
          think(o, d, FEUD.shared, n);
        },
      },
      none: {},
    },
    /** Nobody said anything, or said that it was theirs to settle: now they are rivals. */
    ends(open) {
      const [d, o] = pair(open);
      if (!d || !o || (open.answer && open.answer !== "none") || !m.at(open.x, open.y)) return;
      const n = close(open, "left");
      think(d, o, FEUD.left, n);
      think(o, d, FEUD.left, n);
    },
  };
}
