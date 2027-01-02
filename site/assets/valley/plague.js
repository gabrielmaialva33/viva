// An apple tree gets sick in summer, and dew does not heal it. It gives no apples, and from it others get sick. The god may
// pull it out, or ask those who trust to pick the sick apples, or leave it: the cold ends it, and the sick trees dry.
// trials.js is the frame.
import { HANDS, PICKS, REACH, SEASON, SEASONS, TRUSTS } from "./rules.js";
import { belief } from "./valley.js";

const SUMMER = 1;
const WINTER = 3;
const far = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

export function plague(m, { own, set, turn }) {
  const trees = () => m.state.things.filter((t) => t.kind === "tree" && t.grown);
  const sick = () => trees().filter((t) => t.sick);
  const sound = () => trees().filter((t) => !t.sick);
  const near = (t, all) => all.filter((o) => o !== t && far(o, t) <= REACH);

  /** Each sick tree passes it to the nearest one. */
  function spreads() {
    for (const t of sick()) {
      const [next] = near(t, sound()).sort((a, b) => far(a, t) - far(b, t) || a.id - b.id);
      if (next) m.change(next.id, { sick: true });
    }
  }
  function season() {
    if (!sick().length) return;
    if (turn() % SEASONS !== WINTER) return spreads();
    const lost = sick();
    for (const t of lost) m.change(t.id, { sick: undefined, grown: false, at: m.state.now });
    m.record("plague", null, null, { how: "cold", many: lost.length, x: lost[0].x, y: lost[0].y });
  }
  /** Those who trust the god go when they are awake. Each one answers once. */
  function asked(open) {
    const [tree] = sick();
    if (!tree) return;
    const said = [...open.said];
    for (const d of m.state.dwellers) {
      if (!m.isHere(d) || d.state === "leaving" || said.some((s) => s.who === d.family && s.life === d.life)) continue;
      const day = m.soul.look(d.world);
      if (day.activity !== "awake") continue;
      const no =
        belief(d) === "hates" ? "hate" : (d.faith ?? 0) < TRUSTS ? "trust" : day.pleasure < day.habit ? "mood" : null;
      const spots = [-1, 0, 1].flatMap((x) => [-1, 0, 1].map((y) => ({ x: tree.x + x, y: tree.y + y })));
      const went = !no && spots.some((p) => far(p, tree) > 0 && m.calls(d, p, PICKS, "picks"));
      // Who was busy is asked again.
      if (!no && !went) continue;
      said.push({ who: d.family, life: d.life, ...(no && { no }) });
    }
    const enough = said.filter((s) => !s.no).length >= HANDS * sick().length;
    // They are enough, and now they need the time to get there and pick.
    const until = enough ? (open.until ?? m.state.now + PICKS) : undefined;
    set({ open: { ...open, said, until } });
    if (!enough || m.state.now < until) return;
    const healed = sick();
    for (const t of healed) m.change(t.id, { sick: undefined });
    const hands = said.filter((s) => !s.no).length;
    m.record("plague", null, null, { how: "hands", hands, many: healed.length, x: tree.x, y: tree.y });
  }

  return {
    age: "houses",
    in: SUMMER,
    from: 3 * SEASONS + SUMMER,
    season,
    /** And once more in the middle of the summer. */
    second: () => m.state.now % SEASON === Math.floor(SEASON / 2) && turn() % SEASONS === SUMMER && spreads(),
    /** The tree with the most others around it. Not two summers in a row. */
    asks() {
      const { ill } = own();
      if (ill !== undefined && turn() - ill < 2 * SEASONS) return null;
      const all = trees();
      const [tree] = all.sort((a, b) => near(b, all).length - near(a, all).length || a.id - b.id);
      if (!tree) return null;
      m.change(tree.id, { sick: true });
      set({ ill: turn() });
      return { x: tree.x, y: tree.y, said: [] };
    },
    tells(open) {
      const ill = sick();
      if (!ill.length) return null;
      const next = new Set(ill.flatMap((t) => near(t, sound()).map((o) => o.id))).size;
      const came = open.said.filter((s) => !s.no).length;
      return { many: ill.length, next, came, needs: HANDS * ill.length, all: trees().length };
    },
    answers: {
      cut: {
        does() {
          const ill = sick();
          for (const t of ill) m.fells(t.id);
          m.record("plague", null, null, { how: "cut", many: ill.length, x: ill[0].x, y: ill[0].y });
        },
      },
      ask: { forbids: (open) => (open.asked ? "asked" : null), does: () => ({ asked: true }) },
      none: {},
    },
    goes: (open) => open.asked && asked(open),
  };
}
