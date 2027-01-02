// The winter asks for dew from each one, and some have none: the question of autumn in the age of the houses, the pantry that
// the god fills, who gives when they are asked, and who leaves with nothing. The reasons are in IDEIAS.md.
// trials.js is the frame. society.js asks it who eats from the pantry when the winter is paid.
import { luck } from "../village/luck.js";
import { COST, FED, FRIEND, NEEDS, PANTRY, QUIT, RIVAL, SEASONS, SHUNNED, TRUSTS, WORTH } from "./rules.js";
import { societyOf } from "./society.js";
import { belief } from "./valley.js";

const WINTER = 3;
const NEED = NEEDS[WINTER];

export function winter(m, { own, set, turn }) {
  const way = () => societyOf(m.state).way;
  const settled = () => m.state.dwellers.filter((d) => m.isHere(d) && d.state !== "leaving");
  const has = (d) => d.has ?? 0;
  const hates = (d) => belief(d) === "hates";
  const pantry = () => m.state.things.find((t) => t.kind === "pantry") ?? null;
  const inWinter = () => turn() % SEASONS === WINTER;
  const keep = (more) => set({ winter: { ...bill(), ...more } });
  /** What this winter came to, so far. `ate`: who ate from the pantry, with how they gathered then. `short`: the dew that was
   * missing for who ate nothing. */
  const bill = () => {
    const { winter: w } = own();
    return w?.turn === turn() ? w : { turn: turn(), ate: [], refused: 0, short: 0, bare: 0, left: 0 };
  };

  /** Who can't pay the winter with what they have now, who has the least first, and how much each one lacks. Those who are
   * afraid are not asked for it. When all is in one pile, it is as many as the pile can't pay for. */
  function lacking() {
    if (inWinter())
      return settled()
        .filter((d) => d.bare)
        .map((d) => ({ d, lacks: NEED }));
    const all = settled();
    if (way() === "own")
      return all
        .filter((d) => !d.fears && has(d) < NEED)
        .map((d) => ({ d, lacks: NEED - has(d) }))
        .sort((a, b) => b.lacks - a.lacks || a.d.family - b.d.family);
    const missing = Math.max(0, NEED * all.length - societyOf(m.state).store);
    const many = Math.ceil(missing / NEED);
    return many ? all.slice(-many).map((d, i) => ({ d, lacks: i ? NEED : missing - NEED * (many - 1) })) : [];
  }
  /** Those of them that the pantry is for, and what is still to be put there. In one pile nobody asks whose dew it was. */
  const eaters = () => lacking().filter(({ d }) => way() === "band" || !hates(d));
  const wants = () =>
    Math.max(
      0,
      Math.min(
        PANTRY,
        eaters().reduce((sum, e) => sum + e.lacks, 0),
      ) - (pantry()?.stock ?? 0),
    );
  const puts = () => Math.min(wants(), m.state.seeds);
  function put() {
    const many = puts();
    const t = pantry();
    m.state.seeds -= many;
    m.state.spent += many;
    m.change(t.id, { stock: t.stock + many });
    // In winter they are hungry now.
    if (inWinter()) for (const { d, lacks } of lacking()) if (feeds(d, lacks)) d.bare = false;
    return many;
  }

  /** The pantry was just built. When it is the answer to the winter it already has what is missing now: who paid for an answer
   * does not find it empty. */
  function opened() {
    const { open } = own();
    if (open?.what !== "winter") return;
    m.change(pantry().id, { stock: wants() });
    set({ open: { ...open, answer: "fill" } });
  }

  /** The winter takes `lacks` from someone who does not have it. Do they eat from the pantry? Who hates the god does not. */
  function feeds(d, lacks) {
    const t = pantry();
    const w = bill();
    if (t && hates(d)) return keep({ refused: w.refused + 1 });
    if (!t || t.stock < lacks) return keep({ short: w.short + lacks });
    m.change(t.id, { stock: t.stock - lacks });
    keep({ ate: [...w.ate, { who: d.family, life: d.life, at: d.craft?.at ?? null }] });
    m.judge(d, FED, { what: "pantry" });
    return true;
  }
  /** What the pile lacks for all of them: the pantry gives what it has. How much is still missing? */
  function fills(missing) {
    const t = pantry();
    const many = Math.min(missing, t?.stock ?? 0);
    if (many) {
      m.change(t.id, { stock: t.stock - many });
      keep({ pile: many });
    }
    if (missing > many) keep({ short: missing - many });
    return missing - many;
  }

  // --- Ask who has ---

  const tie = (d, o) => d.ties?.find((t) => t.who === o.family && t.life === o.life)?.worth ?? 0;
  const spare = (d) => has(d) - NEED;
  /** Each one who has more than the winter asks for is asked once, when they are awake, for who has the least. They say yes
   * if they trust the god, on a good day, and never for a rival. */
  function asked(open) {
    for (const d of settled()) {
      if (spare(d) <= 0 || d.aim || open.said.some((s) => s.who === d.family && s.life === d.life)) continue;
      const day = m.soul.look(d.world);
      if (day.activity !== "awake") continue;
      const all = lacking().filter((e) => e.d !== d);
      if (!all.length) break;
      const [front] = all;
      const no = hates(d)
        ? "hate"
        : (d.faith ?? 0) < TRUSTS
          ? "trust"
          : day.pleasure < day.habit
            ? "mood"
            : tie(d, front.d) <= RIVAL
              ? "rival"
              : null;
      const said = { who: d.family, life: d.life, for: front.d.family, forLife: front.d.life };
      if (no) Object.assign(said, { no });
      else {
        said.gave = 0;
        for (const { d: o, lacks } of all) {
          const many = Math.min(lacks, spare(d));
          if (many <= 0) break;
          if (tie(d, o) <= RIVAL) continue;
          d.has -= many;
          o.has = has(o) + many;
          said.gave += many;
          m.feel(o, d, WORTH.fed, "fed");
          m.feel(d, o, WORTH.house, "fed");
        }
        // They gave to the others because the god asked, and the god gave them nothing.
        d.gave = true;
      }
      m.tell({ what: no ? "kept" : "gave", family: d.family, life: d.life, with: said.for, withLife: said.forLife });
      open = { ...open, said: [...open.said, said] };
      set({ open });
    }
  }

  // --- Nothing ---

  /** In winter, who has nothing and has no friend here may leave, when they feel like it: a few of them, and not all. And
   * for a while nobody else wants to come. */
  function quits(d) {
    if (!d.bare || !inWinter() || d.state !== "home" || d.fears || bill().left >= QUIT) return false;
    const friend = (t) => {
      const o = m.state.dwellers[t.who];
      return t.worth >= FRIEND && o?.life === t.life && m.isHere(o) && o.state !== "leaving";
    };
    if (d.ties?.some(friend)) return false;
    const day = m.soul.look(d.world);
    if (day.activity !== "awake" || day.pleasure >= day.habit) return false;
    if (luck(m.seed, "quits", m.fate, d.family, m.state.now)() >= day.leaving) return false;
    m.leave(d, "winter");
    if (d.state !== "leaving") return false;
    keep({ left: bill().left + 1 });
    set({ shunned: m.state.now + SHUNNED });
    return true;
  }
  const shunned = () => (own().shunned ?? 0) > m.state.now;

  /** The winter has begun: who has nothing, and would the dew of the god have been enough? It is over: what came of it. */
  function season() {
    if (inWinter()) {
      const w = bill();
      const bare = settled().filter((d) => d.bare).length;
      const price = w.short + (pantry() ? 0 : COST.pantry);
      if (bare || w.ate.length || w.pile)
        // Who filled the pantry is not told that there was enough: somebody came after the count.
        keep({ bare, ...(w.short && !w.paid && m.state.seeds >= price && { had: m.state.seeds }) });
      return;
    }
    const w = own().winter;
    if (!w || w.turn !== turn() - 1) return;
    const { ate, refused, bare, left, had, pile, gave, givers, no } = w;
    // Did any of those who ate learn to gather more than before?
    const learned = ate.filter(({ who, life, at }) => {
      const d = m.state.dwellers[who];
      return d?.life === life && at !== null && (d.craft?.at ?? at) < at;
    }).length;
    m.record("winter", null, null, { fed: ate.length, learned, refused, bare, left, had, pile, gave, givers, no });
  }

  const question = {
    age: "houses",
    in: 2,
    from: SEASONS + 2,
    asks() {
      const [front] = eaters();
      return front ? { who: front.d.family, life: front.d.life, said: [] } : null;
    },
    tells(open) {
      const all = eaters();
      let left = pantry()?.stock ?? 0;
      const without = all.filter((e) => {
        left -= e.lacks;
        return left < 0;
      });
      if (!without.length) return null;
      const { d } = all.find((e) => e.d.family === open.who && e.d.life === open.life) ?? without[0];
      const people = settled();
      return {
        who: d.family,
        life: d.life,
        many: without.length,
        all: people.length,
        hate: lacking().length - all.length,
        way: way(),
        stock: pantry()?.stock ?? null,
        spare: people.filter((d) => spare(d) > 0).length,
        puts: puts(),
        wants: wants(),
      };
    },
    answers: {
      fill: {
        tool: () => (pantry() ? null : "pantry"),
        cost: () => (pantry() ? puts() : COST.pantry),
        forbids: () => (m.state.seeds < (pantry() ? 1 : COST.pantry) ? "poor" : null),
        does: () => void put(),
      },
      ask: {
        forbids: (open) => (way() === "band" ? "band" : open.asked ? "asked" : null),
        does: () => ({ asked: true }),
      },
      none: {},
    },
    goes: (open) => open.asked && asked(open),
    /** What was given is told with the rest, when the winter is over. */
    ends(open) {
      if (open.answer === "fill") keep({ paid: true });
      if (!open.asked) return;
      const gave = open.said.filter((s) => s.gave);
      keep({ gave: gave.reduce((sum, s) => sum + s.gave, 0), givers: gave.length, no: open.said.length - gave.length });
    },
  };
  return { ...question, feeds, fills, quits, shunned, season, puts, put, opened };
}
