// The altar: in the autumn of its age those who trust the god leave dew on it, and the god may call back one who died
// before their time. The god only calls: she decides. And nobody comes back the same: it is the next life of that soul. The
// reasons are in IDEIAS.md. trials.js is the frame.
import {
  AGES,
  AGREES,
  CALL,
  CALLS,
  COST,
  CROWD,
  DEVOUT,
  FRIEND,
  SEASONS,
  SPARES,
  TOLD,
  TRUSTS,
  WORTH,
  YEAR,
} from "./rules.js";
import { societyOf, tieTo } from "./society.js";

const AGE = AGES.indexOf("altar");
/** A soul is large in the copy that is kept, so only the two who are missed the most keep theirs. */
const SOULS = 2;

export function altar(m, { own, set, turn }) {
  const settled = () => m.state.dwellers.filter((d) => m.isHere(d) && d.state !== "leaving");
  const now = () => m.state.now;
  const age = () => societyOf(m.state).age;
  const stone = () => m.state.things.find((t) => t.kind === "altar") ?? null;
  const year = () => Math.floor(turn() / SEASONS);
  const calls = () => own().calls ?? { many: 0, year: -1 };
  /** Each one costs more than the one before. */
  const price = () => CALL + CALLS * calls().many;
  const living = ({ who, life }) => settled().find((d) => d.family === who && d.life === life);
  const missed = ({ gone }) => gone.by.reduce((sum, w) => sum + w.worth, 0);
  /** Who the god went along with comes before all others, and then who is missed the most. */
  const first = (a, b) => Boolean(b.gone.dear) - Boolean(a.gone.dear) || missed(b) - missed(a) || b.gone.at - a.gone.at;

  /** Did this life of theirs end by the hand? The valley keeps it for the goodbye too. */
  const slain = (d) => (m.state.fallen ?? []).some((f) => f.family === d.family && f.life === d.life);

  /** Someone died, and this is asked before the others let them go. What is kept: who misses them, and their soul. */
  function dies(d, cause) {
    if (age() < AGE - 1 || cause === "left") return;
    const by = m.state.dwellers
      .filter((w) => w !== d && m.isHere(w) && (tieTo(w, d)?.worth ?? 0) >= FRIEND)
      .map((w) => ({ who: w.family, life: w.life, worth: tieTo(w, d).worth }));
    const no = slain(d) ? "hand" : (d.faith ?? 0) <= -DEVOUT ? "hate" : undefined;
    const dear = (m.state.dear ?? []).some(([family, life]) => family === d.family && life === d.life);
    d.gone = { at: now(), by, ties: d.ties ?? [], ...(dear && { dear }), ...(no ? { no } : { world: d.world }) };
    const souls = m.state.dwellers.filter((o) => o === d || (o.state === "dead" && o.gone?.world));
    for (const o of souls
      .filter((o) => o.gone.world)
      .sort(first)
      .slice(SOULS))
      o.gone = { ...o.gone, world: undefined };
  }
  /** Those who can be called now: who died in this year, before their time, and who is missed comes first. */
  const names = () =>
    calls().year === year()
      ? []
      : m.state.dwellers
          .filter((d) => d.state === "dead" && d.gone && now() - d.gone.at <= YEAR && (d.gone.world || d.gone.no))
          .sort(first)
          .slice(0, SOULS);
  /** Those of them who did not say no yet. */
  const left = (open) => names().filter((d) => !open.refused.some((r) => r.who === d.family && r.life === d.life));
  /** Why someone does not come, or null. */
  const refuses = (d) => {
    if (d.gone.no) return d.gone.no;
    const faith = d.faith ?? 0;
    if (faith <= -TRUSTS) return "doubt";
    return faith >= TRUSTS || d.gone.by.some(living) ? null : "nobody";
  };

  function call(open, family) {
    const d = names().find((d) => d.family === family);
    const { life, gone } = d;
    const why = refuses(d);
    if (why) {
      m.record("stays gone", d, null, { cause: why });
      // The dew comes back, and so does the right to call another one.
      return { answer: null, refused: [...open.refused, { who: family, life, why }] };
    }
    const cost = price();
    // Who said no was called too, and nobody was chosen over her.
    const others = left(open).filter((o) => o !== d);
    m.state.seeds += open.givers.length - cost;
    m.state.spent += cost;
    m.returns(d, gone.world);
    d.gone = undefined;
    d.called = { at: now(), life: d.life };
    // Half of what was between them and the others is still there.
    const half = (t) => ({ ...t, worth: t.worth * TOLD });
    d.ties = gone.ties.filter((t) => living(t)).map(half);
    for (const w of gone.by) if (living(w)) m.feel(living(w), d, w.worth * TOLD, "again");
    set({ calls: { many: calls().many + 1, year: year() } });
    const [other] = others.filter((o) => o.gone.by.some(living));
    const not = other && { of: other.family, ofLife: other.life };
    m.record("called", d, null, { cost, before: life, ...not });
    // Who misses another one sees who came back.
    for (const o of others)
      for (const w of o.gone.by)
        if (living(w)) m.envies(living(w), d, "called", WORTH.room, { of: o.family, ofLife: o.life });
    return {};
  }

  const trusting = () => settled().filter((d) => (d.faith ?? 0) >= TRUSTS);
  /** What they leave on the stone: a drop each, before the winter takes its own. */
  function gift() {
    const { way, store } = societyOf(m.state);
    const all = trusting();
    if (way === "band") {
      const givers = all.slice(0, store);
      m.store(-givers.length);
      return givers;
    }
    const givers = all.filter((d) => (d.has ?? 0) >= 1);
    for (const d of givers) d.has -= 1;
    return givers;
  }
  const loved = () => trusting().length > settled().filter((d) => (d.faith ?? 0) <= -TRUSTS).length;
  /** In the age of the altar they sing after the answer. society.js waits for it. */
  const sing = () => {
    if (age() === AGE) m.feast();
  };
  const think = (them, by, what, more) => {
    for (const w of them) {
      const d = living(w);
      if (d) m.judge(d, by, { what, ...more });
    }
  };

  return {
    age: "altar",
    in: 2,
    from: 0,
    /** It is over with the answer, or after half of the season: then the winter can ask. */
    once: true,
    asks() {
      if (!loved()) return null;
      if (!stone()) return own().told ? null : { stone: false, givers: [], refused: [] };
      const givers = gift().map(({ family: who, life }) => ({ who, life }));
      if (givers.length || names().length) return { stone: true, givers, refused: [] };
      // Nothing to answer to, and they sing.
      sing();
      return null;
    },
    tells(open) {
      if (open.stone !== Boolean(stone()) || !settled().length) return null;
      return {
        many: open.givers.length,
        at: stone() ? { x: stone().x, y: stone().y } : m.where(trusting()[0] ?? settled()[0]),
        price: price(),
        food: m.food() - m.living(),
        sings: age() === AGE,
        // Bread is made of dew, and the apple tree feeds this many without it.
        bread: m.grinds() ? CROWD : null,
        names: left(open).map((d) => {
          const by = d.gone.by.filter(living).map(({ who, life }) => ({ who, life }));
          const { dear, no } = d.gone;
          return { who: d.family, life: d.life, cause: d.cause, starved: d.starved, hand: no === "hand", dear, by };
        }),
      };
    },
    answers: {
      build: {
        when: (open) => !open.stone,
        tool: () => "altar",
        cost: () => COST.altar,
        forbids: () => (m.state.seeds < COST.altar ? "poor" : null),
      },
      keep: {
        when: (open) => open.givers.length > 0,
        does(open) {
          m.state.seeds += open.givers.length;
          const [front] = left(open);
          if (front) think(front.gone.by, -AGREES, "not called", { family: front.family, life: front.life });
          sing();
        },
      },
      back: {
        when: (open) => open.givers.length > 0,
        does(open) {
          const all = open.givers.map(living).filter(Boolean);
          if (societyOf(m.state).way === "band") m.store(open.givers.length);
          else for (const d of all) d.has = (d.has ?? 0) + 1;
          think(open.givers, -AGREES / 2, "gift back");
        },
      },
      call: {
        when: (open) => open.stone && left(open).length > 0,
        cost: price,
        // What was left on the stone pays for a part of it.
        forbids: (open) => (m.state.seeds + open.givers.length < price() ? "poor" : null),
        does(open, { who } = {}) {
          const more = call(open, who ?? left(open)[0].family);
          if (more.answer !== null) sing();
          return more;
        },
      },
      none: {
        does(open) {
          if (!open.stone) return set({ told: true });
          // The dew dries on the stone, for nobody.
          think(open.givers, -AGREES, "gift dry");
          sing();
        },
      },
    },
    /** Nobody answered. */
    ends(open) {
      if (open.answer) return;
      if (!open.stone) return set({ told: true });
      think(open.givers, -AGREES, "gift dry");
      sing();
    },
    /** Nobody can be called after a year, and what was kept of them goes. */
    season() {
      for (const d of m.state.dwellers) if (d.gone && now() - d.gone.at > YEAR) d.gone = undefined;
    },
    dies,
    /** Is there something to answer to before they sing? */
    waits: () => Boolean(stone()),
    /** The light is on someone that the others send away to calm the god: then she stays, and nobody is calmed by it. */
    lit(d) {
      if (d?.state !== "leaving" || d.goes !== "offering") return;
      let many = 0;
      for (const w of settled()) {
        if (w.deed?.what !== "paid" || w.deed.family !== d.family || w.deed.life !== d.life) continue;
        m.judge(w, -SPARES, { what: "spared", family: d.family, life: d.life });
        many++;
      }
      m.stays(d);
      m.record("spared", d, null, { many });
    },
  };
}
