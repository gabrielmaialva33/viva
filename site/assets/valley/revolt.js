// Those who hate the god, when they are many: first they whisper, and a season later, if nothing has changed, they pull down
// the altar or leave together. Nobody does it alone, and nobody is moved by a number only: each one hates for what they saw.
// The valley without the player has nobody to hate. trials.js calls it at each season, and it never asks anything.
import { FLEES, FRIEND, REVOLT } from "./rules.js";
import { tieTo } from "./society.js";
import { belief } from "./valley.js";

export function revolt(m, { own, set, turn }) {
  const settled = () => m.state.dwellers.filter((d) => m.isHere(d) && d.state !== "leaving");
  const angry = () => settled().filter((d) => belief(d) === "hates");
  const many = (them, all) => them.length >= REVOLT.least && them.length >= all.length * REVOLT.part;
  const friend = (d, o) => (tieTo(d, o)?.worth ?? 0) >= FRIEND;

  function season() {
    const [all, them] = [settled(), angry()];
    const { plots } = own();
    if (!many(them, all)) {
      if (!plots) return;
      set({ plots: null });
      // It does not say why: some forgave, and some may have died or left.
      return void m.record("calmed", null, null, { many: them.length });
    }
    // Who hates the most speaks first.
    const [first] = [...them].sort((a, b) => a.faith - b.faith || a.family - b.family);
    if (!plots) {
      const altar = m.state.things.some((t) => t.kind === "altar") || undefined;
      m.record("plots", first, null, { many: them.length, all: all.length, altar });
      set({ plots: turn() });
      return;
    }
    const stone = m.state.things.find((t) => t.kind === "altar");
    if (stone) {
      m.fells(stone.id);
      m.record("torn", first, null, { many: them.length, x: stone.x, y: stone.y });
    } else {
      // Her friends go with her before the others.
      const rest = them.filter((d) => d !== first).sort((a, b) => friend(b, first) - friend(a, first));
      const gone = [first, ...rest].slice(0, FLEES).filter((d) => {
        m.leave(d, "revolt");
        return d.state === "leaving" || d.state === "dead";
      });
      if (gone.length) m.record("fled", gone[0], null, { many: gone.length });
    }
    set({ plots: null });
  }
  /** The god has killed someone while they whisper: they warn their friends, and all of them hide. */
  function dies(dead, by) {
    if (!by || !own().plots) return;
    const them = angry().filter((d) => d !== dead);
    const warned = settled().filter((d) => d !== dead && (them.includes(d) || them.some((o) => friend(o, d))));
    const hid = warned.filter((d) => d.state !== "hiding" && m.hides(d, m.where(dead)));
    if (hid.length > 1) m.record("warned", hid[0], null, { many: hid.length });
  }
  return { in: null, season, dies };
}
