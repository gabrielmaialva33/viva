// The word of the valley about who steals. Each one has a side from what they have lived: who was robbed, who was hungry,
// who is a friend. The light of the god can move only who has no side. The reasons are in IDEIAS.md.
import { AGREES, FRIEND, RIVAL, SEASONS, SIGN, TRUSTS, WARNED, YEAR } from "./rules.js";
import { sign } from "./sign.js";
import { chronicle, societyOf, tieTo } from "./society.js";
import { belief } from "./valley.js";

export function word(m, frame) {
  const { own, set, turn } = frame;
  const light = sign(m, frame);
  const settled = () => m.state.dwellers.filter((d) => m.isHere(d) && d.state !== "leaving");
  const find = (who, life) => settled().find((d) => d.family === who && d.life === life) ?? null;
  const worth = (d, o) => tieTo(d, o)?.worth ?? 0;
  const minds = (d) => Math.abs(d.faith ?? 0) >= TRUSTS && belief(d) !== "hates";

  /** The side of someone, and why: what is between them and the one who stole, and what they lived themselves. */
  function side(d, open) {
    const { who, with: robbed } = open;
    const lately = (then) => then !== undefined && then >= open.turn - SEASONS;
    if (d.family === who) return null;
    if (d.family === robbed) return ["go", "robbed"];
    const thief = m.state.dwellers[who];
    if (worth(d, thief) >= FRIEND) return ["stay", "friend"];
    if (worth(d, thief) <= RIVAL) return ["go", "rival"];
    if (lately(d.robbed)) return ["go", "robbed"];
    if (lately(d.lean) || lately(d.stole)) return ["stay", "lean"];
    if (!open.light || !minds(d)) return null;
    return open.saw.some((w) => w.who === d.family && w.life === d.life) ? [open.light, "light"] : null;
  }
  const sides = (open) =>
    settled()
      .map((d) => ({ d, side: side(d, open) }))
      .filter((s) => s.side);
  const count = (all, what) => all.filter(({ side: [s] }) => s === what).length;

  /** The light is on one of the two of them. Who sees it now keeps it in mind. */
  function looks(open) {
    const s = light.light();
    if (!s || !open.light || s.who !== (open.light === "stay" ? open.who : open.with)) return;
    const fresh = s.saw.filter((w) => !open.saw.some((o) => o.who === w.who && o.life === w.life));
    if (fresh.length) set({ open: { ...open, saw: [...open.saw, ...fresh.map(({ who, life }) => ({ who, life }))] } });
  }
  /** What the light means, if it is on one of the two. */
  function shines(d) {
    const { open } = own();
    if (open?.what !== "word" || !d || (d.family !== open.who && d.family !== open.with)) return;
    const means = d.family === open.who ? "stay" : "go";
    const next = { ...open, light: means, answer: means, saw: open.light === means ? open.saw : [] };
    set({ open: next });
    looks(next);
  }

  /** The spring is over, and the valley says it. */
  function ends(open) {
    const thief = find(open.who, open.life);
    const robbed = find(open.with, open.withLife);
    if (!thief || !robbed) return;
    const all = sides(open);
    const most = (them) => (count(them, "go") > count(them, "stay") ? "go" : "stay");
    const { law } = own();
    // What was said once goes on being so, until the light asks for it again.
    const old = Boolean(law && !open.light);
    const says = old ? law.says : most(all);
    // Without those who followed the light it would have been the other way: then it was the god who said it.
    const turned = !old && says !== most(all.filter(({ side: [, why] }) => why !== "light"));
    const [go, stay] = [count(all, "go"), count(all, "stay")];
    const more = old ? { old } : { go, stay, ...(open.light && { light: open.light }), ...(turned && { turned }) };
    m.record("word", thief, robbed, { because: open.because, says, ...more });
    set({ law: { says, at: old ? law.at : turn() } });
    const think = (d, much) =>
      turned && m.judge(d, much, { what: `word ${says}`, family: thief.family, life: thief.life });
    think(says === "go" ? robbed : thief, AGREES);
    for (const { d, side } of all) {
      if (side[0] !== says) think(d, -AGREES);
      // Who sends someone away for it does not do it for a while. And who was robbed, when it is allowed, looks after
      // what is left.
      if (says === "go" && side[0] === "go") d.warned = turn() + WARNED;
      if (says === "stay" && side[1] === "robbed") d.guards = Math.max(d.guards ?? 0, turn() + 1);
    }
    if (says === "go") m.leave(thief, "word");
  }

  return {
    age: "word",
    in: 0,
    from: 2 * SEASONS,
    /** The last one who was seen with what was not theirs, in the year that is over. */
    asks() {
      if (societyOf(m.state).way !== "own") return null;
      const theft = chronicle(m).findLast(
        (e) =>
          e.what === "theft" &&
          e.cause === "hunger" &&
          e.seen &&
          e.many > 0 &&
          m.state.now - e.at <= YEAR &&
          find(e.family, e.life) &&
          find(e.with, e.withLife),
      );
      if (!theft) return null;
      const { family: who, life, with: robbed, withLife, n: because } = theft;
      return { who, life, with: robbed, withLife, because, light: null, saw: [], law: own().law?.says ?? null };
    },
    tells(open) {
      if (!find(open.who, open.life) || !find(open.with, open.withLife)) return null;
      const all = sides(open);
      const [go, stay] = [count(all, "go"), count(all, "stay")];
      const seen = all.filter(({ side: [, why] }) => why === "light").length;
      return { go, stay, none: settled().length - 1 - go - stay, moved: seen };
    },
    answers: {
      stay: { tool: () => "sign", cost: () => SIGN, forbids: light.forbids },
      go: { tool: () => "sign", cost: () => SIGN, forbids: light.forbids },
      none: {},
    },
    goes: looks,
    ends,
    second: light.second,
    sign: {
      forbids: light.forbids,
      put(p, d) {
        light.put(p, d);
        shines(d);
      },
    },
    /** Does someone keep their hands to themselves, after what the valley said? */
    warned: (d) => (d.warned ?? 0) > turn(),
  };
}
