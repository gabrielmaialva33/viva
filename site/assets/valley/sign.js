// The light of the god: it is put on a place or on someone, and each one who sees it decides. Who trusts may come, who
// doubts goes away from it, and who hates does not even look. It moves nobody by force. word.js asks it who saw it.
import { luck } from "../village/luck.js";
import { DEVOUT, LISTEN, MET, MET_MOST, SHINES, SIGN, TRUSTS } from "./rules.js";
import { tieTo } from "./society.js";
import { belief } from "./valley.js";

/** How near they come, and how many stand on one tile. */
const NEAR = 1.5;
const ROOM = 2;

/** The light that is on now, or null. */
export function lightOf(state) {
  const s = state.trials?.sign;
  return s && state.now < s.until ? s : null;
}

export function sign(m, { own, set }) {
  const now = () => m.state.now;
  const light = () => lightOf(m.state);
  const forbids = () => (m.state.seeds < SIGN ? "poor" : null);
  const far = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

  /** Why someone who sees it does not come, or null: then they do. */
  function stays(d, s) {
    const faith = d.faith ?? 0;
    if (belief(d) === "hates") return "hate";
    if (faith <= -TRUSTS) return "doubt";
    if (faith < TRUSTS) return "unaware";
    if (d.fears) return "fear";
    if (d.aim || d.offer || d.waits || !m.calls(d, s, null)) return "busy";
    return luck(m.seed, "sign", m.fate, d.family, s.at)() < Math.min(0.9, faith / DEVOUT) ? null : "will";
  }
  /** Those who see it now and were not there before. Each one answers once, and who was busy when they have time. */
  function seen(s) {
    const done = (d) => s.saw.find((w) => w.who === d.family && w.life === d.life && w.no !== "busy");
    const fresh = m.watching(s).filter((d) => !done(d));
    if (!fresh.length) return;
    const saw = s.saw.filter((w) => w.no !== "busy" || !fresh.some((d) => d.family === w.who && d.life === w.life));
    const taken = (x, y) => saw.filter((w) => w.to?.x === x && w.to.y === y).length;
    const answers = (d) => {
      const one = { who: d.family, life: d.life };
      if (d.family === s.who) return one; // the light is on them
      const no = stays(d, s);
      if (no === "doubt" && far(m.where(d), s) <= 2 * NEAR) m.avoids(d);
      if (no) return { ...one, no };
      const spots = [];
      for (let x = s.x - 1; x <= s.x + 1; x++)
        for (let y = s.y - 1; y <= s.y + 1; y++)
          if ((x !== s.x || y !== s.y) && taken(x, y) < ROOM && m.calls(d, { x, y }, null)) spots.push({ x, y });
      const from = m.where(d);
      const [to] = spots.sort((a, b) => far(a, from) - far(b, from) || a.x - b.x || a.y - b.y);
      if (!to) return { ...one, no: "room" };
      m.calls(d, to, s.until - now());
      return { ...one, to };
    };
    for (const d of fresh) saw.push(answers(d));
    set({ sign: { ...s, saw } });
  }
  /** Put it on a place, or on someone. */
  function put(p, d) {
    m.state.seeds -= SIGN;
    m.state.spent += SIGN;
    ends();
    const s = { x: p.x, y: p.y, at: now(), until: now() + SHINES, ...(d && { who: d.family, life: d.life }), saw: [] };
    set({ sign: s });
    m.tell({ what: "sign", x: p.x, y: p.y, ...(d && { family: d.family, life: d.life }) });
    seen(s);
  }
  /** It goes out. Who stood there together remembers it, a little, and goes on with the day. */
  function ends() {
    const { sign: s } = own();
    if (!s || s.out) return;
    set({ sign: { ...s, out: true } });
    const there = s.saw
      .filter((w) => w.to && m.state.dwellers[w.who]?.life === w.life)
      .map((w) => m.state.dwellers[w.who])
      .filter((d) => d.state === "out" && d.day?.why === "sign");
    const met = there.filter((d) => !d.path.length && far(m.where(d), s) <= NEAR);
    for (const d of met)
      for (const o of met) if (o !== d && (tieTo(d, o)?.worth ?? 0) < MET_MOST) m.feel(d, o, MET, "sign");
    for (const d of there) m.frees(d);
  }
  function second() {
    const { sign: s } = own();
    if (!s || s.out) return;
    if (now() >= s.until) ends();
    else if ((now() - s.at) % LISTEN === 0) seen(s);
  }
  return { put, forbids, second, light };
}
