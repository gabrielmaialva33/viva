// What the seeds are to each other when nobody fights: they read a face and sit beside it, two of them choose each other, a
// place stays empty, and some keep their door against a whole side of the valley for what one of that side did.
// The soul belongs to the kernel: here are only memories with a cause, and the same touches that the valley already uses.
// valley.js and society.js call these at a few places, marked "bonds". The numbers and the two matrices are explained in
// SOCIETY.md.
import { FLOWERS } from "../places.js";
import { luck } from "../village/luck.js";
import { HUNGRY } from "../village/rules.js";
import { copied } from "./genes.js";
import { nextName } from "./lines.js";
import {
  ALARM,
  ASKS,
  BESIDE,
  CONTACT,
  DEED,
  DOORSTEP,
  DUSK,
  EVENING,
  FRIEND,
  GENES,
  GLANCES,
  GLIMPSE,
  GRIEF,
  GROWN,
  HOPS,
  KNOWN,
  LEARNT,
  LIMIT,
  LISTENS,
  OPEN,
  PROJECTS,
  RESTS,
  SEASON,
  SHOWS,
  SHUTS,
  SPILL,
  STRANGE,
  THINKS,
  TIRED,
  VISITS,
  WARY_OF,
} from "./rules.js";
import { tieTo } from "./society.js";

const ref = (d) => ({ who: d.family, life: d.life });
const is = (t, d) => t?.who === d.family && t.life === d.life;
const worth = (d, o) => tieTo(d, o)?.worth ?? 0;
/** What belongs to this life: another one in the same family begins with nothing. */
const own = (memory, d) => (memory?.life === d.life ? memory : null);
const gone = (o) => !o?.world || ["dead", "coming", "leaving"].includes(o.state);

/** Who this one and another one chose, or null. */
export function partnerOf(state, d) {
  const o = state.dwellers[own(d.heart, d)?.partner?.who];
  return o && !gone(o) && is(d.heart.partner, o) && is(own(o.heart, o)?.partner, d) ? o : null;
}
/** Whose place is empty at home, while it is: { who, life, at, until, cause }. */
export function griefOf({ now }, d) {
  const grief = own(d.heart, d)?.grief;
  return grief?.until > now ? grief : null;
}
/** Is the door of this one shut now? */
export const keepsDoor = (d, now) => own(d.doors, d)?.watch?.until > now;
/** The sides that this one does not trust: [{ side, risk, of, ofLife, cause, story }]. `of` is who began it. */
export const waryOf = (d) =>
  ["west", "east"]
    .filter((side) => own(d.doors, d)?.[side]?.risk >= WARY_OF)
    .map((side) => ({ side, ...d.doors[side] }));

/** The founders that someone comes from, by all their parents. A name is no proof of it. */
function roots(dwellers, d, seen = new Set()) {
  if (seen.has(d.family)) return [];
  seen.add(d.family);
  const parents = [d.parent, d.otherParent?.who].filter((p) => p !== undefined && dwellers[p]);
  return parents.length ? parents.flatMap((p) => roots(dwellers, dwellers[p], seen)) : [d.family];
}
export function related(dwellers, a, b) {
  const from = roots(dwellers, b);
  return roots(dwellers, a).some((root) => from.includes(root));
}

/** What a face shows: { word, faint }, or null when there is nothing in it to answer. The cuts are those of the drawn face,
 * and a test holds one against the other. Nobody reads more of another one than this. */
export function sign({
  pleasure,
  arousal,
  dominance,
  satiety,
  energy,
  rest,
  stress,
  wellbeing,
  habit,
  dread,
  age,
  activity,
}) {
  if (activity === "sleeping") return null;
  const faint = Math.min(energy, rest) < 0.46;
  if (pleasure < 0.05 && arousal >= 0.16 && dominance < 0.16) return { word: "afraid", faint };
  const still = arousal < 0.33;
  const quiet = still && pleasure >= -0.24;
  if (quiet && Math.max(stress, 0.72 - wellbeing) >= 0.25) return { word: "worn", faint };
  // The body speaks over the soul.
  if (quiet && (activity === "foraging" || satiety < 0.2 || faint)) return null;
  const fed = satiety >= 0.87 && pleasure >= 0.26;
  if (still && dread >= 0.03 && !fed) return { word: "afraid", faint };
  if (pleasure < -0.1) return { word: dominance < 0.16 ? "sad" : "angry", faint };
  const down = age >= 240 && pleasure - habit < -0.24 && pleasure < 0.26 && arousal < 0.16;
  return down ? { word: "sad", faint } : null;
}

/** How much of `rows` ([[column, weight]], nothing below zero) can pass so that no fright grows from one to the next.
 * For any x > 0 the largest (Mx)i / xi is never less than the spectral radius. So each pass gives a true bound, and the
 * smallest is kept. SPILL holds even when the next turn has another graph: it bounds each column. */
export function guard(rows) {
  const columns = new Float64Array(rows.length);
  for (const row of rows) for (const [j, weight] of row) columns[j] += weight;
  const peak = Math.max(0, ...columns);
  if (!peak) return { upper: 0, peak, scale: 1 };
  let x = new Float64Array(rows.length).fill(1);
  let upper = peak;
  for (let pass = 0; pass < 16; pass++) {
    const sums = rows.map((row) => row.reduce((sum, [j, weight]) => sum + weight * x[j], 0));
    upper = Math.min(upper, Math.max(...sums.map((sum, i) => sum / x[i])));
    x = x.map((v, i) => v + sums[i]);
  }
  return { upper, peak, scale: Math.min(1, SPILL / peak, LIMIT / upper) };
}

/** What each one ends up with when they keep most of what they saw and take the rest from who they like (Friedkin and
 * Johnsen). Who likes nobody keeps what they saw. It can only bring trust: `seen` is who is greeted in peace. */
export function influence(rows, seen) {
  const sums = rows.map((row) => row.reduce((sum, [, weight]) => sum + weight, 0));
  let now = [...seen];
  for (let round = 0; round < 12; round++)
    now = rows.map((row, i) =>
      sums[i]
        ? (1 - LISTENS) * seen[i] + (LISTENS * row.reduce((sum, [j, weight]) => sum + weight * now[j], 0)) / sums[i]
        : seen[i],
    );
  return now;
}

export function bonds(m) {
  const { soul, seed } = m;
  const now = () => m.state.now;
  const view = (d) => soul.look(d.world);
  const all = () => m.state.dwellers;
  const near = (a, b) => Math.hypot(a.x - b.x, a.y - b.y) <= BESIDE;
  /** At home and not busy with anyone: there is a door to stand at, and a face to see. */
  const met = (d) => !gone(d) && d.state === "home" && !m.isLit(d) && !d.aim;
  /** The same, and also out of doors, where their day took them: there is a face to see. */
  const seen = (d) => !gone(d) && m.still(d) && !m.isLit(d) && !d.aim;
  const keep = (d, more) => {
    d.heart = { ...own(d.heart, d), life: d.life, ...more };
  };
  const sideOf = (d) => {
    if (d.home === null) return null;
    const { x } = m.homeOf(d);
    return x < m.home.x ? "west" : x > m.home.x ? "east" : null;
  };
  /** The doors that someone sees from theirs, and who is no friend behind one of them. */
  const door = (a, b) => Math.hypot(a.x - b.x, a.y - b.y) <= DOORSTEP;
  const strange = (d, o) => o.home !== d.home && worth(d, o) < FRIEND;
  const distrusts = (d, o) => waryOf(d).some((w) => w.side === sideOf(o));

  // --- A face ---

  /** A third of them looks around at each turn, so that everyone does it once in THINKS. */
  function listen() {
    const turn = THINKS / 3;
    const shift = Math.floor(now() / THINKS);
    // Who walks by is seen too, and does not stop.
    const seats = all()
      .filter((d) => seen(d) || (d.path.length && !gone(d) && !m.isLit(d)))
      .map((d) => ({ d, p: m.where(d) }))
      .map((seat) => ({ ...seat, self: view(seat.d) }));
    const looks = [];
    const rows = seats.map(({ d, p, self }, i) => {
      if (!seen(d) || self.activity !== "awake" || (d.family + shift) % 3 !== (now() % THINKS) / turn) return [];
      const roll = luck(seed, "glance", now(), d.family, d.life);
      const open =
        OPEN[0] + (OPEN[1] - OPEN[0]) * luck(seed, "open", d.family, d.life)() + (own(d.heart, d)?.helped ? LEARNT : 0);
      const first = Math.floor(roll() * seats.length);
      const row = [];
      for (let k = 0; k < seats.length && row.length < GLANCES; k++) {
        const j = (first + k) % seats.length;
        const o = seats[j];
        if (j === i || !near(p, o.p)) continue;
        // Who killed turns the face away.
        const face = o.d.mark ? null : sign(o.self);
        const far = 1 - Math.hypot(p.x - o.p.x, p.y - o.p.y) / (2 * BESIDE);
        const clear = far * (face?.faint ? GLIMPSE : 1);
        row.push([j, face ? SHOWS * open * clear : 0]);
        if (face) looks.push({ i, j, face, clear, weight: SHOWS * open * clear, rolls: [roll(), roll()] });
      }
      return row;
    });
    const { scale } = guard(rows);
    for (const { i, j, face, clear, weight, rolls } of looks) {
      const [d, o] = [seats[i].d, seats[j].d];
      if (rolls[0] < weight * scale) answers(d, o, seats[i].self, face, clear, rolls[1]);
    }
  }
  /** Someone saw a face and does something about it. */
  function answers(d, o, self, { word }, clear, roll) {
    const [mine, theirs] = [own(d.heart, d), own(o.heart, o)];
    if (mine?.rest > now() || theirs?.rest > now() || word === "angry") return;
    const t = tieTo(d, o);
    const known = t?.worth >= FRIEND || is(mine?.partner, o) || (d.home !== null && d.home === o.home);
    const sure = roll < clear * (known ? KNOWN : word === "afraid" ? ALARM : STRANGE);
    const envy = t?.worth < 0 && ["favour", "more", "room"].includes(t.root);
    const { x, y } = m.where(o);
    const at = { x, y };
    if (!sure) {
      // Who is afraid, or envies them, sees what they have in themselves.
      if (!(d.fears || envy) || roll < 1 - PROJECTS) return;
      keep(d, { rest: now() + RESTS, turned: now() + THINKS });
      m.record("misread", d, o, { cause: envy ? "envy" : "fear", was: word, ...at });
      return;
    }
    const echo = theirs?.echo;
    if (word === "afraid" && self.pleasure < self.habit && !d.fears) {
      // A fright can pass once more, soon after, and no further.
      if (echo && (echo.depth >= HOPS || now() - echo.at > THINKS)) return;
      if (soul.look(soul.scare(soul.carry(d.world, FLOWERS))).dead) return;
      m.suffer(d, m.home, soul.scare);
      keep(d, { rest: now() + THINKS, echo: { at: now(), depth: (echo?.depth ?? 0) + 1 } });
      m.record("startled", d, o, { cause: word, ...at });
    } else {
      if (
        !seen(o) ||
        d.fears ||
        self.energy < TIRED ||
        self.satiety < HUNGRY ||
        self.pleasure < self.habit ||
        distrusts(d, o)
      )
        return;
      o.world = soul.comfort(o.world);
      const grief = griefOf(m.state, o);
      keep(o, {
        helped: { ...ref(d), at: now() },
        ...(grief && { grief: { ...grief, until: Math.min(grief.until, now() + GRIEF / 2) } }),
      });
      keep(d, { rest: now() + RESTS });
      m.record("sat beside", d, o, { cause: word, ...at });
    }
    keep(o, { rest: now() + RESTS });
  }

  // --- Two of them ---

  /** One season old at least, in this life and in this body. */
  const grown = (d) => view(d).age >= GROWN && (d.life > 1 || now() - d.comes >= (d.parent === undefined ? 0 : GROWN));
  /** What someone says to another one of the same house: "yes", or why not. */
  function says(d, o) {
    const day = view(d);
    if (!met(d) || d.offer || d.fears || day.activity !== "awake") return "busy";
    if (worth(d, o) < FRIEND) return "not close";
    if (day.satiety < HUNGRY || day.energy < TIRED) return "tired";
    return day.pleasure >= day.habit ? "yes" : "bad day";
  }
  const single = (d) => !gone(d) && d.home !== null && grown(d) && !partnerOf(m.state, d) && !griefOf(m.state, d);
  /** In the evening someone may ask the one of the house that they like the most. One no is enough, and it lasts. Those who
   * already chose say it again, without a word. */
  function evening() {
    for (const d of all()) {
      const o = partnerOf(m.state, d);
      if (o && says(d, o) === "yes" && says(o, d) === "yes") keep(d, { partner: { ...d.heart.partner, yes: now() } });
    }
    const houses = Map.groupBy(all().filter(single), (d) => d.home);
    for (const house of houses.values())
      for (const d of house) {
        if (own(d.heart, d)?.asked > now()) continue;
        // Who sleeps or is out is not asked. Everyone can see that, and it is not a no.
        const [o] = house
          .filter((o) => o !== d && met(o) && view(o).activity === "awake" && !related(all(), d, o))
          .sort((a, b) => worth(d, b) - worth(d, a) || a.family - b.family);
        if (!o || says(d, o) !== "yes") continue;
        const answer = says(o, d);
        const { x, y } = m.homeOf(d);
        if (answer === "yes") {
          keep(d, { partner: { ...ref(o), since: now(), yes: now() } });
          keep(o, { partner: { ...ref(d), since: now(), yes: now() } });
          m.record("couple", d, o, { cause: tieTo(d, o).root, x, y });
        } else {
          keep(d, { asked: now() + ASKS });
          m.record("no", o, d, { cause: answer, x, y });
        }
        break;
      }
  }
  /** Who was chosen is not here any more. */
  function misses(d) {
    const partner = own(d.heart, d)?.partner;
    if (!partner || gone(d) || partnerOf(m.state, d)) return;
    const o = all()[partner.who];
    const cause = o.life === partner.life && o.state === "leaving" ? "left" : "died";
    keep(d, {
      partner: null,
      grief: { ...ref({ family: partner.who, life: partner.life }), at: now(), until: now() + GRIEF, cause },
    });
    m.record(
      "empty place",
      d,
      { family: partner.who, life: partner.life },
      { cause, x: m.where(d).x, y: m.where(d).y },
    );
  }
  /** Is this a couple that wants it? The yes of an evening counts until the next one, if nothing came between them. Who is
   * afraid, or turned away a moment ago, does not. */
  const wants = (d, o) =>
    !gone(d) &&
    !d.fears &&
    grown(d) &&
    worth(d, o) >= FRIEND &&
    !(d.heart.turned > now()) &&
    now() - d.heart.partner.yes <= SEASON;
  const both = (d) => {
    const o = partnerOf(m.state, d);
    return o && d.home !== null && o.home === d.home && wants(d, o) && wants(o, d) && !related(all(), d, o) ? o : null;
  };
  /** A child that comes by itself to one of two is of both: the body, the tie, and by turns the name. */
  function born(child, parent) {
    const mate = child.asked ? null : both(parent);
    if (!mate) return;
    const roll = luck(seed, "two", child.family);
    const cut = 1 + Math.floor(roll() * (GENES.length - 1));
    const mixed = Object.fromEntries(GENES.map((gene, i) => [gene, (i < cut ? parent : mate).genes[gene]]));
    child.knows = Boolean(parent.knows || mate.knows);
    child.genes = copied(mixed, luck(seed, "bud", child.family), child.knows);
    const before = all().filter((c) => c !== child && siblings(c, parent, mate)).length;
    child.otherParent = ref(mate);
    const line = (before % 2 ? mate : parent).names.at(-1).line;
    child.names = [
      nextName(
        all().filter((d) => d !== child),
        line,
      ),
    ];
    m.kin(child, mate);
    const { x, y } = m.homeOf(parent);
    m.record("two", child, parent, { other: mate.family, otherLife: mate.life, cause: "couple", x, y });
  }
  /** They could have a child now, and there is no bed or no food for one more. */
  function crowded(d) {
    const o = both(d);
    if (o) m.record("no room", d, o, { x: m.homeOf(d).x, y: m.homeOf(d).y });
  }
  const siblings = (c, a, b) =>
    c.otherParent &&
    [c.parent, c.otherParent.who].includes(a.family) &&
    [c.parent, c.otherParent.who].includes(b.family);

  // --- A door ---

  /** Who was beside it saw what one of a side did. A wrong teaches not to trust that side, and a good deed the opposite. */
  function saw(eyes, what, d, o, story) {
    const side = sideOf(d);
    const harm = what === "theft" || what === "quarrel";
    if (!side) return;
    for (const w of eyes) {
      if (w === d || !seen(w) || view(w).activity !== "awake") continue;
      const doors = own(w.doors, w) ?? { life: w.life };
      const old = doors[side];
      if (!harm && !old) continue;
      const risk = (old?.risk ?? 0) * (1 - DEED) + (harm ? DEED : 0);
      const began = { of: d.family, ofLife: d.life, to: o.family, toLife: o.life, cause: what, story, at: now() };
      learns(w, side, { ...(harm ? began : old), risk }, d, { cause: what, because: story });
    }
  }
  /** Below WARY_OF nothing is left of it, and the door opens: `o` did it, and `how`. It is told when it was shut before. */
  function learns(d, side, entry, o, how) {
    const doors = own(d.doors, d) ?? { life: d.life };
    const left = entry.risk >= WARY_OF;
    const watch = !left && doors.watch?.side === side ? null : doors.watch;
    d.doors = { ...doors, [side]: left ? entry : null, watch };
    if (left || entry.shut === undefined) return;
    m.record("opened", d, o, { side, of: entry.of, ofLife: entry.ofLife, ...how, ...at(d) });
  }
  const at = (d) => ({ x: m.homeOf(d).x, y: m.homeOf(d).y });
  /** Nobody of that side takes anything from a shut door. */
  const keeps = (d, o) => keepsDoor(d, now()) && d.doors.watch.side === sideOf(o);

  /** Who does not trust a side meets one of them at the door. On a bad day it shuts. On any other, it gets smaller. */
  function visits() {
    if (!all().some((d) => waryOf(d).length && met(d))) return;
    const here = all()
      .filter((d) => met(d) && d.home !== null && view(d).activity === "awake")
      .map((d) => ({ d, p: m.homeOf(d), side: sideOf(d) }));
    const rows = here.map(({ d, p }) =>
      here.flatMap((o, j) => (o.d !== d && door(p, o.p) && worth(d, o.d) > 0 ? [[j, worth(d, o.d)]] : [])),
    );
    for (const side of ["west", "east"]) {
      const wary = here.map(({ d }) => waryOf(d).find((w) => w.side === side));
      if (!wary.some(Boolean)) continue;
      const guests = here.map(({ d, p }, i) => {
        let others = here.filter(
          (o) =>
            o.side === side &&
            o.d !== d &&
            door(p, o.p) &&
            worth(d, o.d) >= 0 &&
            !is({ who: wary[i]?.of, life: wary[i]?.ofLife }, o.d),
        );
        // Whom they do not know comes first, until the door was shut once.
        const strangers = others.filter((o) => strange(d, o.d));
        if (wary[i]?.shut === undefined && strangers.length) others = strangers;
        return others[Math.floor(luck(seed, "door", now(), d.family)() * others.length)]?.d;
      });
      // What others can see is who stands in peace beside one of that side. Nobody sees distrust in a friend.
      const greets = guests.map((o, i) => Number(Boolean(o) && !wary[i] && !keepsDoor(here[i].d, now())));
      const heard = influence(rows, greets);
      for (const [i, { d }] of here.entries()) {
        const [w, o] = [wary[i], guests[i]];
        if (!w || !o || keepsDoor(d, now())) continue;
        const day = view(d);
        const entry = d.doors[side];
        const guards = m.ownDew() && d.has > 0 && !d.fears && day.pleasure < day.habit;
        if (entry.shut === undefined && guards && strange(d, o)) {
          const until = now() + SHUTS;
          const { of, ofLife, to, toLife, cause, story: because } = w;
          const shut = m.record("shut", d, o, { side, of, ofLife, to, toLife, cause, because, until, ...at(d) });
          d.doors = { ...d.doors, [side]: { ...entry, shut }, watch: { side, until, who: o.family, life: o.life } };
          continue;
        }
        const friend = rows[i].map(([j]) => j).find((j) => greets[j]);
        const risk = entry.risk * (1 - Math.min(1, CONTACT * (1 + heard[i])));
        const like = friend !== undefined && { like: here[friend].d.family, likeLife: here[friend].d.life };
        learns(d, side, { ...entry, risk }, o, { cause: "contact", because: entry.shut, ...like });
      }
    }
  }

  /** After everyone has moved. */
  function second() {
    for (const d of all()) if (d.heart?.partner) misses(d);
    if (now() % (THINKS / 3) === 0) listen();
    const dusk = (now() % SEASON) - Math.floor(SEASON * DUSK);
    if (dusk >= 0 && dusk < EVENING && dusk % THINKS === 0) evening();
    if (now() % VISITS === 0) visits();
  }
  return { second, born, crowded, saw, keeps };
}
