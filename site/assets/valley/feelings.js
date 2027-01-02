// The abstract feelings: each one is the name of a memory together with how the soul is now. The kernel says how they are
// (joy, fear, hunger, sleep), the state says what happened, and nothing here changes any of it. Without a cause that can be
// named there is no feeling. Only the god reads this: the others see a face, and guess.
import { HUNGRY } from "../village/rules.js";
import { griefOf, keepsDoor, partnerOf, waryOf } from "./bonds.js";
import { AWAY, BESIDE, FAVOURITE, FRIEND, RIVAL, SEASON, YEAR } from "./rules.js";
import { chronicle, tieTo } from "./society.js";
import { belief, isLit, isOld, people } from "./valley.js";

/** All of them, for who draws them or has words for them. */
export const FEELINGS = [
  "longing",
  "guilt",
  "shame",
  "gratitude",
  "pride",
  "jealousy",
  "lonely",
  "bored",
  "hope",
  "awe",
  "forsaken",
  "relief",
  "nostalgia",
  "empty",
];
/** At most this many at once. */
const MOST = 2;
const DAY = YEAR / 360;
/** What is rare and has one strong cause goes before what comes to anybody on a common week. Nobody has more than two. */
const STRONG = {
  empty: 0.95,
  guilt: 0.9,
  shame: 0.8,
  forsaken: 0.75,
  jealousy: 0.7,
  gratitude: 0.65,
  longing: 0.6,
  nostalgia: 0.6,
  hope: 0.55,
  awe: 0.5,
  pride: 0.45,
  relief: 0.35,
  lonely: 0.25,
  bored: 0.15,
};
/** When each one begins after its cause, and when it is over, in seconds. Longing has no end: it gets weaker. */
const SPAN = {
  guilt: [0, YEAR],
  shame: [2 * DAY, SEASON / 2],
  gratitude: [0, SEASON],
  pride: [0, SEASON],
  hope: [0, SEASON / 2],
  awe: [0, 12 * DAY],
  relief: [0, 10 * DAY],
  empty: [3 * DAY, YEAR],
};
/** First they breathe, and then they think of who planted the roof. First they stare at the sky, and then they hope. And who
 * is gone is missed after the first days. */
const AFTER = 4 * DAY;
/** How long a child, and a fear that was lost under the roof of the god, are on their mind. */
const LATELY = 25 * DAY;
/** A prayer without an answer hurts after this long, and being alone after this long here. */
const SILENCE = 25 * DAY;
const ALONE = 2 * SEASON;
/** Nothing new for this long is dull. After one season it was one in five of a quiet valley, and that says nothing. */
const DULL = 1.5 * SEASON;
/** What is left of longing after each year. */
const FAINTER = 0.8;
/** How far under what they are used to a day is bad enough to hide what is good. A meal and a walk move it by less than this,
 * and a feeling does not come and go with each of them. */
const BAD = 0.15;
/** What they are used to moves slowly (viva_live.gleam). Under LOW it was a hard time, and over HIGH all is well: about a fourth
 * of those who are alone, and some of those with nothing to do. */
const LOW = 0.3;
const HIGH = 0.44;

const NONE = Object.freeze([]);
const is = (d, who, life) => d.family === who && d.life === life;
const ref = (who, life) => ({ who, life });

/** What happened this year, by who was there. The list of the year is a new one whenever something happens. */
const years = new WeakMap();
function factsOf({ facts }, family) {
  let by = years.get(facts);
  if (!by) {
    by = new Map();
    const add = (who, f) => (by.has(who) ? by.get(who).push(f) : by.set(who, [f]));
    for (const f of facts) {
      if (f.family !== undefined) add(f.family, f);
      if (f.with !== undefined && f.with !== f.family) add(f.with, f);
      if (f.parent !== undefined && f.parent !== f.family) add(f.parent, f);
      for (const who of f.families ?? []) add(who, f);
    }
    years.set(facts, by);
  }
  return by.get(family) ?? NONE;
}
const lastOf = (state, family, fits) => factsOf(state, family).findLast(fits);

/** Where someone is, or null under the apple tree. */
function spot({ things }, d) {
  if (d.path?.length) return d.path[d.step - 1] ?? d.from;
  if (d.state === "inside") return things[d.roof];
  if (d.state === "hiding") return d.lair;
  if (d.state === "out") return d.day;
  return d.home === null ? null : things[d.home];
}
function close(state, a, b) {
  const [p, q] = [spot(state, a), spot(state, b)];
  return p && q ? Math.hypot(p.x - q.x, p.y - q.y) <= BESIDE : p === q;
}

/** How a life ended, and when at the latest: { what, at, known }. Null if it goes on. */
function end(state, who, life) {
  const o = state.dwellers[who];
  if (!o || (o.life === life && o.state !== "dead")) return null;
  const f = lastOf(state, who, (f) => is(f, who, life) && (f.what === "lost" || f.what === "died"));
  const cause = o.life === life ? o.cause : f?.cause;
  const what = { left: "left", eaten: "eaten", murdered: "killed" }[cause] ?? "died";
  // What is not in this year was before it, and nobody knows when.
  return { what, at: f?.at ?? Math.floor(state.now / YEAR) * YEAR, known: Boolean(f) };
}
const childOf = (a, who, life) =>
  a.life === 1 &&
  ((a.parent === who && a.parentLife === life) || (a.otherParent?.who === who && a.otherParent.life === life));

/** What bonds.js keeps, as it is now: { partner, grief, wary }, each one or null. `wary` is while they watch their door against
 * a side of the valley: { of, to, cause }, who began it and to whom. */
export function company(state, d) {
  if (d.state === "dead") return { partner: null, grief: null, wary: null };
  const partner = partnerOf(state, d);
  const from = keepsDoor(d, state.now) ? waryOf(d).find((w) => w.side === d.doors.watch.side) : null;
  return {
    partner: partner && ref(partner.family, partner.life),
    grief: griefOf(state, d),
    wary: from ? { of: ref(from.of, from.ofLife), to: ref(from.to, from.toLife), cause: from.cause } : null,
  };
}

/** Since when this life goes on, at the latest. */
function began(state, d) {
  if (d.life === 1) return d.comes;
  return (
    lastOf(state, d.family, (f) => f.what === "born" && is(f, d.family, d.life))?.at ??
    Math.floor(state.now / YEAR) * YEAR
  );
}
const WRONGS = ["envy", "quarrel", "theft", "swears", "attack", "murder"];

/** Who they had and do not have any more: [{ who, life, what, at, n?, dear }], the dearest and the last first. */
function gone(state, all, d) {
  const found = [];
  const add = (who, life, dear, n, when) => {
    if (life === undefined || who === d.family || found.some((g) => g.who === who && g.life === life)) return;
    const ended = end(state, who, life);
    const over = ended && (when === undefined ? ended : { ...ended, at: when, known: true });
    // Who did them wrong is not missed.
    const wrong = (e) =>
      WRONGS.includes(e.what) &&
      ((is(e, d.family, d.life) && e.with === who && e.withLife === life) ||
        (is(e, who, life) && e.with === d.family && e.withLife === d.life));
    if (over && !all.some(wrong)) found.push({ who, life, ...over, n, dear });
  };
  // Grief has its own name (bonds.js) while it lasts. What stays after it is longing.
  const { grief } = d.heart?.life === d.life ? d.heart : {};
  if (grief && state.now >= grief.until) add(grief.who, grief.life, 1, undefined, grief.at);
  for (const e of all) {
    if (!is(e, d.family, d.life)) continue;
    if (e.what === "suspects") add(e.of, e.ofLife, 0.7, e.because);
  }
  if (d.life === 1) {
    if (d.parent !== undefined) add(d.parent, d.parentLife, 0.8);
    if (d.otherParent) add(d.otherParent.who, d.otherParent.life, 0.8);
  }
  for (const o of state.dwellers) if (childOf(o, d.family, d.life)) add(o.family, 1, 0.9);
  for (const t of d.ties ?? []) {
    // Who they liked, until the valley forgets it at the turn of the season (society.js).
    if (t.worth > 0) add(t.who, t.life, Math.min(1, 0.5 + t.worth / 4), t.n);
    // Blood between them: someone of their side was killed.
    const e = t.worth < 0 && t.root === "blood" ? all.find((e) => e.n === t.n && e.what === "murder") : null;
    if (e) add(e.with, e.withLife, 0.7, e.n);
    // A friend grew old. What was between them goes on with the next life, and it is not the same.
    const o = state.dwellers[t.who];
    if (t.worth < FRIEND || !o || o.life !== t.life || o.life === 1) continue;
    const born = lastOf(state, o.family, (f) => f.what === "born" && is(f, o.family, o.life));
    if (born && t.since < born.at) add(o.family, o.life - 1, 0.7);
  }
  return found.sort((a, b) => b.dear - a.dear || b.at - a.at);
}

/** What was felt the last time that somebody asked, for each one as they were in that second. */
const felt = new WeakMap();

/** What someone feels about what happened to them: at most two, the strongest first, each
 * { what, cause: { what, at?, n? }, of, strong, near?, third? }. `view` is what the kernel says of them now. `of`, `near` and
 * `third` are { who, life }. `of` is null when the cause is the god, or the days. The result is kept: nobody changes it. */
export function feelings(state, d, view) {
  if (!d?.world || !view || d.state === "dead" || d.state === "coming" || d.state === "arriving" || isLit(d))
    return NONE;
  const old = felt.get(d);
  if (old && old.now === state.now && old.facts === state.facts && old.world === d.world) return old.all;
  const all = Object.freeze(feel(state, d, view));
  felt.set(d, { now: state.now, facts: state.facts, world: d.world, all });
  return all;
}

function feel(state, d, view) {
  const { now } = state;
  const all = chronicle({ state });
  const found = [];
  /** `left` is 1 when it begins and 0 when it is over. */
  const add = (what, left, cause, of = null, more) =>
    found.push({ what, cause, of, strong: STRONG[what] * (0.9 + 0.1 * left), ...more });
  const part = (at, from, to) => {
    const age = now - at;
    return age < from || age >= to ? 0 : 1 - (age - from) / (to - from);
  };
  const fresh = (what, at) => part(at, ...SPAN[what]);
  const mine = (e) => is(e, d.family, d.life);
  const toMe = (e) => e.with === d.family && e.withLife === d.life;
  const last = (fits) => lastOf(state, d.family, fits);
  const alive = (o) => o && o !== d && o.state !== "dead" && o.state !== "coming";
  const good = view.pleasure > view.habit - BAD;
  const calm = !d.fears && view.satiety >= HUNGRY && d.state !== "hiding" && d.state !== "leaving";

  // --- What they did ---

  const death = d.mark && all.find((e) => e.n === d.mark.n && e.what === "murder");
  const theft = last((f) => f.what === "theft" && mine(f) && f.many > 0);
  if (death) {
    const of = ref(death.with, death.withLife);
    const cause = { what: "murder", at: death.at, n: death.n };
    const revenge = death.revenge || ["blood", "saw", "suspect"].includes(death.cause);
    const seen = death.seen ? fresh("shame", death.at) : 0;
    if (revenge && fresh("empty", death.at)) add("empty", fresh("empty", death.at), { ...cause, what: "revenge" }, of);
    else if (seen) add("shame", seen, cause, witness(state, d, death.n), { victim: of });
    else if (fresh("guilt", death.at)) {
      const victim = state.dwellers[of.who];
      const theirs = (o) =>
        childOf(o, of.who, of.life) ||
        (victim.life === of.life &&
          (childOf(victim, o.family, o.life) || (o.home !== null && o.home === victim.home))) ||
        (o.ties ?? []).some((t) => t.n === death.n && t.root === "blood");
      const near = state.dwellers.find((o) => alive(o) && theirs(o) && close(state, d, o));
      if (near) add("guilt", fresh("guilt", death.at), cause, of, { near: ref(near.family, near.life) });
    }
  }
  if (theft) {
    const o = state.dwellers[theft.with];
    const of = ref(theft.with, theft.withLife);
    const cause = { what: "theft", at: theft.at, n: theft.story };
    const seen = theft.seen ? fresh("shame", theft.at) : 0;
    if (seen) add("shame", seen, cause, witness(state, d, theft.story) ?? of, { victim: of });
    // Who steals from a rival is not sorry.
    else if (
      alive(o) &&
      o.life === of.life &&
      fresh("guilt", theft.at) &&
      (tieTo(d, o)?.worth ?? 0) > RIVAL &&
      close(state, d, o)
    )
      add("guilt", fresh("guilt", theft.at), cause, of, { near: of });
  }

  // --- What others did for them, and they for others ---

  const fed = last((f) => f.what === "fed" && toMe(f));
  const gave = last((f) => f.what === "fed" && mine(f));
  const spared = last((f) => f.what === "forgave" && toMe(f));
  const child = last((f) => f.what === "bud" && f.parent === d.family && f.parentLife === d.life);
  const safe = last((f) => mine(f) && ["dodged", "cracked", "healed"].includes(f.what));
  const { helped } = d.heart?.life === d.life ? d.heart : {};
  const likes = (d.faith ?? 0) > 0;
  if (good && !d.fears) {
    const thanks = [
      fed && { at: fed.at, what: "fed", n: fed.story, of: ref(fed.family, fed.life) },
      helped?.at !== undefined && { at: helped.at, what: "helped", of: ref(helped.who, helped.life) },
      spared && { at: spared.at, what: "forgave", n: spared.story, of: ref(spared.family, spared.life) },
    ].filter((t) => t && fresh("gratitude", t.at));
    const roof = safe?.what === "healed" && d.deed?.what === "roof" && likes ? part(safe.at, AFTER, LATELY) : 0;
    if (thanks.length) {
      const { of, ...cause } = thanks.reduce((a, b) => (b.at > a.at ? b : a));
      add("gratitude", fresh("gratitude", cause.at), cause, of);
    } else if (roof) add("gratitude", roof, { what: "roof", at: safe.at });
    const turn = Math.floor(now / SEASON);
    const gifts = d.favours?.turn === turn && belief(d) !== "hates" ? d.favours.many : 0;
    if (gave && fresh("pride", gave.at))
      add(
        "pride",
        fresh("pride", gave.at),
        { what: "shared", at: gave.at, n: gave.story },
        ref(gave.with, gave.withLife),
      );
    else if (child && part(child.at, 0, LATELY) && alive(state.dwellers[child.family]))
      add("pride", part(child.at, 0, LATELY), { what: "child", at: child.at }, ref(child.family, child.life));
    else if (gifts >= FAVOURITE) add("pride", 0, { what: "chosen" });
    else if (gifts && !state.dwellers.some((o) => alive(o) && o.favours?.turn === turn))
      add("pride", 0, { what: "only" });
  }

  // --- Who they have, and who they had ---

  const fond = (d.ties ?? []).filter((t) => t.worth > 0).sort((a, b) => b.worth - a.worth);
  const [first] = fond;
  const { partner } = company(state, d);
  const dear = partner ?? (first?.worth >= FRIEND ? first : null);
  const friend = dear && state.dwellers[dear.who];
  if (alive(friend) && friend.life === dear.life) {
    const back = tieTo(friend, d)?.worth ?? 0;
    // A friend is with who lives there. A partner may have somebody else anywhere.
    const beside = (o) => (partner ? true : friend.home !== null && friend.home !== d.home && o.home === friend.home);
    const [third] = state.dwellers
      .filter((o) => alive(o) && o !== friend && beside(o) && !childOf(o, d.family, d.life))
      .map((o) => ({ o, worth: tieTo(friend, o)?.worth ?? 0 }))
      .sort((a, b) => b.worth - a.worth);
    if (third?.worth >= FRIEND && third.worth > back)
      add("jealousy", 1, { what: "third", home: third.o.home === friend.home }, ref(friend.family, friend.life), {
        third: ref(third.o.family, third.o.life),
      });
  }
  if (calm) {
    const away = gone(state, all, d).filter((g) => now - g.at >= AFTER);
    if (away.length) {
      const [{ who, life, what, at, known, n, dear }] = away;
      const left = dear * FAINTER ** ((now - at) / YEAR);
      add(
        isOld(d, now) ? "nostalgia" : "longing",
        left,
        { what, ...(known && { at }), ...(n !== undefined && { n }) },
        ref(who, life),
        {
          ...(away.length > 1 && { more: away.length - 1 }),
        },
      );
    }
  }
  if (!fond.length && now - began(state, d) >= ALONE && people(state).length > 1 && !kin(state, d) && view.habit < LOW)
    add("lonely", 0, { what: "nobody" });

  // --- The god, and the days ---

  const golden = state.golden === null ? null : state.facts.findLast((f) => f.what === "golden" && f.on);
  const heard = likes ? last((f) => f.what === "answered" && mine(f)) : null;
  // To move the clouds is a miracle. A roof and an apple are only an answer.
  const sky = heard && ["rain", "sun"].includes(heard.asked) ? AFTER : 0;
  if (sky && part(heard.at, 0, sky)) add("awe", part(heard.at, 0, sky), { what: heard.asked, at: heard.at });
  else if (golden && belief(d) !== "hates" && fresh("awe", golden.at))
    add("awe", fresh("awe", golden.at), { what: "flower", at: golden.at });
  else if (d.deed?.what === "saw saved" && likes && d.deed.family !== undefined)
    add("awe", 0, { what: "saved" }, ref(d.deed.family, d.deed.life));
  if (heard && now - heard.at >= sky && fresh("hope", heard.at))
    add("hope", fresh("hope", heard.at), { what: "answered", at: heard.at, asked: heard.asked });
  if (d.asks && now - d.asks.since >= SILENCE)
    add("forsaken", 1, { what: "silence", at: d.asks.since, asked: d.asks.what });
  else if (d.waits && d.soothed !== undefined && now - d.soothed >= AWAY)
    add("forsaken", 1, { what: "waits", at: d.soothed });
  if (
    safe &&
    fresh("relief", safe.at) &&
    (safe.what !== "healed" || !d.fears) &&
    !found.some((f) => f.cause.at === safe.at)
  )
    add("relief", fresh("relief", safe.at), {
      what: safe.what,
      at: safe.at,
      ...(safe.what === "healed" && { side: d.side }),
    });
  if (!found.length && quiet(state, d, view, all)) add("bored", 0, { what: "quiet" });

  return found.sort((a, b) => b.strong - a.strong).slice(0, MOST);
}

/** Who saw it, and has it against them. */
function witness(state, d, n) {
  if (n === undefined) return null;
  const o = state.dwellers.find(
    (o) => o.state !== "dead" && o !== d && o.ties?.some((t) => t.who === d.family && t.life === d.life && t.n === n),
  );
  return o ? ref(o.family, o.life) : null;
}

/** Is there a partner, a mother, a child or somebody under the same roof? */
function kin(state, d) {
  if (company(state, d).partner) return true;
  return state.dwellers.some(
    (o) =>
      o !== d &&
      o.state !== "dead" &&
      ((o.home !== null && o.home === d.home) || childOf(o, d.family, d.life) || childOf(d, o.family, o.life)),
  );
}

/** What each one does on any day: nobody would tell it. */
const DAILY = ["ate", "sets out", "refused", "hungry"];
/** All is well, and for more than a season nothing happened to them. At the beginning of a year nobody can say it: the
 * year before is not written any more. */
function quiet(state, d, view, all) {
  const { now } = state;
  const since = now - DULL;
  if (now % YEAR < DULL || d.fears || d.asks || d.aim || d.waits || d.offer || d.home === null) return false;
  if (
    d.state === "hiding" ||
    d.state === "leaving" ||
    began(state, d) > since ||
    view.satiety < HUNGRY ||
    view.habit < HIGH
  )
    return false;
  if (d.favours?.turn >= Math.floor(since / SEASON) || d.soothed > since) return false;
  const there = (e) => is(e, d.family, d.life) || (e.with === d.family && e.withLife === d.life);
  const tells = (f) => f.at > since && !DAILY.includes(f.what);
  return !factsOf(state, d.family).some(tells) && !all.some((e) => e.at > since && there(e));
}
