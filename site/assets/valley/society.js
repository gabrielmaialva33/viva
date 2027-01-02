// What the seeds make of each other: envy, ties, theft, quarrels, murder, revenge, pardon, how they share, and the ages of
// the valley. The reasons are in SOCIETY.md. A tie is a memory with a cause, as faith is, and never a feeling: the kernel
// says if this is a good day or a bad one, and that decides who acts. No gesture commands any of it.
// valley.js calls these at a few places, marked "society".
import { luck } from "../village/luck.js";
import {
  AGES,
  BESIDE,
  BLAMED,
  BLOOD,
  BROOD,
  CHRONICLE,
  CIRCLE,
  DARLING,
  DEAR,
  DOTES,
  EASES,
  ENOUGH_OF_IT,
  ENVIOUS,
  FAVOURITE,
  FRIEND,
  GAVE,
  GOALS,
  GRUDGE,
  HEALS,
  KEEP,
  KIND,
  LASTS,
  MORE,
  NEEDS,
  RIVAL,
  SEASON,
  SEASONS,
  STARE,
  THIN,
  THINKS,
  TIE,
  TIE_FADES,
  TIES,
  TIRED,
  TOIL,
  TOLD,
  UNWANTED,
  WORTH,
  YEAR,
} from "./rules.js";
import { belief, people } from "./valley.js";

/** A valley before anything happened between them. A save from before the ages opens with this. */
const NEW = {
  age: 0,
  /** When this age began, and the road that led to it: "loved", "feared" or null. */
  since: 0,
  road: null,
  /** How they share: null before the second age, then "own" (each keeps what they find) or "band" (one store for all). */
  way: null,
  waySince: 0,
  store: 0,
  /** The store was not enough for this season. */
  short: false,
  /** 1 from the winter when too many were hurt by this way, to the spring. */
  strain: 0,
  pushed: null,
  /** Who was beside the last one that the god killed: { who, life, turn, of, ofLife }. */
  omen: null,
  /** When one of them last killed another one. */
  blood: 0,
  /** What happened between them, each with its number: see `record`. */
  told: 0,
  chronicle: [],
};
export const societyOf = (state) => state.society ?? NEW;

/** What someone keeps of someone else. It has no name while it is small. */
export function bond({ worth, what }) {
  if (worth <= GRUDGE) return "grudge";
  if (worth <= RIVAL) return "rival";
  if (what === "fed" && worth >= FRIEND) return "debt";
  return worth >= DEAR ? "love" : worth >= FRIEND ? "friend" : null;
}
export const tieTo = (d, o) => (d.ties ?? []).find((t) => t.who === o.family && t.life === o.life);
const worthOf = (d, o) => tieTo(d, o)?.worth ?? 0;

/** What someone keeps of others, the strongest first: [{ who, life, bond, worth, cause, story }]. `cause` is where it began
 * and `story` its number in the chronicle. What is small has no name and is not here. */
export const ties = (d) =>
  (d.ties ?? [])
    .filter(bond)
    .sort((a, b) => Math.abs(b.worth) - Math.abs(a.worth) || a.who - b.who)
    .map((t) => ({ who: t.who, life: t.life, bond: bond(t), worth: t.worth, cause: t.root, story: t.n }));
/** What can be seen in the body of someone who has another one in mind, or null: { does, what, who, life }. `does` is
 * "broods" (for long, and life goes on), "stares" (still, a moment before), "goes" (on the way) or "strikes" (the last
 * moment). `what` is "kill", "quarrel", "steal", "feed" or "forgive". */
export function intent(m, d) {
  if (!d.aim || d.state === "dead") return null;
  const { what, who, life, ready, strikes } = d.aim;
  const does = strikes ? "strikes" : d.state === "seeking" ? "goes" : what === "kill" ? "broods" : "stares";
  return does === "stares" && m.state.now >= ready ? null : { does, what, who, life };
}
const believers = (state, way) => people(state).filter((d) => (d.faith ?? 0) * way >= 0.5).length;
/** The goal of this age, one at a time: { age, next, road, have, need, waits }, or null in the last age. `road` is "housed",
 * "loved", "feared" or "peace": when there are two, it is the one that they are nearer to. `waits`: seconds that this age
 * still has to last, even with the goal done. */
export function goal({ state }) {
  const { age, since, blood } = societyOf(state);
  const wants = GOALS[age];
  if (!wants) return null;
  const have = {
    housed: () => people(state).filter((d) => d.home !== null).length,
    loved: () => believers(state, 1),
    feared: () => believers(state, -1),
    peace: () => Math.floor((state.now - Math.max(blood, since)) / SEASON),
  };
  const goals = Object.entries(wants).map(([road, need]) => ({ road, have: Math.min(need, have[road]()), need }));
  const best = goals.sort((a, b) => b.have / b.need - a.have / a.need)[0];
  return { age: AGES[age], next: AGES[age + 1], ...best, waits: Math.max(0, since + SEASONS * SEASON - state.now) };
}
/** What happened between them, the oldest first. */
export const chronicle = ({ state }) => societyOf(state).chronicle;
/** Everything that led to something of the chronicle, from the first cause to it. */
export function chain(m, n) {
  const all = chronicle(m);
  const found = [];
  for (let e = all.find((e) => e.n === n); e; e = all.find((o) => o.n === e.because && o.n < e.n)) found.unshift(e);
  return found;
}

/** What the chronicle forgets last. */
const WEIGHT = {
  ...{ winter: 6, word: 7, called: 9, "stays gone": 6, spared: 7 }, // trials
  ...{ torn: 9, fled: 9, plots: 6, warned: 4, calmed: 4, plague: 4, feud: 4 },
  died: 5,
  ...{ wrecks: 6, endured: 4, rescued: 5, torched: 3 }, // what the hand of the god did
  gone: 3,
  age: 9,
  murder: 8,
  ways: 7,
  exile: 7,
  pushed: 7,
  offering: 7,
  feast: 3,
  stopped: 6,
  forgave: 5,
  couple: 6,
  two: 6,
  "empty place": 5,
};
/** So many of the last things are never forgotten, however small. */
const NEWEST = 8;
const REPEATS = ["envy", "quarrel", "theft", "sat beside", "no", "shut"];
const SMALL = ["sat beside", "startled", "misread", "no", "no room", "opened"]; // bonds
/** Who the god killed is not forgotten for a quarrel. */
const weight = (e) =>
  (e.what === "died" && e.by ? 8 : null) ??
  WEIGHT[e.what] ??
  (SMALL.includes(e.what) ? 0.5 : e.what === "envy" || e.what === "fed" ? 1 : 2);

export function society(m) {
  const { soul, seed, fate, tell } = m;
  const now = () => m.state.now;
  const turn = () => Math.floor(now() / SEASON);
  const own = () => societyOf(m.state);
  const set = (more) => {
    m.state.society = { ...own(), ...more };
  };
  const here = () => m.state.dwellers.filter(m.isHere);
  const settled = (d) => m.isHere(d) && d.state !== "leaving";
  const find = (t) => {
    const o = t && m.state.dwellers[t.who];
    return o && settled(o) && o.life === t.life ? o : null;
  };
  /** What they do to each other makes little noise: only who is beside sees it. */
  const beside = (p) => m.watching(p).filter((d) => near(m.where(d), p));
  const near = (a, b) => Math.hypot(a.x - b.x, a.y - b.y) <= BESIDE;
  const view = (d) => soul.look(d.world);
  /** On a bad day someone is worse than usual. */
  const bad = (day) => day.pleasure < day.habit;

  /** Something for the chronicle, and for the news: { n, at, what, family, life, with?, withLife?, cause?, because?, ... }.
   * `because` is the number of what led to it. It gives its own number. */
  function record(what, d, o, more) {
    const { told, chronicle: before } = own();
    const who = { ...(d && { family: d.family, life: d.life }), ...(o && { with: o.family, withLife: o.life }) };
    // The same thing between the same two in a year is one entry that grows.
    const again = (e) =>
      REPEATS.includes(what) &&
      e.what === what &&
      e.with === who.with &&
      e.family === who.family &&
      e.life === who.life && // bonds: another life did not do it
      e.withLife === who.withLife &&
      now() - e.at < YEAR;
    const old = before.findLast(again);
    if (old) {
      const grown = { ...old, times: (old.times ?? 1) + 1 };
      // What was true of the first theft may not be of the next one: somebody saw it, or it took something.
      if (what === "theft")
        Object.assign(grown, {
          many: Math.max(old.many, more.many),
          seen: old.seen || more.seen,
          empty: (old.empty && more.empty) || undefined,
        });
      set({ chronicle: before.map((e) => (e === old ? grown : e)) });
      const { n: story, at: _at, ...fact } = grown;
      tell({ ...fact, ...more, story });
      return old.n;
    }
    const entry = { n: told, what, ...who, ...more, at: now() };
    let all = [...before, entry];
    if (all.length > CHRONICLE) {
      // What has just happened stays for a while, so that it is told.
      const old = all.slice(0, -NEWEST);
      const least = Math.min(...old.map(weight));
      const out = old.findIndex((e) => weight(e) === least);
      all = all.toSpliced(out, 1);
    }
    set({ told: told + 1, chronicle: all });
    const { n: story, at: _at, ...fact } = entry;
    // valley.js told this death as "lost" already. As a fact, "died" is only who died of old age.
    if (what !== "died") tell({ ...fact, story });
    return told;
  }

  /** How many saw it is known only after it happened. */
  function amend(what, d, more) {
    const { chronicle: all } = own();
    const e = all.findLast((e) => e.what === what && e.family === d.family && e.life === d.life);
    if (e) set({ chronicle: all.map((o) => (o === e ? { ...e, ...more } : o)) });
  }

  /** Someone remembers something about someone else. `least`: this alone goes no further down. `n`: its place in the
   * chronicle. The first cause of a grudge stays with it. */
  function feel(d, o, by, what, { least = -TIE, n } = {}) {
    if (!o || o === d) return;
    const old = tieTo(d, o);
    const was = old?.worth ?? 0;
    const worth = by < 0 ? Math.min(was, Math.max(least, was + by)) : Math.min(TIE, was + by);
    const same = old && old.worth < 0 === worth < 0;
    const tie = {
      who: o.family,
      life: o.life,
      worth,
      what: by < 0 === worth < 0 ? what : old.what,
      root: same ? old.root : what,
      since: same ? old.since : now(),
      last: by < 0 ? now() : (old?.last ?? now()),
      n: n ?? old?.n,
    };
    const ties = [...(d.ties ?? []).filter((t) => t !== old), tie];
    if (ties.length > TIES) {
      const least = Math.min(...ties.map((t) => Math.abs(t.worth)));
      ties.splice(
        ties.findIndex((t) => Math.abs(t.worth) === least),
        1,
      );
    }
    d.ties = ties;
  }
  /** Envy is told once, when it gets its name. */
  function envies(d, o, cause, by, more, most = ENVIOUS) {
    const was = worthOf(d, o);
    // Who is a friend is glad. And two who cannot bear it are enough: the others look at those two.
    if (was >= FRIEND || (was > RIVAL && here().filter((w) => worthOf(w, o) <= RIVAL).length >= most)) return;
    feel(d, o, by, cause, { least: GRUDGE });
    const is = tieTo(d, o);
    if (was > RIVAL && is && is.worth <= RIVAL) {
      const n = record("envy", d, o, { cause, ...more });
      d.ties = d.ties.map((t) => (t === is ? { ...t, n } : t));
    }
  }

  // --- The god ---

  const favours = (d) => (d.favours ? d.favours.many * 0.5 ** (turn() - d.favours.turn) : 0);
  /** The god gave something to someone, and others see it. Who is not having a good day compares. */
  function favour(d, what) {
    ease(d);
    d.tired = undefined;
    d.favours = { many: favours(d) + 1, turn: turn() };
    d.gave = false;
    // When they no longer look up, they do not compare either.
    if (AGES[own().age] === "grown") return;
    for (const o of m.watching(m.where(d))) {
      const more = favours(d) - favours(o);
      if (o === d || belief(o) === "hates" || more < FAVOURITE) continue;
      const dotes = more >= DARLING ? DOTES : 1;
      const hurts = (o.gave ? GAVE : 1) * dotes;
      if (bad(view(o))) envies(o, d, "favour", WORTH.favour * hurts, { gift: what }, ENVIOUS + dotes - 1);
    }
  }
  /** A kind hand makes each grudge a little smaller, once a season. */
  function ease(d) {
    if (d.eased === turn() || !d.ties?.some((t) => t.worth < 0)) return;
    d.eased = turn();
    d.ties = d.ties.map((t) => (t.worth < 0 ? { ...t, worth: Math.min(-THIN, t.worth + EASES) } : t));
    const t = d.aim?.what === "kill" && d.ties.find((t) => t.who === d.aim.who);
    if (!t || t.worth <= BLOOD) return;
    stop(d, "care");
  }
  function stop(d, by) {
    const o = find(d.aim);
    if (o) record("stopped", d, o, { by, because: d.aim.n });
    d.aim = null;
  }
  /** The hand took someone. Whatever they were about to do is over, for now. */
  function held(d) {
    if (d.aim?.what === "kill" && (d.state === "seeking" || d.aim.strikes)) {
      d.ties = d.ties?.map((t) => (t.who === d.aim.who ? { ...t, worth: t.worth + EASES } : t));
      stop(d, "hand");
    } else if (d.aim?.what !== "kill") d.aim = null;
    for (const o of m.state.dwellers) {
      if (o.aim?.what !== "kill" || o.aim.who !== d.family || (o.state !== "seeking" && !o.aim.strikes)) continue;
      stop(o, "hand");
    }
  }
  /** The god can mark who killed: who believes, for love or for fear, will not touch them. */
  const canMark = (d) => (d?.mark && !d.mark.spared ? null : "nobody");
  function mark(d) {
    d.mark = { ...d.mark, spared: true };
    record("marked", d, null, { because: d.mark.n });
    for (const o of m.state.dwellers)
      if (o.aim?.what === "kill" && o.aim.who === d.family && minds(o)) {
        o.aim = null;
      }
  }
  /** The god killed someone. Who was beside them, and lived, is looked at: why them, and not that one? */
  function wrath(d) {
    const p = m.where(d);
    const near = (o) => Math.hypot(m.where(o).x - p.x, m.where(o).y - p.y);
    const all = here().filter((o) => o !== d && settled(o) && near(o) <= BESIDE);
    const [o] = all.sort(
      (a, b) => near(a) - near(b) || (b.home === d.home) - (a.home === d.home) || a.family - b.family,
    );
    if (o) set({ omen: { who: o.family, life: o.life, turn: turn(), of: d.family, ofLife: d.life } });
  }
  const minds = (d) => Math.abs(d.faith ?? 0) >= 0.5 && belief(d) !== "hates";

  /** Someone wanted a place under a roof, and another one is in the last of them. */
  function shut(d, guests) {
    if (d.shut === turn() || !guests.length || !bad(view(d))) return;
    d.shut = turn();
    // The one they already had something against, or the first who came.
    const [o] = [...guests].sort((a, b) => worthOf(d, a) - worthOf(d, b) || a.family - b.family);
    envies(d, o, "room", WORTH.room);
  }

  // --- What they do ---

  /** Someone at home has a moment to think about the others. Did they set out, or are they busy with it? */
  function act(d) {
    if (d.aim) return pursue(d);
    if ((now() + d.family * 7) % THINKS) return false;
    const day = view(d);
    if (day.activity !== "awake") return false;
    const roll = luck(seed, "others", fate, d.family, now())();
    return bad(day) ? roll < day.leaving && harm(d) : roll < KIND && kind(d);
  }
  const aim = (d, what, o, more) => {
    const t = tieTo(d, o);
    const cause = t?.worth <= RIVAL ? { root: t.root, n: t.n } : {};
    d.aim = { what, who: o.family, life: o.life, ready: now(), ...cause, ...more };
    return pursue(d);
  };
  /** On a good day: give to who has nothing, or forgive. */
  function kind(d) {
    if (own().way === "own" && (d.has ?? 0) >= 2) {
      const poor = here().find(
        (o) => o !== d && o.bare && o.state === "home" && ((d.home !== null && o.home === d.home) || worthOf(d, o) > 0),
      );
      if (poor) return aim(d, "feed", poor);
    }
    const old = (t) => now() - t.last >= HEALS || (d.soothed !== undefined && now() - d.soothed < SEASON);
    const t = (d.ties ?? []).filter((t) => t.worth <= RIVAL && old(t)).sort((a, b) => a.worth - b.worth)[0];
    const o = find(t);
    return o?.state === "home" ? aim(d, "forgive", o) : false;
  }
  /** On a bad day: what was brooded, or what a grudge asks for. */
  function harm(d) {
    const [t] = (d.ties ?? []).filter((t) => t.worth <= RIVAL && find(t)).sort((a, b) => a.worth - b.worth);
    if (!t) return steals(d);
    const o = find(t);
    if (t.worth <= BLOOD && !waits(o) && !(o.mark?.spared && minds(d))) {
      const n = record("swears", d, o, { cause: t.root, because: t.n });
      d.aim = { what: "kill", who: o.family, life: o.life, ready: now() + BROOD, root: t.root, n };
      return false;
    }
    if (own().way === "own" && (o.has ?? 0) >= 1 && (d.has ?? 0) < KEEP && o.state === "home" && d.stole !== turn())
      return aim(d, "steal", o);
    if (d.fought === turn() || !m.still(o) || m.rests(d)) return steals(d); // flow: still, rests
    return aim(d, "quarrel", o, { ready: now() + STARE });
  }
  /** Who has nothing for this season takes it from who has the most, on a bad day. */
  function steals(d) {
    if (!d.bare || d.stole === turn() || own().way !== "own" || m.warned(d)) return false;
    const rich = here()
      .filter((o) => o !== d && o.state === "home" && (o.has ?? 0) >= 2 && worthOf(d, o) < FRIEND)
      .sort((a, b) => b.has - a.has || a.family - b.family)[0];
    return rich ? aim(d, "steal", rich) : false;
  }
  /** In the age of the word they wait for what the valley will say. */
  const waits = (o) => own().age >= AGES.indexOf("word") && o.mark?.seen && !o.mark.judged;

  function pursue(d) {
    const o = find(d.aim);
    const { what } = d.aim;
    const kills = what === "kill";
    if (!o || (kills && (worthOf(d, o) > BLOOD + 0.5 || waits(o)))) {
      if (o && kills && !waits(o)) record("let go", d, o, { because: d.aim.n });
      d.aim = null;
      return false;
    }
    // A death is brooded for long, and life goes on meanwhile.
    if (now() < d.aim.ready) return !kills;
    if (d.aim.strikes) {
      arrive(d);
      return true;
    }
    if (!m.still(o) && o.state !== "inside") {
      // flow: still
      if (!kills) d.aim = null;
      return false;
    }
    if (kills) {
      if ((now() + d.family * 7) % THINKS) return false;
      const day = view(d);
      const wants = day.activity === "awake" && bad(day);
      if (!wants || luck(seed, "blow", fate, d.family, now())() >= day.leaving || guarded(d, o)) return false;
    }
    const [from, to] = [m.where(d), m.where(o)];
    if (from.x === to.x && from.y === to.y) {
      arrive(d);
      return !kills || Boolean(d.aim?.strikes);
    }
    if (!m.way(from, to)) {
      d.aim = null;
      return false;
    }
    m.walk(d, "seeking", from, to, null);
    return true;
  }
  /** Nobody is killed beside a friend who is awake. */
  const guarded = (d, o) => beside(m.where(o)).some((w) => w !== d && w !== o && worthOf(w, o) >= FRIEND);

  /** They are there. Is the other one? Who came to kill stands beside them for a moment: it can still be stopped. */
  function arrive(d) {
    const { aim: a } = d;
    const o = find(a);
    const kills = a?.what === "kill";
    const there = Boolean(o) && !o.path.length && near(m.where(d), m.where(o)) && !(kills && guarded(d, o));
    if (there && kills && !(now() >= a.strikes)) {
      if (!a.strikes) d.aim = { ...a, strikes: now() + STARE };
      // The way is not over: they stay at the end of it.
      if (d.path.length) Object.assign(d, { step: d.path.length - 1, wait: 0 });
      return;
    }
    d.aim = null;
    if (there) ({ kill, steal, quarrel, feed, forgive })[a.what](d, o, a);
    else if (kills && o) d.aim = { ...a, strikes: undefined };
    if (d.state === "seeking") m.walk(d, "back", m.where(d), m.homeOf(d), null);
  }
  function feed(d, o) {
    d.has -= 1;
    o.bare = false;
    const { x, y } = m.where(o);
    const n = record("fed", d, o, { x, y });
    feel(o, d, WORTH.fed, "fed", { n });
    feel(d, o, WORTH.house, "fed", { n });
    m.saw(beside(m.where(o)), "fed", d, o, n); // bonds
  }
  function forgive(d, o) {
    const t = tieTo(d, o);
    if (!t) return;
    const { x, y } = m.where(o);
    const n = record("forgave", d, o, { cause: t.root, because: t.n, deep: t.worth <= GRUDGE, x, y });
    d.ties = d.ties.map((x) => (x === t ? { ...t, worth: -THIN, n } : x));
    feel(o, d, WORTH.forgave, "forgave", { n });
    m.saw(beside(m.where(o)), "forgave", d, o, n); // bonds
  }
  /** They push each other. Friends take a side. */
  function quarrel(d, o, a) {
    const p = { ...m.where(o) };
    d.fought = turn();
    const n = record("quarrel", d, o, { cause: a.root, because: a.n, x: p.x, y: p.y });
    feel(d, o, WORTH.quarrel, "quarrel", { n });
    feel(o, d, WORTH.quarrel, "quarrel", { n });
    m.saw(beside(p), "quarrel", d, o, n); // bonds
    for (const w of beside(p)) {
      if (w === d || w === o) continue;
      if (worthOf(w, o) >= FRIEND) feel(w, d, WORTH.side, "side", { n });
      else if (worthOf(w, d) >= FRIEND) feel(w, o, WORTH.side, "side", { n });
    }
    m.suffer(o, p, soul.scare);
  }
  function steal(d, o, a) {
    d.stole = turn();
    const p = m.where(o);
    const saw = beside(p).filter((w) => w !== d);
    const caught = saw.includes(o);
    const many = caught && (o.guards >= turn() || m.keeps(o, d)) ? 0 : Math.min(2, o.has ?? 0);
    const empty = !o.has || undefined; // nobody was on guard: there was nothing
    o.has = (o.has ?? 0) - many;
    d.has = (d.has ?? 0) + many;
    if (many) d.bare = false;
    if (many) o.robbed = turn(); // trials: what they lived is their side when the valley gives its word
    const more = { cause: a.root ?? "hunger", because: a.n, many, empty, seen: saw.length > 0, x: p.x, y: p.y };
    const n = record("theft", d, o, more);
    tire(o, "theft");
    if (!saw.length) return;
    // Who was robbed stays at home with what is left.
    o.guards = turn() + 1;
    if (many) m.saw(saw, "theft", d, o, n); // bonds
    feel(o, d, WORTH.theft, "theft", { n });
    for (const w of saw) if (w !== o) feel(w, d, WORTH.side, "theft", { n });
  }
  /** One of them kills another one. They have no hands: they roll a stone, or push into the river. */
  function kill(d, o, a) {
    const p = { ...m.where(o) };
    const saw = beside(p).filter((w) => w !== d && w !== o);
    const cause = a.root;
    if (m.shields(o)) {
      const n = record("attack", d, o, { cause, because: a.n });
      m.suffer(o, p, soul.hurt);
      feel(o, d, WORTH.blood, "blood", { n });
      return;
    }
    const revenge = Boolean(o.mark);
    const n = record("murder", d, o, { cause, because: a.n, seen: saw.length, revenge, x: p.x, y: p.y });
    set({ blood: now() });
    d.mark = { family: o.family, life: o.life, at: now(), seen: saw.length > 0, n };
    const close = (w) => worthOf(w, o) >= FRIEND || childOf(w, o) || childOf(o, w) || lives(w, o);
    const mourners = here().filter((w) => w !== d && w !== o && close(w));
    m.lose(o, "murdered", false, { hand: d.family });
    for (const w of saw) {
      m.suffer(w, p, soul.scare);
      if (!m.isHere(w)) continue;
      // One death for another is easier to understand.
      feel(w, d, revenge ? WORTH.quarrel : WORTH.saw, "saw", { n });
      m.hide(w, p);
    }
    // The favour of the god began it, and they know it.
    if (cause === "favour") blame(saw.filter(m.isHere), o, n);
    if (saw.length) tell({ what: "saw", families: saw.map((w) => w.family), x: p.x, y: p.y });
    for (const w of mourners) {
      if (!m.isHere(w)) continue;
      if (saw.length) feel(w, d, revenge ? WORTH.saw : WORTH.blood, "blood", { n });
      else suspect(w, o, n);
    }
    // What they did frightens them too.
    m.suffer(d, p, soul.scare);
    if (m.isHere(d)) m.hide(d, p);
  }
  /** Only the life that was born from that life: the next one in the family is someone else. */
  const childOf = (a, b) => a.life === 1 && a.parent === b.family && (a.parentLife ?? b.life) === b.life;
  const lives = (a, b) => a.home !== null && a.home === b.home;
  /** One line for all of them: the first one has the name. */
  function blame(them, o, n) {
    for (const w of them) m.judge(w, BLAMED, { what: "blamed", family: o.family, life: o.life });
    if (them.length) record("blamed", them[0], o, { because: n, many: them.length });
  }
  /** Nobody saw who did it. They think of who they already had something against, or of the god. */
  function suspect(w, o, n) {
    const [t] = (w.ties ?? []).filter((t) => t.worth <= RIVAL && find(t)).sort((a, b) => a.worth - b.worth);
    if (t) {
      const s = find(t);
      const at = record("suspects", w, s, { because: n, of: o.family, ofLife: o.life, right: s.mark?.n === n });
      feel(w, s, WORTH.suspect, "suspect", { n: at });
    } else if ((w.faith ?? 0) <= -0.5) blame([w], o, n);
  }

  // --- Dew, and how they share it ---

  /** Less than 1 is more often. Who was robbed guards, and who shares rests when the body asks for it. */
  function toil(d) {
    const { way } = own();
    if (!way) return 1;
    if (way === "own") return d.guards >= turn() ? Infinity : TOIL.own;
    return view(d).energy < TIRED ? Infinity : TOIL.band;
  }
  /** They came home with something. It is also theirs, or of everyone. */
  function brings(d, many) {
    const { way, store } = own();
    d.brought = { year: year(), many: broughtOf(d) + many };
    if (way === "own") d.has = Math.min(KEEP, (d.has ?? 0) + many);
    if (way === "band") set({ store: Math.min(store + many, KEEP * here().length) });
  }
  const bare = (d) => Boolean(d.bare);
  /** The way they live hurt someone. */
  const tire = (d, cause) => {
    d.tired = { turn: turn(), cause };
  };
  const year = () => Math.floor(now() / YEAR);
  /** What someone brought this year. */
  const broughtOf = (d) => (d.brought?.year === year() ? d.brought.many : 0);

  /** What the season takes, from each one or from the store. */
  function pay(all) {
    const need = NEEDS[turn() % SEASONS];
    const { way, store } = own();
    if (!need) {
      for (const d of all) d.bare = false;
      return;
    }
    if (way === "own")
      for (const d of all) {
        const lacks = need - (d.has ?? 0);
        const eats = lacks > 0 && !d.fears && m.feeds(d, lacks); // trials: from the pantry
        d.bare = !d.fears && lacks > 0 && !eats;
        if (d.bare) d.lean = turn(); // trials
        if (lacks > 0 && !eats) tire(d, "poor");
        d.has = Math.max(0, (d.has ?? 0) - need);
      }
    if (way !== "band") return;
    const lacks = need * all.length - store;
    // trials: the pantry fills the pile, and what is still missing is missing for the last ones who came, and not for all.
    const many = lacks > 0 ? Math.ceil(m.fills(lacks) / need) : 0;
    const without = new Set(many ? all.slice(-many) : []);
    set({ store: Math.max(0, store - need * all.length), short: many > 0 });
    if (many) record("hungry", null, null, { many, all: all.length });
    for (const d of all) {
      d.bare = !d.fears && without.has(d);
      // The store takes the same from everyone, and some carried much more than they get.
      if (without.has(d)) tire(d, "hungry");
      else if (broughtOf(d) > need) tire(d, "carried");
    }
  }
  /** Each one looks at someone near: those of the house, or a few under the tree. */
  function look(d, all) {
    const roll = luck(seed, "looks", d.family, now());
    const house = all.filter((o) => o !== d && o.home === d.home);
    const others = d.home === null ? house : all.filter((o) => o !== d && o.home !== d.home);
    const pick = (list) => list[Math.floor(roll() * list.length)];
    const mates = d.home === null ? Array.from({ length: Math.min(CIRCLE, house.length) }, () => pick(house)) : house;
    // Peace lived together is a tie.
    for (const o of new Set(mates.slice(0, d.home === null ? 1 : BEDMATES)))
      if (
        ((!d.fears && !o.fears) || (belief(d) === "hates" && belief(o) === "hates")) &&
        worthOf(d, o) > RIVAL &&
        worthOf(d, o) < DEAR
      )
        feel(d, o, d.home === null ? WORTH.tree : WORTH.house, d.home === null ? "tree" : "house");
    if (!bad(view(d))) return;
    const { way, omen } = own();
    const marked = omen && turn() - omen.turn <= 1 && (d.faith ?? 0) <= -0.5 && find(omen);
    if (marked) return envies(d, marked, "omen", WORTH.omen, { of: omen.of, ofLife: omen.ofLife });
    const seen = [...new Set([...mates, pick(others)])].filter(Boolean);
    // Some have much, and some do not carry. And some think otherwise of the god.
    const rich = seen.find((o) => (o.has ?? 0) - (d.has ?? 0) >= MORE);
    const lazy = broughtOf(d) > 0 && seen.find((o) => !broughtOf(o) && !o.fears && o.comes < now() - YEAR);
    const odd = seen.find((o) => belief(o) !== belief(d) && (o.faith ?? 0) * (d.faith ?? 0) < 0);
    if (way === "own" && rich) envies(d, rich, "more", WORTH.more);
    else if (way === "band" && lazy) envies(d, lazy, "idle", WORTH.idle);
    else if (odd) envies(d, odd, "creed", WORTH.creed);
  }
  /** How much everyone else has against each one: family -> { many, sum }. */
  function against(all) {
    const count = new Map();
    for (const d of all)
      for (const t of d.ties ?? []) {
        if (t.worth > RIVAL || !find(t)) continue;
        const c = count.get(t.who) ?? { many: 0, sum: 0 };
        count.set(t.who, { many: c.many + 1, sum: c.sum + t.worth });
      }
    return [...count]
      .map(([who, c]) => ({ o: m.state.dwellers[who], ...c }))
      .sort((a, b) => a.sum - b.sum || a.o.family - b.o.family);
  }
  /** In winter, who was hurt by the way they live says so. If in spring they are still as many, the valley changes it.
   * It is a count of what each one lived in the last year, and a kind hand can make it smaller. */
  function choose(all) {
    const { way, strain, waySince } = own();
    const winter = turn() % SEASONS === SEASONS - 1;
    if (!way || !all.length || !(winter || strain) || now() - waySince < LASTS - SEASON) return;
    const tired = all.filter((d) => d.tired && turn() - d.tired.turn < SEASONS);
    if (tired.length / all.length < ENOUGH_OF_IT) return set({ strain: 0 });
    // What hurt the most of them is the cause.
    const causes = Object.entries(Object.groupBy(tired, (d) => d.tired.cause));
    const [[cause]] = causes.sort((a, b) => b[1].length - a[1].length);
    if (winter) {
      record("murmur", null, null, { way, many: tired.length, cause });
      return set({ strain: 1 });
    }
    settle(all, way === "own" ? "band" : "own", { many: tired.length, cause });
  }
  function settle(all, way, more) {
    const { store } = own();
    if (way === "band") {
      set({ store: store + all.reduce((sum, d) => sum + (d.has ?? 0), 0) });
      for (const d of all) d.has = 0;
    } else {
      const each = Math.min(KEEP, Math.floor(store / (all.length || 1)));
      for (const d of all) d.has = each;
      set({ store: 0 });
    }
    for (const d of all) d.tired = undefined;
    set({ way, waySince: now(), strain: 0, short: false });
    record("ways", null, null, { way, ...more });
  }

  // --- The word, the altar and the ages ---

  /** In the age of the word the valley says what happens to who killed and was seen: go, or stay. */
  function judgement(all) {
    if (own().age < AGES.indexOf("word")) return;
    for (const o of all) {
      if (!o.mark?.seen || o.mark.judged) continue;
      let [go, stay] = [0, 0];
      for (const d of all) {
        if (d === o) continue;
        const w = worthOf(d, o);
        if (w <= RIVAL) go += 1;
        // In a band, who breaks it is out for everyone. Who keeps to their own says nothing.
        else if (w >= FRIEND || (o.mark.spared && minds(d))) stay += 1;
        else if (own().way === "band" && bad(view(d))) go += 1;
      }
      const out = go > stay;
      const n = record(out ? "exile" : "pardon", o, null, { because: o.mark.n, go, stay });
      o.mark = { ...o.mark, judged: true };
      if (out) m.leave(o, "exile");
      else
        for (const d of all)
          d.ties = d.ties?.map((t) => (t.who === o.family && t.worth < 0 ? { ...t, worth: t.worth / 2, n } : t));
    }
  }
  function pushes(all) {
    const { way, pushed } = own();
    if (way !== "band" || (pushed !== null && turn() - pushed < SEASONS)) return;
    const worst = against(all).filter((c) => c.many >= UNWANTED && !c.o.mark && settled(c.o))[0];
    if (!worst) return;
    set({ pushed: turn() });
    const t = all.map((d) => tieTo(d, worst.o)).find((t) => t?.worth <= RIVAL);
    record("pushed", worst.o, null, { cause: t.root, because: t.n, many: worst.many });
    for (const d of all) if (worthOf(d, worst.o) >= FRIEND) tire(d, "pushed");
    m.leave(worst.o, "pushed");
  }
  /** Once a year, in autumn, they do something about the god: a feast for who is loved, and for who is feared, someone is
   * sent away to calm them. */
  function altar(all) {
    if (own().age !== AGES.indexOf("altar") || turn() % SEASONS !== 2) return;
    const [loved, feared] = [1, -1].map((way) => all.filter((d) => (d.faith ?? 0) * way >= 0.5).length);
    if (loved > feared) {
      if (!m.waits()) feast(all); // trials: at the altar they sing after the answer
    } else if (feared) {
      const goat = against(all).find((c) => settled(c.o))?.o;
      if (!goat) return;
      const t = all.map((d) => tieTo(d, goat)).find((t) => t?.worth <= RIVAL);
      record("offering", goat, null, { because: t.n, many: feared });
      // They think that they have paid.
      for (const d of all)
        if ((d.faith ?? 0) < 0) m.judge(d, 0.5, { what: "paid", family: goat.family, life: goat.life });
      m.leave(goat, "offering");
    }
  }
  function feast(all = here().filter(settled)) {
    const homes = Map.groupBy(all, (d) => d.home);
    for (const d of all) {
      const mate = homes.get(d.home).find((o) => o !== d && worthOf(d, o) < DEAR);
      if (mate) feel(d, mate, WORTH.feast, "feast");
    }
    record("feast", null, null, { many: all.filter((d) => (d.faith ?? 0) >= 0.5).length });
  }
  function ages(all) {
    const next = goal(m);
    if (!next || next.waits > 0 || next.have < next.need) return;
    const age = own().age + 1;
    const both = [1, -1].map((way) => all.filter((d) => (d.faith ?? 0) * way >= 0.5).length);
    const road = both[0] + both[1] === 0 ? null : both[0] >= both[1] ? "loved" : "feared";
    set({ age, since: now(), road });
    record("age", null, null, { age: AGES[age], road });
    if (age !== 1) return;
    // A third with a friend is enough to put everything together. Who has none keeps it.
    const friends = all.filter((d) => d.ties?.some((t) => t.worth >= FRIEND)).length;
    for (const d of all) d.has = 2;
    settle(all, friends * 3 >= all.length ? "band" : "own", { many: friends, cause: "friends" });
  }
  /** What each season does to them, after it has begun. */
  function season() {
    const all = here().filter(settled);
    for (const d of m.state.dwellers) {
      if (!d.ties?.length) continue;
      const left = d.ties.map((t) => ({ ...t, worth: t.worth * TIE_FADES }));
      d.ties = left.filter((t) => Math.abs(t.worth) >= THIN && m.state.dwellers[t.who]?.state !== "dead");
    }
    for (const d of all) look(d, all);
    pay(all);
    judgement(all);
    pushes(all);
    altar(all);
    const left = all.filter(settled);
    choose(left);
    ages(left);
  }

  // --- Lives ---

  /** Someone is born from someone: they are each other's. */
  function born(child, parent) {
    feel(child, parent, WORTH.kin, "kin");
    feel(parent, child, WORTH.kin, "kin");
  }
  const passed = (t) => ({ ...t, worth: t.worth * TOLD, root: t.worth < 0 ? "heir" : t.root });
  /** A new life in the same family: half of what was between them and the others passes on. */
  function heir(d) {
    d.ties = d.ties?.map(passed);
    Object.assign(d, { aim: null, mark: null, favours: undefined, gave: false });
    for (const o of m.state.dwellers) {
      if (!o.ties?.some((t) => t.who === d.family)) continue;
      o.ties = o.ties.map((t) => (t.who === d.family ? { ...t, ...passed(t), life: d.life } : t));
    }
  }
  return {
    act,
    arrive,
    favour,
    wrath,
    shut,
    held,
    canMark,
    mark,
    toil,
    brings,
    bare,
    season,
    born,
    heir,
    record,
    amend,
    feel,
    feast,
    envies,
    store: (by) => set({ store: own().store + by }),
  };
}
/** The most of a house that someone gets nearer to in a season. */
const BEDMATES = 2;
