// The valley lives by itself: whoever is afraid sets out alone when there is a room under a roof where the fear is. The
// player builds on the ground and drags the clouds, and can also take people in the hand, comfort them, burn them or drop
// rocks on them. What a soul feels about it is what the kernel says: who sees a death nearby is frightened as by
// a storm, in that place, and who comes out of a fire takes the blow of the trauma experiment. Who lives in peace makes others want to come,
// and they come when there is a house and food. They also go out to gather, and the rain can find them there. Every change
// makes a new state, so `save` and `load` cost nothing.
import { APPLE_TREE, BRAMBLES, FLOWERS, THORNS } from "../places.js";
import { cast } from "../village/cast.js";
import { fearOf as fearIn } from "../village/fear.js";
import { between, luck } from "../village/luck.js";
import { past } from "../village/past.js";
import { FAMILIES, HUNGRY, OLD_AGE, ROAD, TIME_HERE } from "../village/rules.js";
import { bonds } from "./bonds.js";
import { broken } from "./check.js";
import { BEAT, flies, flow, rests } from "./flow.js";
import { copied, effort, found, mean, slowness, strong } from "./genes.js";
import { newName, nextName, withNames } from "./lines.js";
import { guide, island, SIZE } from "./map.js";
import { abed, routine } from "./routine.js";
import {
  ABLAZE,
  AGAIN,
  AGES,
  ANSWERED,
  AWAY,
  BASKET,
  BASKETS,
  BEDS,
  BLOOM,
  BREAD,
  BUD,
  BURNS,
  CALM_SEED,
  CARE_AGAIN,
  CATCH,
  CHOSEN,
  CIRCLE,
  CIRCLES,
  CLAWS,
  COMING,
  COST,
  CROWD,
  DAWN,
  DEEDS,
  DEVOUT,
  DIVE,
  DODGE,
  DRINKS,
  DRY,
  DRY_OUT,
  DUSK,
  EATS,
  ENDURES,
  FADES,
  FAITH,
  FEET_DODGE,
  FIRST,
  FIRST_SEEDS,
  FLIGHT,
  GIFT,
  GIVEN,
  GIVES,
  GOOD_NAME,
  GREEN,
  HARVEST,
  HATE_WILTS,
  HEAT,
  HIDE,
  HOUR,
  LATER,
  LEAN,
  LEAVES,
  LEE,
  LIFE,
  LISTEN,
  LOAF,
  LOOKS,
  MORE_BLOOM,
  MORE_CROWS,
  MOST_CROWS,
  MOST_STONES,
  MOST_WANT,
  MOVED,
  MOVES_IN,
  OFFER,
  OLD_FOR,
  PANIC,
  PEACE_SEEDS,
  PEEK,
  PLENTY,
  PLUMES,
  QUICK,
  RAIN,
  RANK_SEEDS,
  RANKS,
  REACH,
  REST,
  REST_BUD,
  RICH,
  RIPE,
  RIVAL,
  ROOMS,
  RUNS_OFF,
  SAIL,
  SCAR,
  SEASON,
  SEASON_SEEDS,
  SEASONS,
  SEATS,
  SEEN,
  SEEN_DEEDS,
  SIGHT,
  SMOKE,
  SOOTHE,
  SOW,
  SPREAD,
  STEP,
  STEP_OFF,
  STORM,
  TALK,
  TEMPTED,
  TOLD,
  TRIP,
  TRUSTS,
  WARY,
  WAX_BURNS,
  WIDE,
  WILTS,
  YEAR,
} from "./rules.js";
import { fading, hears, mends, most, fades as scarFades, scarred, told } from "./scars.js";
import { lightOf } from "./sign.js";
import { society, societyOf, tieTo } from "./society.js";
import { culture, VERSE } from "./song.js";
import { trials } from "./trials.js";

export const SIDES = [BRAMBLES, THORNS];
/** Here someone can also fear the middle of the valley, which for a soul is the place with the flowers. */
const fearOf = (soul, world) => fearIn(soul, world, (place) => place !== APPLE_TREE);
const far = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

/** The clouds of a year. `id` is the first number that no cloud has had. */
function weather(seed, year, id) {
  const named = year ? [year] : [];
  const clouds = SIDES.flatMap((side) => {
    const roll = luck(seed, "cloud", side, ...named);
    const own = [];
    for (let from = between(year ? LATER : FIRST, roll); from + RAIN[1] < YEAR; ) {
      const to = from + between(RAIN, roll);
      const field = island(seed).fields[side];
      own.push({ ...field[between([0, field.length - 1], roll)], from, to, wide: WIDE, moved: 0 });
      from = to + between(DRY, roll);
    }
    return own;
  });
  clouds.sort((a, b) => a.from - b.from);
  if (year) {
    const late = clouds.filter((c) => c.from > SEASON);
    Object.assign(late[between([0, late.length - 1], luck(seed, "storm", year))], { wide: STORM, storm: true });
  }
  const start = year * YEAR;
  return clouds.map((c, i) => ({ id: id + i, ...c, from: c.from + start, to: c.to + start }));
}

const lifespan = (seed, family, life) => between(LIFE, luck(seed, "life", family, life));
/** Is this one on fire? */
export const isLit = (d) => (d.fire ?? null) !== null;
export const isOld = (d, now) => d.ends !== null && d.ends - now <= OLD_FOR;

/** One family, ready for the first second. It lives their past, which takes a while. */
export function settle(soul, seed, family) {
  // The village only has twelve families. Who comes later has lived in another one.
  if (family >= FAMILIES) {
    const other = settle(soul, seed + 7919 * Math.floor(family / FAMILIES), family % FAMILIES);
    return { ...other, family };
  }
  const roll = luck(seed, "time", family);
  const when = ROAD[family - (FAMILIES - ROAD.length)];
  const comes = when ? between(when, roll) : 0;
  const ends = cast(seed)[family].old
    ? Math.max(between(OLD_AGE, roll), comes ? comes + TIME_HERE : 0)
    : comes + lifespan(seed, family, 1);
  const world = past(soul, seed, family);
  const fears = fearOf(soul, world);
  const state = comes ? "coming" : "home";
  return {
    family,
    life: 1,
    genes: found(seed, family),
    world,
    fears,
    side: fears?.place,
    state,
    /** The house where they live, or null for the apple tree. */
    home: null,
    roof: null,
    path: [],
    step: 0,
    wait: 0,
    comes,
    ends,
  };
}

/** The mill and the boat, as they were found. `left` is when the boat last set out. */
const ruins = ({ mill, boat }) => [
  { kind: "mill", ...mill, at: 0, fixed: false, on: true },
  { kind: "boat", ...boat, at: 0, fixed: false, left: null },
];

/** The valley at its first second. It can be shared by many matches of the same seed. */
export function first(
  soul,
  seed,
  dwellers = Array.from({ length: FAMILIES }, (_, family) => settle(soul, seed, family)),
) {
  return {
    now: 0,
    seeds: FIRST_SEEDS,
    calm: 0,
    dwellers,
    /** Seeds that came and that were used this year. */
    earned: 0,
    spent: 0,
    /** How many of the RANKS the valley has had. */
    rank: 0,
    clouds: weather(seed, 0, 0),
    /** How long people have lived on bread since the last seed that the mill ground. */
    bread: 0,
    /** Tiles that burn: { x, y, at }. And the marks that stay: { x, y, kind: "burnt" | "rock", at }. */
    fires: [],
    marks: [],
    /** What the player did to the ground and still waits to show its other face: { id, what: "fire", side, tiles, from, until }
     * is ground that is rich between `from` and `until`, and { id, what: "rock", x, y } a stone that shelters. `shown`: it
     * has. And the last season when each other deed turned. */
    deeds: [],
    turns: {},
    /** Crows in the sky: { id, at, prey, dive, gone, x, y }. */
    crows: [],
    /** Does the golden fruit hang on the apple tree? */
    fruit: false,
    /** How far the flower of the apple tree is open, from 0 to 1, when its golden season ends, and how many there were. */
    bloom: 0,
    golden: null,
    goldens: 0,
    /** Everything on the ground: { id, kind: "roof" | "tree" | "road" | "house" | "mill" | "boat", x, y, at, ...its own }.
     * The `id` is the place in this list, and nothing leaves it: what is destroyed becomes "gone". */
    things: [
      ...island(seed).stones.map((p) => ({ kind: "roof", ...p, at: 0, rooms: 1, stone: true })),
      ...ruins(island(seed)),
    ].map((t, id) => ({ id, ...t })),
    /** What happened this year, each with its number `n`, and what each year before it came to. */
    facts: [],
    told: 0,
    years: [],
  };
}

/** A valley saved with the rules 4 to 8, before the mill and the boat, the powers, the bodies or the golden season, gets them now. So does one of the rules 8, before
 * a deed could turn. What stands in their place is paid back. */
export function renew(state, seed) {
  const none = { fires: [], marks: [], deeds: [], turns: {}, crows: [] };
  const late = { ...none, bread: 0, fruit: false, bloom: 0, golden: null, goldens: 0 };
  // Who was saved before bodies could change has the one they would have had.
  state = { ...state, dwellers: withNames(state.dwellers.map((d) => ({ genes: found(seed, d.family), ...d }))) };
  if (state.things.some((t) => t.kind === "mill")) return { ...late, ...state };
  let { things, seeds, dwellers } = state;
  for (const ruin of ruins(island(seed))) {
    const old = things.find((t) => t.x === ruin.x && t.y === ruin.y);
    const id = old?.id ?? things.length;
    if (old) seeds += COST[old.kind === "road" && ruin.kind === "boat" ? "bridge" : old.kind];
    things = things.toSpliced(id, 1, { id, ...ruin });
    dwellers = dwellers.map((d) => (old && d.home === id ? { ...d, home: null } : d));
  }
  return { ...late, ...state, things, seeds, dwellers };
}

/** trials: from which age on some of them can be built. */
const FROM = { pantry: "houses", altar: "altar" };
/** What the player can build, and do. */
const BUILDS = ["roof", "tree", "road", "house", "pantry", "altar"];
const POWERS = ["rock", "fire", "care", "sow", "mark", "sign"];
/** scars: the deeds of the hand that mend what it did, for whoever they were done to. */
const MENDERS = ["care", "saved", "roof", "answered"];

/** The same valley, where everyone has a name. */
function called(state) {
  const dwellers = withNames(state.dwellers);
  return dwellers === state.dwellers ? state : { ...state, dwellers };
}

/** Up to 1 January 2027 an empty place was written with the time when the house there was built. It happened right after
 * what comes before it in the chronicle. */
function dated(state) {
  const all = state.society?.chronicle ?? [];
  const wrong = (e, i) => e.what === "empty place" && i > 0 && e.at < all[i - 1].at;
  if (!all.some(wrong)) return state;
  const chronicle = [];
  for (const [i, e] of all.entries()) chronicle.push(wrong(e, i) ? { ...e, at: chronicle[i - 1].at } : e);
  return { ...state, society: { ...state.society, chronicle } };
}

export function begin(soul, seed, { start = first(soul, seed), fate = 0 } = {}) {
  let state = called(start);
  const map = island(seed);
  const ways = guide(map);
  const tell = (fact) => {
    state.facts = [...state.facts, { n: state.told, at: state.now, ...fact }];
    state.told += 1;
  };
  const gain = (seeds) => {
    state.seeds += seeds;
    state.earned += seeds;
  };
  const note = (what, d, more) => tell({ what, family: d.family, life: d.life, ...more });
  /** An old deed shows its other face: `good` is what it became. Those of a place say it once, and the others once a season. */
  const turned = (deed, good, more = {}) => {
    const key = `${deed} ${good}`;
    if (state.turns[key] === turn()) return;
    state.turns = { ...state.turns, [key]: turn() };
    tell({ what: "turned", deed, good, ...more });
  };
  const shows = (old, more) => {
    if (old.shown) return;
    state.deeds = state.deeds.map((t) => (t.id === old.id ? { ...t, shown: true } : t));
    tell({ what: "turned", deed: old.what, good: true, ...more });
  };
  /** The stone that shelters a place, if there is one. */
  const lee = (p) => state.deeds.find((t) => t.what === "rock" && far(t, p) <= LEE);
  /** The old fire that made a tile rich. */
  const rich = (p) =>
    state.deeds.find(
      (t) => t.what === "fire" && t.from <= state.now && t.tiles.some((q) => q.x === p.x && q.y === p.y),
    );
  const unstone = (x, y) => {
    if (state.deeds.some((t) => t.what === "rock" && t.x === x && t.y === y))
      state.deeds = state.deeds.filter((t) => t.what !== "rock" || t.x !== x || t.y !== y);
  };
  const rains = (c, at = state.now) => c.from <= at && at < c.to;
  /** The number of this season, from the first one of all. */
  const turn = () => Math.floor(state.now / SEASON);
  const wet = (p) => state.clouds.some((c) => rains(c) && far(c, p) <= c.wide);
  const isHere = (d) => d.world !== null && d.state !== "dead" && d.state !== "coming";
  const atHome = (x, y) => Math.abs(x - map.home.x) <= 1 && Math.abs(y - map.home.y) <= 1;
  const roofOf = (d) => state.things.find((t) => t.id === d.roof);
  const guests = (roof) => state.dwellers.filter((d) => d.roof === roof.id).length;
  const homeOf = (d) => (d.home === null ? map.home : state.things.find((t) => t.id === d.home));
  const residents = (house) => state.dwellers.filter((d) => d.home === house.id && d.state !== "dead").length;
  /** How many more people want to live here: nobody at first, and more as more people lose their fear. */
  const wants = () => {
    const [here, calm] = [people(state).length, calmOf(state)];
    // An empty valley has no bad name.
    if (!here) return 1;
    if (asks.of.winter.shunned()) return 0; // trials: some left it hungry
    return calm / here < GOOD_NAME ? 0 : Math.min(MOST_WANT, 1 + Math.floor(calm / 3));
  };
  /** Who moved from the apple tree to a house left a place there, and someone can come to it. */
  const beds = () =>
    state.things.reduce((sum, t) => sum + (t.kind === "house" ? BEDS - residents(t) : 0), state.places ?? 0);
  /** The id of a house for someone new, or null for a place under the apple tree, which is taken. */
  function bed() {
    const house = state.things.find((t) => t.kind === "house" && residents(t) < BEDS);
    if (!house) state.places -= 1;
    return house?.id ?? null;
  }
  const only = (kind) => state.things.find((t) => t.kind === kind);
  const grinds = () => {
    const mill = only("mill");
    return mill.fixed && mill.on && state.seeds > 0;
  };
  const living = () => state.dwellers.filter((d) => d.state !== "dead").length;
  /** How many people there is food for. */
  const food = () => CROWD + (grinds() ? BREAD : 0);
  /** How many people could come now. */
  const room = () => (wants() ? Math.min(beds(), food() - living()) : 0);
  const change = (id, more) => {
    state.things = state.things.map((t) => (t.id === id ? { ...t, ...more } : t));
  };
  const at = (x, y) => state.things.find((t) => t.x === x && t.y === y) ?? null;
  /** In the ground, or behind their own door. */
  const buried = (d) => d.state === "hiding" && !d.path.length;
  /** Still there, and looking if it is safe to come out. */
  const peeking = (d) => d.state === "hiding" && (d.peeks ?? null) !== null;
  /** Where someone is now, as a tile. */
  const where = (d) => {
    if (d.path.length) return d.path[d.step - 1] ?? d.from;
    // routine: "out" is where their day took them, and they stand there
    if (d.state === "out") return { x: d.day.x, y: d.day.y };
    return d.state === "inside" ? roofOf(d) : d.state === "hiding" ? d.lair : homeOf(d);
  };

  /** Someone changes their mind about the player, and keeps the deed that did it. */
  function judge(d, by, deed, heals = true) {
    const was = belief(d);
    // scars: only what the hand does for them mends it, not what they see or hear.
    const mended = heals && by >= 0 && MENDERS.includes(deed?.what) ? mends(d, turn()) : null;
    if (mended) {
      // Who forgives has nothing against the hand any more.
      d.faith = Math.max(0, d.faith ?? 0);
      note("forgave you", d, { of: mended.family, ofLife: mended.life, many: mended.many, told: mended.told });
    }
    // Who hates is slow to believe in a kind hand.
    let more = by > 0 && was === "hates" ? by / 2 : by;
    // A good deed tells less to who already believes. Who learned to live without the hand trusts it, and does not kneel.
    if (by > 0 && d.faith > 0 && (d.alone || deed?.what !== "told"))
      more *= Math.max(0, 1 - d.faith / (d.alone ? DEVOUT : FAITH));
    d.faith = Math.max(-FAITH, Math.min(Math.max(d.faith ?? 0, most(d)), (d.faith ?? 0) + more)); // scars
    if (deed) d.deed = deed;
    const now = belief(d);
    if (now !== was && (now === "hates" || now === "worships")) note("belief", d, { now });
  }
  /** Who is awake near a place, and can see what is done there. */
  const watching = (p) =>
    state.dwellers.filter(
      (d) =>
        isHere(d) &&
        !isLit(d) &&
        (!buried(d) || peeking(d)) &&
        !abed(d) && // routine: behind their own door, asleep
        far(where(d), p) <= SIGHT &&
        soul.look(d.world).activity !== "sleeping",
    );
  const seenBy = (p, deed, but, part = 1) => {
    for (const d of watching(p))
      if (d !== but) judge(d, SEEN_DEEDS[deed] * part, { what: `saw ${deed}`, family: but?.family, life: but?.life });
  };
  /** They run from a place: to their own house if they have one, or else away from it and into the ground. Is there
   * somewhere to go? */
  function hide(d, p) {
    if (d.state === "dead" || d.state === "leaving" || d.state === "inside" || isLit(d)) return false;
    // Who was only looking goes back in, unless it is this very place that is not safe.
    if (buried(d) && far(d.lair, p) > 0 && !burns(d.lair.x, d.lair.y)) {
      bury(d);
      return true;
    }
    const from = where(d);
    const house = d.home === null ? null : homeOf(d);
    const lair = house && !burns(house.x, house.y) ? house : hole(d, from, p);
    if (!lair) return false;
    d.lair = { x: lair.x, y: lair.y };
    d.hides = state.now + HIDE;
    walk(d, "hiding", from, d.lair, null);
    return true;
  }
  /** Open ground to hide in, far from a place and not too far to run. */
  function hole(d, from, p) {
    const roll = luck(seed, "hide", d.family, state.now);
    const others = state.dwellers.filter((o) => o !== d && o.state === "hiding");
    const taken = new Set(others.map((o) => `${o.lair.x} ${o.lair.y}`));
    const open = (t) =>
      map.ground(t.x, t.y) && !map.water(t.x, t.y) && !at(t.x, t.y) && !atHome(t.x, t.y) && !burns(t.x, t.y);
    const [least, most] = FLIGHT;
    return tiles
      .filter((t) => far(t, from) >= least && far(t, from) <= most && open(t) && !taken.has(`${t.x} ${t.y}`))
      .map((t) => ({ t, far: far(t, p) + roll() * 4 - far(t, from) * 0.5 }))
      .sort((a, b) => b.far - a.far)
      .slice(0, 12)
      .find(({ t }) => ways.way(state.things, from, t))?.t;
  }
  /** Now they are out of sight. A seed lacks nothing in the ground: for the soul it is as good as home. */
  function bury(d) {
    Object.assign(d, {
      path: [],
      step: 0,
      hides: state.now + HIDE,
      peeks: null,
      world: soul.carry(d.world, APPLE_TREE),
    });
  }
  /** Their hiding place is not one any more: whoever is in it, or runs to it, looks for another one. */
  function flush(p) {
    for (const d of state.dwellers) {
      if (d.state !== "hiding" || isLit(d) || far(d.lair, p) > 0) continue;
      if (!hide(d, p)) walk(d, "back", where(d), homeOf(d), null);
    }
  }
  /** Something burns or falls there. It hurt nobody yet, and nobody stays to see who is next. */
  function warn(p, but = []) {
    for (const d of watching(p)) {
      if (but.includes(d)) continue;
      judge(d, SEEN_DEEDS.near, { what: "saw near" });
      hide(d, p);
    }
  }

  /** A strong shell breaks in the place of its owner, once in a life. */
  function shields(d) {
    if (!strong(d.genes, "shell") || d.cracked) return false;
    d.cracked = true;
    note("cracked", d);
    return true;
  }
  /** Someone dies before their time. `by` is true when it was the player. */
  function lose(d, cause, by, more) {
    note("lost", d, { left: d.fears?.left ?? 0, cause, ...(by && { by }), ...more });
    if (by) wilt("kill");
    // Who died by the hand, for the day when the valley says goodbye to it.
    if (by) state.fallen = [...(state.fallen ?? []), { family: d.family, life: d.life, at: state.now }];
    asks.of.altar.dies(d, cause); // trials
    asks.of.revolt.dies(d, by);
    if (by) folk.wrath(d); // society
    // A murder has its own line, and who was old or left is not a loss of this kind.
    if (cause === "left" && d.goes === "knows") folk.record("gone", d, null, { cause: "knows" });
    if (!["left", "murdered"].includes(cause)) folk.record("died", d, null, { cause, by, starved: more?.starved });
    takeBack(d);
    Object.assign(d, {
      state: "dead",
      cause,
      asks: null,
      peeks: null,
      world: null,
      roof: null,
      path: [],
      ends: null,
      fire: null,
    });
  }
  /** Who was hurt by the player runs home, and no seeds come when that fear is gone. */
  function wrong(d) {
    if (soul.look(d.world).dead) return lose(d, soul.look(d.world).cause, true);
    d.fears = fearOf(soul, d.world);
    d.side = d.fears?.place ?? d.side;
    d.wronged = true;
    // Who has decided to go still goes.
    if (d.state === "leaving") return;
    // Who ate the fruit knows who did this, and does not stay.
    if (d.knows) return leave(d, "knows");
    if (d.path.length || d.state === "inside" || d.state === "out") walk(d, "back", where(d), homeOf(d), null); // routine: out
  }
  /** Someone goes out of the garden by the gate, and does not come back. `why`: they know what the player did ("knows"),
   * "hunger", or the village wants it: "exile", "pushed", "offering". */
  function leave(d, why) {
    if (d.state === "leaving") return;
    const from = where(d);
    if (!reaches(from, map.gate)) return;
    Object.assign(d, { roof: null, home: null, goes: why });
    note("leaves", d, { why });
    walk(d, "leaving", from, map.gate, null);
  }
  /** A blow in a place, for someone who may be in another one. */
  function strike(d, p, blow) {
    scarred(d, "hurt");
    judge(d, DEEDS.hurt, { what: "hurt" });
    wilt("hurt");
    scared(d, p, blow);
  }
  function scared(d, p, blow) {
    const { place } = soul.look(d.world);
    const there = map.side(p.x, p.y) ?? FLOWERS;
    d.world = soul.carry(blow(soul.carry(d.world, there)), place);
    wrong(d);
  }
  /** `by`: the player did it. Nobody blames the player for a crow. */
  function witness(p, by = true, ...victims) {
    const [victim] = victims;
    const near = by ? watching(p) : watching(p).filter((d) => far(where(d), p) <= CLAWS);
    for (const d of near) {
      (by ? scared : suffer)(d, p, soul.scare);
      if (by && d.state !== "dead") {
        scarred(d, "kill", victim);
        judge(d, SEEN_DEEDS.kill, { what: "saw kill", family: victim?.family, life: victim?.life });
      }
      hide(d, p);
    }
    if (near.length) tell({ what: "saw", families: near.map((d) => d.family), x: p.x, y: p.y, ...(by && { by }) });
    if (by) for (const o of victims) folk.amend("died", o, { seen: near.length });
  }
  /** Destroy what stands on a tile. Roads, bridges and the old stone roofs resist. */
  function wreck(t) {
    if (!t || t.stone || t.kind === "road" || t.fixed === false) return false;
    if (t.kind === "mill" || t.kind === "boat")
      change(t.id, { fixed: false, ...(t.kind === "boat" && { left: null }) });
    else {
      const homeless = state.dwellers.filter((d) => isHere(d) && (d.roof === t.id || d.home === t.id)).length;
      for (const d of state.dwellers) {
        if (d.roof === t.id && d.state !== "leaving") walk(d, "back", where(d), homeOf(d), null);
      }
      for (const d of state.dwellers) {
        if (d.home !== t.id) continue;
        // Who was on the way there goes on to the apple tree.
        const walks = d.path.length > 0 && !["going", "gathering", "hiding", "out"].includes(d.state);
        const from = walks ? where(d) : null;
        Object.assign(d, { home: null, lost: true });
        // Only the player breaks houses, with a rock or with a fire.
        if (isHere(d)) judge(d, DEEDS.home, { what: "home" });
        if (walks) walk(d, d.state, from, map.home, null);
      }
      change(t.id, { kind: "gone", x: -9, y: -9 });
      folk.record("wrecks", null, null, { kind: t.kind, many: homeless, by: "hand" });
      flush(t);
    }
    tell({ what: "wrecked", kind: t.kind });
    if (t.kind === "house") wilt("home");
    return true;
  }
  /** What is left on a tile. `broke`: something stood there. */
  function scar({ x, y }, kind, broke) {
    const mark = { x, y, kind, at: state.now, ...(broke && { broke }) };
    state.marks = [...state.marks.filter((k) => k.x !== x || k.y !== y), mark];
    unstone(x, y);
    if (kind !== "rock") return;
    const stones = [
      ...state.deeds.filter((t) => t.what === "rock"),
      { id: `rock ${state.now} ${x} ${y}`, what: kind, x, y },
    ];
    // The oldest one sinks in the ground.
    for (const old of stones.slice(0, -MOST_STONES)) {
      state.marks = state.marks.filter((k) => k.x !== old.x || k.y !== old.y);
      unstone(old.x, old.y);
    }
    state.deeds = [...state.deeds, stones.at(-1)];
  }
  /** A tile that has burned rests, and then it is rich. The whole fire is one deed. */
  function rest({ x, y, of }) {
    const side = map.side(x, y);
    if (side === null) return;
    const id = `fire ${of}`;
    const old = state.deeds.find((t) => t.id === id) ?? { id, what: "fire", side, tiles: [] };
    const from = state.now + SCAR;
    const deed = { ...old, tiles: [...old.tiles, { x, y }], from, until: from + GREEN };
    // The same ground is not rich twice.
    const others = state.deeds
      .filter((t) => t.id !== id)
      .map((t) => (t.what === "fire" ? { ...t, tiles: t.tiles.filter((q) => q.x !== x || q.y !== y) } : t));
    state.deeds = [...others, deed];
  }
  /** Who is on a tile: on the way, under its roof, or at the house there. */
  const on = (p) =>
    state.dwellers.filter((d) => isHere(d) && !(d.state === "home" && d.home === null) && far(where(d), p) === 0);
  const burns = (x, y) => state.fires.some((f) => f.x === x && f.y === y);
  const marked = (x, y) => state.marks.some((f) => f.kind === "burnt" && f.x === x && f.y === y);
  const catches = (x, y) => map.ground(x, y) && !map.water(x, y) && !atHome(x, y) && !burns(x, y) && !wet({ x, y });

  function fire() {
    const { now } = state;
    const fades = (k) => now - k.at >= SCAR && !(k.kind === "rock" && lee(k));
    if (state.marks.some(fades)) state.marks = state.marks.filter((k) => !fades(k));
    const spent = (t) => t.what === "fire" && (now >= t.until || !t.tiles.length);
    if (state.deeds.some(spent)) state.deeds = state.deeds.filter((t) => !spent(t));
    if (state.fires.length) {
      const over = state.fires.filter((f) => wet(f) || now - f.at >= BURNS);
      const lit = state.fires.filter((f) => !over.includes(f));
      const more = [];
      for (const f of lit) {
        if (now === f.at || (now - f.at) % CATCH) continue;
        const roll = luck(seed, "fire", f.x, f.y, now);
        for (const [dx, dy] of [
          [1, 0],
          [0, 1],
          [-1, 0],
          [0, -1],
        ]) {
          const [x, y] = [f.x + dx, f.y + dy];
          const side = map.side(x, y);
          const chance = side === BRAMBLES ? SPREAD.brambles : side === THORNS ? SPREAD.thorns : SPREAD.middle;
          if (roll() >= chance || !catches(x, y) || marked(x, y) || more.some((m) => m.x === x && m.y === y)) continue;
          more.push({ x, y, at: now, of: f.of });
        }
      }
      // Who asked for this rain, and the player brought it.
      for (const f of over)
        if (state.clouds.some((c) => c.moved && rains(c) && far(c, f) <= c.wide))
          for (const d of asking("rain", (o) => !o.asks.side && far(f, where(o)) <= HEAT)) answer(d);
      // The rain saves what was burning.
      for (const f of over) {
        scar(f, "burnt", !wet(f) && wreck(at(f.x, f.y)));
        rest(f);
      }
      state.fires = [...lit, ...more];
      for (const f of state.fires)
        for (const d of on(f)) {
          // Who is awake runs out of a hole or a house that burns.
          const wakes = (buried(d) || d.state === "home") && !isLit(d) && soul.look(d.world).activity !== "sleeping";
          if (wakes && hide(d, f)) continue;
          if (now - f.at >= SMOKE) d.fire ??= now;
        }
    }
    for (const d of state.dwellers) {
      if (!isHere(d) || !isLit(d)) continue;
      const p = where(d);
      if (wet(p) || map.water(p.x, p.y)) {
        d.fire = null;
        strike(d, p, soul.hurt);
        // While they burned, someone may have built on their hole.
        if (buried(d) && at(d.lair.x, d.lair.y) && at(d.lair.x, d.lair.y).id !== d.home) flush(d.lair);
      } else if (now - d.fire >= ABLAZE * (1 - WAX_BURNS * d.genes.wax)) {
        lose(d, "burned", true);
        witness(p, true, d);
      }
    }
  }
  /** Change the people of a new state, so that the one before stays as it was. */
  const act = (change_) => {
    state = { ...state, dwellers: state.dwellers.map((d) => ({ ...d })) };
    return change_();
  };

  /** In a full valley nobody can bud, and the same soul takes the body of who has been ready for it the longest. */
  function mould(d) {
    const ready = state.dwellers.filter((o) => o !== d && isHere(o) && (o.ripe ?? 0) >= BUD * effort(o.genes));
    const from = ready.sort((a, b) => b.ripe - a.ripe || a.family - b.family)[0] ?? d;
    from.ripe = 0;
    return copied(from.genes, luck(seed, "copy", d.family, d.life), from.knows);
  }
  function pass(d) {
    note("died", d, { left: d.fears?.left ?? 0 });
    takeBack(d);
    lives(d, d.world);
    note("born", d, { left: d.fears?.left ?? 0 });
  }
  /** The next life of a soul, in the same family. */
  function lives(d, before) {
    const world = soul.carry(soul.next_life(before), APPLE_TREE);
    const fears = fearOf(soul, world);
    const side = fears?.place ?? d.side;
    Object.assign(d, {
      life: d.life + 1,
      world,
      fears,
      side,
      state: "home",
      roof: null,
      path: [],
      fire: null,
      asks: null,
      peeks: null,
      wronged: Boolean(d.wronged && fears),
      genes: mould(d),
      cracked: false,
      ripe: 0,
      given: 0,
      waits: false,
      soothed: undefined,
      cared: undefined,
      answered: undefined,
      unfed: 0,
      faith: (d.faith ?? 0) * TOLD,
      deed: d.faith ? { what: "told" } : undefined,
      scar: told(d),
      names: [...d.names, nextName(state.dwellers, d.names.at(-1).line)],
    });
    folk.heir(d); // society
    days.heir(d); // routine
    d.ends = state.now + lifespan(seed, d.family, d.life);
  }

  /** They stand where they can be found: at home, or where their day took them. */
  const still = (d) => d.state === "home" || (d.state === "out" && !d.path.length);
  const reaches = (from, to) => ways.cost(state.things, from, to) !== Infinity;
  function walk(d, name, from, to, roof) {
    // Who was hungry at home finds something on the way.
    if (soul.look(d.world).place === FLOWERS && d.fears?.place !== FLOWERS) d.world = soul.carry(d.world, APPLE_TREE);
    const path = ways.way(state.things, from, to);
    // Nobody sets out for where no way goes.
    if (!path) return;
    Object.assign(d, { state: name, roof, peeks: null, from: { x: from.x, y: from.y }, path, step: 0 });
    d.wait = path.length ? pace(from, path[0], d) : 1;
    // Already there: nobody would take the step that ends the way.
    if (path.length) return;
    if (name === "hiding") return bury(d);
    if (name === "leaving") lose(d, "left");
    else Object.assign(d, { state: "home", roof: null, world: soul.carry(d.world, APPLE_TREE) });
  }
  /** Cork crosses a ford as if it was grass. */
  const pace = (a, b, d) => {
    const ford = strong(d.genes, "cork") && map.water(b.x, b.y) === 2 && at(b.x, b.y)?.kind !== "road";
    return Math.max(
      1,
      Math.round(
        (ford ? STEP.grass : ways.pace(state.things, a, b)) * slowness(d.genes) * (d.state === "hiding" ? PANIC : 1),
      ),
    );
  };

  function move(d) {
    if (--d.wait > 0) return;
    if (d.step < d.path.length && days.holds(d, d.path[d.step])) return; // routine: they wait for the rain to end
    d.step += 1;
    if (d.step < d.path.length) {
      d.wait = pace(where(d), d.path[d.step], d);
      return;
    }
    if (d.state === "leaving") return lose(d, "left");
    if (d.state === "hiding") return bury(d);
    if (d.state === "seeking") return folk.arrive(d); // society
    if (d.state === "out") return days.arrive(d); // routine
    if (d.state === "gathering") {
      d.rich = reap(d.path.at(-1));
      // The rain may have found them on the way: then there is nothing to bring back.
      walk(d, d.fears ? "back" : "bringing", d.path.at(-1), homeOf(d), null);
      return;
    }
    // Who hates the player keeps what they found.
    if (d.state === "bringing" && !d.fears && belief(d) !== "hates")
      gain(HARVEST * (strong(d.genes, "shoot") ? 2 : 1) * (d.rich ? RICH : 1) * (state.golden === null ? 1 : PLENTY));
    if (d.state === "bringing") folk.brings(d, (strong(d.genes, "shoot") ? 2 : 1) * (d.rich ? RICH : 1)); // society
    if (d.state === "bringing" && !d.fears) days.brings(d); // routine
    const arrives = d.state === "going";
    d.path = [];
    d.state = arrives ? "inside" : "home";
    d.moving = undefined;
    d.world = soul.carry(d.world, arrives ? d.side : APPLE_TREE);
  }

  /** What burnt ground gives is for the first who finds it: someone who gathers, or a tree. */
  function reap(p) {
    const old = rich(p);
    if (!old) return false;
    shows(old, { side: old.side });
    const left = (t) => t.tiles.filter((q) => q.x !== p.x || q.y !== p.y);
    state.deeds = state.deeds.map((t) => (t.id === old.id ? { ...t, tiles: left(t) } : t));
    return true;
  }

  /** Is there a cloud in the sky that will rain on a tile, or a crow? Only who ate the fruit looks up. */
  const threatened = (p) =>
    state.crows.some((c) => c.gone === null) ||
    state.clouds.some((c) => c.from - SEEN <= state.now && state.now < c.to && far(c, p) <= c.wide + 1);
  /** The fruit hangs over whoever lives by the apple tree. To eat it is their own will, as it is to go out. */
  function tempt(d) {
    if (!state.fruit || d.knows || d.home !== null || d.state !== "home") return;
    const view = soul.look(d.world);
    if (view.activity !== "awake" || luck(seed, "fruit", fate, d.family, state.now)() >= view.leaving * TEMPTED) return;
    state.fruit = false;
    d.knows = true;
    d.waits = false;
    d.world = soul.feed(d.world);
    note("ate", d);
  }
  /** Why someone does not want to live in a house, or null. Nobody lives with a rival, or takes a house from who they hate. */
  function shuns(d, house) {
    if (belief(d) === "hates") return "hate";
    if (residents(house) >= BEDS) return "full";
    return housemates(house).some((o) => (tieTo(d, o)?.worth ?? 0) <= RIVAL) ? "rival" : null;
  }
  const housemates = (house) => state.dwellers.filter((o) => o.home === house.id && o.state !== "dead");
  /** They live there from now on. Who lost a house under them has no place to leave: the apple tree only took them in. */
  function settles(d, house, asked) {
    if (!d.lost) state.places = (state.places ?? 0) + 1;
    Object.assign(d, { home: house.id, lost: undefined });
    state.moved = state.now;
    note("moved", d, { thing: house.id, ...(asked && { asked }) });
  }
  /** Who lives by the apple tree moves to a house with a free bed, one at a time: to where their friends live, or else to the
   * nearest. It is their own will, as it is to go out. Who lost their house does not think twice. */
  function moves(d) {
    if (d.home !== null || (state.now + d.family * 7) % LOOKS || state.now < (state.moved ?? -MOVED) + MOVED)
      return false;
    const free = state.things.filter(
      (t) => t.kind === "house" && !shuns(d, t) && !burns(t.x, t.y) && reaches(map.home, t),
    );
    if (!free.length) return false;
    const view = soul.look(d.world);
    if (view.activity !== "awake") return false;
    if (!d.lost && luck(seed, "moves", fate, d.family, state.now)() >= view.leaving * MOVES_IN) return false;
    const liked = (house) => housemates(house).reduce((sum, o) => sum + (tieTo(d, o)?.worth ?? 0), 0);
    const [house] = free.sort((a, b) => liked(b) - liked(a) || far(a, map.home) - far(b, map.home) || a.id - b.id);
    settles(d, house);
    walk(d, "back", map.home, house, null);
    // Who is beside it is already there.
    d.moving = d.state === "back" || undefined;
    return true;
  }
  /** Someone in peace, with a house, makes another one: the soul that the next life would have, and a copy of the body. */
  function bud(d, asked) {
    const family = state.dwellers.length;
    const world = soul.carry(soul.next_life(d.world), APPLE_TREE);
    const fears = fearOf(soul, world);
    Object.assign(d, { ripe: 0, bore: state.now });
    const child = {
      family,
      life: 1,
      names: [nextName(state.dwellers, d.names.at(-1).line)],
      genes: copied(d.genes, luck(seed, "bud", family), d.knows),
      parent: d.family,
      parentLife: d.life,
      // Who learned to live without the hand teaches it.
      ...(d.alone && { alone: true }),
      ...(asked && { asked: true }),
      faith: (d.faith ?? 0) * TOLD,
      ...(d.faith && { deed: { what: "told" } }),
      scar: told(d),
      knows: Boolean(d.knows),
      world,
      fears,
      side: fears?.place ?? d.side,
      wronged: Boolean(d.wronged && fears),
      state: "home",
      home: bed(),
      roof: null,
      path: [],
      step: 0,
      wait: 0,
      comes: state.now,
      ends: state.now + lifespan(seed, family, 1),
    };
    state.dwellers = [...state.dwellers, child];
    folk.born(child, d); // society
    links.born(child, d); // bonds
    note("bud", child, { left: fears?.left ?? 0, parent: d.family, parentLife: d.life, ...(asked && { asked }) });
    ranked();
  }
  /** The dew of an offer goes back to the player. */
  function takeBack(d) {
    if (!d.offer) return;
    d.offer = null;
    state.seeds += SOW;
  }
  /** Someone was offered dew to bud. It is their body: they answer when they are awake and at home, and nobody buds in fear,
   * hungry, or for who they hate. A yes needs a day at least as good as most. */
  function consider(d) {
    const view = soul.look(d.world);
    if (isLit(d) || view.activity === "sleeping") return;
    const no = d.fears ? "fear" : belief(d) === "hates" ? "hate" : view.satiety < HUNGRY ? "hunger" : null;
    const late = d.offer.left <= 0 ? "mood" : null;
    const why = no ?? (space() <= 0 ? "room" : late);
    if (why) {
      takeBack(d);
      note("refused", d, { power: "sow", why });
    } else if (d.state === "home" && view.pleasure >= view.habit) {
      d.offer = null;
      state.spent += SOW;
      bud(d, true);
    } else if (d.state === "home") d.offer = { left: d.offer.left - 1 };
  }
  const space = () => Math.min(beds(), food() - living());
  function ripen(d) {
    if (d.fears || d.home === null || (d.state !== "home" && d.state !== "out")) return; // routine: out
    d.ripe = (d.ripe ?? 0) + 1;
    const time = BUD * effort(d.genes) * (state.golden === null ? 1 : QUICK);
    if (d.ripe >= time && space() > 0) bud(d);
    else if (d.ripe >= time && d.ripe - 1 < time) links.crowded(d); // bonds
  }

  /** Is someone under the open sky? And is a crow able to take them there? It does not see who is beside a stone. */
  const open = (d) =>
    isHere(d) &&
    !isLit(d) &&
    (d.path.length > 0 || d.state === "out" || (d.state === "home" && d.home === null && !d.knows));
  const outside = (d) => open(d) && !lee(where(d));
  /** Crows eat seeds. They come at dusk, choose someone outside, the tallest shoot first, and come down. */
  function hunt() {
    const { now } = state;
    // flow: when they come back depends on what they ate, and on the noise
    const comes = now % SEASON === Math.floor(SEASON * DUSK) ? flies(state, Math.floor(now / SEASON) % SEASONS) : null;
    if (comes) {
      const many = Math.min(MOST_CROWS, 1 + Math.floor(now / YEAR / MORE_CROWS));
      const fresh = Array.from({ length: many }, (_, i) => ({
        id: now * 10 + i,
        at: now + i * 5,
        prey: null,
        dive: null,
        gone: null,
      }));
      state.crows = [...state.crows, ...fresh];
      tell({ what: "crows", many, ...(comes === "starved" && { starved: true }) }); // flow
    }
    if (!state.crows.length) return;
    state.crows = state.crows.filter((c) => c.gone === null || now - c.gone < LEAVES).map((c) => ({ ...c }));
    for (const c of state.crows) {
      if (c.gone !== null || now < c.at + CIRCLES) continue;
      // A new life in the same family is not who it came down for.
      const last = c.prey === null ? null : state.dwellers[c.prey];
      const prey = last && hunts(c, last) ? last : null;
      if (!prey) {
        const roll = luck(seed, "crow", fate, c.id);
        const seen = state.dwellers
          .filter((d) => open(d) && !state.crows.some((o) => o.prey === d.family && o.gone === null))
          .map((d) => ({ d, sees: d.genes.shoot + roll() * 2 }))
          .sort((a, b) => b.sees - a.sees);
        // Whoever it would have taken, and the stone hides.
        while (seen.length && !outside(seen[0].d)) {
          const { d } = seen.shift();
          shows(lee(where(d)), { family: d.family });
        }
        if (seen.length) Object.assign(c, { prey: seen[0].d.family, life: seen[0].d.life, dive: now, saved: false });
        else if (now >= c.at + CIRCLES * 3) c.gone = now;
        continue;
      }
      if (now - c.dive < DIVE) continue;
      c.gone = now;
      if (!open(prey)) continue;
      const p = { ...where(prey) };
      const stone = lee(p);
      if (stone) {
        shows(stone, { family: prey.family });
        continue;
      }
      const awake = soul.look(prey.world).activity !== "sleeping";
      const quick = DODGE + FEET_DODGE * prey.genes.feet;
      if (awake && luck(seed, "dodge", fate, c.id)() < quick) {
        note("dodged", prey);
        continue;
      }
      c.ate = true;
      Object.assign(c, { x: p.x, y: p.y });
      if (shields(prey)) suffer(prey, p, soul.hurt);
      else {
        lose(prey, "eaten");
        witness(p, false);
      }
    }
  }
  const hunts = (c, d) => c.gone === null && c.prey === d.family && (c.life ?? d.life) === d.life;
  /** The player kept them from a crow. Each dive is thanked for once. */
  function saved(d, from, crows = state.crows) {
    const dives = crows.filter((c) => hunts(c, d) && !c.saved);
    if (!dives.length) return;
    folk.record("rescued", d);
    state.crows = state.crows.map((c) => (dives.includes(c) ? { ...c, saved: true } : c));
    judge(d, DEEDS.saved, { what: "saved" });
    seenBy(from, "saved", d);
  }
  /** A blow that the player did not give. */
  function suffer(d, p, blow) {
    const { place } = soul.look(d.world);
    d.world = soul.carry(blow(soul.carry(d.world, map.side(p.x, p.y) ?? FLOWERS)), place);
    if (soul.look(d.world).dead) return lose(d, soul.look(d.world).cause);
    d.fears = fearOf(soul, d.world);
    d.side = d.fears?.place ?? d.side;
    if ((d.path.length || d.state === "out") && d.state !== "leaving") walk(d, "back", where(d), homeOf(d), null); // routine: out
  }

  /** Who is under a roof of a side. */
  const under = (side) =>
    state.dwellers.filter((d) => d.state === "inside" && map.side(roofOf(d).x, roofOf(d).y) === side);
  /** Whoever is home and afraid looks for the free room that is quickest to reach, and sets out when they feel like it. */
  function think(d) {
    const view = soul.look(d.world);
    if (view.activity !== "awake" || luck(seed, "will", fate, d.family, state.now)() >= view.leaving) return;
    const home = homeOf(d);
    const free = state.things
      .filter((t) => t.kind === "roof" && map.side(t.x, t.y) === d.side && guests(t) < t.rooms)
      .map((t) => ({ t, cost: ways.cost(state.things, home, t) }))
      .sort((a, b) => a.cost - b.cost || a.t.id - b.t.id)
      .map(({ t }) => t);
    const roof = free.find((t) => !wet(t));
    if (!free.length) folk.shut(d, under(d.side)); // society
    if (!roof || (d.knows && threatened(roof))) return;
    walk(d, "going", home, roof, roof.id);
    note("sets out", d, { side: d.side });
  }

  /** What someone eats is not always what the tree has. Who was given everything waits for an apple from the hand, and when it
   * does not come they are hungry, until they get up and eat. Who has no bread eats what the others leave. They are hungry
   * because there is nothing in the body: it is the kernel that says so. */
  const starves = (d) =>
    !d.fears && ((d.waits && state.now - d.soothed >= AWAY) || (d.unfed ?? 0) >= LEAN || folk.bare(d)); // society: bare
  function hunger(d) {
    if (!starves(d)) return;
    const view = soul.look(d.world);
    if (!d.waits && !folk.bare(d) && view.satiety < HUNGRY && state.dwellers.some((o) => o.asked && isHere(o)))
      turned("sow", false, { family: d.family });
    if (view.satiety >= EATS) return;
    d.world = soul.feed(d.world);
    if (!d.waits) return;
    Object.assign(d, { waits: false, given: 0, alone: true });
    turned("care", true, { family: d.family });
  }
  /** Bread is for who came first. When there is none, the last ones are without. */
  function share() {
    const short = living() - food();
    if (short <= 0 && !state.dwellers.some((d) => d.unfed)) return;
    const here = state.dwellers.filter(isHere);
    for (const [i, d] of here.entries()) d.unfed = Math.max(0, (d.unfed ?? 0) + (i >= here.length - short ? 1 : -1));
  }
  /** Who was hungry for too long leaves the garden, when they feel like it. */
  function gives(d) {
    if ((d.unfed ?? 0) < LEAN + ENDURES || d.state !== "home") return false;
    const view = soul.look(d.world);
    if (view.activity !== "awake" || luck(seed, "hunger", fate, d.family, state.now)() >= view.leaving) return false;
    leave(d, "hunger");
    return true;
  }
  /** How many others near someone got an apple from the hand in this hour. And theirs is written down. */
  function gifts(d) {
    const p = where(d);
    const last = (state.gifts ?? []).filter((g) => state.now - g.at < HOUR && g.family !== d.family);
    state.gifts = [...last, { family: d.family, at: state.now, x: p.x, y: p.y }];
    return last.filter((g) => far(g, p) <= SIGHT).length;
  }
  /** Someone got an apple from the hand. Who knows, and who learned to live without it, goes on as before. */
  function spoil(d) {
    if (d.knows || d.alone || d.waits) return;
    d.given = (d.given ?? 0) + 1;
    if (d.given < between(GIVEN, luck(seed, "given", d.family, d.life))) return;
    d.waits = true;
    turned("care", false, { family: d.family });
  }

  /** Whoever has no fear goes out to gather, to a tile that is dry when they leave. Who waits for the hand does not. */
  // routine: when, and to which place of theirs, is of their day. Did they set out?
  function gather(d, any) {
    const roll = luck(seed, "errand", fate, d.family, state.now);
    const side = map.side(any.x, any.y);
    // What is green after a fire is seen from far away.
    const green = state.deeds.find(
      (t) => t.what === "fire" && t.side === side && t.from <= state.now && t.tiles.length,
    );
    const seen = green?.tiles[between([0, green.tiles.length - 1], roll)];
    // What burned may be across deep water, where no way goes.
    const to = seen && reaches(homeOf(d), seen) ? seen : any;
    if (wet(to) || (d.knows && threatened(to))) return false;
    // The place where the rain would hurt them now. They fear nothing, so there is no other side to remember.
    d.side = side;
    walk(d, "gathering", where(d), to, null);
    return d.state === "gathering";
  }

  function live(d) {
    const rained = d.path.length > 0 && wet(where(d)) && map.side(where(d).x, where(d).y) === d.side;
    const stone = rained && lee(where(d));
    if (stone) shows(stone, { family: d.family, side: d.side });
    const storm = rained && !stone;
    // The storm of a side can only find them there, so that is where a blow on the way is remembered.
    if (storm) d.world = soul.carry(d.world, d.side);
    // The rain runs off wax, now and then.
    const dry = storm && d.genes.wax && luck(seed, "wax", d.family, state.now)() < RUNS_OFF * d.genes.wax;
    d.world = soul.second(d.world, true, !storm || dry);
    const view = soul.look(d.world);
    // Who leaves eats what there is on the way: nobody who was told to have gone dies of hunger before the gate.
    if (d.state === "leaving" && !view.dead && view.satiety < HUNGRY) d.world = soul.feed(d.world);
    // A body that gives out with nothing in it died of hunger: with food, it lives.
    if (view.dead) {
      const starved = view.cause === "body" && view.satiety < HUNGRY;
      if (starved) d.starved = true;
      return lose(d, view.cause, false, starved ? { starved, side: d.side } : undefined);
    }
    if (view.place === d.side) {
      const before = d.fears;
      d.fears = fearOf(soul, d.world);
      if (view.event === "hurt" && !before) days.hurt(d); // routine
      if (view.event === "hurt")
        note("hurt", d, { left: d.fears?.left ?? 0, again: !before, x: where(d).x, y: where(d).y });
      else if (before && !d.fears) {
        note("healed", d, d.wronged && { wronged: true });
        if (!d.wronged) gain(PEACE_SEEDS);
        if (!d.wronged && d.state === "inside" && !roofOf(d).stone) judge(d, DEEDS.roof, { what: "roof" });
        d.wronged = false;
      }
      // One fear can hide another one.
      d.side = d.fears?.place ?? d.side;
    }
    if (d.state === "home") {
      // Who fears the middle of the valley gets used to it again there, with the apples at hand.
      d.world = soul.carry(d.world, d.fears?.place === FLOWERS || starves(d) ? FLOWERS : APPLE_TREE);
      if (d.fears?.place === FLOWERS && view.satiety < HUNGRY) d.world = soul.feed(d.world);
    }
    if (d.state !== "inside") return;
    if (d.fears && ++state.calm % CALM_SEED === 0) gain(1);
    const roof = roofOf(d);
    const here = map.side(roof.x, roof.y);
    const hungry = here === THORNS && view.satiety < HUNGRY;
    const fed = hungry && !barren(roof);
    if (fed) d.world = soul.feed(d.world);
    if ((d.fears?.place !== here || (hungry && !fed)) && !wet(roof)) {
      if (d.fears?.place === here) note("hungry", d);
      walk(d, "back", roof, homeOf(d), null);
    }
  }

  /** Apples in the hand of the god in this season: how many there were, and how many are left. */
  const apples = () => {
    const grown = state.things.filter((t) => t.kind === "tree" && t.grown && !t.sick).length;
    const all = Math.min(BASKETS, BASKET + grown);
    return { all, left: Math.max(0, all - (state.given?.season === turn() ? state.given.many : 0)) };
  };

  /** Is this a roof with nothing to eat? In the thorns there is only what an apple tree beside it gives. */
  const barren = (t) =>
    t.kind === "roof" &&
    map.side(t.x, t.y) === THORNS &&
    !state.things.some((o) => o.kind === "tree" && o.grown && !o.sick && far(o, t) <= REACH);

  /** What is left of a rain that was moved counts as one when it is as long as the shortest one. */
  const full = (c) => !c.cut || c.to - c.from >= RAIN[0];
  function grow() {
    const ended = state.clouds.filter((c) => c.to === state.now);
    const drinks = (t) =>
      t.kind === "tree" && !t.grown && (map.moist(t.x, t.y) || t.rich) && state.now - t.at >= DRINKS;
    if (!ended.length && !state.things.some(drinks)) return;
    state.things = state.things.map((t) => {
      const watered = (t.kind === "roof" && !t.stone) || t.kind === "tree";
      if (!watered || !(drinks(t) || ended.some((c) => c.from >= t.at && full(c) && far(c, t) <= c.wide))) return t;
      if (t.kind === "tree") {
        if (!t.grown) tell({ what: "grew", thing: t.id, kind: "tree", side: map.side(t.x, t.y) });
        return { ...t, grown: true };
      }
      if (t.rooms >= ROOMS) return { ...t, rained: state.now };
      tell({ what: "grew", thing: t.id, kind: "roof", side: map.side(t.x, t.y), rooms: t.rooms + 1 });
      return { ...t, rooms: t.rooms + 1, rained: state.now };
    });
  }
  function dry() {
    state.things = state.things.map((t) => {
      if (t.kind !== "roof" || t.stone || !t.rooms || map.moist(t.x, t.y)) return t;
      if (guests(t) >= t.rooms || state.now - t.rained < DRY_OUT) return t;
      tell({ what: "dried", thing: t.id, side: map.side(t.x, t.y), rooms: t.rooms - 1 });
      return { ...t, rooms: t.rooms - 1, rained: state.now };
    });
  }

  /** Someone who wants to live here sets out. There is a bed and food for them. */
  function call(comes, more) {
    const genes = found(seed, state.dwellers.length);
    const still = { genes, world: null, fears: null, side: null, roof: null, path: [], step: 0, wait: 0, ends: null };
    state.dwellers.push({
      family: state.dwellers.length,
      life: 1,
      names: [newName(state.dwellers)],
      state: "coming",
      home: bed(),
      comes,
      ...still,
      ...more,
    });
  }
  const invite = () => room() > 0 && call(state.now + between(TRIP, luck(seed, "trip", state.dwellers.length)));
  /** The boat goes to the other islands when someone there wants to live here, and comes back with them. */
  function sail() {
    const boat = only("boat");
    if (!boat.fixed || (boat.left !== null && state.now < boat.left + SAIL + REST)) return;
    const seats = Math.min(SEATS, room());
    if (seats <= 0) return;
    change(boat.id, { left: state.now });
    for (let i = 0; i < seats; i++) call(state.now + SAIL + i * STEP_OFF, { boat: true });
    tell({ what: "sailed" });
  }
  /** Who is more than what the apple tree can feed lives on bread, and bread is made of seeds. */
  function grind() {
    const more = living() - CROWD;
    if (more <= 0 || !grinds()) return;
    state.bread += more;
    if (state.bread < LOAF) return;
    state.bread -= LOAF;
    state.seeds -= 1;
    state.spent += 1;
    if (!state.seeds) tell({ what: "no bread" });
  }
  function arrive(d) {
    if (!d.world) {
      const { world, fears, side } = settle(soul, seed, d.family);
      Object.assign(d, {
        world,
        fears,
        side,
        genes: d.genes ?? found(seed, d.family),
        ends: state.now + lifespan(seed, d.family, 1),
      });
    }
    walk(d, "arriving", d.boat ? map.landing : map.gate, homeOf(d), null);
    note("came", d, { left: d.fears?.left ?? 0 });
    ranked();
  }
  function ranked() {
    const rank = RANKS.findLastIndex((size) => people(state).length >= size) + 1;
    if (rank <= state.rank) return;
    state.rank = rank;
    gain(RANK_SEEDS);
    tell({ what: "rank", rank });
  }

  /** What someone lacks now and the player could give, or null: { what: "roof" | "rain" | "sun" | "apple", side? }. */
  function lacks(d) {
    if (!isHere(d) || isLit(d) || (d.state !== "home" && d.state !== "inside")) return null;
    const p = where(d);
    if (state.fires.some((f) => far(f, p) <= HEAT)) return { what: "rain" };
    // At home they find their food. Under a roof in the brambles there is none.
    if (d.state === "inside") return soul.look(d.world).satiety < HUNGRY ? { what: "apple" } : null;
    const { side } = d;
    if (starves(d)) return soul.look(d.world).satiety < HUNGRY ? { what: "apple" } : null;
    if (!d.fears || !SIDES.includes(side)) return null;
    // The first ones have the free rooms, the next ones will have those of the roofs that wait for rain, and for the rest
    // there is nothing: together it is as many as `waiting` counts.
    const before = state.dwellers.filter(
      (o) => o.state === "home" && o.fears && o.side === side && o.family < d.family,
    );
    const roofs = state.things.filter((t) => t.kind === "roof" && map.side(t.x, t.y) === side);
    const free = roofs.filter((t) => guests(t) < t.rooms);
    const rooms = free.reduce((sum, t) => sum + t.rooms - guests(t), 0);
    if (before.length < rooms) return free.every(wet) ? { what: "sun", side } : null;
    const bare = roofs.filter((t) => !t.stone && !t.rooms);
    if (before.length >= rooms + bare.length * ROOMS) return { what: "roof", side };
    return bare.every(wet) ? null : { what: "rain", side };
  }
  /** Who trusts the player turns to them with what they lack. Silence costs nothing, and nobody asks again in the season
   * of an answer. */
  function plead(d) {
    const believes = (d.faith ?? 0) > 0 && belief(d) !== "unaware";
    const lack = believes && d.answered !== turn() ? lacks(d) : null;
    if (lack && d.asks?.what === lack.what && d.asks.side === lack.side) return;
    const asks = lack && soul.look(d.world).activity !== "sleeping" ? { ...lack, since: state.now } : null;
    if (asks || d.asks) d.asks = asks;
  }
  /** Do they still trust the player, and still lack what they asked for? */
  const hopes = (d) => {
    const lack = (d.faith ?? 0) > 0 && belief(d) !== "unaware" && d.asks ? lacks(d) : null;
    return lack?.what === d.asks?.what && lack?.side === d.asks?.side;
  };
  const asking = (what, more = () => true) =>
    state.dwellers
      .filter((d) => d.asks?.what === what && more(d) && hopes(d))
      .sort((a, b) => a.asks.since - b.asks.since || a.family - b.family);
  /** The player did what someone asked for. `judged`: the deed itself was already counted. */
  function answer(d, judged) {
    const asked = d.asks.what;
    Object.assign(d, { asks: null, answered: turn() });
    if (!judged) judge(d, ANSWERED, { what: "answered", asked });
    note("answered", d, { asked });
    if (!judged) folk.favour(d, asked); // society
  }

  /** The flower of the apple tree fills with the peace of the valley, whoever it comes from. */
  function flower() {
    if (state.golden !== null) {
      if (state.now < state.golden) return;
      state.golden = null;
      tell({ what: "golden", on: false });
      return;
    }
    const hate = people(state).filter((d) => belief(d) === "hates").length;
    const needs = SEASON * (BLOOM + MORE_BLOOM * state.goldens);
    state.bloom = Math.max(0, state.bloom + ((calmOf(state) - HATE_WILTS * hate) * LISTEN) / needs);
    if (state.bloom < 1) return;
    Object.assign(state, { bloom: 0, golden: state.now + SEASON, goldens: state.goldens + 1 });
    tell({ what: "golden", on: true });
  }
  /** Violence closes it, and a death by the player ends a golden season. */
  function wilt(deed) {
    state.bloom = Math.max(0, state.bloom - WILTS[deed]);
    if (deed === "kill" && state.golden !== null) state.golden = state.now;
  }

  /** At dawn, who worships the player gives dew, if they feel like it. Nobody asked them to. */
  function pray() {
    const gives = (d) => luck(seed, "gift", d.family, state.now)() < GIVES;
    const many = state.dwellers.filter((d) => d.state === "home" && belief(d) === "worships" && gives(d));
    if (!many.length) return;
    gain(GIFT * many.length);
    for (const d of many) d.gave = true; // society
    tell({ what: "gift", many: many.length });
  }
  /** Those who share a house talk, and what they think of the player comes nearer. Under the apple tree each one talks
   * only with a few. */
  function talk() {
    const here = state.dwellers.filter(isHere);
    const crowd = here.filter((d) => d.home === null);
    const circle = (d) => {
      if (d.home !== null) return here.filter((o) => o.home === d.home);
      const roll = luck(seed, "talk", d.family, state.now);
      const others = crowd.filter((o) => o !== d);
      return [
        d,
        ...Array.from(
          { length: Math.min(CIRCLE, others.length) },
          () => others.splice(Math.floor(roll() * others.length), 1)[0],
        ),
      ];
    };
    const heard = state.dwellers.map((d) => {
      if (!isHere(d)) return 0;
      const near = circle(d);
      return near.reduce((sum, o) => sum + (o.faith ?? 0), 0) / near.length;
    });
    // Nothing good is forgotten in a golden season, and nothing bad.
    const fades = state.golden === null ? FADES : 1;
    for (const [i, d] of state.dwellers.entries()) {
      if (!isHere(d)) continue;
      const by = fading(d, fades) + hears(d, (heard[i] - (d.faith ?? 0)) * TALK); // scars
      if (fades < 1) scarFades(d);
      // A deed explains what they think only while it points the same way.
      const own = d.deed && (d.faith ?? 0) * ((d.faith ?? 0) + by) > 0;
      if (by) judge(d, belief(d) === "hates" && by > 0 ? by * 2 : by, own ? d.deed : { what: "told" });
    }
  }

  /** A season without an apple is a season of looking for food. And who shares a house with someone who lives without the
   * hand learns it from them, unless they are waiting for it. */
  function learn() {
    const wise = new Set(state.dwellers.filter((d) => d.alone && isHere(d) && d.home !== null).map((d) => d.home));
    for (const d of state.dwellers) {
      if (d.waits || !isHere(d)) continue;
      if (d.given && d.cared?.season !== turn() - 1) d.given -= 1;
      if (!d.alone && wise.has(d.home)) d.alone = true;
    }
  }

  function season() {
    gain(SEASON_SEEDS);
    if (state.now % YEAR === 0) {
      const year = state.now / YEAR;
      state.years = [...state.years, tally(state)];
      const clouds = weather(seed, year, state.clouds.at(-1).id + 1);
      Object.assign(state, { facts: [], earned: 0, spent: 0, clouds });
      tell({ what: "year", year });
    }
    // The facts of a year start again above, so what the talk changes comes after that.
    talk();
    learn();
    folk.season(); // society
    days.season(); // routine: who was hungry learns from it
    asks.season(); // trials: after the winter took what it takes
    tell({ what: "season", season: (state.now / SEASON) % SEASONS });
    dry();
  }

  function second() {
    state = { ...state, dwellers: state.dwellers.map((d) => ({ ...d })) };
    share();
    for (const d of state.dwellers) {
      if (d.state === "dead" || d.comes > state.now) continue;
      if (d.state === "coming") {
        arrive(d);
      }
      if (d.ends !== null && state.now >= d.ends) {
        pass(d);
        continue;
      }
      if (isLit(d)) {
        // Nobody walks while they burn.
      } else if (d.path.length) move(d);
      else if (d.state === "hiding") {
        if (state.now < d.hides) {
          // They are not ready to look yet.
        } else if (!peeking(d)) d.peeks = state.now + PEEK * (belief(d) === "hates" ? WARY : 1);
        else if (state.now >= d.peeks) walk(d, "back", d.lair, homeOf(d), null);
      } else if (d.state === "home") {
        tempt(d);
        hunger(d);
        // society: act. routine: who sets out for their day is not at home any more
        // trials: who has nothing in the winter may leave
        if (!gives(d) && !asks.of.winter.quits(d) && !folk.act(d) && !moves(d) && !days.live(d) && d.fears) think(d);
      } else if (d.state === "out" && !folk.act(d)) days.live(d); // routine
      // Who went out by the gate is gone.
      if (d.state === "dead") continue;
      live(d);
      if (d.offer) consider(d);
      ripen(d);
    }
    fire();
    hunt();
    links.second(); // bonds
    asks.second(); // trials
    if (state.now % LISTEN === 0) {
      for (const d of state.dwellers) plead(d);
      flower();
    }
    if (state.now % SEASON === DAWN) pray();
    if (state.now % SEASON === RIPE) state.fruit = true;
    state.now += 1;
    grow();
    // The songs hear what happened before the year clears its facts.
    if (state.now % VERSE === 0) state.culture = culture(state, seed);
    if (state.now % BEAT === 0) days.beat(); // routine
    if (state.now % BEAT === 0) state.flow = flow(state); // flow: before the year clears its facts
    if (state.now % SEASON === 0) season();
    grind();
    if (state.now % COMING === 0) invite();
    sail();
    for (const c of state.clouds) if (c.storm && c.from - SEEN === state.now) tell({ what: "storm" });
  }

  /** A road over the water is a bridge. */
  const price = (kind, x, y) => COST[kind === "road" && map.water(x, y) ? "bridge" : kind];
  /** Why something can't be built on a tile, or null if it can. */
  function refusal(kind, x, y) {
    if (!BUILDS.includes(kind)) return "unknown";
    if (!map.ground(x, y)) return "outside";
    if (at(x, y) || atHome(x, y)) return "taken";
    if (burns(x, y)) return "burns";
    // trials: what comes with an age, and there is only one of
    const alone = kind in FROM;
    if (alone && societyOf(state).age < AGES.indexOf(FROM[kind])) return "age";
    if (alone && only(kind)) return "one";
    if (kind !== "road") {
      if (x === map.landing.x && y === map.landing.y) return "taken";
      const side = map.side(x, y);
      if (map.water(x, y)) return "water";
      const middle = kind === "house" || alone;
      if (middle && side !== null) return "side";
      if (!middle && side === null) return "middle";
      if (ways.cost(state.things, map.home, { x, y }) === Infinity) return "lost";
    }
    if ((kind === "road" || alone) && !map.water(x, y) && map.side(x, y) === null && !roomElse(x, y)) return "last";
    return state.seeds < price(kind, x, y) ? "poor" : null;
  }
  /** Could a house stand somewhere else, now or when the one there falls? A road never goes away, and without a place for a
   * house nobody would ever come again. */
  const roomElse = (x, y) =>
    tiles.some(
      (t) =>
        (t.x !== x || t.y !== y) &&
        map.ground(t.x, t.y) &&
        !map.water(t.x, t.y) &&
        map.side(t.x, t.y) === null &&
        !atHome(t.x, t.y) &&
        (t.x !== map.landing.x || t.y !== map.landing.y) &&
        (at(t.x, t.y)?.kind ?? "house") === "house" &&
        reaches(map.home, t),
    );

  /** Why a power can't be used on a tile or on someone, or null. */
  function forbids(power, { x, y, family = null }) {
    if (!POWERS.includes(power)) return "unknown";
    const d = family === null ? null : state.dwellers[family];
    if (family !== null && !(d && isHere(d))) return "nobody";
    if (power === "mark") return folk.canMark(d); // society
    // trials
    if (power === "sign") {
      if (societyOf(state).age < AGES.indexOf("word")) return "age";
      if (!d && !map.ground(x, y)) return "outside";
      return asks.of.word.sign.forbids();
    }
    if (power === "sow") {
      if (!d) return "nobody";
      if (isLit(d) || d.state === "leaving" || d.offer) return "busy";
      if (state.now - (d.bore ?? -REST_BUD) < REST_BUD) return "bore";
      if (beds() <= 0) return "beds";
      if (food() <= living()) return "food";
      return state.seeds < SOW ? "poor" : null;
    }
    if (power === "care") {
      if (!d) return "nobody";
      if (!apples().left) return "apples";
      return state.now - (d.soothed ?? -SOOTHE) < SOOTHE ? "soothed" : null;
    }
    if (d && power === "fire") {
      const p = where(d);
      return wet(p) ? "wet" : map.water(p.x, p.y) ? "river" : isLit(d) ? "burns" : null;
    }
    if (d) return null;
    if (!map.ground(x, y)) return "outside";
    if (atHome(x, y)) return "apple";
    if (power === "rock") return null;
    if (map.water(x, y)) return "river";
    return wet({ x, y }) ? "wet" : burns(x, y) ? "burns" : null;
  }
  const tiles = Array.from({ length: SIZE * SIZE }, (_, i) => ({ x: i % SIZE, y: Math.floor(i / SIZE) }));
  const shore = (p, home) =>
    tiles
      .filter((t) => map.ground(t.x, t.y) && map.water(t.x, t.y) !== 1)
      .sort((a, b) => far(a, p) - far(b, p) || a.y - b.y || a.x - b.x)
      .find((t) => ways.way(state.things, t, home));
  /** Is there a free place for them under this roof? */
  const fits = (d, roof) =>
    roof?.kind === "roof" &&
    Boolean(d.fears) &&
    map.side(roof.x, roof.y) === d.side &&
    guests(roof) - (d.roof === roof.id ? 1 : 0) < roof.rooms;
  /** Where someone goes when the hand lets go. */
  const goal = (d) => (d.state === "leaving" ? map.gate : homeOf(d));
  /** What would happen to someone in the hand, if they were left here. */
  function landing(family, x, y) {
    const d = state.dwellers[family];
    if (!d || !isHere(d)) return null;
    if (!map.ground(x, y)) return "fell";
    const there = at(x, y);
    if (map.water(x, y) === 1 && there?.kind !== "road") return strong(d.genes, "cork") ? "floats" : "drowned";
    // Who decided to go can be carried, and not kept.
    if (d.state !== "leaving") {
      if (atHome(x, y) || there?.kind === "house") return "home";
      if (fits(d, there) && belief(d) !== "hates") return "roof";
    }
    return ways.way(state.things, { x, y }, goal(d)) ? "down" : null;
  }

  // What they make of each other. It changes the people of the state of now, as everything here does.
  const folk = society({
    soul,
    seed,
    fate,
    get state() {
      return state;
    },
    tell,
    isHere,
    where,
    homeOf,
    watching,
    walk,
    way: (from, to) => ways.way(state.things, from, to),
    // flow: no new quarrel for a while after one, or after a peak that they saw. Who stands still can be found: at home, and
    // (when they have a day of their own) where it took them.
    rests: (d) => rests(state, d),
    still,
    hide,
    suffer,
    shields,
    judge,
    lose,
    leave,
    // trials
    feeds: (d, lacks) => asks.of.winter.feeds(d, lacks),
    fills: (missing) => asks.of.winter.fills(missing),
    warned: (d) => asks.of.word.warned(d),
    waits: () => asks.of.altar.waits(),
    // bonds
    saw: (...deed) => links.saw(...deed),
    keeps: (d, o) => links.keeps(d, o),
  });

  // bonds: what they are to each other when nobody fights.
  const links = bonds({
    soul,
    seed,
    home: map.home,
    get state() {
      return state;
    },
    isLit,
    still, // routine
    where,
    homeOf,
    suffer,
    record: folk.record,
    kin: folk.born,
    ownDew: () => societyOf(state).way === "own",
  });

  // routine: the day of each one. It changes the people of the state of now, as `folk` does.
  const days = routine({
    soul,
    seed,
    map,
    sides: SIDES,
    get state() {
      return state;
    },
    tell,
    isHere,
    where,
    homeOf,
    at,
    wet,
    walk,
    starves,
    threatened,
    gather,
    toil: folk.toil,
    cost: (from, to) => ways.cost(state.things, from, to),
    way: (from, to) => ways.way(state.things, from, to),
  });

  // trials: what each age asks of the player.
  const asks = trials({
    soul,
    seed,
    fate,
    get state() {
      return state;
    },
    tell,
    isHere,
    where,
    judge,
    leave,
    change,
    record: folk.record,
    feel: folk.feel,
    envies: folk.envies,
    feast: () => folk.feast(),
    food,
    living,
    store: folk.store,
    grinds,
    /** Who died is here again, in the next life of the same soul. */
    returns(d, world) {
      // Their own house if there is room, or another one. Who lived under the apple tree still has the place there.
      const own = state.things.find((t) => t.id === d.home && t.kind === "house");
      const stays = d.home === null ? !d.lost && !d.goes : Boolean(own) && residents(own) < BEDS;
      const lost = (!stays && beds() <= 0) || undefined;
      const home = stays ? d.home : lost ? null : bed();
      lives(d, world);
      Object.assign(d, { cause: undefined, starved: undefined, goes: undefined, home, lost });
    },
    /** Who was sent away turns back. */
    stays(d) {
      d.goes = undefined;
      walk(d, "back", where(d), homeOf(d), null);
    },
    at,
    apples,
    /** So many apples of the basket go to someone without the hand. */
    gives(many) {
      state.given = { season: turn(), many: (state.given?.season === turn() ? state.given.many : 0) + many };
    },
    hides: (d, p) => hide(d, p),
    /** They take it down themselves, or the god pulls it out with no rock and no fire: nobody is hurt. */
    fells(id) {
      const t = state.things.find((t) => t.id === id);
      change(id, { kind: "gone", x: -9, y: -9, sick: undefined });
      flush(t);
    },
    watching,
    calls: (...a) => days.calls(...a),
    frees: (d) => days.frees(d),
    avoids: (d) => days.avoids(d),
  });

  return {
    second,
    /** trials: what the valley asks of the player now, and what each answer costs, or null. */
    question: asks.question,
    /** Answer it. It says why not, or null. */
    answer(id, of) {
      const why = asks.forbids(id);
      if (!why) act(() => asks.answer(id, of));
      return why;
    },
    forbids,
    landing,
    burns,
    /** Leave someone from the hand on a tile. It says what came of it, or null if they can't be left there. */
    put(family, x, y) {
      const what = landing(family, x, y);
      if (!what) return null;
      return act(() => {
        const who = state.dwellers[family];
        const from = where(who);
        const burned = isLit(who);
        who.peeks = null;
        folk.held(who); // society
        // Who hates the hand does not stay where it leaves them.
        if (what === "down" && who.state !== "leaving" && fits(who, at(x, y)))
          note("refused", who, { power: "hand", why: "hate" });
        const [then, to] = [who.state === "leaving" ? "leaving" : "back", goal(who)];
        // What they lived under a roof stays there: on the way they are in no place of their own.
        const falls = what === "down" || what === "floats";
        if (falls) who.world = soul.carry(who.world, APPLE_TREE);
        if (what === "fell" || what === "drowned") {
          lose(who, what, true);
          witness(what === "fell" ? from : { x, y }, true, who);
        } else if (what === "roof") {
          const roof = at(x, y);
          Object.assign(who, {
            state: "inside",
            roof: roof.id,
            path: [],
            step: 0,
            world: soul.carry(who.world, who.side),
          });
        } else if (what === "home") {
          // To leave them at a house is an invitation. Who has one already goes to their own.
          const house = at(x, y)?.kind === "house" && who.home === null ? at(x, y) : null;
          const why = house && shuns(who, house);
          if (why) note("refused", who, { power: "house", why });
          else if (house) settles(who, house, true);
          Object.assign(who, {
            state: "home",
            roof: null,
            path: [],
            step: 0,
            world: soul.carry(who.world, APPLE_TREE),
          });
        } else if (what === "floats") {
          // They come out on the nearest bank from where there is a way home.
          walk(who, then, shore({ x, y }, to), to, null);
        } else walk(who, then, { x, y }, to, null);
        if (who.state === "dead") return what;
        const p = where(who);
        if (burned && (what === "floats" || wet(p) || map.water(p.x, p.y))) {
          // The hand that took them out of the fire is the one that lit it, and they know both.
          who.fire = null;
          judge(who, DEEDS.hurt + DEEDS.saved, { what: "hurt" });
          wilt("hurt");
          seenBy(from, "saved", who);
          scared(who, { x, y }, soul.hurt);
        } else if (!outside(who)) saved(who, from);
        return what;
      });
    },
    /** Use a power on someone ({ family }) or on a tile. */
    use(power, target) {
      if (forbids(power, target)) return false;
      const { x, y, family = null } = target;
      act(() => {
        const d = family === null ? null : state.dwellers[family];
        if (power === "mark") return folk.mark(d); // society
        if (power === "sign") {
          // trials: over who killed, it is the mark of the god
          if (d && !folk.canMark(d)) folk.mark(d);
          asks.of.word.sign.put(d ? where(d) : { x, y }, d);
          return asks.of.altar.lit(d);
        }
        if (power === "sow") {
          // The dew is with them while they think. It is spent if they say yes, and comes back whole if they do not.
          state.seeds -= SOW;
          d.offer = { left: OFFER };
          return;
        }
        if (power === "care") {
          const asked = d.asks?.what === "apple" && hopes(d);
          state.given = { season: turn(), many: (state.given?.season === turn() ? state.given.many : 0) + 1 };
          const needs = asked || d.state === "hiding" || soul.look(d.world).satiety < HUNGRY;
          d.world = soul.feed(soul.comfort(d.world));
          d.soothed = state.now;
          // The same kindness again and again is worth less and less, until the next season.
          const times = d.cared?.season === turn() ? d.cared.times : 0;
          // What comes every day is not a gift any more.
          // And what everyone near gets in the same hour does not choose anyone.
          const near = gifts(d);
          const crowd = needs ? 1 : Math.min(1, CHOSEN / (near + 1)) ** 2;
          const part = d.waits ? 0 : CARE_AGAIN ** times * crowd;
          const less = d.waits ? "waits" : crowd < 1 ? "all" : times && !needs ? "again" : null;
          const mended = d.scar?.mended;
          d.cared = { season: turn(), times: times + 1, less, near };
          judge(d, Math.max(DEEDS.care * part, needs && !d.waits ? ANSWERED : 0), { what: "care" }, less !== "all");
          if (d.scar && d.scar.mended !== mended) d.cared.mends = true; // scars
          if (asked) answer(d, true);
          seenBy(where(d), "care", d, part);
          folk.favour(d, "apple"); // society
          spoil(d);
          if (!buried(d)) return;
          // A kind hand calls. Who hates it, or still fears what it did, stays in the ground.
          const why = belief(d) === "hates" ? "hate" : d.fears && d.wronged ? "fear" : null;
          if (why) note("refused", d, { power: "care", why });
          else Object.assign(d, { hides: state.now, peeks: state.now });
          return;
        }
        const p = d ? { ...where(d) } : { x, y };
        if (power === "fire") {
          if (d) d.fire = state.now;
          else {
            // Once in a season is enough to say it.
            if (!societyOf(state).chronicle.some((e) => e.what === "torched" && Math.floor(e.at / SEASON) === turn()))
              folk.record("torched");
            state.marks = state.marks.filter((m) => m.x !== x || m.y !== y);
            unstone(x, y);
            state.fires = [...state.fires, { x, y, at: state.now, of: `${state.now} ${x} ${y}` }];
          }
          warn(p);
          return;
        }
        const under = d ? [d] : on(p);
        const held = under.filter(shields);
        for (const who of under) {
          if (held.includes(who)) {
            strike(who, p, soul.hurt);
            folk.record("endured", who);
          } else lose(who, "crushed", true);
        }
        const broke = !d && wreck(at(x, y));
        if (!atHome(p.x, p.y) && !at(p.x, p.y) && !map.water(p.x, p.y)) scar(p, "rock", broke);
        for (const who of held) hide(who, p);
        // A shell that held is a blow, and not a death.
        const victims = under.filter((who) => who.state === "dead");
        if (victims.length) witness(p, true, ...victims);
        else warn(p, held);
      });
      return true;
    },
    get state() {
      return state;
    },
    wants,
    beds,
    food,
    living,
    grinds,
    residents,
    wet,
    where,
    at,
    guests,
    map,
    price,
    refusal,
    /** Where someone is, between two tiles while they walk. Null for whoever stands at home. */
    spot(d) {
      if (!d.path.length) return ["inside", "hiding", "out"].includes(d.state) ? where(d) : null; // routine: out
      const [a, b] = [where(d), d.path[d.step]];
      const done = Math.max(0, 1 - d.wait / pace(a, b, d));
      return { x: a.x + (b.x - a.x) * done, y: a.y + (b.y - a.y) * done };
    },
    save: () => state,
    /** Go back to a saved state. What is broken is not taken, and the valley stays as it was. */
    load: (saved) => {
      if (broken(saved)) return false;
      state = dated(called(saved));
      return true;
    },
    /** Clouds that are in the sky now: about to rain, or raining. */
    get sky() {
      return state.clouds.filter((c) => c.from - SEEN <= state.now && state.now < c.to);
    },
    /** People who wait for a room on each side. */
    waiting: (side) =>
      state.dwellers.filter((d) => d.state === "home" && d.fears && d.side === side).length -
      state.things.reduce(
        (sum, t) => sum + (t.kind === "roof" && map.side(t.x, t.y) === side ? t.rooms - guests(t) : 0),
        0,
      ),
    build(kind, x, y) {
      if (refusal(kind, x, y)) return false;
      const more = { roof: { rooms: 0, rained: state.now }, tree: { grown: false }, pantry: { stock: 0 } }[kind];
      const thing = { id: state.things.length, kind, x, y, at: state.now, ...more };
      const cost = price(kind, x, y);
      const [seeds, spent] = [state.seeds - cost, state.spent + cost];
      const marks = state.marks.filter((k) => k.x !== x || k.y !== y);
      // Those who still lack it, before it is there.
      const side = map.side(x, y);
      const hope = kind === "roof" ? asking("roof", (o) => o.asks.side === side).map((d) => d.family) : [];
      state = { ...state, seeds, spent, marks, things: [...state.things, thing] };
      act(() => {
        flush(thing);
        unstone(x, y);
        if (kind === "pantry") asks.of.winter.opened(); // trials
        // An apple tree on rich ground needs no rain.
        if (kind === "tree" && reap(thing)) change(thing.id, { rich: true });
        // A roof is for as many as will fit under it.
        for (const family of hope.slice(0, ROOMS)) answer(state.dwellers[family]);
      });
      return true;
    },
    /** Take the fruit before anyone eats it. */
    pick() {
      if (!state.fruit) return false;
      state = { ...state, fruit: false };
      return true;
    },
    /** A rock on a crow. */
    shoot(id) {
      if (!state.crows.some((c) => c.id === id && c.gone === null)) return false;
      const crow = state.crows.find((c) => c.id === id);
      const { prey } = crow;
      act(() => {
        state.crows = state.crows.filter((c) => c.id !== id);
        const d = state.dwellers[prey];
        // Who is already safe does not know what was coming.
        if (d && outside(d)) saved(d, where(d), [crow]);
      });
      gain(PLUMES);
      tell({ what: "shot" });
      return true;
    },
    outside,
    buried,
    lacks,
    barren,
    apples,
    /** Those that the player goes along with: [[family, life]]. It moves nobody: only the altar names them first. */
    follows(dear) {
      if (JSON.stringify(dear) !== JSON.stringify(state.dear ?? [])) state = { ...state, dear };
    },
    /** trials: how much dew goes into the pantry now, and put it there. */
    puts: () => (only("pantry") ? asks.of.winter.puts() : 0),
    stock() {
      if (!only("pantry") || !asks.of.winter.puts()) return false;
      return Boolean(act(() => asks.of.winter.put()));
    },
    /** trials: does nobody want to come, because some left hungry? */
    shunned: () => asks.of.winter.shunned(),
    /** trials: the light of the god that is on now, or null. */
    light: () => lightOf(state),
    /** Repair the mill or the boat. */
    fix(id) {
      const thing = state.things[id];
      const cost = COST[thing?.kind];
      if (thing?.fixed !== false || state.seeds < cost) return false;
      state = { ...state, seeds: state.seeds - cost, spent: state.spent + cost };
      change(id, { fixed: true, at: state.now });
      return true;
    },
    /** Stop the mill, or let it work again. */
    turn(id) {
      const thing = state.things[id];
      if (thing?.kind !== "mill" || !thing.fixed) return false;
      state = { ...state };
      change(id, { on: !thing.on });
      return true;
    },
    /** What the next drag of a cloud costs. */
    fare: (cloud) => cloud.moved * AGAIN,
    /** Drag a cloud anywhere. Its rain, or what is left of it, falls there. */
    drag(id, x, y) {
      const cloud = state.clouds.find((c) => c.id === id);
      if (!cloud || state.now >= cloud.to || cloud.from - SEEN > state.now || !map.ground(x, y)) return false;
      const fare = cloud.moved * AGAIN;
      if (fare > state.seeds) return false;
      // Who would have the sun, or the rain, anyway owes nothing to the player.
      const hoping = ["sun", "rain"].flatMap((what) => asking(what)).map((d) => d.family);
      // It is already there.
      if (cloud.x === x && cloud.y === y) return false;
      const cut = state.now > cloud.from;
      const from = Math.max(cloud.from, state.now);
      const moved = { ...cloud, x, y, from, moved: cloud.moved + 1, ...(cut && { cut }) };
      const [seeds, spent] = [state.seeds - fare, state.spent + fare];
      state = { ...state, seeds, spent, clouds: state.clouds.map((c) => (c === cloud ? moved : c)) };
      act(() => {
        const hope = hoping.map((family) => state.dwellers[family]);
        for (const d of hope) if (d.asks.what === "sun" && lacks(d)?.what !== "sun") answer(d);
        const covers = (p) => far(p, moved) <= moved.wide;
        // A fire that waits for its rain is not out yet: who is beside it thanks for that when it is (see `fire`).
        for (const d of hope)
          if (d.asks?.what === "rain" && !d.asks.side && rains(moved))
            if (state.fires.some((f) => covers(f) && far(f, where(d)) <= HEAT)) answer(d);
        if (!full(moved)) return;
        for (const t of state.things) {
          if (t.kind !== "roof" || t.stone || t.rooms || !covers(t)) continue;
          const side = map.side(t.x, t.y);
          const dry = hope.filter((d) => d.asks?.what === "rain" && d.asks.side === side);
          for (const d of dry.slice(0, ROOMS)) answer(d);
        }
      });
      return true;
    },
  };
}

/** What someone makes of the player. It is a memory of deeds, not a feeling: those belong to the kernel. */
export function belief({ faith = 0 }) {
  if (Math.abs(faith) >= DEVOUT) return faith > 0 ? "worships" : "hates";
  return Math.abs(faith) < 0.5 ? "unaware" : faith > 0 ? "trusts" : "doubts";
}
/** Everyone who is in the valley. */
export const people = ({ dwellers }) => dwellers.filter((d) => d.state !== "dead" && d.state !== "coming");
/** How many of them have no fear. */
export const calmOf = (state) => people(state).filter((d) => !d.fears).length;

/** What the year has come to. */
export function tally(state) {
  const { facts, earned, spent } = state;
  const count = (what, more = () => true) => facts.filter((f) => f.what === what && more(f)).length;
  return {
    people: people(state).length,
    calm: calmOf(state),
    came: count("came"),
    born: count("born") + count("bud"),
    buds: count("bud"),
    eaten: count("lost", (f) => f.cause === "eaten"),
    left: count("lost", (f) => f.cause === "left"),
    starved: count("lost", (f) => f.starved),
    body: mean(people(state)),
    worship: people(state).filter((d) => belief(d) === "worships").length,
    hate: people(state).filter((d) => belief(d) === "hates").length,
    /** What happened between them. */
    quarrels: count("quarrel"),
    thefts: count("theft"),
    murders: count("murder"),
    answered: count("answered"),
    refused: count("refused"),
    /** Old deeds that showed another face, for good and for bad. */
    boons: count("turned", (f) => f.good),
    banes: count("turned", (f) => !f.good),
    golden: count("golden", (f) => f.on),
    healed: count("healed"),
    hurt: count("hurt"),
    peaceful: count("died", (f) => !f.left),
    afraid: count("died", (f) => f.left > 0) + count("lost", (f) => !f.by && f.cause !== "left"),
    slain: count("lost", (f) => f.by),
    /** Who saw the player kill, each one once, and how many distrust or hate the player now. */
    saw: new Set(facts.filter((f) => f.what === "saw" && f.by).flatMap((f) => f.families)).size,
    feared: people(state).filter((d) => (d.faith ?? 0) <= -TRUSTS).length,
    earned,
    spent,
  };
}
