// The day of each one, and the rhythm of the village.
// Everyone has needs, and each place offers something for them. What they do next is what gives them the most now: the need,
// how far it is, whether it is their hour for it, what they did at this hour before, and who is there. Sleep is a pressure that
// grows while they are up, against a wave that follows their own clock (the model of two processes). Nothing here writes a
// feeling: the body and the mood are of the kernel, and this only reads them.
import { between, luck } from "../village/luck.js";
import { griefOf, partnerOf } from "./bonds.js";
import { BEAT } from "./flow.js";
import { guide } from "./map.js";
import { CROWD, FRIEND, LEAN, LOAF, NEEDS, SEASON, SEASONS, TIE, YEAR } from "./rules.js";

/** What can be done: how long, which need it takes away and how much of it, the hour when most like it (a part of the day, from
 * 0 at first light), and how many fit there. */
const DOES = {
  drinks: { spot: "dew", long: 45, need: "thirst", gives: 1, hour: 0.06, room: 2 },
  eats: { spot: "pantry", long: 50, need: "hunger", gives: 0.7, hour: 0.14, room: 3 },
  naps: { spot: "nest", long: 90, need: "tired", gives: 0.7, hour: 0.42, room: 3 },
  roams: { spot: "shore", long: 180, need: "air", gives: 1, hour: 0.5, room: 3 },
  looks: { spot: "view", long: 180, need: "air", gives: 1, hour: 0.56, room: 4 },
  visits: { spot: "friend", long: 140, need: "company", gives: 0.8, hour: 0.5, room: 4 },
  sings: { spot: "tree", long: 180, need: "company", gives: 1, hour: 0.68, room: 8 },
  warms: { spot: "sunstone", long: 130, need: "company", gives: 0.6, hour: 0.72, room: 3 },
  works: { spot: "field", long: 0, need: "dew", gives: 1, hour: 0.14, room: Infinity },
};
/** What they do only because they like it. Each one does it once or twice a day, and then it is worth the time. */
const FREE = ["roams", "looks", "visits", "sings", "warms"];
/** How far from that hour each one can have their own, and how many parts of a day around it are still a good time. */
const OWN = 0.25;
const WIDE = 0.16;
/** How long a need takes to grow from nothing to all of it. */
const GROWS = { thirst: 0.6 * SEASON, air: 1.2 * SEASON, company: 0.7 * SEASON };
/** They learn to gather, and nobody tells them to. What is missing calls everyone, and each one hears it from their own
 * threshold on: the lower it is, the sooner they go (response thresholds with reinforcement, as in ants). It starts in the
 * middle for most. A trip that brought dew makes it lower, and days without one make it higher again. */
const WORK = 1.5;
const MIDDLE = [0.35, 0.65];
const MOST = 0.9;
const LEAST = 0.1;
const DOES_IT = 0.05;
const FORGETS_IT = 0.03;
/** Who was hungry when the season turned does not forget it. Who had plenty is a little less in a hurry. */
const HUNGRY_ONCE = 0.2;
const PLENTY = 0.04;
/** A friend who is there when someone comes back with dew learns a little of it, and never more than this many of them. */
const SEES_IT = 0.015;
const SEEN_BY = 2;
/** Who was caught by the rain on the way, or saw it happen this near, knows what to do from then on: they wait at the edge of
 * it, for so many seconds at a time, and take cover when it finds them. A trip that takes more of a day than TOO_FAR is too
 * far, and they try another field. */
const WAITS = 5;
const SAW_IT = 3;
const TOO_FAR = 0.5;
/** From here on they are someone who gathers. */
export const GATHERS = 0.25;
/** A walk of this many seconds halves what they get out of it. */
const WALK = 250;
/** They want to be at home at this hour: nobody sets out for where they would not be back from. */
const BACK = 0.8;
/** Who works far may come back in the dark, this much later. A road brings them home in time. */
const LATE = 0.1;
/** Before this hour a field that is too far is changed for another one. And dew is worth this much at any hour. */
const NOON = 0.35;
const ANY_TIME = 0.5;
/** What is worth less than this is not worth getting up for, and how long they stay at home then. */
const WORTH_IT = 0.1;
const IDLE = [40, 80];
/** How much more they like what they did at this hour before, and how quickly that becomes a habit, and is lost. */
const HABIT = 1.2;
const LEARNS = 0.35;
const FORGETS = 0.2;
const PARTS = 12;
/** How much more they like a place where a friend is, for each step of the tie. */
const WITH = 0.15;
/** Sleep: how quickly the pressure grows and goes, where it sends them to bed and lets them up, and how much the wave moves that. */
const TIRES = 0.76 * SEASON;
const RESTS = 0.19 * SEASON;
const BED = 0.72;
const UP = 0.3;
const WAVE = 0.2;
const TOP_OF_DAY = 0.45;

// --- The rhythm of the village ---
/** How strongly the light sets a clock, and how strongly the others do, in days for each day. */
const SUN = 0.3;
const TIED = 0.2;
/** The paces of their clocks, and how far before or after the light each one is at home with: there are early and late ones. */
const PACE = 0.09;
const EARLY = 0.11;
/** All the clocks within a quarter of a day is no step at all. */
const QUARTER = 4;

/** Like a sine, for a part of a whole turn, and made only of sums and products: the same on every machine. */
export function wave(turns) {
  const x = turns - Math.floor(turns + 0.5);
  const y = 8 * x * (1 - 2 * Math.abs(x));
  return y * (0.775 + 0.225 * Math.abs(y));
}
/** The part of the day, from 0 at first light to 1 at the next one. The night is from 0.74. (light.js has the same one.) */
export const hourOf = (now) => (now / SEASON + 0.08) % 1;
const between01 = (v) => Math.max(0, Math.min(1, v));

const memo = new WeakMap();
/** The places of an island that someone can go to: [{ spot, x, y }]. Those by the tree are where dress() of ground.js puts them. */
export function places(map) {
  if (memo.has(map)) return memo.get(map);
  const { home } = map;
  const apart = (a, b) => Math.abs(a.x - b.x) + Math.abs(a.y - b.y);
  const kept = [...map.stones, map.gate, map.mill, map.boat, map.landing];
  const free = (p) => map.ground(p.x, p.y) && !map.water(p.x, p.y) && kept.every((q) => apart(p, q) > 1);
  const found = [{ spot: "tree", ...home }];
  const put = (spot, dx, dy) => {
    const p = { spot, x: home.x + dx, y: home.y + dy };
    if (free(p)) found.push(p);
    return free(p);
  };
  put("nest", 2, 2);
  put("dew", -2, 3);
  put("sunstone", 3, 1);
  const level = map.high(home.x, home.y);
  for (const dx of [4, -3, -4]) if (map.high(home.x + dx, home.y) === level && put("pantry", dx, 0)) break;
  const ways = guide(map);
  const tiles = [];
  for (let y = home.y - 9; y <= home.y + 9; y++)
    for (let x = home.x - 9; x <= home.x + 9; x++) {
      const p = { x, y };
      if (!free(p) || map.side(x, y) !== null || apart(p, home) < 4) continue;
      const cost = ways.cost([], home, p);
      if (cost < 230) tiles.push({ ...p, cost });
    }
  // Where the water is widest, and where the ground is highest.
  const wet = ({ x, y }) => {
    let n = 0;
    for (let a = -2; a <= 2; a++) for (let b = -2; b <= 2; b++) if (map.water(x + a, y + b) === 1) n++;
    return n;
  };
  const best = (list, good, many, spot) => {
    const own = [];
    for (const p of list
      .map((p) => ({ ...p, good: good(p) }))
      .sort((a, b) => b.good - a.good || a.cost - b.cost || a.y - b.y || a.x - b.x))
      if (own.length < many && own.every((q) => apart(p, q) >= 4)) own.push(p);
    for (const { x, y } of own) found.push({ spot, x, y });
  };
  best(
    tiles.filter((p) => map.moist(p.x, p.y)),
    (p) => wet(p) - p.cost / 60,
    3,
    "shore",
  );
  best(
    tiles.filter((p) => !map.moist(p.x, p.y)),
    (p) => map.high(p.x, p.y) * 3 - p.cost / 60,
    2,
    "view",
  );
  memo.set(map, found);
  return found;
}

/** Who they are in their days: half of it is of the line and half of this life. The same seed gives the same one. */
export function nature(seed, family, life) {
  const [line, own] = [luck(seed, "nature", family), luck(seed, "nature", family, life)];
  const some = () => (line() + own()) / 2;
  const pace = 1 + (some() - 0.5) * 2 * PACE;
  const early = (some() - 0.5) * 2 * EARLY;
  const likes = {
    thirst: 1,
    hunger: 1,
    tired: 0.6 + 0.8 * some(),
    air: 0.5 + some(),
    company: 0.5 + some(),
  };
  const hours = Object.fromEntries(Object.entries(DOES).map(([does, o]) => [does, o.hour + (some() - 0.5) * 2 * OWN]));
  // The morning is for dew: a field is far, and the way back is long.
  hours.works = DOES.works.hour;
  const gathers = MIDDLE[0] + (MIDDLE[1] - MIDDLE[0]) * some();
  const outings = own() < 0.5 ? 1 : 2;
  return {
    pace,
    early,
    likes,
    hours,
    gathers,
    outings,
    patch: [own(), own()],
    taste: [own(), own(), own(), own(), own()],
  };
}
const MORNING = {
  does: "rests",
  x: null,
  y: null,
  until: 0,
  why: null,
  clock: null,
  sleep: 0.3,
  needs: { thirst: 0.6, air: 0.4, company: 0.4 },
  habits: [],
};
/** The day of someone. Who has none yet, as in an old save, is in the middle of an ordinary one. */
export const dayOf = (d) => d.day ?? MORNING;
/** In their own house, with the door shut: who sleeps there sees nothing of what happens outside. */
export const abed = (d) => d.state === "home" && d.home !== null && !d.fears && dayOf(d).does === "sleeps";

/** What someone learned, for the page: null, or { gathers, why, hungry, caught }. `gathers` is true for who goes sooner than most,
 * and `why` is what made them so: "hunger", "trips", "friend" or "home". `hungry` is the last season that began with them
 * hungry, and `caught` the one when they learned about the rain, as turns from the first season of all. */
export const learnedOf = ({ craft }) =>
  craft
    ? { gathers: craft.at <= GATHERS, why: craft.why, hungry: craft.hungry ?? null, caught: craft.caught ?? null }
    : null;

/** `m` gives what the valley knows: see the hooks in SOCIETY.md. */
export function routine(m) {
  const { soul, seed, map } = m;
  const spots = places(map);
  const known = new Map();
  const of = (d) => {
    const key = `${d.family} ${d.life}`;
    if (!known.has(key)) known.set(key, nature(seed, d.family, d.life));
    return known.get(key);
  };
  const now = () => m.state.now;
  const set = (d, more) => {
    d.day = { ...dayOf(d), ...more };
  };
  const same = (a, b) => a.x === b.x && a.y === b.y;
  const tie = (d, o) =>
    d.ties?.find((t) => t.who === o.family && t.life === o.life)?.worth ??
    (d.home !== null && d.home === o.home ? 1 : 0);
  /** Someone close who died in this season. It is over when the season forgets the tie. */
  const lost = (d) => {
    const t = d.ties?.find((t) => t.worth >= FRIEND && m.state.dwellers[t.who]?.state === "dead");
    return t ? m.state.dwellers[t.who] : null;
  };

  const clamp = (v) => Math.max(LEAST, Math.min(MOST, v));
  /** How much is missing, from 0 to 1: of what the winter will ask from them, and of the dew of everyone, which is a drop for
   * each one and what the mill grinds in a day. */
  const lacks = (() => {
    let [at, common] = [-1, 0];
    return (d) => {
      const { dwellers, seeds, society, things } = m.state;
      if (at !== now()) {
        const many = dwellers.filter((o) => o.state !== "dead").length;
        const mill = things.some((t) => t.kind === "mill" && t.fixed && t.on);
        const day = mill ? (Math.max(0, many - CROWD) * SEASON) / LOAF : 0;
        [at, common] = [now(), between01(1 - seeds / (many + day))];
      }
      const need = Math.max(...NEEDS);
      const has =
        society?.way === "own"
          ? (d.has ?? 0) / need
          : society?.way === "band"
            ? (society.store ?? 0) / (need * Math.max(1, dwellers.filter(m.isHere).length))
            : 1;
      return Math.max(common, between01(1 - has));
    };
  })();
  /** What they learned of gathering: { at: the threshold, went: when they last came back with dew, hungry: the last season that
   * began with them hungry, why: what made them someone who gathers }. Who is new begins near those of their home. */
  function craft(d) {
    if (d.craft) return d.craft;
    const own = of(d).gathers;
    const mates =
      d.home === null ? [] : m.state.dwellers.filter((o) => o !== d && o.craft && o.home === d.home && m.isHere(o));
    const at = mates.length ? (own + mates.reduce((sum, o) => sum + o.craft.at, 0) / mates.length) / 2 : own;
    d.craft = { at: clamp(at), went: now(), hungry: null, caught: null, why: at <= GATHERS ? "home" : null };
    return d.craft;
  }
  function learns(d, by, why) {
    const c = craft(d);
    const at = clamp(c.at + by);
    d.craft = { ...c, at, why: at > GATHERS ? null : (c.why ?? why) };
  }
  /** Someone is back with dew. */
  function brings(d) {
    learns(d, -DOES_IT, "trips");
    d.craft.went = now();
    // A good field is the one of tomorrow too. One that is too far is not.
    if (now() - dayOf(d).set > TOO_FAR * SEASON) shifts(d);
    const p = m.homeOf(d);
    let many = 0;
    for (const o of m.state.dwellers) {
      if (many === SEEN_BY) break;
      if (o === d || !m.isHere(o) || o.fears || o.path.length || !same(m.where(o), p) || tie(o, d) < FRIEND) continue;
      learns(o, -SEES_IT, "friend");
      many++;
    }
  }
  /** The season has turned, and the winter took what it takes. */
  function season() {
    const turn = now() / SEASON;
    for (const d of m.state.dwellers) {
      if (!m.isHere(d)) continue;
      if (d.bare || (d.unfed ?? 0) >= LEAN) {
        learns(d, -HUNGRY_ONCE, "hunger");
        d.craft.hungry = turn;
      } else if (lacks(d) === 0) learns(d, PLENTY);
    }
    if (now() % YEAR === 0) news(turn);
  }
  /** Once a year at most: the village gathers more after a hunger, or someone became the one who gathers for the house. */
  function news(turn) {
    const last = now() / YEAR - 1;
    const all = m.state.dwellers.filter(m.isHere);
    const many = (d) => (d.brought?.year === last ? d.brought.many : 0);
    const sum = all.reduce((n, d) => n + many(d), 0) / Math.max(1, all.length);
    const before = m.state.rhythm?.brought ?? null;
    m.state.rhythm = { ...m.state.rhythm, brought: sum };
    const hungry = all.filter((d) => d.craft?.hungry !== null && turn - d.craft?.hungry <= 2 * SEASONS).length;
    // It is news only the first time.
    if (before && !m.state.rhythm.told && sum >= before * 1.2 && hungry * 4 >= all.length) {
      m.state.rhythm.told = true;
      return m.tell({
        what: "gathers more",
        many: Math.round(sum * 10) / 10,
        before: Math.round(before * 10) / 10,
        hungry,
      });
    }
    const found = all
      .filter((d) => d.home !== null && d.craft?.why && !d.craft.told && many(d) >= 4)
      .filter((d) => {
        const house = all.filter((o) => o.home === d.home);
        return house.length > 2 && many(d) * 2 > house.reduce((n, o) => n + many(o), 0);
      })
      .sort((a, b) => many(b) - many(a) || a.family - b.family)[0];
    if (!found) return;
    found.craft = { ...found.craft, told: true };
    m.tell({ what: "gatherer", family: found.family, life: found.life, many: many(found), why: found.craft.why });
  }

  /** Each BEAT: the clocks, the sleep and the needs of everyone. */
  function beat() {
    const { dwellers } = m.state;
    const hour = hourOf(now());
    const clocks = dwellers.map((d) =>
      m.isHere(d) ? (dayOf(d).clock ?? (hour + of(d).early + 1 - (1 - of(d).pace) / SUN / 6.3) % 1) : null,
    );
    const homes = new Map();
    for (const d of dwellers)
      if (clocks[d.family] !== null && d.home !== null) homes.set(d.home, [...(homes.get(d.home) ?? []), d]);
    let [a, b, many] = [0, 0, 0];
    for (const d of dwellers) {
      const clock = clocks[d.family];
      if (clock === null) continue;
      const day = dayOf(d);
      const free = !d.fears && d.state !== "hiding";
      // Who is afraid listens to nobody, and those who cannot bear each other do not walk together.
      let [pull, weight] = [0, 0];
      const hear = (o, w) => {
        const other = o && clocks[o.family];
        if (other === null || other === undefined) return;
        pull += w * wave(other - clock);
        weight += Math.abs(w);
      };
      if (free) {
        for (const t of d.ties ?? []) hear(dwellers[t.who], t.worth / TIE);
        if (d.home !== null) for (const o of homes.get(d.home)) if (o !== d) hear(o, 0.2);
      }
      const light = d.state === "hiding" ? 0 : SUN * wave(hour + of(d).early - clock);
      const next = clock + (BEAT / SEASON) * (of(d).pace + light + (TIED * pull) / Math.max(1, weight));
      const asleep = day.does === "sleeps" && d.state === "home";
      const sleep =
        d.state === "hiding" || d.state === "inside" || !d.day
          ? 0.2 + 0.6 * hour // as on any other day
          : asleep
            ? day.sleep * (1 - BEAT / RESTS)
            : day.sleep + ((1 - day.sleep) * BEAT) / TIRES;
      const needs = {};
      if (now() - craft(d).went > SEASON) learns(d, (FORGETS_IT * BEAT) / SEASON);
      for (const key of Object.keys(GROWS)) needs[key] = Math.min(1, day.needs[key] + BEAT / GROWS[key]);
      set(d, { clock: next - Math.floor(next), sleep, needs });
      a += wave(QUARTER * clock + 0.25);
      b += wave(QUARTER * clock);
      many++;
    }
    m.state.rhythm = { ...m.state.rhythm, order: many ? Math.min(1, Math.sqrt(a * a + b * b) / many) : 0 };
  }

  const sleepy = (d) => {
    const day = dayOf(d);
    const line = (day.does === "sleeps" ? UP : BED) + WAVE * wave((day.clock ?? hourOf(now())) - TOP_OF_DAY + 0.25);
    return day.sleep >= line;
  };
  /** They go home, or stay there. */
  function home(d, does, why, long) {
    const from = m.where(d);
    set(d, { does, why, x: null, y: null, until: now() + long });
    if (d.state === "out") m.walk(d, "back", from, m.homeOf(d), null);
  }
  const fits = (t, hour) => {
    const off = Math.abs(wave((t - hour) / 2)) / 3.1;
    return Math.max(0.15, 1 - (off / WIDE) ** 2);
  };

  /** Would they be home again before the night? */
  const inTime = (d, from, does, p) =>
    hourOf(now()) + (m.cost(from, p) + DOES[does].long + m.cost(p, m.homeOf(d))) / SEASON <
    BACK + (does === "works" ? LATE : 0);
  /** What they could do now, each with what it is worth to them. */
  function offers(d, view) {
    const [me, day, from] = [of(d), dayOf(d), m.where(d)];
    const roll = luck(seed, "day", d.family, now());
    const needs = {
      ...day.needs,
      hunger: between01((0.9 - view.satiety) / 0.5),
      tired: between01((0.9 - view.energy) / 0.5),
    };
    const clock = day.clock ?? hourOf(now());
    const habit = day.habits[Math.floor(hourOf(now()) * PARTS)];
    const others = m.state.dwellers.filter((o) => o !== d && m.isHere(o));
    const all = [];
    const add = (does, p, kind = 0) => {
      const o = DOES[does];
      if (FREE.includes(does) && (day.outings ?? 0) >= me.outings) return;
      const there = others.filter((o) => o.state === "out" && o.day && o.day.x === p.x && o.day.y === p.y);
      if (there.length >= o.room) return;
      const need = needs[o.need] * me.likes[o.need];
      const gain = does === "works" ? needs.dew : need ** 2 - Math.max(0, need - o.gives) ** 2;
      const mates = does === "works" ? 0 : there.reduce((sum, o) => sum + Math.max(-2, Math.min(3, tie(d, o))), 0);
      const key = does === "visits" ? `visits ${p.who}` : `${does} ${p.x} ${p.y}`;
      const used = habit?.key === key ? habit.worth : 0;
      const way = m.cost(from, p);
      if (!inTime(d, from, does, p)) return;
      const worth =
        (gain *
          Math.max(does === "works" ? ANY_TIME : 0, fits(clock, me.hours[does])) *
          (1 + HABIT * used) *
          Math.max(0.1, 1 + WITH * mates) *
          (0.7 + 0.6 * (me.taste[kind] ?? 0.5)) *
          (0.9 + 0.2 * roll())) /
        (1 + (does === "works" ? 0 : way / WALK));
      all.push({
        does,
        x: p.x,
        y: p.y,
        worth,
        key,
        why: used > 0.5 ? "habit" : mates >= FRIEND ? "friend" : o.need,
        who: p.who,
      });
    };
    for (const [i, p] of spots.entries()) {
      if ((p.spot !== "tree" && m.at(p.x, p.y)) || m.wet(p) || (d.knows && m.threatened(p))) continue;
      for (const does in DOES) if (DOES[does].spot === p.spot) add(does, p, i % 5);
    }
    const partner = partnerOf(m.state, d);
    const friend = others
      .filter(
        (o) =>
          tie(d, o) >= FRIEND &&
          (o.state === "home" || o.state === "out") &&
          !o.path.length &&
          dayOf(o).does !== "sleeps",
      )
      .sort((a, b) => (b === partner) - (a === partner) || tie(d, b) - tie(d, a) || a.family - b.family)[0];
    if (friend && !same(m.where(friend), from)) add("visits", { ...m.where(friend), who: friend.family }, 0);
    const toil = m.toil(d);
    const [s, t] = [lacks(d), craft(d).at];
    needs.dew = s ? (WORK * s * s) / (s * s + t * t) / toil : 0;
    if (toil < Infinity) {
      // A field from where they would not be back in time is too far, and they look for another one, a few at a time.
      for (let i = 0; i < 3 && hourOf(now()) < NOON && !inTime(d, from, "works", patch(d)); i++) shifts(d);
      add("works", patch(d));
    }
    return all.sort((a, b) => b.worth - a.worth);
  }
  /** Was this one caught once, or does someone of the house know it? */
  const wary = (d) =>
    (d.craft?.caught ?? null) !== null ||
    (d.home !== null &&
      m.state.dwellers.some((o) => o.home === d.home && m.isHere(o) && (o.craft?.caught ?? null) !== null));
  /** Nobody sets out through the rain that they see now. */
  const dry = (d, to) => {
    const way = m.way(m.where(d), to);
    return Boolean(way) && !way.some(m.wet);
  };
  /** On the way, before each step. Who knows the rain does not walk into it, and in the middle of it they stand under the
   * leaves until it is over. Then they go on. */
  function holds(d, next) {
    if (d.fears || !["gathering", "bringing", "out"].includes(d.state)) return false;
    const here = m.where(d);
    const wet = m.wet(here);
    if (!(wet || m.wet(next)) || !wary(d)) return false;
    d.wait = WAITS;
    if (!wet) return true;
    set(d, { does: "shelters", why: "rain", after: d.state, to: d.path.at(-1), x: here.x, y: here.y, until: 0 });
    Object.assign(d, { state: "out", path: [], step: 0 });
    return true;
  }
  /** Another field from now on. */
  const shifts = (d) => set(d, { moved: (dayOf(d).moved ?? 0) + 1 });
  /** Each one has their own piece of a field, and another one after they were hurt there. */
  function patch(d) {
    const { patch: p } = of(d);
    const moved = dayOf(d).moved ?? 0;
    const field = map.fields[m.sides[(Math.floor(p[0] * 2) + moved) % 2]];
    return field[Math.floor(((p[1] + moved * 0.37) % 1) * field.length)];
  }

  /** What they did at this hour is a little more likely tomorrow. */
  function learn(day, key) {
    const i = Math.floor(hourOf(now()) * PARTS);
    const old = day.habits[i];
    const habits = Array.from({ length: PARTS }, (_, k) => day.habits[k] ?? null);
    if (old?.key === key) habits[i] = { key, worth: old.worth + (1 - old.worth) * LEARNS };
    else if (!old || old.worth <= FORGETS) habits[i] = { key, worth: LEARNS };
    else habits[i] = { ...old, worth: old.worth - FORGETS };
    return habits;
  }

  /** Someone who walks nowhere, at home or out, each second. True when they set out. */
  function live(d) {
    const day = dayOf(d);
    const out = d.state === "out";
    // What breaks a day comes first, and the habits wait for them.
    const breaks = d.fears ? "fear" : d.offer ? "offer" : d.waits ? "hunger" : null;
    // Who is afraid sleeps too, with an ear to the door.
    const rests =
      (breaks === "fear" || breaks === "hunger") && !out && sleepy(d) && soul.look(d.world).activity !== "foraging";
    if (rests) {
      if (day.does !== "sleeps") home(d, "sleeps", "night", 0);
      return false;
    }
    if (breaks) {
      if (day.does !== "stays" || out) home(d, "stays", breaks, 0);
      return out;
    }
    if (day.does === "sleeps") {
      if (sleepy(d)) return false;
      set(d, { does: "rests", why: null, until: now(), outings: 0 });
    } else if (out && m.wet(m.where(d))) {
      // The rain only hurts who walks in it: they stand under the leaves until it is over.
      return false;
    } else if (out && day.does === "shelters") {
      const { after, to } = day;
      m.walk(d, after, m.where(d), to, null);
      if (after === "out") set(d, { does: "roams", why: "air", x: to.x, y: to.y });
      else set(d, { does: "works", why: "dew", x: to.x, y: to.y, until: 0 });
      return true;
    } else if (out && d.knows && m.threatened(m.where(d))) {
      home(d, "rests", "sky", IDLE[1]);
      return true;
    } else if (day.does !== "stays" && now() < day.until) return false;
    const view = soul.look(d.world);
    // A body that sleeps does not get up for this.
    if (view.activity === "sleeping") return false;
    if (sleepy(d)) {
      home(d, "sleeps", "night", 0);
      return out;
    }
    // Who lost the one they chose stays at home for a while, and has no outing until the grief is over.
    const grief = griefOf(m.state, d);
    if (grief && day.grief !== grief.at) {
      home(d, "mourns", "grief", SEASON / 4);
      set(d, { grief: grief.at });
      return out;
    }
    const gone = lost(d);
    if (gone && day.why !== "grief") {
      const p = m.homeOf(gone) ?? map.home;
      if (same(p, m.where(d))) home(d, "mourns", "grief", SEASON / 4);
      else go(d, { does: "mourns", x: p.x, y: p.y, why: "grief" }, SEASON / 8);
      return true;
    }
    // Who has nothing to eat gathers, or stays at home.
    const best = gone
      ? null
      : offers(d, view)
          .filter((o) => o.does === "works" || !(m.starves(d) || (grief && FREE.includes(o.does))))
          .slice(0, 4)
          .find((o) => {
            if (dry(d, o)) return true;
            // Their field is under the rain: today they try another one.
            if (o.does !== "works") return false;
            shifts(d);
            return dry(d, patch(d));
          });
    if (!best || best.worth < WORTH_IT) {
      home(d, gone ? "mourns" : "rests", gone ? "grief" : null, between(IDLE, luck(seed, "idle", d.family, now())));
      return out;
    }
    const o = DOES[best.does];
    const needs = { ...day.needs };
    if (o.need in needs) needs[o.need] = Math.max(0, needs[o.need] - o.gives);
    set(d, { needs, habits: learn(day, best.key) });
    if (best.does === "works") {
      if (!m.gather(d, patch(d))) {
        home(d, "rests", null, IDLE[1]);
        return out;
      }
      const { x, y } = d.path.at(-1) ?? best;
      set(d, { does: "works", x, y, why: best.why, until: 0, set: now() });
      return true;
    }
    if (FREE.includes(best.does)) set(d, { outings: (day.outings ?? 0) + 1 });
    call(d, best);
    go(d, best, o.long);
    return true;
  }
  function go(d, to, long) {
    const from = m.where(d);
    set(d, {
      does: to.does,
      x: to.x,
      y: to.y,
      why: to.why,
      until: now() + long,
      long,
      ...(to.who !== undefined && { who: to.who }),
    });
    if (same(from, to)) Object.assign(d, { state: "out", path: [], step: 0 });
    else m.walk(d, "out", from, to, null);
  }
  /** Who is at home with nothing to do sees a friend set out, and thinks again: so they go together, or not. */
  function call(d, to) {
    let many = 0;
    for (const o of m.state.dwellers) {
      if (many === 2 || o === d || o.state !== "home" || o.fears || dayOf(o).does !== "rests" || tie(o, d) < FRIEND)
        continue;
      if (DOES[to.does].room < 3) continue;
      set(o, { until: Math.min(dayOf(o).until, now() + 2) });
      many++;
    }
  }
  /** They are there. */
  function arrive(d) {
    d.path = [];
    set(d, { until: now() + (dayOf(d).long ?? IDLE[0]) });
  }
  /** The rain or a claw found them at work: from now on they gather somewhere else. */
  function hurt(d) {
    shifts(d);
    const p = m.where(d);
    for (const o of m.state.dwellers) {
      if (!m.isHere(o) || (o !== d && !o.path.length)) continue;
      const q = m.where(o);
      // A copy: the valley that was kept before this does not know of it.
      if (Math.hypot(p.x - q.x, p.y - q.y) <= SAW_IT && craft(o).caught === null)
        o.craft = { ...o.craft, caught: Math.floor(now() / SEASON) };
    }
  }
  /** A new life has its own days. */
  const heir = (d) => {
    d.day = undefined;
    d.craft = undefined;
  };
  /** trials: the light of the god. Someone with nothing to do goes there, for as long as it lasts. With no time it only
   * says if they could. */
  function calls(d, { x, y }, long, why = "sign") {
    if (!["home", "out"].includes(d.state) || dayOf(d).does === "sleeps" || sleepy(d)) return false;
    const from = m.where(d);
    if (!same(from, { x, y }) && !m.way(from, { x, y })) return false;
    if (long) go(d, { does: why === "picks" ? "picks" : "follows", x, y, why }, long);
    return true;
  }
  /** It went out: they think again about the day. Or they do not want to be near it, and go home. */
  const frees = (d) => set(d, { until: now() });
  const avoids = (d) => d.state === "out" && !d.fears && home(d, "rests", "sign", IDLE[1]);
  return { beat, live, arrive, hurt, heir, brings, season, lacks, holds, calls, frees, avoids };
}
