// One match: twelve families, three shelters and what the player asked for. It changes the world around the souls (where
// they are, an apple, the next life) and nothing in them. No screen here.
// A match is its seed plus the orders and when they came, so `replay` lives it again.

import { lacking } from "../game/body.js";
import { RISK } from "../game/pace.js";
import { APPLE_TREE, BRAMBLES, THORNS } from "../places.js";
import { cast } from "./cast.js";
import { fearOf } from "./fear.js";
import { between, luck } from "./luck.js";
import { past } from "./past.js";
import { FAMILIES, HUNGRY, LENGTH, OLD_AGE, ROAD, SHELTERS, TIME_HERE, VERSION, WALK } from "./rules.js";
import { forecast, openFrom } from "./sky.js";

const DANGEROUS = [THORNS, BRAMBLES];

/**
 * States of a dweller: "coming" by the road, "home", "going" to a shelter, "inside" it, "back" on the way home, "dead".
 * `family` never changes; `life` is 1, or 2 after an old one dies. `walk`: seconds until they arrive. `ends`: when an old
 * one dies, or null. `fears`: kept here because only a second in that place can change it.
 */
function settle(soul, seed, family) {
  const roll = luck(seed, "time", family);
  const when = ROAD[family - (FAMILIES - ROAD.length)];
  const comes = when ? between(when, roll) : 0;
  const ends = cast(seed)[family].old ? Math.max(between(OLD_AGE, roll), comes ? comes + TIME_HERE : 0) : null;
  const world = past(soul, seed, family);
  const state = comes ? "coming" : "home";
  return { family, life: 1, world, fears: fearOf(soul, world), state, shelter: null, goal: null, walk: 0, comes, ends };
}

export function begin(soul, seed) {
  const sky = forecast(seed);
  const dwellers = Array.from({ length: FAMILIES }, (_, family) => settle(soul, seed, family));
  const orders = [];
  const facts = [];
  let now = 0;
  let stops = [];
  let seen = null;

  const note = (what, { family, life }, more = {}) =>
    facts.push(Object.freeze({ at: now, what, family, life, ...more }));
  const holder = (shelter) => dwellers.find((dweller) => dweller.shelter === shelter) ?? null;
  const anyFree = () => Array.from({ length: SHELTERS }, (_, shelter) => holder(shelter)).includes(null);
  /** Nobody walks in the rain: whoever leaves now has to arrive before it starts. */
  const open = (place) => openFrom(sky[place], now) === now;
  const wanted = (place) => anyFree() && dwellers.some((who) => who.state === "home" && who.fears?.place === place);
  let paths = DANGEROUS.map(open);
  for (const dweller of dwellers) if (dweller.state === "home") note("came", dweller, { left: dweller.fears.left });

  const goHome = (dweller) => Object.assign(dweller, { state: "back", shelter: null, walk: WALK });

  const ORDERS = {
    /** Send someone from home to an empty shelter, which goes where their fear is. */
    shelter(family, shelter) {
      const dweller = dwellers[family];
      if (dweller?.state !== "home") return "busy";
      if (!(shelter >= 0 && shelter < SHELTERS) || holder(shelter)) return "taken";
      if (!dweller.fears) return "calm";
      const { place } = dweller.fears;
      if (!open(place)) return "rain";
      Object.assign(dweller, { state: "going", shelter, walk: WALK, goal: place });
      note("sent", dweller, { shelter, place });
      return null;
    },
    /** Call someone back before they heal. The calm they lived there still counts. */
    leave(family) {
      const dweller = dwellers[family];
      if (dweller?.state !== "inside") return "busy";
      if (!open(dweller.goal)) return "rain";
      note("called", dweller);
      goHome(dweller);
      return null;
    },
  };

  /** The old one dies and the heir is born at the apple tree, with the same calm still missing. */
  function pass(dweller) {
    note("died", dweller, { left: dweller.fears?.left ?? 0 });
    const world = soul.carry(soul.next_life(dweller.world), APPLE_TREE);
    const life = dweller.life + 1;
    Object.assign(dweller, {
      life,
      world,
      fears: fearOf(soul, world),
      state: "home",
      shelter: null,
      walk: 0,
      ends: null,
    });
    note("born", dweller, { left: dweller.fears?.left ?? 0 });
  }

  function arrive(dweller) {
    const inside = dweller.state === "going";
    dweller.world = soul.carry(dweller.world, inside ? dweller.goal : APPLE_TREE);
    dweller.state = inside ? "inside" : "home";
  }

  function live(dweller) {
    // Nobody is in the open when it rains, so no blow can reach them: the second is always calm.
    dweller.world = soul.second(dweller.world, true, true);
    const view = soul.look(dweller.world);
    if (view.dead) {
      note("lost", dweller, { left: dweller.fears?.left ?? 0, cause: view.cause });
      Object.assign(dweller, { state: "dead", shelter: null, walk: 0, ends: null });
      return;
    }
    // On the way back the body is still there for a while, and that calm counts too.
    if (view.place === dweller.fears?.place) {
      dweller.fears = fearOf(soul, dweller.world);
      if (!dweller.fears) note("healed", dweller);
    }
    if (dweller.state !== "inside") return;
    const needs = view.stress >= RISK && lacking(view).length > 0;
    if ((!dweller.fears || needs) && open(dweller.goal)) {
      if (dweller.fears) note("needed", dweller);
      goHome(dweller);
    }
  }

  /** One second of everyone. Answers why `skip` would stop here. */
  function second() {
    if (now >= LENGTH) return [];
    const free = anyFree();
    const reasons = new Set();
    const awake = [];
    const arrived = [];
    for (const dweller of dwellers) {
      if (dweller.state === "dead" || dweller.comes > now) continue;
      if (dweller.state === "coming") {
        dweller.state = "home";
        note("came", dweller, { left: dweller.fears.left });
        reasons.add("came");
      }
      if (dweller.ends !== null && now >= dweller.ends) {
        pass(dweller);
        reasons.add("died");
        continue; // the heir lives from the next second on
      }
      if (dweller.walk > 0 && --dweller.walk === 0) {
        arrive(dweller);
        arrived.push(dweller);
      }
      if (dweller.state === "inside" && dweller.goal === THORNS && soul.look(dweller.world).satiety < HUNGRY)
        dweller.world = soul.feed(dweller.world);
      awake.push(dweller);
    }
    for (const dweller of awake) live(dweller);
    for (const dweller of arrived)
      if (dweller.state === "home" && dweller.fears) {
        note("home", dweller, { left: dweller.fears.left });
        if (anyFree() && open(dweller.fears.place)) reasons.add("home");
      }
    if (awake.some((dweller) => dweller.state === "dead")) reasons.add("died");
    now += 1;
    if (!free && anyFree()) reasons.add("free");
    const were = paths;
    paths = DANGEROUS.map(open);
    if (DANGEROUS.some((place, i) => paths[i] && !were[i] && wanted(place))) reasons.add("dry");
    if (now >= LENGTH) reasons.add("over");
    stops = [...reasons];
    seen = null;
    return stops;
  }

  /** What the page can see. Nothing in it changes the match. */
  function read() {
    seen ??= Object.freeze({
      seed,
      now,
      over: now >= LENGTH,
      /** Why `skip` would stop here: "came", "died", "free", "dry", "home" (someone still afraid is back), "over". */
      stops: Object.freeze(stops),
      sky,
      coming: dwellers.filter((dweller) => dweller.state === "coming").length,
      shelters: Object.freeze(Array.from({ length: SHELTERS }, (_, shelter) => holder(shelter)?.family ?? null)),
      dwellers: Object.freeze(
        dwellers
          .filter((dweller) => dweller.state !== "coming")
          .map((dweller) => {
            const { family, life, state, shelter, goal, walk, ends, fears, world } = dweller;
            const ready = state === "home" && fears !== null && open(fears.place);
            return Object.freeze({
              family,
              life,
              state,
              shelter,
              /** The place of their shelter, or of the one they are coming back from. */
              goal: state === "home" ? null : goal,
              walk,
              /** Seconds an old one has left, or null. */
              old: ends === null ? null : ends - now,
              fears: fears && Object.freeze(fears),
              /** Can they set out now? Only the rain and the state count here, not whether a shelter is empty. */
              ready: ready || (state === "inside" && open(dweller.goal)),
              body: Object.freeze(soul.look(world)),
            });
          }),
      ),
    });
    return seen;
  }

  return {
    get view() {
      return read();
    },
    /** What happened so far, for story.js. */
    get facts() {
      return [...facts];
    },
    second,
    /** Seconds until something may ask for a choice, at most `limit` of them. Answers why it stopped, or []. */
    skip(limit) {
      for (let left = limit; left > 0 && now < LENGTH; left--) if (second().length) return stops;
      return [];
    },
    /** order("shelter", family, shelter) or order("leave", family). It is done at once, or it says why not. */
    order(name, ...rest) {
      const why = now >= LENGTH ? "over" : ORDERS[name](...rest);
      if (why) return { ok: false, why };
      orders.push([now, name, ...rest]);
      seen = null;
      return { ok: true };
    },
    /** Enough to live all of this again. */
    record: () => ({ version: VERSION, seed, seconds: now, orders: orders.map((order) => [...order]) }),
  };
}

/** Live a recorded match again. Null if it was played with other rules. */
export function replay(soul, { version, seed, seconds, orders }) {
  if (version !== VERSION) return null;
  const match = begin(soul, seed);
  const until = (at) => {
    while (match.view.now < at) match.second();
  };
  for (const [at, name, ...rest] of orders) {
    until(at);
    match.order(name, ...rest);
  }
  until(seconds);
  return match;
}
