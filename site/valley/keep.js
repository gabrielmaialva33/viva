// Keeps the valley in this browser, so that it is still there tomorrow. Nothing leaves the device.
//
// Each valley has three copies and a head, which says where the newest one is. A copy and its head are written in one
// transaction, so a page that dies in the middle leaves the others as they were. The copy that this visit began with is not
// written over until the next visit: if something goes wrong today, yesterday is still there.
//
// A page that closes gets no answer from the database any more, so it can't ask where the newest copy is. It leaves its
// valley as the `last` one, with the mark of the head that it knew, and who opens the valley next puts it in its place.
import { broken } from "../assets/valley/check.js";
import { read, write } from "../assets/valley/memory.js";
import { VERSION } from "../assets/valley/rules.js";

/** A choice of the player, or null. Some browsers do not let a page keep anything, and the game goes on without it. */
export function setting(key) {
  try {
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}
export function remember(key, value) {
  try {
    localStorage.setItem(key, value);
  } catch {
    // It is only forgotten when the page closes.
  }
}

/** What the player reads when a copy could not be opened (`fell`), or nothing can be kept. */
export const TELLS = {
  damaged: "A última lembrança deste jardim se perdeu. Ele volta de um pouco antes.",
  newer: "Este jardim foi guardado por um jogo mais novo. Aqui ele volta de um pouco antes.",
  lost: "As lembranças deste jardim não abrem mais. Ele começa de novo.",
  forgets: "Este navegador não está guardando o jardim. Ele dura enquanto esta página estiver aberta.",
};

const STORE = "valleys";
const COPIES = [0, 1, 2];
const headOf = (seed) => `${seed} head`;
const copyOf = (seed, slot) => `${seed} ${slot}`;
const lastOf = (seed) => `${seed} last`;
/** A valley that another one took the place of, by the wish of the player or because its rules are newer. */
const asideOf = (seed) => `${seed} aside`;
/** Where the first version of this file kept the newest copy, and the last one that could be opened. */
const oldOf = (seed) => [seed, `${seed} good`];

const asked = (request) =>
  new Promise((done, fail) => {
    request.onsuccess = () => done(request.result);
    request.onerror = () => fail(request.error);
  });

let door = null; // the promise of the database
let base = null; // and the database, when it is open: a page that closes has no time to wait for it
function database() {
  door ??= new Promise((done, fail) => {
    const request = indexedDB.open("viva-valley", 1);
    request.onupgradeneeded = () => request.result.createObjectStore(STORE);
    request.onerror = () => fail(request.error);
    request.onsuccess = () => {
      base = request.result;
      base.onclose = forget;
      base.onversionchange = () => {
        base?.close();
        forget();
      };
      done(base);
    };
  });
  door.catch(forget);
  return door;
}
function forget() {
  door = null;
  base = null;
}
/** One transaction: everything that `work(shelf)` asks for is kept, or nothing is. It is over when it is on the disk. */
function deal(base, mode, work) {
  return new Promise((done, fail) => {
    const whole = base.transaction(STORE, mode);
    let answer;
    let why = null;
    whole.oncomplete = () => done(answer);
    whole.onabort = () => fail(why ?? whole.error ?? new Error("The browser gave up."));
    work(whole.objectStore(STORE)).then(
      (given) => (answer = given),
      (error) => {
        why = error;
        try {
          whole.abort();
        } catch {
          fail(error); // it was over already
        }
      },
    );
  });
}
async function within(mode, work) {
  // Not a single wait if it is open.
  const open = base ?? (await database());
  try {
    return await deal(open, mode, work);
  } catch (error) {
    // Safari closes the database of a page that was in the back for long, and only says so when it is used.
    if (error?.name !== "InvalidStateError" && error?.name !== "UnknownError") throw error;
    forget();
    return deal(await database(), mode, work);
  }
}

/** A moment when the picture needs nothing. Safari can't say when that is, so there it is after the next frame. */
const quiet = () =>
  new Promise((done) =>
    globalThis.requestIdleCallback ? requestIdleCallback(done, { timeout: 60 }) : setTimeout(done),
  );
/** A state with its souls as text. */
const text = (d, shapes) => souls(d, (world) => write(world, shapes));
/** Each soul that someone has: their own, or the one that is kept of who died (altar.js). */
const souls = ({ gone, ...d }, as) => ({
  ...{ ...d, world: d.world && as(d.world) },
  ...(gone && { gone: { ...gone, world: gone.world && as(gone.world) } }),
});
const pack = (state, shapes) => ({ ...state, dwellers: state.dwellers.map((d) => text(d, shapes)) });
/** The same, and it stops between two souls, so that the picture never does. */
async function packSlowly(state, shapes) {
  const dwellers = [];
  for (const d of state.dwellers) {
    dwellers.push(text(d, shapes));
    if (d.world) await quiet();
  }
  return { ...state, dwellers };
}
const unpack = (state, shapes) => ({
  ...state,
  dwellers: state.dwellers.map((d) => souls(d, (world) => read(world, shapes))),
});

/** A copy as the game uses it. It throws when the copy is not whole, with `fell` when the reason is its age. */
export function opened(copy, seed, shapes, renew) {
  const { version } = copy;
  if (!(Number.isInteger(version) && version >= 4 && version <= VERSION))
    throw Object.assign(new Error(`rules ${version}`), { fell: version > VERSION ? "newer" : "damaged" });
  const [mine, alone] = [copy.mine, copy.alone].map((kept) => {
    const state = unpack(kept, shapes);
    return version === VERSION ? state : renew(state, seed);
  });
  const why = broken(mine) ?? broken(alone);
  if (why) throw new Error(`broken: ${why}`);
  return { ...copy, mine, alone };
}

/** What this page knows of each valley. `mark`: of the newest copy, undefined when there is none. `ours`: the marks of the
 * copies that it read or wrote, and another mark in the head means that another page wrote it. `begun`: the copy that this visit began with. `bad`: those that could not be opened. */
const known = new Map();
function about(seed) {
  if (!known.has(seed)) known.set(seed, { mark: null, ours: new Set(), begun: null, bad: [] });
  return known.get(seed);
}
let turn = 0;

const headIn = async (shelf, seed) => (await asked(shelf.get(headOf(seed)))) ?? (await asked(shelf.get(seed)));
/** The place for the next copy: a damaged one, an empty one, or else the oldest that is not the one of the last visit. */
const placeIn = (order, { bad, begun }) =>
  bad.find((slot) => order.includes(slot)) ??
  COPIES.find((slot) => !order.includes(slot)) ??
  order.findLast((slot) => slot !== begun);

/** Put a copy in its place. `lean`: the disk is full, so the newest of the others stays and the rest goes.
 * `aside`: the newest one of now is set aside, and whoever plays it now can't write over the new one. */
const put = (seed, copy, { lean = false, aside = false } = {}) =>
  within("readwrite", async (shelf) => {
    const mine = about(seed);
    const head = await headIn(shelf, seed);
    if (head && !aside && !mine.ours.has(head.mark)) return false;
    const order = head?.order ?? [];
    if (aside && head) {
      const now = head.order ? await asked(shelf.get(copyOf(seed, order[0]))) : head;
      if (now) shelf.put(now, asideOf(seed));
    }
    const slot = placeIn(order, mine);
    const rest = order.filter((other) => other !== slot).slice(0, lean ? 1 : COPIES.length);
    if (lean) {
      shelf.delete(asideOf(seed));
      for (const other of COPIES) if (!rest.includes(other)) shelf.delete(copyOf(seed, other));
    }
    shelf.delete(lastOf(seed));
    shelf.put(copy, copyOf(seed, slot));
    shelf.put({ mark: copy.mark, order: [slot, ...rest] }, headOf(seed));
    if (rest.length) for (const key of oldOf(seed)) shelf.delete(key);
    if (!aside) {
      mine.ours.add(copy.mark);
      mine.mark = copy.mark;
    }
    mine.bad = mine.bad.filter((other) => other !== slot);
    return true;
  });

/** Everything is asked for in this moment, and nothing is waited for. */
function leave(seed, copy, mine) {
  mine.ours.add(copy.mark);
  return new Promise((done, fail) => {
    const whole = base.transaction(STORE, "readwrite");
    whole.oncomplete = () => done(true);
    whole.onabort = () => fail(whole.error ?? new Error("The browser gave up."));
    whole.objectStore(STORE).put({ copy, after: mine.mark }, lastOf(seed));
    whole.commit?.();
  });
}
/** Puts the copy of a page that closed in its place. If another page has written since, it is an old one. */
async function settle(seed) {
  const found = await within("readonly", async (shelf) => {
    const last = await asked(shelf.get(lastOf(seed)));
    return last && { ...last, head: await headIn(shelf, seed) };
  });
  if (!found || found.after !== found.head?.mark) return;
  about(seed).ours.add(found.after);
  await put(seed, found.copy).catch(() => put(seed, found.copy, { lean: true }));
}

/** `valley`: { mine, alone, ...anything plain }. It says false, and keeps nothing, when another page has written since. What
 * is broken does not take the place of what is whole. `now`: the page may close, so it does not wait for a quiet moment.
 * `aside`: this valley comes from outside, and the one that was here is set aside. */
export async function store(seed, { mine, alone, ...more }, shapes, { now = false, aside = false } = {}) {
  const why = broken(mine) ?? broken(alone);
  if (why) throw new Error(`The valley is broken: ${why}.`);
  turn += 1;
  const own = turn;
  const souls = now
    ? { mine: pack(mine, shapes), alone: pack(alone, shapes) }
    : { mine: await packSlowly(mine, shapes), alone: await packSlowly(alone, shapes) };
  // A newer copy was made while this one waited.
  if (own !== turn) return true;
  const copy = { ...more, ...souls, mark: `${Date.now()} ${Math.random()}`, version: VERSION };
  if (now && base && about(seed).mark !== null) {
    try {
      return await leave(seed, copy, about(seed));
    } catch {
      // The page may be there still: then it is kept in the other way.
    }
  }
  try {
    return await put(seed, copy, { aside });
  } catch (error) {
    // The valley that was here must not go to make room for the one from outside.
    if (error?.name !== "QuotaExceededError" || aside) throw error;
    return put(seed, copy, { lean: true });
  }
}

/** The newest copy of a valley as it is on the disk, with its souls as text, or null. */
export async function newest(seed) {
  await settle(seed);
  return within("readonly", async (shelf) => {
    const head = await headIn(shelf, seed);
    return (head?.order ? await asked(shelf.get(copyOf(seed, head.order[0]))) : head) ?? null;
  });
}
/** Has nobody else written this valley since this page did? */
export const isOurs = async (seed) => {
  const head = await within("readonly", (shelf) => headIn(shelf, seed));
  return !head || about(seed).ours.has(head.mark);
};

/** The valley of a seed as it was left, or null if there is none. `renew` brings a state of older rules up to date. When the
 * newest copy can't be opened it is the one before, and `fell` says why: "damaged" or "newer" (see TELLS). When none can, it
 * throws, with `fell: "lost"`. */
export async function recall(seed, shapes, renew) {
  await settle(seed);
  const { head, keys } = await within("readonly", async (shelf) => {
    const head = await headIn(shelf, seed);
    return { head, keys: [...(head?.order ?? []).map((slot) => copyOf(seed, slot)), ...oldOf(seed)] };
  });
  known.delete(seed);
  const mine = about(seed);
  mine.mark = head?.mark;
  if (!head) return null;
  mine.ours.add(head.mark);
  let fell = null;
  for (const [i, key] of keys.entries()) {
    const copy = await within("readonly", (shelf) => asked(shelf.get(key)));
    const slot = head.order?.[i];
    if (!copy && slot === undefined) continue;
    try {
      const valley = opened(copy, seed, shapes, renew);
      mine.begun = slot ?? null;
      return { ...valley, fell };
    } catch (error) {
      console.warn("A copy of the valley could not be opened.", error);
      const why = error.fell ?? "damaged";
      // A newer game can open it again.
      if (!fell && why === "newer")
        await within("readwrite", async (shelf) => shelf.put(copy, asideOf(seed))).catch(() => {});
      fell ??= why;
      if (slot !== undefined && why === "damaged") mine.bad.push(slot);
    }
  }
  throw Object.assign(new Error("No copy of the valley could be opened."), { fell: "lost" });
}

/** When the valley that was set aside was left ({ now }), or null. */
export const aside = (seed) =>
  within("readonly", async (shelf) => {
    const copy = await asked(shelf.get(asideOf(seed)));
    return copy ? { now: copy.mine?.now } : null;
  });
/** The valley that was set aside comes back, and the one that is here is set aside. Open the page again after it. */
export const swap = (seed) =>
  within("readwrite", async (shelf) => {
    const [head, back] = [await headIn(shelf, seed), await asked(shelf.get(asideOf(seed)))];
    if (!head?.order || !back) return false;
    const key = copyOf(seed, head.order[0]);
    const now = await asked(shelf.get(key));
    const mark = `${Date.now()} ${Math.random()}`;
    shelf.put({ ...back, mark }, key);
    shelf.put({ ...head, mark }, headOf(seed));
    if (now) shelf.put(now, asideOf(seed));
    else shelf.delete(asideOf(seed));
    return true;
  });
