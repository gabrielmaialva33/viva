// What the browser does for the valley: when it is saved, which page plays it, and that it is not thrown away.
//
// One page plays a valley at a time. It holds a lock with the name of the valley. Another page that wants to play asks
// for it: who has it saves first and then lets go, so nothing is lost. A page that does not answer is asleep, and a page
// that goes to sleep has already saved, so its lock can be taken. Without locks the mark of each copy still keeps a page
// from writing over what another one wrote (see keep.js).
import { isOurs, store, TELLS } from "./keep.js";

/** What the page says about itself. `play` is a button. */
export const TABS = {
  taken: "Este jardim está aberto em outra aba.",
  play: "Jogar aqui",
  given: "Este jardim continua em outra aba. Nada se perdeu.",
  waits: "Chamando o jardim…",
  refused: "A outra aba ainda não conseguiu guardar o jardim. Tente de novo.",
};

/** Milliseconds between two saves. A full village is 4 MB, so more often would only wear the disk: to leave saves too. */
const EVERY = 30_000;
/** What the player did is kept sooner: on an iPhone a page that is closed can't save any more, and this is all it can lose. */
const SOON = 10_000;
/** How long another page can take to save and let go. */
const PATIENCE = 4000;
const named = (seed) => `viva-valley ${seed}`;
/** The valleys that this page plays. */
const playing = new Set();
const wait = (ms, answer) => new Promise((done) => setTimeout(done, ms, answer));
const locks = globalThis.navigator?.locks;

/**
 * `read()`: { mine, alone, track } as they are now, or null when there is nothing to keep yet. `say(text)`: one line for the
 * player. `lost(text)`: this page does not play any more; stop the time and show the text with the button TABS.play, which
 * calls `take()`. `reload`: only the tests give it.
 */
export function create({ seed, shapes, read, say, lost, reload = () => location.reload() }) {
  let here = false; // does this page play the valley?
  let free = null; // lets go of the lock
  let kept = null; // the state that was saved last
  let warned = false;
  let resting = false; // it had the valley when it went to sleep
  let saving = Promise.resolve();

  let forced = false; // something else than the valley changed
  let last = { mine: null, done: null }; // the save that could not wait, which the page may ask for twice as it closes
  function write(now) {
    const valley = here ? read() : null;
    if (!valley || (kept === valley.mine && !forced)) return Promise.resolve(true);
    if (last.mine === valley.mine && !forced) return last.done;
    forced = false;
    const done = keep(valley, now);
    if (now) last = { mine: valley.mine, done };
    return done;
  }
  async function keep(valley, now) {
    try {
      if (await store(seed, valley, shapes, { now })) {
        kept = valley.mine;
        return true;
      }
      leave(TABS.taken);
    } catch (error) {
      console.warn("The valley could not be saved.", error);
      if (!warned) say(TELLS.forgets);
      warned = true;
      last = { mine: null, done: null }; // the next one tries again
    }
    return false;
  }
  /** At a quiet moment, and one at a time. */
  function save() {
    saving = saving.then(() => write(false));
    return saving;
  }
  function open() {
    free?.();
    free = null;
    here = false;
    playing.delete(named(seed));
  }
  function leave(text) {
    if (!here) return;
    open();
    lost(text);
  }

  /** True when this page has the valley. */
  function lock(options) {
    if (!locks) {
      here = true;
      return Promise.resolve(true);
    }
    return new Promise((done) => {
      let mine = null;
      locks
        .request(named(seed), options, (got) => {
          if (!got) return done(false);
          here = true;
          playing.add(named(seed));
          done(true);
          return new Promise((go) => {
            mine = go;
            free = go;
          });
        })
        .catch(() => {
          // Nobody gave it in time, or another page took it.
          done(false);
          if (mine && free === mine) leave(TABS.given);
        });
    });
  }

  let channel = null;
  function listen() {
    if (!globalThis.BroadcastChannel) return;
    channel = new BroadcastChannel(named(seed));
    channel.onmessage = async ({ data }) => {
      if (data !== "ask" || !here) return;
      // If it can't be saved it only lives here, so it stays here.
      if (await write(true)) leave(TABS.given);
      else if (here) channel?.postMessage("no");
    };
  }

  /** Before the valley is read. False when another page plays it: show TABS.taken and the button. */
  async function hold() {
    if (!channel) listen();
    return here || lock({ ifAvailable: true });
  }
  /** The button "Jogar aqui". True: this page has the valley now, as the other one left it. Open the page again, or read it.
   * False: the other page could not save it, and keeps it. */
  async function take() {
    if (await hold()) return true;
    const stop = new AbortController();
    const got = lock({ signal: stop.signal });
    const no = new Promise((done) => {
      if (!channel) return;
      const hear = ({ data }) => data === "no" && done("no");
      channel.addEventListener("message", hear, { signal: stop.signal });
    });
    channel?.postMessage("ask");
    const answer = await Promise.race([got, no, wait(PATIENCE, "asleep")]);
    if (answer === true) return true;
    stop.abort();
    // It can come in the same moment as the end of the patience.
    if (await got) return true;
    return answer === "asleep" && lock({ steal: true });
  }

  /** The page goes to the back or closes: saved at once, in this same moment, because there may be no other. */
  function rest() {
    return write(true);
  }
  const turn = () => globalThis.document?.hidden || save();
  const clock = setInterval(turn, EVERY);
  let due = null;
  function soon() {
    due ??= setTimeout(() => {
      due = null;
      turn();
    }, SOON);
  }
  function hide() {
    rest();
    resting = here;
    // The save has begun before this, and who reads the valley waits for it. A page that sleeps with the lock would stop the
    // others, and the browser would not keep it to go back to.
    open();
    channel?.close();
    channel = null;
  }
  /** Back from the memory of the browser, as it was. Another page may have played since. */
  async function show(event) {
    if (!event.persisted || !resting) return;
    resting = false;
    here = true; // so that it can be lost
    listen();
    if (!locks || (await lock({ ifAvailable: true }))) {
      if (!(await isOurs(seed).catch(() => true))) reload();
    } else leave(TABS.taken);
  }
  // Safari forgets what a page writes in `pagehide`, and keeps what it wrote in the moment before.
  globalThis.addEventListener?.("beforeunload", rest);
  globalThis.addEventListener?.("pagehide", hide);
  globalThis.addEventListener?.("pageshow", show);

  return {
    hold,
    take,
    save,
    /** After each gesture of the player. */
    soon,
    /** What is kept with the valley changed, and the valley itself did not. */
    now() {
      forced = true;
      return save();
    },
    rest,
    /** The valley that was read is the one that is saved: nothing to do until it changes. With null, there is something
     * beside it that has to be saved. */
    read(mine) {
      last = { mine: null, done: null };
      kept = mine;
    },
    get here() {
      return here;
    },
    stop() {
      clearInterval(clock);
      clearTimeout(due);
      globalThis.removeEventListener?.("beforeunload", rest);
      globalThis.removeEventListener?.("pagehide", hide);
      globalThis.removeEventListener?.("pageshow", show);
      open();
      channel?.close();
      channel = null;
    },
  };
}

/** Is another page playing this valley? */
export async function taken(seed) {
  const { held = [] } = (await locks?.query()) ?? {};
  return !playing.has(named(seed)) && held.some((lock) => lock.name === named(seed));
}

let asks = true;
/** The player has made something worth keeping: ask the browser not to throw it away when it needs room. Once in a visit.
 * Chrome and Safari answer by themselves, Firefox asks the player. */
export async function stay() {
  if (!asks || !navigator.storage?.persist) return;
  asks = false;
  try {
    if (!(await navigator.storage.persisted())) await navigator.storage.persist();
  } catch {
    // Then it stays as it is.
  }
}

/** Milliseconds without a new file before the visit is kept. */
const STILL = 4000;
/** The valley opens again without a connection after one visit. The worker of the site (sw.js) keeps the files that this visit
 * used, which are those of the chosen quality. Only over https, as in the rest of the site. `anywhere`: for the tests. */
export async function offline(anywhere = false) {
  if (!navigator.serviceWorker || !(anywhere || location.protocol === "https:")) return;
  try {
    await navigator.serviceWorker.register(new URL("../sw.js", import.meta.url));
    const site = await navigator.serviceWorker.ready;
    const files = new Set();
    const add = (address) => {
      const url = new URL(address, location.href);
      if (url.origin === location.origin) files.add(url.origin + url.pathname);
    };
    for (const link of document.querySelectorAll("link[href]")) add(link.href);
    const page = location.origin + location.pathname;
    const made = Date.parse(document.lastModified);
    let still;
    new PerformanceObserver((list) => {
      for (const entry of list.getEntries()) add(entry.name);
      clearTimeout(still);
      still = setTimeout(() => site.active?.postMessage({ keep: { page, made, files: [...files] } }), STILL);
    }).observe({ type: "resource", buffered: true });
  } catch (error) {
    console.warn("The valley will need a connection.", error);
  }
}
