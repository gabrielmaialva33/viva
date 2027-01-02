// The great stories come to the stage: the camera goes to where it happens, the time of the valley waits, one line says what
// it is, and then everything is as the player left it. Nothing here changes the valley, the speed or the camera of the
// player: while a scene is on, the stage only gets another view. It is rare, the greatest first, and any press ends it.
import { tells, why } from "./chronicle.js";

/** How great each story is. What is not here stays on the line of news. */
export const GREAT = {
  ...{ feast: 9, murmur: 9, offering: 9, revenge: 9, exile: 8, pushed: 7, murder: 7, pardon: 6 },
  ...{ word: 10, called: 10, theft: 6, fled: 10 }, // trials
};
/** With less than this, there is no crowd to see. */
const CROWD = 6;
/** Milliseconds of the clock on the wall. After a scene there is none for a good while, and a smaller one waits longer.
 * The same kind again waits most of all. */
export const RESTS = { great: 4 * 60_000, small: 8 * 60_000, same: 15 * 60_000 };
/** From here on a story is great, see RESTS. */
const GREATEST = 8;
/** How long a story waits for the hand of the player to be free. A blow does not wait: it happens now. */
export const WAITS = { crowd: 20_000, blow: 900 };
/** How long the camera takes to go, how long it stays, and how long it takes to come back. */
export const TAKES = { goes: 650, stays: 3400, back: 450 };
/** When nothing may fly: the dark comes and goes, and the picture changes in the middle of it. */
const DARK = 420;
/** After a press that ends it, the next one is still not for the valley: a browser makes a click of each touch. */
const SWALLOWS = 350;
/** What has to be seen, in pixels of the picture: wide, high, and how far over the feet its middle is. */
const ROOM = { feast: [236, 152, 16], murmur: [190, 120, -14], blow: [120, 76, 8], ring: [168, 104, 8] };

/** It happens now, in a place, between two of them. */
const blow = (e) => e.what === "murder" || e.what === "theft";
export const kind = (e) => (e.what === "murder" && e.revenge ? "revenge" : e.what);

/** How great this story is for this player, or 0. Who the player follows makes it greater. */
export function worth(e, follows = () => false) {
  const great = GREAT[kind(e)];
  if (!great || (e.what === "feast" && e.many < CROWD) || (e.what === "murmur" && e.many < CROWD)) return 0;
  // Only who was caught with something: from that comes the word of the valley. And what it says again is known.
  if ((e.what === "theft" && !(e.seen && e.many && e.cause === "hunger")) || (e.what === "word" && e.old)) return 0;
  const known = [
    [e.family, e.life],
    [e.with, e.withLife],
  ].some(([family, life]) => family !== undefined && follows(family, life));
  return great + (known ? 3 : 0);
}

/** May it be on the stage now? `past`: [{ at, kind }], the ones that were. */
export function rested(e, value, past, now) {
  const last = past.at(-1);
  if (last && now - last.at < (value >= GREATEST ? RESTS.great : RESTS.small)) return false;
  return !past.some((p) => p.kind === kind(e) && now - p.at < RESTS.same);
}

/** The greatest of the ones that wait, or null. `waiting`: [{ e, worth, since }]. Of two equal ones, the newest. */
export const greatest = (waiting) => waiting.reduce((a, b) => (a && a.worth > b.worth ? a : b), null);

/** One short line, in the time of now. `name(family, life)`. `mark`: who the one who died had killed, if anyone. */
export function says(e, name, mark = null) {
  const who = e.family === undefined ? "" : name(e.family, e.life);
  switch (e.what) {
    case "feast":
      return `Festa para você: ${e.many} vivas cantam.`;
    case "offering":
      return `Para acalmar você, o vale manda ${who} embora.`;
    case "exile":
      return `O vale manda ${who} embora: ${e.go} contra ${e.stay}.`;
    case "pushed":
      return `${e.many} vivas viram as costas para ${who}.`;
    case "theft":
      return `${who} rouba o orvalho de ${name(e.with, e.withLife)}, e alguém vê.`;
    case "word": {
      const sum = `${Math.max(e.go, e.stay)} contra ${Math.min(e.go, e.stay)}`;
      if (e.says === "go") return `O vale dá a palavra: quem rouba vai embora. ${sum}.`;
      return `O vale dá a palavra: ${who} fica. ${e.go === e.stay ? "Deu empate" : sum}.`;
    }
    case "fled":
      return e.many > 1
        ? `${who} e mais ${e.many - 1} vão embora juntas. Odeiam você.`
        : `${who} vai embora. Odeia você.`;
    case "called":
      return `${who} volta do lugar de onde ninguém volta.`;
    case "pardon":
      return `O vale deixa ${who} ficar: ${e.stay} contra ${e.go}.`;
    case "murder": {
      const called = name(e.with, e.withLife);
      const other = called === who ? `outra ${called}` : called;
      if (e.revenge && mark) return `${who} mata ${other}, que já matou ${name(mark.family, mark.life)}.`;
      const because = why(e.cause, other);
      return `${who} mata ${other}${because ? `, porque ${because}` : ""}.`;
    }
    default:
      return tells(e, name);
  }
}

const soft = (k) => k * k * k * (k * (k * 6 - 15) + 10);
const clamp = (v) => Math.min(1, Math.max(0, v));

const STYLE = `
#scene { position: fixed; inset: 0; z-index: 7; touch-action: none; cursor: pointer; user-select: none; color: #fff4e2; --low: clamp(64px, 15vh, 150px); }
#scene > i { position: absolute; left: 0; right: 0; height: 0; background: #12061c; transition: height 0.4s cubic-bezier(0.6, 0, 0.2, 1); }
#scene > i:first-child { top: 0; }
#scene > i + i { bottom: 0; }
#scene.on > i { height: clamp(28px, 8vh, 80px); }
#scene.on > i + i { height: calc(var(--low) + env(safe-area-inset-bottom)); }
#scene p { position: absolute; left: 0; right: 0; bottom: env(safe-area-inset-bottom); height: var(--low); display: grid; place-content: center;
  margin: 0; padding: 0 max(5vw, 12px); text-align: center; text-wrap: balance; font: 500 clamp(1.25rem, 3.2vmin + 0.5rem, 2.25rem) / 1.12 "Pixelify Sans", "Bricolage Grotesque", sans-serif;
  opacity: 0; transition: opacity 0.25s steps(5); font-variant-ligatures: none; }
#scene.on p { opacity: 1; }
#scene b { position: absolute; inset: 0; background: #12061c; opacity: 0; transition: opacity ${DARK / 2}ms linear; }
#scene.dark b { opacity: 1; }
.scene .panel, .scene .window, .scene #heirs, .scene #dock, .scene #goal, .scene #news, .scene #tip, .scene #toward, .scene #alarm, .scene #age { opacity: 0; transition: opacity 0.25s steps(4); pointer-events: none; }
@media (max-height: 480px) { #scene { --low: 56px; } #scene p { font-size: 1.25rem; } }
@media (prefers-reduced-motion: reduce) { #scene > i, #scene p { transition: none; } }`;

/**
 * `canvas`, `still` (no motion), `name(family, life)` and `stage()`. `cam` is the camera of the player, which is only read.
 * `map.home` is where the tree is. `on()`: does the player want to see them? `follows(family, life)`: see follow.js.
 */
export function create({ canvas, still, name, stage, cam, map, reading, on, follows }) {
  const dpr = () => window.devicePixelRatio || 1;
  let seen = null; // the facts before this one are known
  let waiting = []; // [{ e, worth, since }]
  let past = []; // [{ at, kind }]
  let show = null; // { e, from, leaves, at, zoom, done }
  let box = null;
  let view = null; // what the stage was last given

  function overlay() {
    if (box) return box;
    document.head.append(Object.assign(document.createElement("style"), { textContent: STYLE }));
    box = Object.assign(document.createElement("div"), { id: "scene", hidden: true });
    const line = Object.assign(document.createElement("p"), { role: "status" });
    box.append(document.createElement("i"), document.createElement("i"), line, document.createElement("b"));
    for (const kind of ["pointerdown", "wheel", "contextmenu"])
      box.addEventListener(kind, (e) => {
        if (e.cancelable) e.preventDefault();
        skip();
      });
    document.body.append(box);
    return box;
  }
  const keyed = (e) => {
    if (["Shift", "Control", "Alt", "Meta"].includes(e.key)) return;
    e.preventDefault();
    e.stopImmediatePropagation();
    skip();
  };
  const lasts = () => (still ? DARK / 2 : TAKES.goes) + TAKES.stays;
  function skip() {
    if (show) show.leaves = Math.min(show.leaves, performance.now());
  }

  /** The place of a story, in the picture, or null when it cannot be seen any more. */
  function where(e) {
    const { home } = map;
    if (e.what === "feast" || e.what === "murmur") return stage().project(home.x, home.y);
    if (blow(e)) return e.x === undefined ? null : stage().project(e.x, e.y);
    const at = stage().whereIs(e.family);
    return at && { x: at.x, y: at.y };
  }
  function begin(e, now, m) {
    const at = where(e);
    if (!at) return false;
    // A crowd around the tree stands where there is room: the camera sees the two of them.
    // Around who the valley judges, and around who came back, they stand as around who is sent away or may stay.
    const like = { word: e.says === "go" ? "exile" : "pardon", called: "pardon", fled: "exile" }[e.what];
    const crowd = blow(e) ? null : stage().plays(like ? { ...e, what: like } : e, m, now / 1000, reading);
    const k = e.family === undefined ? 0.6 : 1;
    if (crowd) Object.assign(at, { x: at.x + (crowd.x - at.x) * k, y: at.y + (crowd.y - at.y) * k });
    const [wide, high, up] = ROOM[e.what] ?? (blow(e) ? ROOM.blow : ROOM.ring);
    const low = innerHeight <= 480 ? 56 : Math.min(150, Math.max(64, innerHeight * 0.15));
    const top = Math.min(80, Math.max(28, innerHeight * 0.08));
    const fits = Math.min(innerWidth / wide, (innerHeight - low - top) / high) * dpr();
    const zoom = Math.max(1, Math.floor(fits));
    // The middle of what is free between the two bars, and not the middle of the screen.
    const down = (((low - top) / 2) * dpr()) / zoom;
    show = { e, from: now, leaves: now + lasts(), zoom, at: { x: at.x, y: at.y - up + down } };
    const victim = m.state.dwellers[e.with];
    const mark = victim?.life === e.withLife ? victim?.mark : null;
    overlay().hidden = false;
    box.querySelector("p").textContent = says(e, name, mark);
    void box.offsetWidth;
    box.classList.add("on");
    box.classList.toggle("dark", still);
    document.body.classList.add("scene");
    addEventListener("keydown", keyed, true);
    past = [...past.slice(-20), { at: now, kind: kind(e) }];
    waiting = [];
    return true;
  }
  function finish() {
    show = null;
    view = null;
    stage().rests();
    removeEventListener("keydown", keyed, true);
    document.body.classList.remove("scene");
    box.classList.remove("on", "dark");
    setTimeout(() => {
      if (!show) box.hidden = true;
    }, SWALLOWS);
  }

  return {
    /** Is there a scene now? Then the time of the valley waits. */
    get on() {
      return show !== null;
    },
    /** What is on the screen instead of what the camera of the player sees: { view, size, zoom }, or null. */
    get view() {
      return view;
    },
    /** Once in each picture. `free(blow)`: may the camera go now? */
    see(m, now, free) {
      const { state } = m;
      if (seen === null || state.told < seen) {
        seen = state.told;
        waiting = [];
      }
      if (state.told > seen) {
        if (on())
          for (const e of state.facts) {
            if (e.n < seen) continue;
            const value = worth(e, follows);
            if (value && rested(e, value, past, now)) waiting.push({ e, worth: value, since: now });
          }
        seen = state.told;
      }
      if (!waiting.length || show) return;
      waiting = waiting.filter((w) => now - w.since < (blow(w.e) ? WAITS.blow : WAITS.crowd));
      const best = greatest(waiting);
      if (best && free() && !begin(best.e, now, m)) waiting = waiting.filter((w) => w !== best);
    },
    /** The player asked for it, on the line of news. It does not wait for its turn. Can it still be seen? */
    play(e, m) {
      if (show || blow(e) || !GREAT[kind(e)]) return false;
      return begin(e, performance.now(), m);
    },
    /** Another view of the same valley for the stage, while it lasts. */
    frame(shot, now) {
      if (!show) return shot;
      const { from, leaves, at, zoom } = show;
      const [goes, back] = still ? [DARK, DARK] : [TAKES.goes, TAKES.back];
      if (now > leaves + back) {
        finish();
        return shot;
      }
      // How much of the way is done: 0 is the camera of the player.
      const there = clamp((now - from) / goes);
      const k = still
        ? now > leaves + back / 2 || there < 0.5
          ? 0
          : 1
        : soft(now > leaves ? Math.min(there, 1 - clamp((now - leaves) / back)) : there);
      if (still) box.classList.toggle("dark", there < 0.5 || (now > leaves && now < leaves + back / 2));
      if (now > leaves) box.classList.remove("on");
      if (k === 0) {
        view = null;
        return shot;
      }
      const near = Math.exp(Math.log(cam.zoom) * (1 - k) + Math.log(zoom) * k);
      const [w, h] = [canvas.width, canvas.height];
      const point = { x: cam.x + (at.x - cam.x) * k, y: cam.y + (at.y - cam.y) * k };
      // The size of the picture changes only twice: on the way it has room for both ends.
      const least = k === 1 ? zoom : Math.min(cam.zoom, zoom);
      view = {
        view: { x: point.x - w / near / 2, y: point.y - h / near / 2 },
        size: { w: Math.ceil(w / least) + 2, h: Math.ceil(h / least) + 2 },
        zoom: near,
      };
      const hands = { hand: null, hover: null, aim: null, hints: [], lead: null };
      return { ...shot, ...view, ...hands, chosen: null };
    },
    /** Something else needs the screen: it is over at once. */
    cut() {
      if (show) finish();
    },
    /** Another time of the valley, or one that was kept: what it has lived until now is known, and nothing waits. */
    forget() {
      seen = null;
      waiting = [];
      if (show) finish();
    },
  };
}
