// The page: tools, windows, camera and memory. The rules are in assets/valley/valley.js.

import * as soul from "../assets/soul.js";
import { island, SIZE } from "../assets/valley/map.js";
import { AGES, COST, PEACE_SEEDS, PLUMES, SEASON, SIGN, SOW, YEAR } from "../assets/valley/rules.js";
import { societyOf } from "../assets/valley/society.js";
import { begin, belief, calmOf, first, isLit, isOld, people, renew, SIDES, settle } from "../assets/valley/valley.js";
import { mood } from "../assets/village/mood.js";
import { FAMILIES } from "../assets/village/rules.js";
import { create as ask } from "./ask.js"; // trials
import { create as camera } from "./camera.js";
import { raise } from "./cover.js";
import { create as device, offline, stay, TABS } from "./device.js";
import { grown, quiet } from "./farewell.js";
import { create as following } from "./follow.js";
import * as genesis from "./genesis.js";
import { create as hearts } from "./hearts.js"; // hearts
import { branch, ICONS, OUTSIDE, picture } from "./icons.js";
import { newest, recall, remember, setting, TELLS } from "./keep.js";
import { beforeReload } from "./light.js";
import { naming } from "./names.js";
import * as parcel from "./parcel.js";
import { report } from "./report.js";
import { create as director } from "./scenes.js";
import { YOUNG } from "./sheet.js";
import * as sound from "./sound.js";
import { CLOUD, create, light } from "./stage.js";
import { create as chronicles } from "./story.js"; // society
import { tips } from "./tips.js";
import { hearing, murmur } from "./voice.js";
import {
  action,
  advice,
  answer,
  costs,
  date,
  devout,
  garden,
  LAYERS,
  LEAVE,
  leaving,
  MOST_HATE,
  meanings,
  moved,
  news,
  offered,
  outcome,
  person,
  QUALITY,
  REFUSAL,
  roots,
  stamp,
  TOOLS,
  thing,
} from "./words.js";

const $ = (id) => document.getElementById(id);
const canvas = $("view");
const seed = Number(new URLSearchParams(location.search).get("seed") ?? setting("valley-last")) || 52;
const map = island(seed);
/** 1 for everybody. Who has a good card can ask for two or three times the pixels in each thing. */
const QUALITIES = [1, 2, 3];
let quality = QUALITIES.find((q) => String(q) === setting("valley-quality")) ?? 1;
let stage;
try {
  stage = await create(canvas, map, quality);
} catch (error) {
  console.warn("This quality could not be loaded.", error);
  quality = 1;
  stage = await create(canvas, map, 1);
}
const project = (x, y) => stage.project(x, y);
const tileAt = (p) => stage.tileAt(p) ?? stage.footOf(p);
/** The tile that is meant by who points there. A house is larger than its tile: its roof is the house, and not the water
 * behind it. Who builds means the ground. */
const meant = (p) => {
  const house = mine && (tool === "hand" || TOOLS[tool].power) ? stage.houseAt(p.x, p.y, shown().state.things) : null;
  return house ? { x: house.x, y: house.y } : tileAt(p);
};
const name = naming(seed, () => shown()?.state); // society: the name follows the line
const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
const eyes = camera(canvas, { bounds: stage.bounds, still, opening: $("intro") });
const { cam, point, corner, keep, zoom } = eyes;
/** The opening and the last image. Who was never here finds the dark behind the first window. */
const film = genesis.create({
  ...{ canvas, map, island: seed, still, name, stage: () => stage, sounds: sound.screen },
  reading: (d) => reading(d),
  sings: (d, tone, wait, near) => sound.chant({ ...throat(d), feels: "even", near }, tone, wait),
});
if (!genesis.seen()) film.wait();
/** The great stories, seen. The camera of the player stays where it is. */
const scenes = director({
  ...{ canvas, map, still, cam },
  name: (family, life) => named(family, life),
  stage: () => stage,
  reading: (d) => reading(d),
  on: () => $("scenes").checked,
  follows: (family, life) => follow.has(family, life),
});
let ended = false; // has the last image of this valley been shown?
/** The goodbye, once in a valley: { at, left }, and `left` when the player went away and only watches. */
let bye = null;
/** Is there no hand here? So it is in the valley without the player, and in one that the player left. */
const handless = () => layer === "alone" || bye?.left === true;
const set = (node, text) => {
  if (node.textContent !== String(text)) node.textContent = text;
};
const press = (group, chosen) => {
  for (const b of group) b.setAttribute("aria-pressed", String(b === chosen));
};

let mine = null;
let alone = null;
let speed = 0;
let usual = 12; // the speed to go back to after a pause
let rush = 0; // the speed from before a crow came, to go back to when it is gone
let owed = 0;
let last = null;
let tool = "hand";
let layer = null;
let chosen = null; // { family } or { thing }
let hover = null;
let keyed = false; // the keyboard points, and not a hand
let marked = null; // who the light was promised to: an arrow shows them
/** Who is led to the gate to calm the god: the light can bring them back. */
const led = () => mine.state.dwellers.find((d) => d.state === "leaving" && d.goes === "offering")?.family ?? null;
let pointer = null; // the last event of a pointer that is over the valley
let pointed = 0; // when the tip was last looked at again
let held = null; // in the hand, a cloud { id, x, y, px, py } or someone { family, x, y, px, py, what }
let grab = null; // who is under the finger, and will be in the hand if it moves
let aim = null; // who is under the pointer
let hints = []; // tiles that the hand points at: { x, y, colour }
let lifted = setting("valley-lifted") === "yes"; // has the player ever had someone in the hand?
let hushed = 0; // the facts before this one were told by the gesture
let said = { text: "", first: false, until: 0 }; // what the last gesture did, for a moment
let stroke = null; // what this press has built so far: { before, count, side }
let pan = null; // { x, y, moved, only, road } since the press began. `only`: it moves the map, and nothing else
let gestures = []; // { at, text, mine, alone, track }: everything as it was just before each gesture, until it is sealed
let track = []; // [when, in peace, in peace without the player, people]
let seen = 0;
let blows = new Map();
/** What the valley has already been told about: that someone worships, that someone hates, that most of them hate. */
let creeds = new Set();
const moods = new Map();
const hurts = new Map();

const shown = () => (layer === "alone" ? alone : mine);

/** What the kernel says of someone, read again only when their soul has lived another second. */
const views = new WeakMap();
function reading(d) {
  if (!views.has(d.world)) views.set(d.world, soul.look(d.world));
  return views.get(d.world);
}
function face(d) {
  const feels = mood(reading(d), moods.get(d.family));
  moods.set(d.family, feels);
  if (layer !== "alone" && performance.now() - (hurts.get(d.family) ?? -9999) < 1600) return "HURT";
  if (isLit(d)) return "HURT";
  return "AWAKE";
}

let halted = Number.NEGATIVE_INFINITY; // when time stopped by itself: who was about to press the pause wanted the same
function pace(to) {
  if (!tab.here) to = 0; // another page plays this valley
  speed = to;
  if (to) {
    usual = to;
    said.until = 0;
  }
  for (const b of $("pace").children) b.classList.toggle("usual", Number(b.dataset.speed) === usual);
  press(
    $("pace").children,
    [...$("pace").children].find((b) => Number(b.dataset.speed) === to),
  );
}
/** The pointer is a hand in the picture's own pixels, or what the hand holds. */
const cursors = {};
function holdUp(name) {
  cursors[name] ??= (() => {
    const icon = picture(ICONS[name]);
    const large = Object.assign(document.createElement("canvas"), { width: icon.width * 2, height: icon.height * 2 });
    const pen = large.getContext("2d");
    pen.imageSmoothingEnabled = false;
    pen.drawImage(icon, 0, 0, large.width, large.height);
    const [x, y] = { open: [14, 6], closed: [14, 10] }[name] ?? [16, 28];
    return `url(${large.toDataURL()}) ${x} ${y}, ${name === "open" ? "grab" : "crosshair"}`;
  })();
  if (canvas.style.cursor !== cursors[name]) canvas.style.cursor = cursors[name];
}
function pick(to) {
  if (bye?.left) to = "hand";
  // What was being painted ends here, with the tool that it began with, and the press that goes on does nothing more.
  endStroke();
  grab = null;
  if (pan) Object.assign(pan, { road: null, moved: true });
  [tool, marked] = [to, null];
  if (keyed) $("tip").hidden = true;
  keyed = false;
  // Another tool never lets go of who is in the hand.
  if (held && to !== "hand") {
    empty();
    $("tip").hidden = true;
  }
  hover = null;
  const all = [...document.querySelectorAll("[data-tool]")];
  press(
    all,
    all.find((b) => b.dataset.tool === to),
  );
  holdUp(to === "hand" ? "open" : to);
  // The works are open while one of them is chosen.
  const building = !TOOLS[to].power && to !== "hand";
  works(building);
  $("open-works").setAttribute("aria-pressed", String(building));
  if (!held) hints = to === "roof" ? places() : [];
}
/** Where a roof can go: the tile nearest to the village in each land that needs one. */
function places() {
  const needy = SIDES.filter((side) => mine?.waiting(side) > 0);
  const best = {};
  for (let y = 0; y < SIZE && mine; y++)
    for (let x = 0; x < SIZE; x++) {
      const side = map.side(x, y);
      if (!(needy.length ? needy : SIDES).includes(side) || mine.refusal("roof", x, y)) continue;
      const far = Math.hypot(x - map.home.x, y - map.home.y) + (map.moist(x, y) ? 0 : 3);
      if (!best[side] || far < best[side].far) best[side] = { x, y, far, colour: "#ffe08a" };
    }
  return Object.values(best);
}

/** One window at a time. */
function only(id) {
  const from = document.activeElement?.matches(":focus-visible") && document.activeElement.closest(".window");
  for (const other of WINDOWS) {
    // A window that opens is read from its beginning.
    if (other === id && $(id).hidden)
      for (const box of [$(id), ...$(id).children]) queueMicrotask(() => box.scrollTo(0, 0));
    $(other).hidden = other !== id;
  }
  // The keyboard goes on in the window that took the place of its own, or in the valley.
  if (from?.hidden) (id ? $(id).querySelector("button") : canvas)?.focus({ preventScroll: true });
  $("open-menu").setAttribute("aria-expanded", String(id === "menu"));
  $("open-asks").setAttribute("aria-expanded", String(id === "hearts")); // hearts
}
const WINDOWS = ["ask", "card", "chronicle", "diary", "hearts", "menu", "report"];
/** On a phone, going back closes the window that is open, and only then leaves the game. Asked on each frame, because windows
 * also open and close by themselves. */
let guard = null;
function backCloses() {
  const open = WINDOWS.some((id) => !$(id).hidden);
  if (open === Boolean(guard) || !window.CloseWatcher) return;
  if (!open) {
    guard.destroy();
    guard = null;
    return;
  }
  guard = new CloseWatcher();
  guard.onclose = () => {
    guard = null;
    only(null);
    chosen = null;
  };
}
/** A phone on its side has the bar in its two lower corners, and the windows at its left. */
const sideways = matchMedia("(max-height: 480px) and (orientation: landscape)");
/** What is seen of the valley between the bars and beside the windows. `corners`: where the bar of a phone on its side begins. */
function room() {
  const [top, bar] = [$("stats").getBoundingClientRect().bottom, $("dock").getBoundingClientRect()];
  if (!sideways.matches) return { left: 0, right: innerWidth, top, low: bar.top, corners: bar.top };
  const open = WINDOWS.find((id) => !$(id).hidden);
  const low = $("ticker").getBoundingClientRect().top;
  return { left: open ? $(open).getBoundingClientRect().right : 0, right: innerWidth, top, low, corners: bar.top };
}
const THUMB = 150; // how wide each corner of the bar is
/** The window of someone never covers them: the valley moves until they are seen beside it, or under it. */
function uncover() {
  if (chosen?.family === undefined || $("card").hidden) return;
  words(); // its height comes from what it says
  const at = stage.whereIs(chosen.family);
  if (!at) return;
  const box = $("card").getBoundingClientRect();
  const p = eyes.onScreen(at);
  const { left, right, top, low } = room();
  const out = (v, from, to) => (v < from + FINGER || v > to - FINGER ? v - (from + to) / 2 : 0);
  // Out of the corner of the other thumb too.
  if (sideways.matches) return eyes.shift(out(p.x, left, right - THUMB), out(p.y, top, low));
  // Under a window that is as wide as the screen, or else beside it.
  if (box.width > innerWidth * 0.8)
    return eyes.shift(out(p.x, 0, innerWidth), out(p.y, box.bottom + FINGER, low + FINGER));
  if (p.x < box.left - FINGER || p.x > box.right + FINGER || p.y > box.bottom + 2 * FINGER) return;
  eyes.shift(p.x - (box.left > innerWidth - box.right ? box.left / 2 : (box.right + innerWidth) / 2), 0);
}
/** The window of someone closes: on a phone they may be behind the line of the words, and they come out of it. */
function unhide() {
  const at = chosen?.family !== undefined && !sideways.matches && stage.whereIs(chosen.family);
  if (!at) return;
  const p = eyes.onScreen(at);
  const [top, low] = [$("goal").getBoundingClientRect().bottom, $("ticker").getBoundingClientRect().top];
  if (p.y < top + FINGER || p.y > low - FINGER / 2) eyes.shift(0, p.y - (top + low) / 2);
}
/** The few that the player goes along with. */
const follow = following({
  $,
  name: (family, life) => named(family, life),
  reading: (d) => reading(d),
  tell: (text, family) => inform(text, family, true),
  say: (text) => say(text),
  icon: () => picture(ICONS.star),
  changed() {
    tab.read(null);
    tab.soon();
  },
});
document.documentElement.style.setProperty("--star", `url(${picture(ICONS.star).toDataURL()})`);
/** hearts: everybody at once, and the way to one of them. What the garden asks for is there too. */
const heart = hearts({
  $,
  reading,
  name: (family, life) => called(family, life),
  young: (d, state) => (d.parent !== undefined || d.life > 1) && isNew(d, state),
  follows: (family, life) => layer !== "alone" && follow.has(family, life),
  go(family) {
    const m = shown();
    const d = m.state.dwellers[family];
    const at = m.spot(d) ?? (d.world && m.where(d)) ?? map.home;
    Object.assign(cam, stage.whereIs(family) ?? project(at.x, at.y));
    keep();
    eyes.rest();
    chosen = { family };
    only("card");
    uncover();
    $("card").querySelector("button").focus({ preventScroll: true });
  },
});
/** A tile goes to the middle of the screen, with no window over it. */
function turnTo(x, y) {
  Object.assign(cam, project(x, y));
  keep();
  eyes.rest();
  only(null);
}
/** trials: the question of the valley, in the line of the goal. */
const trials = ask({
  $,
  name: (family, life) => named(family, life),
  icon: (name) => picture(ICONS[name]),
  /** Who only watches is asked nothing. */
  watches: () => bye?.left === true,
  free: () =>
    !scenes.on &&
    WINDOWS.every((id) => $(id).hidden) &&
    layer !== "alone" &&
    !held &&
    !pan &&
    !film.playing &&
    $("intro").hidden &&
    !danger(true),
  open: () => only("ask"),
  close: () => only(null),
  look: turnTo,
  place: (family) => mine.spot(mine.state.dwellers[family]) ?? mine.where(mine.state.dwellers[family]),
  say,
  sound: (name) => sound.play(name),
  /** Time waits for the first look at a question, if the player lets it stop. */
  stops(once) {
    const first = once && setting("valley-judged") !== "yes";
    if (!speed || !(first || $("stop").checked)) return false;
    if (first) remember("valley-judged", "yes");
    pace(0);
    halted = performance.now();
    return true;
  },
  /** And while it is read. */
  holds() {
    if (!speed) return false;
    pace(0);
    return true;
  },
  tool: () => tool,
  goes: () => !speed && pace(usual),
  /** Without that, it only slows down, until the question was looked at. */
  slow() {
    if (speed <= SLOW) return;
    const from = speed;
    pace(SLOW);
    rush = from;
  },
  pick(to, family) {
    pick(to);
    marked = family ?? null;
  },
  thing(id) {
    const { x, y } = mine.state.things[id];
    turnTo(x, y);
    chosen = { thing: id };
    only("card");
  },
  /** `tried`: what the diary says when nobody took it. */
  answer(id, text, of, tried = text) {
    const from = before();
    const { told } = mine.state;
    const asked = mine.question();
    const why = mine.answer(id, of);
    if (why) {
      sound.play("no");
      return REFUSAL[why];
    }
    hushed = told;
    const open = mine.question();
    did(open?.what === asked.what && open.answer === null ? tried : text, from);
    // What the altar was told is told for good.
    if (asked.what === "altar" && asked.stone) seal("O que foi dito no Altar fica dito.");
    return null;
  },
});
/** society: the goal, the news between them, the chronicle and the ties. */
const story = chronicles({
  $,
  name: (family, life) => called(family, life),
  on: (family) => {
    const at = layer === "alone" ? null : stage.whereIs(family);
    return at && eyes.onScreen(at);
  },
  icon: (name) => picture(ICONS[name]),
  go(family, card) {
    const m = card ? shown() : mine;
    const d = m.state.dwellers[family];
    const at = m.spot(d) ?? (d.world && m.where(d)) ?? map.home;
    Object.assign(cam, stage.whereIs(family) ?? project(at.x, at.y));
    keep();
    eyes.rest();
    chosen = { family };
    only(card ? "card" : null);
    if (card) uncover();
  },
  look: turnTo,
  shows: (e) => layer !== "alone" && scenes.play(e, mine),
  tree: () => turnTo(map.home.x, map.home.y),
  mark(family) {
    const from = before();
    if (bye?.left || mine.forbids("mark", { family })) return;
    mine.use("mark", { family });
    did(`Pôs a sua marca em ${called(family)}.`, from);
  },
  open: () => only("chronicle"),
  asked: trials,
  hunted: (family) => sound.deeds.alarm(heardAt({ family, ...map.home })),
  aged: (dark) => sound.deeds.age(dark),
});
function census(open) {
  if (open) pick("hand");
  only(open ? "hearts" : null);
  if (!open) return;
  heart.open();
  $("hearts-filters").firstElementChild.focus({ preventScroll: true });
}
function works(open) {
  $("works").hidden = !open;
  $("open-works").setAttribute("aria-expanded", String(open));
}

const before = () => {
  twin();
  return { at: mine.state.now, mine: mine.save(), alone: alone.save(), track };
};
/** Each gesture keeps a whole valley, so only the last ones can be undone. */
const MEMORY = 30;
function did(text, from, side) {
  tab.soon();
  gestures = [...gestures, { ...from, text, side }].slice(-MEMORY);
  if (tool === "roof") hints = places();
  list();
}
/** Nobody comes back from death by an undo. What was done before it stays in the list, and can't be taken back any more. */
function seal(why) {
  if (!gestures.at(-1)?.mine) return;
  gestures = gestures.map(({ at, text, side }) => ({ at, text, side }));
  gestures.at(-1).sealed = why;
  list();
}
const DEAD = "Quem morreu não volta.";
/** How many times each general tip was given in this browser. */
const rarely = tips({ read: () => setting("valley-tips"), write: (text) => remember("valley-tips", text) });
function back(index) {
  twin();
  const to = gestures[index];
  if (!to.mine) return;
  mine.load(to.mine);
  alone.load(to.alone);
  track = to.track;
  gestures = gestures.slice(0, index);
  seen = mine.state.told;
  hushed = 0;
  blows = new Map();
  for (const f of mine.state.facts) bruise(f);
  believed();
  hurts.clear();
  moods.clear();
  stage.forget();
  story.forget(); // society
  trials.forget();
  scenes.forget();
  follow.forget();
  owed = 0;
  rush = 0;
  pace(0);
  // What was on the screen belongs to a time that did not happen.
  empty();
  aim = null;
  stroke = null;
  grab = null;
  pan = null;
  $("news").hidden = true;
  $("tip").hidden = true;
  pick("hand");
  say("Desfeito. O tempo está parado.");
  $("report").hidden = true;
  $("diary").hidden = true;
  list();
}
function list() {
  const rows = gestures.map((g, i) => {
    const li = document.createElement("li");
    li.append(Object.assign(document.createElement("span"), { textContent: `${stamp(g.at)}. ${g.text}` }));
    if (g.sealed)
      li.append(
        Object.assign(document.createElement("small"), { textContent: `${g.sealed} Daqui para trás, nada se desfaz.` }),
      );
    if (!g.mine) return li;
    const b = Object.assign(document.createElement("button"), { type: "button", textContent: "Voltar para antes" });
    b.addEventListener("click", () => back(i));
    li.append(b);
    return li;
  });
  if (!rows.length)
    rows.push(
      Object.assign(document.createElement("li"), {
        textContent: mine && mine.state.now > YEAR ? "Nenhum desde que a página abriu." : "Nenhum ainda.",
      }),
    );
  $("gestures").replaceChildren(...rows.reverse());
  $("undo").disabled = !gestures.length;
  $("undo").setAttribute("aria-disabled", String(!gestures.at(-1)?.mine));
  for (const side of SIDES_OF_BAR) dress(side);
}
/** The branch of each side opens a flower, or an ember, as the player uses it. What is undone closes again. */
const SIDES_OF_BAR = ["blessings", "plagues"];
const OPENS = [1, 3, 6, 10, 15];
function dress(side) {
  const box = $(side);
  const paper = box.querySelector("canvas");
  const unit = Number.parseFloat(getComputedStyle(box).getPropertyValue("--unit"));
  const [w, h] = [box.offsetWidth, box.offsetHeight].map((size) => Math.ceil(size / unit));
  const used = gestures.filter((g) => g.side === side).length;
  const many = OPENS.filter((n) => used >= n).length;
  const key = `${w} ${h} ${unit} ${many}`;
  if (!w || paper.dataset.key === key) return;
  paper.classList.toggle("opens", many > Number(paper.dataset.many ?? 0));
  Object.assign(paper.dataset, { key, many });
  branch(paper, side, w, h, many);
  const out = `${-OUTSIDE * unit}px`;
  Object.assign(paper.style, { width: `${paper.width * unit}px`, height: `${paper.height * unit}px`, top: out });
  paper.style[side === "blessings" ? "left" : "right"] = out;
}

const bruise = (f) => {
  if (f.what === "hurt") blows.set(`${f.x} ${f.y}`, (blows.get(`${f.x} ${f.y}`) ?? 0) + 1);
};

/** What they already think of the player is not news. */
function believed() {
  creeds = new Set(people(mine.state).map(belief));
  if (most()) creeds.add("most");
}
const most = (part = 2) => {
  const here = people(mine.state);
  return here.filter((d) => belief(d) === "hates").length * part > here.length;
};

const SLOW = 12;
/** A crow over someone who is outside, or one that still flies away. */
const danger = (real) =>
  story.danger() || // society
  (!real && trials.slows()) ||
  mine.state.crows.some((c) => c.gone !== null || c.prey !== null || mine.state.dwellers.some(mine.outside));
/** A crow is quick. Time slows down while there is something to do about it, and then goes back to what it was. */
function watch(came) {
  if (bye?.left) return;
  const { crows } = mine.state;
  const chosen = crows.filter((c) => c.gone === null && c.prey !== null).map((c) => c.id);
  const dives = chosen.some((id) => !dived.has(id)) || (story.danger() && !hunted); // society
  hunted = story.danger();
  dived = new Set(chosen);
  if ((dives || (came && danger())) && speed > SLOW) {
    const from = speed;
    pace(SLOW);
    rush = from;
  } else if (rush && speed && !held && !danger()) {
    pace(rush);
    rush = 0;
  }
}
let dived = new Set();
let hunted = false; // society
const called = (family, life = shown().state.dwellers[family]?.life) => name(family, life);
/** The same in the valley of the player, whatever is on the screen. */
const nameHere = naming(seed, () => mine?.state); // society: the twin can have another one with this number
const named = (family, life = mine.state.dwellers[family]?.life) => nameHere(family, life);
const OUT = { x: -9, y: -9 };
/** Is this life new here? */
function isNew(d, { culture, now } = mine.state) {
  const since = culture?.songs?.[d.family]?.since ?? 0;
  return since > 0 && now - since < YEAR / 5;
}
/** How a point of the picture is heard: where it is on the screen. */
function heard(p) {
  const { view, size } = scenes.view ?? { view: corner(), size: eyes.size };
  return p ? hearing(p.x - view.x, p.y - view.y, size.w, size.h) : { pan: 0, loud: 0.5 };
}
/** The same for a tile, or for who is there. */
const heardAt = ({ family, x, y }) => heard((family !== undefined && stage.whereIs(family)) || project(x, y));
/** Where a fact happens, for the ear, or nowhere in the picture. */
function happens({ family, thing }) {
  if (family !== undefined) return heardAt({ family, ...map.home });
  const at = mine.state.things[thing];
  return at && heardAt({ x: at.x, y: at.y });
}
/** What their voice needs: the body, the mood and the place on the screen. Who is inside a house or a hole is muffled. */
function throat(d) {
  const near = heard(stage.whereIs(d.family));
  if (d.state === "inside" || mine.buried(d)) near.loud *= 0.5;
  return {
    family: d.family,
    genes: d.genes,
    old: isOld(d, mine.state.now),
    young: isNew(d),
    feels: moods.get(d.family),
    near,
  };
}
/** What they do to each other, when it is seen. */
const overhears = (what, at) => sound.deeds[what](at && heard(at));
const CRUSH = 0.45; // after a rock falls there is a moment of silence, and then they scream
/** The voices of what has just happened. */
function voiced(fresh) {
  const { dwellers, crows } = mine.state;
  const say = (kind, family, wait) => sound.cry(kind, throat(dwellers[family]), wait);
  for (const f of fresh) {
    if (f.what === "lost" && f.cause !== "left") died = performance.now();
    if (f.what === "lost" || f.what === "died") sound.hush(f.family);
    if (f.what === "lost" && f.cause === "drowned") say("drown", f.family);
    if (f.what === "lost" && f.cause === "eaten") say("hurt", f.family);
    if (f.what === "hurt") say("hurt", f.family);
    if (f.what === "dodged") say("startled", f.family);
    if (f.what === "healed") say("coo", f.family, 0.4);
    if (f.what === "saw") for (const family of f.families) say("panic", family, tool === "rock" ? CRUSH : 0.15);
    if (f.what === "gift") {
      const devoted = dwellers.find((d) => d.state !== "dead" && belief(d) === "worships");
      if (devoted) say("pray", devoted.family, 0.8);
    }
  }
  for (const d of dwellers) if (isLit(d) && d.state !== "dead") sound.cry("burn", throat(d)); // as often as its rest lets
  for (const c of crows)
    if (c.gone === null && !cawed.has(`${c.id} ${c.dive}`)) {
      cawed.add(`${c.id} ${c.dive}`); // when it comes, and when it goes down
      sound.cry("caw", { family: c.id % 7, near: { pan: Math.random() - 0.5, loud: 0.7 } });
    }
}
const wetted = new Map(); // in which season the rain on someone was last told
const cawed = new Set();
let died = Number.NEGATIVE_INFINITY; // when the last violent death was
/** How near the river is to the middle of the screen, from 0 to 1. */
function river() {
  const tile = tileAt({ x: cam.x, y: cam.y });
  if (!tile) return 0;
  let far = SHORE;
  for (let y = -SHORE; y <= SHORE; y++)
    for (let x = -SHORE; x <= SHORE; x++)
      if (Math.hypot(x, y) < far && map.water(tile.x + x, tile.y + y)) far = Math.hypot(x, y);
  return 1 - far / SHORE;
}
const SHORE = 6; // tiles: from here on the river is not heard
let bank = 0;
/** What the music and the weather follow. */
function scored(now) {
  const { state } = mine;
  const here = people(state);
  const raining = mine.sky.filter((c) => c.from <= state.now);
  const believe = (what) => here.filter((d) => belief(d) === what).length;
  return {
    now: now / 1000,
    season: Math.floor(state.now / SEASON) % 4,
    night: light(state).night,
    rain: raining.length,
    storm: raining.some((c) => c.storm),
    fires: state.fires.length,
    water: bank,
    near: (cam.zoom / devicePixelRatio - 1) / 4,
    crows: state.crows.filter((c) => c.gone === null).length,
    people: here.length,
    worship: believe("worships"),
    hate: believe("hates"),
    dead: (performance.now() - died) / 1000,
    paused: !speed || !$("intro").hidden || $("report").checkVisibility(),
  };
}
let murmurs = 0;
/** Now and then someone who is calm makes a small sound. The voices themselves keep the long silences between them. */
function calm(now) {
  if (now < murmurs || !speed || held || layer === "alone" || !$("intro").hidden) return;
  murmurs = now + 2500 + Math.random() * 2500;
  const here = people(mine.state).filter(
    (d) => d.state !== "hiding" && stage.whereIs(d.family) && throat(d).near.loud > 0.3,
  );
  const d = here[Math.floor(Math.random() * here.length)];
  if (!d) return;
  const p = stage.whereIs(d.family);
  const together = here.some(
    (o) => o !== d && Math.hypot(stage.whereIs(o.family).x - p.x, stage.whereIs(o.family).y - p.y) < 26,
  );
  const who = throat(d);
  const kind = murmur({ ...who, belief: belief(d), together }, Math.random);
  if (kind) sound.cry(kind, who);
}
/** Someone goes to the hand. Until they are left somewhere, time waits. */
function take(family, p) {
  held = { family };
  lifted = true;
  remember("valley-lifted", "yes");
  sound.play("lift", heardAt({ family, ...map.home }));
  const d = mine.state.dwellers[family];
  if (!isLit(d)) sound.cry("startled", throat(d));
  hints = mine.state.things
    .filter((t) => t.kind === "roof" && mine.landing(family, t.x, t.y) === "roof")
    .map(({ x, y }) => ({ x, y, colour: "#ffe08a" }));
  // Who burns is saved by the fords near the river.
  if (isLit(d))
    for (let y = 0; y < SIZE; y++)
      for (let x = 0; x < SIZE; x++) if (map.water(x, y) === 2) hints.push({ x, y, colour: "#effcf9" });
  carry(p);
}
/** Nothing is in the hand any more. */
function empty() {
  held = null;
  hints = [];
}
/** Say what came of a gesture, from the first fact that it made. The news does not repeat it. */
function tell(from, ran) {
  const facts = mine.state.facts.filter((f) => f.n >= from);
  say(outcome(facts, named, { ran, hides }), true);
  hushed = mine.state.told;
}
/** Say something where the advice is, for a moment. `first`: it came of a gesture, and what the chronicle tells waits. */
function say(text, first = false) {
  if (text) said = { text, first, until: performance.now() + Math.max(3500, text.length * 65) };
}
const hides = (family) => mine.state.dwellers[family]?.state === "hiding";
function carry(p) {
  const tile = meant(p) ?? OUT;
  Object.assign(held, tile, { px: p.x, py: p.y - 8, what: mine.landing(held.family, tile.x, tile.y) });
}
/** Leave who is in the hand. */
function leave() {
  const { family, x, y } = held;
  const from = before();
  const who = called(family);
  empty();
  const { told } = mine.state;
  const what = mine.put(family, x, y);
  if (!what) return;
  tell(told);
  did(LEAVE[what].did(who), from);
  if (what === "fell" || what === "drowned") buzz();
  sound.play({ fell: "fell", drowned: "splash" }[what] ?? "left", heardAt({ x, y }));
}
/** The hand feels what is heavy: a rock that lands, and a death that it caused. Nothing else. */
const buzz = (wait = 0) =>
  setTimeout(() => !$("buzzes").hidden && $("buzz").checked && !document.hidden && navigator.vibrate(35), wait);
const LANDS = 320; // milliseconds that a rock takes to fall
const time = () => performance.now() / 1000;
/** Use a power on someone or on a tile: the one of now, or the one that a window names. It says why not, or null. */
function wield(target, power = tool) {
  const why = mine.forbids(power, target);
  if (why) {
    sound.play("no", heardAt(target));
    return why;
  }
  const from = before();
  const some = target.family ?? null;
  const who = some === null ? null : called(some);
  if (power === "rock") stage.rock({ ...target, thing: some === null ? mine.at(target.x, target.y) : null }, time());
  const { told, dwellers } = mine.state;
  if (power === "rock") buzz(LANDS);
  mine.use(power, target);
  // Who ran from it without seeing a death. The facts tell of the others.
  const saw = new Set(mine.state.facts.filter((f) => f.n >= told && f.what === "saw").flatMap((f) => f.families));
  const ran = mine.state.dwellers
    .filter((d, i) => d.state === "hiding" && d.hides !== dwellers[i]?.hides && !saw.has(d.family))
    .map((d) => d.family);
  for (const family of ran) {
    stage.startle?.(family, time());
    sound.cry("startled", throat(mine.state.dwellers[family]), 0.35 + Math.random() * 0.3);
  }
  tell(told, ran);
  if (power === "sow") {
    stage.effect("care", some, time());
    if (mine.state.dwellers[some]?.offer) say(offered(who));
  }
  if (power === "care") {
    stage.effect("care", some, time());
    stage.float(some, "apple", time());
    if (performance.now() > said.until || told === mine.state.told) say(answer(mine.state.dwellers[some], who));
    // The window of someone follows the hand.
    if (chosen?.family !== undefined && !$("card").hidden) chosen = { family: some };
  }
  did(TOOLS[power].did(who), from, TOOLS[power].side);
  // An offer is a question, and the answer comes later. A rock on someone is not a rock on the ground.
  const no = mine.state.facts.some((f) => f.n >= told && f.what === "refused"); // and that has its own sound
  if (!no)
    sound.play(power === "sow" ? "offer" : power, heardAt({ ...target, family: some ?? undefined }), {
      on: some !== null,
    });
  return null;
}
/** A rock for the crow at a point, if there is one. */
function shoot(p) {
  const id = stage.crowAt(p.x, p.y, mine.state.crows);
  const from = before();
  if (id === null || !mine.shoot(id)) return false;
  stage.down(id, time());
  did("Derrubou um corvo.", from, TOOLS[tool].side);
  say(`Um corvo a menos. +${PLUMES} de orvalho`);
  hushed = mine.state.told;
  sound.play("rock", heard(p), { on: true });
  return true;
}
/** Half of what a finger touches, in pixels of the page. */
const FINGER = 22;
/** Who is at a point. A finger is larger than a seed, so for it near is enough: but not with what kills, because who aims at
 * the ground beside someone means the ground. */
function whom(p, e) {
  const on = stage.someoneAt(p.x, p.y);
  if (on !== null || e.pointerType !== "touch" || tool === "rock" || tool === "fire") return on;
  let [near, far] = [null, Math.min(FINGER * eyes.grain, 18)];
  for (const { family } of shown().state.dwellers) {
    const q = stage.whereIs(family);
    const away = q ? Math.hypot(q.x - p.x, q.y - 6 - p.y) : far;
    if (away < far) [near, far] = [family, away];
  }
  return near;
}
/** Who is under a point, or else the tile. */
const target = (tile, family) => (family === null ? tile : { ...tile, family });

/** Build on a tile as part of the press that is going on. */
function build(tile) {
  const why = mine.refusal(tool, tile.x, tile.y);
  if (why) {
    sound.play("no", heardAt(tile));
    return why;
  }
  stroke ??= { tool, before: before(), count: 0, side: map.side(tile.x, tile.y) };
  mine.build(tool, tile.x, tile.y);
  stay();
  sound.play({ road: "road", tree: "plant" }[tool] ?? "build", heardAt(tile));
  stage.burst(tile.x, tile.y, performance.now() / 1000);
  stroke.count += 1;
  return null;
}
function endStroke() {
  const done = stroke;
  stroke = null;
  if (!done?.count) return;
  const { stock } = mine.state.things.at(-1);
  const has =
    done.tool !== "pantry"
      ? ""
      : stock
        ? ` Já vem com ${stock} de orvalho.`
        : " Está vazia: toque nela quando faltar para alguém.";
  const text = TOOLS[done.tool].did(done, done.count) + has;
  did(text, done.before);
  // Without this the next price would read as a refusal of what was just built.
  const { one } = TOOLS[done.tool];
  if (one || mine.price(done.tool, map.home.x, map.home.y) > mine.state.seeds) say(text);
  // There is no second one to build.
  if (one) pick("hand");
}
function inspect(tile, p, e) {
  const family = e ? whom(p, e) : stage.someoneAt(p.x, p.y);
  const { things } = shown().state;
  // What was put on this very tile comes before a mill that is drawn over it.
  const here = tile && shown().at(tile.x, tile.y);
  const found = (["altar", "pantry"].includes(here?.kind) && here) || (stage.ruinAt(p.x, p.y, things) ?? here);
  const tree = tile && Math.abs(tile.x - map.home.x) + Math.abs(tile.y - map.home.y) === 0;
  // Who lives in a house stands at its door, and a finger always finds them first: the second touch is for the house.
  const again = found?.kind === "house" && family !== null && chosen?.family === family;
  chosen = family !== null && !again ? { family } : found ? { thing: found.id } : tree ? { tree } : null;
  only(chosen ? "card" : null);
  uncover();
}
function drop() {
  if (held.family !== undefined) return leave();
  const from = before();
  const cloud = mine.state.clouds.find((c) => c.id === held.id);
  const far = Math.hypot(held.x - cloud.x, held.y - cloud.y);
  if (far > 0.5 && mine.drag(held.id, held.x, held.y)) {
    did(moved(map.side(held.x, held.y)), from);
    sound.play("wind");
  }
  empty();
}

// The pointer. One finger uses the tool, two fingers move and zoom the map, and the right button always moves it.
const fingers = new Map();
let pinch = null;
const AIMS = 220; // milliseconds: a finger that did not move by then is not moving the map
canvas.addEventListener("pointerdown", (e) => {
  if (!mine || !$("intro").hidden) return;
  canvas.setPointerCapture(e.pointerId);
  fingers.set(e.pointerId, e);
  pointer = e;
  eyes.rest();
  sound.start(); // a call can stop the sound, and only a press brings it back
  if (fingers.size === 2) {
    const [a, b] = [...fingers.values()];
    pinch = { far: Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY) };
    empty();
    grab = null;
    endStroke();
    pan = null;
    return;
  }
  // A third finger does nothing.
  if (fingers.size > 2) return;
  const p = point(e);
  const tile = meant(p);
  pan = { x: e.clientX, y: e.clientY, moved: false, only: e.button > 0 };
  if (pan.only || handless() || held) return;
  // A finger that waits aims: it is told who is under it, and it can go to another one before it lets the power fall.
  if (TOOLS[tool].power && e.pointerType === "touch") {
    const press = pan;
    setTimeout(() => {
      if (pan !== press || pan.moved) return;
      pan.aims = true;
      hover = meant(point(pointer));
      hint(pointer);
    }, AIMS);
  }
  if (tool === "hand") {
    const cloud = stage.cloudAt(p.x, p.y);
    grab = cloud ? null : whom(p, e);
    if (cloud && mine.fare(cloud) <= mine.state.seeds)
      held = {
        id: cloud.id,
        x: cloud.x,
        y: cloud.y,
        px: cloud.px,
        py: cloud.py,
        ox: cloud.px - p.x,
        oy: cloud.py - p.y,
      };
    else if (cloud) tip(e, `Puxar de novo custa ${mine.fare(cloud)} de orvalho.`);
  } else if (tool === "road" && tile) {
    // A second finger may come, to zoom: on a screen that is touched, the road waits for a movement.
    if (e.pointerType === "touch") pan.road = tile;
    else build(tile);
  }
});
canvas.addEventListener("pointermove", (e) => {
  if (!mine) return;
  pointer = e;
  const was = fingers.get(e.pointerId);
  if (was) fingers.set(e.pointerId, e);
  if (pinch && fingers.size === 2) {
    const [a, b] = [...fingers.values()];
    cam.x -= ((e.clientX - was.clientX) / 2) * eyes.grain;
    cam.y -= ((e.clientY - was.clientY) / 2) * eyes.grain;
    const far = Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY);
    const step = Math.round(Math.log2(far / pinch.far) * 3);
    if (step) {
      zoom(step, { clientX: (a.clientX + b.clientX) / 2, clientY: (a.clientY + b.clientY) / 2 });
      pinch.far = far;
    }
    return keep();
  }
  if (was && pan?.only) slide(e, was);
  const p = point(e);
  const tile = meant(p);
  hover = e.pointerType === "touch" && !was ? null : tile;
  if (held) return bring(e, p);
  if (pan?.aims) return aims(e, p, tile);
  if (was && pan && !pan.only) {
    // A finger trembles more than a mouse.
    if (Math.hypot(e.clientX - pan.x, e.clientY - pan.y) > (e.pointerType === "touch" ? 9 : 5)) pan.moved = true;
    if (pan.moved && grab !== null) {
      take(grab, p);
      grab = null;
      return;
    }
    if (tool === "road" && layer !== "alone") {
      if (pan.moved && pan.road) {
        build(pan.road);
        pan.road = null;
      }
      if (tile && !pan.road) build(tile);
    } else if (pan.moved) slide(e, was);
  }
  hint(e, p, tile);
});
/** What is in the hand goes with the pointer, and it says what comes of leaving it there. */
function bring(e, p = point(e)) {
  if (held.family !== undefined) {
    carry(p);
    if (!over(e)) return tip(e, "Solte para cancelar");
    const d = mine.state.dwellers[held.family];
    return tip(e, leaving(d, held.what, mine.at(held.x, held.y), map.water(held.x, held.y), map.side(held.x, held.y)));
  }
  held.px = p.x + held.ox;
  held.py = p.y + held.oy;
  const under = tileAt({ x: held.px, y: held.py + CLOUD });
  if (under) Object.assign(held, under);
  const fare = mine.fare(mine.sky.find((c) => c.id === held.id) ?? held);
  tip(e, fare ? `Mover: ${fare} de orvalho` : "Mover: grátis");
}
/** A power waits under the finger. Over a window it is not used. */
function aims(e, p = point(e), tile = meant(p)) {
  if (over(e)) return hint(e, p, tile);
  hover = null;
  aim = null;
  tip(e, "Solte para cancelar");
}
/** Near an edge, with something under the finger, the valley comes: where it has to go may be out of the screen. */
let waits = 0; // for how long the finger has been there
function edge(passed) {
  const busy = (held || pan?.aims) && fingers.size === 1 && pointer && over(pointer);
  const { clientX: x, clientY: y } = pointer ?? {};
  const { top, low } = room();
  const push = (at, from, to) => Math.max(0, EDGE - (to - at)) - Math.max(0, EDGE - (at - from));
  const [dx, dy] = busy ? [push(x, 0, innerWidth), push(y, top, low)] : [0, 0];
  waits = dx || dy ? waits + passed : 0;
  if (waits < 0.25) return;
  cam.x += (dx / EDGE) * EDGE_SPEED * eyes.grain * passed;
  cam.y += (dy / EDGE) * EDGE_SPEED * eyes.grain * passed;
  keep();
  hover = meant(point(pointer));
  if (held) bring(pointer);
  else aims(pointer);
}
const EDGE = 40; // pixels of the page
const EDGE_SPEED = 420; // and how many a second at the very edge
function slide(e, was) {
  cam.x -= (e.clientX - was.clientX) * eyes.grain;
  cam.y -= (e.clientY - was.clientY) * eyes.grain;
  keep();
}
/** Say what is under the pointer, and what the tool would do there. */
function hint(e, p = point(e), tile = meant(p)) {
  aim = (tool === "hand" || TOOLS[tool].power) && !handless() ? whom(p, e) : null;
  if (TOOLS[tool].power) {
    const why = (tile || aim !== null) && mine.forbids(tool, target(tile, aim));
    if (tool === "rock" && stage.crowAt(p.x, p.y, mine.state.crows) !== null) tip(e, "Pedra: corvo");
    else
      tip(e, why ? REFUSAL[why] : aim !== null ? `${TOOLS[tool].name}: ${called(aim)}` : tile ? TOOLS[tool].name : "");
  } else if (tool === "hand") {
    const cloud = stage.cloudAt(p.x, p.y);
    if (cloud) aim = null;
    const ruin = !cloud && !handless() && stage.ruinAt(p.x, p.y, mine.state.things);
    if (cloud && !handless()) tip(e, cloud.moved ? `Puxar de novo: ${mine.fare(cloud)} de orvalho` : "Arraste a nuvem");
    else tip(e, aim !== null ? `${called(aim)}: arraste para pegar` : ruin ? thing(ruin, mine)[0] : "");
  } else if (tile) {
    const why = mine.refusal(tool, tile.x, tile.y);
    const name = tool === "road" && map.water(tile.x, tile.y) ? "Ponte" : TOOLS[tool].name;
    tip(e, why ? REFUSAL[why] : `${name}: ${mine.price(tool, tile.x, tile.y)} de orvalho`);
  } else tip(e, "");
}
/** The valley moves under a pointer that is still: who was there may be gone. */
function again(now) {
  if (now - pointed > 150 && keyed) {
    if (pointer) keyed = false;
    pointed = now;
    return label();
  }
  if (now - pointed < 150 || !pointer || pointer.pointerType === "touch" || held || pan || !$("intro").hidden) return;
  pointed = now;
  if (over(pointer)) hint(pointer);
}
/** The keyboard has the label of the mouse: what is there, and who. */
function label() {
  if (!keyed || !hover || held || pointer) return;
  const p = project(hover.x, hover.y);
  const on = eyes.onScreen(p);
  hint({ clientX: on.x, clientY: on.y }, p, hover);
}
/** Is this over the valley, and not over a window? */
const over = (e) => document.elementFromPoint(e.clientX, e.clientY) === canvas;
let slipped = null;
function lift(e, done) {
  if (!fingers.delete(e.pointerId)) return;
  if (pinch) {
    if (!fingers.size) pinch = null;
    return;
  }
  // The button that moves the map leaves everything else as it was.
  if (pan?.only) {
    pan = null;
    return;
  }
  const p = point(e);
  const tile = meant(p);
  grab = null;
  // The phone takes the finger away when it is turned, and then this one goes back to the hand.
  slipped = !done && held?.family !== undefined ? { held, hints, at: performance.now() } : null;
  if (held && done) {
    // Over a window nobody is let go.
    const on = over(e);
    if (held.family !== undefined) carry(p);
    if (on || held.family === undefined) drop();
    // What would come of it is not news any more.
    if (e.pointerType === "touch") tip(e, "");
  } else if (!held && done && pan && !pan.moved && (!pan.aims || over(e))) {
    if (pan.road && layer !== "alone") {
      const why = build(pan.road);
      tip(e, why ? REFUSAL[why] : "");
    }
    if (tool === "hand" || layer === "alone") inspect(tile, p, e);
    else if (tool === "rock" && shoot(p));
    else if (TOOLS[tool].power) {
      const family = whom(p, e);
      const why = (tile || family !== null) && wield(target(tile, family));
      if (why) tip(e, REFUSAL[why]);
    } else if (tool !== "road" && tile) {
      const why = build(tile);
      tip(e, why ? REFUSAL[why] : "");
    }
  }
  empty();
  endStroke();
  pan = null;
  pointed = 0;
  if (e.pointerType === "touch") {
    pointer = null;
    hover = null;
    aim = null;
    tipping = setTimeout(() => tip(e, ""), 1400);
  }
}
canvas.addEventListener("pointerup", (e) => lift(e, true));
canvas.addEventListener("pointercancel", (e) => lift(e, false));
canvas.addEventListener("pointerleave", (e) => {
  if (!fingers.size) {
    hover = null;
    pointer = null;
    aim = null;
  }
  // A finger always leaves, and what it was told has to stay long enough to be read.
  if (e.pointerType !== "touch") $("tip").hidden = true;
});
canvas.addEventListener("contextmenu", (e) => e.preventDefault());
// After a touch the browser also makes a click, and it would press the button of the window that has just opened there.
canvas.addEventListener("touchend", (e) => e.cancelable && e.preventDefault(), { passive: false });
// Safari zooms the page with two fingers even where the style says no.
document.addEventListener("gesturestart", (e) => e.preventDefault());
canvas.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    if (Math.abs(e.deltaY) >= 4) zoom(e.deltaY < 0 ? 1 : -1, e);
  },
  { passive: false },
);
/** What is under the finger, seen above it: only while it holds or aims. It copies the picture that was just drawn. */
const LENS = 92; // pixels of the page
const glass = $("lens").getContext("2d");
function magnify() {
  const on = fingers.size === 1 && pointer?.pointerType === "touch" && (held?.family !== undefined || pan?.aims);
  const seen = Boolean(on && over(pointer));
  $("lens").hidden = !seen;
  if (!seen) return;
  const { clientX, clientY } = pointer;
  const size = Math.round(LENS * devicePixelRatio);
  if ($("lens").width !== size) Object.assign($("lens"), { width: size, height: size });
  const from = size / 1.5;
  glass.imageSmoothingEnabled = false;
  glass.fillStyle = "#ffaff3";
  glass.fillRect(0, 0, size, size);
  // The feet of who is in the hand are a little above the finger, and the place is under it.
  const [x, y] = [clientX * devicePixelRatio - from / 2, (clientY - 6) * devicePixelRatio - from / 2];
  glass.drawImage(canvas, x, y, from, from, 0, 0, size, size);
  const { x: left, y: top } = aside(pointer);
  $("lens").style.transform = `translate(${left}px, ${top}px)`;
}
/** Where the lens goes: above the finger, or beside it when there is no room above. */
function aside({ clientX, clientY }) {
  const up = clientY - LENS - 44;
  const roof = $("stats").getBoundingClientRect().bottom + 44;
  if (up > roof) return { x: Math.max(8, Math.min(clientX - LENS / 2, innerWidth - LENS - 8)), y: up };
  const right = clientX + 48;
  return { x: right + LENS < innerWidth - 8 ? right : clientX - 48 - LENS, y: Math.max(roof, clientY - LENS / 2) };
}
let tipping = 0;
function tip(e, text) {
  clearTimeout(tipping);
  $("tip").hidden = !text;
  set($("tip"), text);
  // Beside the pointer, or above the finger that would cover it, and always inside the screen.
  const touch = e.pointerType === "touch";
  const { offsetWidth: w, offsetHeight: h } = $("tip");
  const lens = touch && (held?.family !== undefined || pan?.aims) && over(e) ? aside(e) : null;
  const x = lens ? lens.x + (LENS - w) / 2 : touch ? e.clientX - w / 2 : e.clientX + 16;
  const y = lens ? lens.y - h - 8 : touch ? e.clientY - h - 48 : e.clientY + 20;
  $("tip").style.left = `${Math.max(8, Math.min(x, innerWidth - w - 8))}px`;
  $("tip").style.top = `${Math.max(8, Math.min(y, innerHeight - h - 8))}px`;
}

/** Who presses a button with the mouse goes on with the valley: Space and the arrows are for it again. The keyboard stays
 * on its button. */
for (const id of ["pace", "dock"])
  $(id).addEventListener("click", (e) => {
    if (e.detail > 0 && e.target.closest("button:not([aria-expanded])")) canvas.focus({ preventScroll: true });
  });
// The keyboard: a cursor over the tiles, and Enter for the tool. Enter also picks a cloud up and drops it.
const ARROWS = { ArrowRight: [1, 0], ArrowLeft: [-1, 0], ArrowDown: [0, 1], ArrowUp: [0, -1] };
addEventListener("keydown", (e) => {
  if (!mine || !tab.here || !$("intro").hidden) return;
  if ((e.ctrlKey || e.metaKey) && e.key === "z") {
    e.preventDefault();
    return undo();
  }
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (e.key >= "1" && e.key <= "9") pick(Object.keys(TOOLS)[e.key - 1]);
  const more = late.find((b) => !b.hidden && String(TOOLS[b.dataset.tool].key) === e.key); // trials
  if (more) pick(more.dataset.tool);
  if (e.key === "Escape") {
    empty();
    only(null);
    pick("hand");
    canvas.focus();
  }
  if (e.target !== canvas && e.target !== document.body) return;
  if (e.key === " ") {
    e.preventDefault();
    pace(speed ? 0 : usual);
  }
  if (e.key === "+" || e.key === "=") zoom(1);
  if (e.key === "-") zoom(-1);
  const go = ARROWS[e.key];
  if (go) {
    e.preventDefault();
    // From here on it is the keyboard that points.
    pointer = null;
    aim = null;
    $("tip").hidden = true;
    hover ??= { x: map.home.x, y: map.home.y + 2 };
    const next = { x: hover.x + go[0], y: hover.y + go[1] };
    if (map.ground(next.x, next.y)) hover = next;
    const p = project(hover.x, hover.y);
    if (held?.family !== undefined) carry(p);
    else if (held) Object.assign(held, hover, { px: p.x, py: p.y - CLOUD });
    if (Math.abs(p.x - cam.x) > eyes.size.w * 0.35) cam.x = p.x;
    if (Math.abs(p.y - cam.y) > eyes.size.h * 0.3) cam.y = p.y;
    // The label of the mouse, for the keys too: what is there, and who.
    keyed = true;
    label();
  }
  if (e.key === "Enter" && hover && bye?.left) return inspect(hover, project(hover.x, hover.y));
  if (e.key === "Enter" && hover && layer !== "alone") {
    e.preventDefault();
    if (held) return drop();
    if (TOOLS[tool].power) {
      const p = project(hover.x, hover.y);
      const why = wield(target(hover, stage.someoneAt(p.x, p.y)));
      return why && say(REFUSAL[why]);
    }
    if (tool !== "hand") {
      build(hover);
      return endStroke();
    }
    const cloud = mine.sky.find(
      (c) => mine.fare(c) <= mine.state.seeds && Math.hypot(c.x - hover.x, c.y - hover.y) < c.wide,
    );
    const p = project(hover.x, hover.y);
    if (cloud) held = { id: cloud.id, ...hover, px: p.x, py: p.y - CLOUD };
    else {
      inspect(hover, p);
      words();
      if ($("card-do").checkVisibility()) $("card-do").focus();
    }
  }
});

/** The buttons that cost dew, and those that an age brings. */
const priced = [];
let basket = null; // the button of care, and how many apples are left
const late = [];
for (const [i, [key, { name: text, side }]] of Object.entries(TOOLS).entries()) {
  const b = document.createElement("button");
  b.type = "button";
  b.dataset.tool = key;
  const press = i < 9 ? i + 1 : TOOLS[key].key; // trials: what an age brings comes after the nine keys
  b.title = press === undefined ? text : `${text} (${press})`;
  if (press !== undefined) b.setAttribute("aria-keyshortcuts", press);
  b.append(picture(ICONS[key]), Object.assign(document.createElement("span"), { textContent: text }));
  const cost = { sow: SOW, sign: SIGN }[key] ?? COST[key];
  if (cost) {
    // The same drop as the one of the counter. It is empty when there is not enough dew.
    const price = document.createElement("small");
    const empty = picture(ICONS.dew, { a: "#fff", w: "#fff" });
    empty.className = "empty";
    price.append(picture(ICONS.dew), empty, document.createElement("span"));
    b.append(price);
    priced.push({ b, text, cost, number: price.lastChild, key: press });
  }
  // Care costs no dew, and the basket has an end.
  if (key === "care") {
    const many = document.createElement("small");
    many.append(picture(ICONS.fruit), document.createElement("span"));
    b.append(many);
    basket = { b, number: many.lastChild, title: b.title };
  }
  b.addEventListener("click", () => pick(key));
  if (TOOLS[key].age) {
    b.hidden = true;
    b.classList.add("late");
    late.push(b);
  }
  $(side ?? (key === "hand" ? "palm" : "works")).append(b);
}
const fits = new ResizeObserver((all) => {
  for (const { target } of all) dress(target.id);
});
for (const side of SIDES_OF_BAR) fits.observe($(side));
$("open-works").prepend(picture(ICONS.works));
$("open-works").addEventListener("click", (e) => {
  // Closing the works puts down what was chosen there.
  if ($("works").hidden) {
    works(true);
    // For the keyboard only: a click gives the focus back to the valley.
    if (e.detail === 0) $("works").querySelector("button:not([hidden])")?.focus({ preventScroll: true });
  } else pick("hand");
});
function undo() {
  if (bye?.left) return;
  // Only what has been painted so far, if the press goes on.
  endStroke();
  const last = gestures.at(-1);
  if (last?.mine) back(gestures.length - 1);
  else if (last) say(`${last.sealed} Só dá para desfazer o que vier depois.`);
}
$("undo").prepend(picture(ICONS.undo));
$("undo").addEventListener("click", undo);
$("open-menu").append(picture(ICONS.menu));
$("toward").append(picture(ICONS.toward));
for (const id of ["open-asks", "open-food", "open-twin"])
  $(id).addEventListener("click", () => census($("hearts").hidden)); // hearts
/** The whole screen, only where the browser can give it and only when it is asked for. The way the phone is held stays free,
 * and going back leaves it before it closes a window: the browser sees to that. */
const root = document.documentElement;
const whole = () => root.requestFullscreen({ navigationUI: "hide" }).catch(() => {});
const wholes = document.querySelectorAll(".whole");
for (const b of wholes) {
  b.hidden = !document.fullscreenEnabled;
  b.addEventListener("click", () => (document.fullscreenElement ? document.exitFullscreen().catch(() => {}) : whole()));
}
$("open-whole").append(picture(ICONS.whole));
function saysWhole() {
  const on = Boolean(document.fullscreenElement);
  const name = on ? "Sair da tela cheia" : "Tela cheia";
  $("open-whole").setAttribute("aria-label", name);
  $("open-whole").title = name;
  set($("menu-whole"), name);
  for (const b of wholes) b.setAttribute("aria-pressed", String(on));
}
document.addEventListener("fullscreenchange", saysWhole);
saysWhole();
// It is offered once, beside the first button. An iPhone has it only from the home screen.
$("whole-first").parentElement.hidden =
  !document.fullscreenEnabled || !matchMedia("(pointer: coarse)").matches || setting("valley-whole") === "asked";
$("home-screen").hidden =
  navigator.standalone !== false ||
  Boolean(document.fullscreenEnabled) ||
  navigator.maxTouchPoints < 2 ||
  /CriOS|FxiOS|EdgiOS/.test(navigator.userAgent);
$("open-menu").addEventListener("click", async () => {
  $("open-farewell").hidden = !bye || !grown(mine.state);
  only($("menu").hidden ? "menu" : null);
  if ($("menu").hidden) return;
  // The file is made before it is asked for: Safari sends one only right after a touch. Until then the button waits in its
  // place: the file of the last time is of an older valley.
  const own = ++files;
  $("carry").hidden = false;
  $("carry").disabled = true;
  await save();
  const made = await parcel.prepare(seed);
  if (own !== files) return;
  $("carry").hidden = !made;
  $("carry").disabled = false;
});
let files = 0; // how many times the file was asked for
// On an iPhone, to take the valley along is the first step to the home screen.
if (!$("home-screen").hidden) $("home-screen").querySelector("ol").before($("carry"));
$("carry").addEventListener("click", async () => {
  const { say: told } = await parcel.carry();
  if (!told) return;
  // The menu would cover it.
  only(null);
  say(told);
});
for (const b of $("pace").children) {
  const icon = picture(ICONS[b.dataset.icon]);
  icon.style.width = `${icon.width * 2}px`;
  b.append(icon);
  // Pressed again, the pause ends. On a phone the speeds share one button, and each press goes to the next one.
  b.addEventListener("click", () => {
    if (!mine) return;
    const to = Number(b.dataset.speed);
    // Who chooses a speed while a crow is there keeps it.
    if (to) rush = 0;
    const list = [...$("pace").children].map((o) => Number(o.dataset.speed)).filter(Boolean);
    const shared = [...$("pace").children].filter((o) => o.checkVisibility()).length === 2;
    if (!to) pace(speed || performance.now() - halted < 900 ? 0 : usual);
    else pace(shared && speed === to ? list[(list.indexOf(to) + 1) % list.length] : to);
  });
}
function look(to) {
  const was = layer;
  layer = layer === to ? null : to;
  press(
    $("layers").children,
    [...$("layers").children].find((b) => b.dataset.layer === layer),
  );
  pick("hand");
  document.body.classList.toggle("twin", handless());
  $("leave-twin").hidden = layer !== "alone";
  if (was === "alone" || layer === "alone") {
    stage.forget();
    moods.clear();
    only(null);
  }
  say(LAYERS[layer]);
}
$("layers").addEventListener("click", (e) => e.target.dataset.layer && look(e.target.dataset.layer));
$("leave-twin").addEventListener("click", () => {
  look("alone");
  if (visits) $("report").hidden = false;
  visits = false;
});

/** Draw everything with more pixels, or with less. The game goes on from where it is. */
let changing = false;
async function refine(to, why) {
  if (changing || to === quality) return;
  changing = true;
  for (const b of $("quality").children) b.disabled = true;
  set($("quality-note"), QUALITY.loading);
  try {
    const next = await create(canvas, map, to);
    stage.free?.();
    stage = next;
    quality = to;
    remember("valley-quality", to);
    say(why);
  } catch (error) {
    console.warn("This quality could not be loaded.", error);
    say(QUALITY.failed);
  }
  changing = false;
  slow = 0;
  qualities();
}
function qualities() {
  press(
    $("quality").children,
    [...$("quality").children].find((b) => Number(b.dataset.quality) === quality),
  );
  const poor = stage.card === false;
  for (const b of $("quality").children) b.disabled = poor && b.dataset.quality !== "1";
  set($("quality-note"), poor ? QUALITY.none : QUALITY.some);
}
$("quality").addEventListener("click", (e) => {
  if (!e.target.dataset.quality) return;
  firm = eased;
  refine(Number(e.target.dataset.quality));
});
/** An arrow over the nearest place that the hand points at, or at the edge of the screen when it is out of sight. */
function lead() {
  // The cursor of the keyboard may be behind a house: the arrow is over everything.
  const all = keyed && hover ? [hover] : layer === "alone" ? [] : hints;
  const at = all.map((h) => eyes.onScreen(stage.project(h.x, h.y)));
  $("toward").hidden = !at.length;
  if (!at.length) return;
  const [middle, high] = [innerWidth / 2, innerHeight / 2];
  const far = (p) => Math.hypot(p.x - middle, p.y - high);
  const to = at.reduce((a, b) => (far(a) < far(b) ? a : b));
  const up = 27 / eyes.grain;
  const { left, right, low, corners } = room();
  const y = Math.max(104, Math.min(low - 34, to.y - up));
  const thumb = y > corners - 34 && sideways.matches ? THUMB : 0;
  const x = Math.max(Math.max(left, thumb) + 34, Math.min(right - thumb - 34, to.x));
  const seen = x === to.x && y === to.y - up;
  const turn = seen ? 0 : Math.atan2(to.y - y, to.x - x) - Math.PI / 2;
  $("toward").style.transform = `translate(${x}px, ${y}px) rotate(${turn}rad)`;
}

/** A device that can't keep up gets less to draw, and never more by itself. `slow`: for how many seconds it has been slow. */
let slow = 0;
/** Who asks again after it was taken away keeps it, slow or not. */
let [eased, firm] = [false, false];
function pulse(passed) {
  if (quality === 1 || firm || changing || document.hidden) return;
  slow = passed > 1 / 26 ? slow + passed : Math.max(0, slow - passed * 2);
  if (slow < 3) return;
  slow = 0;
  eased = true;
  refine(quality - 1, QUALITY.slow);
}
$("zoom").addEventListener("click", (e) => e.target.dataset.zoom && zoom(Number(e.target.dataset.zoom)));
$("open-chronicle").addEventListener("click", () => only("chronicle")); // society
$("open-diary").addEventListener("click", () => {
  only("diary");
});
$("open-report").addEventListener("click", () => {
  pace(0);
  only("report");
  $("report").scrollTop = 0;
  twin();
  report({ seed, mine, alone, track, ended: false });
});
$("go-on").addEventListener("click", () => {
  $("report").hidden = true;
  canvas.focus();
  pace(usual);
});
$("buzzes").hidden = !navigator.vibrate || !matchMedia("(pointer: coarse)").matches;
for (const id of ["blur", "gore", "buzz", "scenes"]) {
  // The first window has the switch of the blood too.
  const both = [$(id), $(`${id}-first`)].filter(Boolean);
  for (const box of both) {
    box.checked = setting(`valley-${id}`) !== "no";
    box.addEventListener("change", () => {
      remember(`valley-${id}`, box.checked ? "yes" : "no");
      for (const other of both) other.checked = box.checked;
    });
  }
}
$("stop").checked = setting("valley-stop") !== "no";
$("stop").addEventListener("change", () => remember("valley-stop", $("stop").checked ? "yes" : "no"));
$("rewind").addEventListener("click", () => {
  $("report").hidden = true;
  $("diary").hidden = false;
});
/** To another island. This one stays as it was saved, and the first window has the way back. */
function sail(to, played) {
  if (played && to !== seed) remember("valley-before", `${seed} ${date(played.now).year}`);
  remember("valley-last", String(to));
  location.search = `?seed=${to}`;
}
$("again").addEventListener("click", () => {
  set($("sail-asks"), `Esta ilha fica guardada no ano ${date(mine.state.now).year}, e você pode voltar a ela.`);
  $("sail").hidden = false;
  $("sail-no").focus();
  $("sail").scrollIntoView({ block: "nearest" });
});
$("sail-no").addEventListener("click", () => {
  $("sail").hidden = true;
  $("again").focus();
});
$("sail-yes").addEventListener("click", async () => {
  await save();
  sail(seed + 1, mine.state);
});
/** The same valley without the hand, from the window of the year and back to it. */
let visits = false;
$("visit").addEventListener("click", () => {
  $("report").hidden = true;
  visits = true;
  look("alone");
});
for (const b of document.querySelectorAll("[data-close]"))
  b.addEventListener("click", () => {
    only(null);
    if (b.dataset.close === "card") {
      unhide();
      chosen = null;
    }
  });
$("mini").addEventListener("pointerdown", (e) => {
  const box = $("mini").getBoundingClientRect();
  const mini = $("mini");
  const at = [((e.clientX - box.left) / box.width) * mini.width, ((e.clientY - box.top) / box.height) * mini.height];
  Object.assign(cam, stage.fromMini(mini, ...at));
  keep();
});
/** Who reads that someone is hungry or afraid comforts them from there, with the cost and the reasons of the tool. */
$("card-care").addEventListener("click", () => {
  if (chosen?.family === undefined || handless()) return;
  const why = wield({ family: chosen.family }, "care");
  if (why) say(REFUSAL[why]);
});
$("card-do").addEventListener("click", () => {
  if (handless()) return;
  if (chosen?.family !== undefined) {
    // From here the next press, or Enter, says where.
    pick("hand");
    take(chosen.family, project(...Object.values(hover ?? map.home).slice(0, 2)));
    $("card").hidden = true;
    return canvas.focus();
  }
  if (chosen?.tree) {
    const from = before();
    if (!mine.pick()) return;
    did("Colheu o fruto do saber.", from);
    sound.play("step");
    return;
  }
  const found = mine.state.things[chosen?.thing];
  const offer = found && action(found, mine);
  if (!offer) return;
  const from = before();
  if (found.kind === "pantry") {
    // trials
    if (!mine.stock()) return;
    did(offer.did, from);
    return sound.play("fills", heardAt(found));
  }
  if (!(found.fixed ? mine.turn(found.id) : mine.fix(found.id))) return;
  did(offer.did, from);
  sound.play(found.fixed ? "road" : "grow", heardAt(found));
  if (!found.fixed) stage.burst(found.x, found.y, performance.now() / 1000);
});
$("card-follow").addEventListener("click", () => {
  if (chosen?.family !== undefined && layer !== "alone") follow.toggle(mine.state, chosen.family);
});
$("news").addEventListener("click", () => {
  const family = Number($("news").dataset.family);
  if (!Number.isInteger(family) || $("news").dataset.family === "") return;
  chosen = { family };
  only("card");
  uncover();
});

function badge(button, count) {
  if (count) button.dataset.count = count;
  else delete button.dataset.count;
}
let read = 0; // when the news goes away
let theirs = 0; // until then it is of someone that the player goes along with, and nothing else takes its place
function inform(text, family, star = false) {
  if (!star && performance.now() < theirs && !$("news").hidden) return;
  if (star) theirs = performance.now() + 5000;
  $("news").classList.toggle("star", star);
  set($("news"), text);
  $("news").dataset.family = family ?? "";
  $("news").hidden = false;
  read = performance.now() + Math.max(6000, text.length * 75);
}
/** What they think of the player is news the first time that someone worships or hates, and when most of them hate. */
function faith(fresh) {
  const turns = fresh.filter((f) => f.what === "belief");
  const firsts = turns.filter((f) => !creeds.has(f.now));
  for (const f of turns) creeds.add(f.now);
  const saint = firsts.find((f) => f.now === "worships");
  if (saint && setting("valley-worshipped") !== "yes") {
    remember("valley-worshipped", "yes");
    say(devout(name(saint.family, saint.life)));
  }
  if (!most(3)) creeds.delete("most");
  const many = !creeds.has("most") && most();
  if (many) creeds.add("most");
  return { many, turns: firsts.filter((f) => f.n >= hushed && !(many && f.now === "hates")) };
}
function words() {
  const { state } = mine;
  const now = date(state.now);
  set($("year-name"), `Ano ${now.year}`);
  set($("season"), now.season);
  set($("today"), `Ano ${now.year}, ${now.season.toLowerCase()}`);
  $("year").firstElementChild.style.width = `${((state.now % SEASON) / SEASON) * 100}%`;
  // Nobody gathers dew for a god in the other valley.
  set($("seeds"), layer === "alone" ? "–" : state.seeds);
  set($("mine"), calmOf(shown().state));
  set($("people"), people(shown().state).length);
  set($("twin"), calmOf(alone.state));
  set($("twins"), people(alone.state).length);
  for (const [id, now] of [
    ["worship", "worships"],
    ["hate", "hates"],
  ]) {
    const n = people(shown().state).filter((d) => belief(d) === now).length;
    set($(id).lastChild, n);
    $(id).setAttribute("aria-label", id === "worship" ? `Veneram você: ${n}.` : `Odeiam você: ${n}.`);
  }
  for (const { b, text, cost, number, key } of priced) {
    const poor = cost > state.seeds;
    const label = `${text}, ${costs(cost, state.seeds)}`;
    set(number, poor ? `${state.seeds}/${cost}` : cost);
    if (b.getAttribute("aria-label") === label) continue;
    b.classList.toggle("poor", poor);
    b.setAttribute("aria-label", label);
    b.title = key === undefined ? label : `${label} (${key})`;
  }
  const { left, all } = mine.apples();
  if (basket.number.textContent !== `${left}`) {
    basket.number.textContent = left;
    basket.b.classList.toggle("none", !left);
    const label = `Cuidar, ${left ? `${left} de ${all} maçãs nesta estação` : "sem maçãs até a próxima estação"}`;
    basket.b.setAttribute("aria-label", label);
    basket.b.title = `${label} (1)`;
  }
  // What fits is of the valley that is on the screen.
  const [here, food] = [shown().living(), shown().food()];
  set($("food"), Math.abs(food - here));
  set($("food-label"), food >= here ? "Cabem mais" : "Sem comida");
  $("food").classList.toggle("poor", here >= food);
  if (!$("hearts").hidden) {
    const lines = meanings(mine, alone);
    if ($("meanings").dataset.key !== lines.join()) {
      $("meanings").dataset.key = lines.join();
      $("meanings").replaceChildren(
        ...lines.map((textContent) => Object.assign(document.createElement("p"), { textContent })),
      );
    }
  }
  const [foods, twins] = meanings(mine, alone);
  if ($("open-food").title !== foods) $("open-food").title = foods;
  if ($("open-twin").title !== twins) $("open-twin").title = twins;
  // How many are missing, on the button that gives them.
  const missing = {
    roof: SIDES.reduce((sum, side) => sum + Math.max(0, mine.waiting(side)), 0),
    house: Math.max(0, Math.min(mine.wants(), food - here) - mine.beds()),
  };
  for (const b of $("works").children) badge(b, missing[b.dataset.tool]);
  // trials: a tool comes with its age, and what there is only one of goes when it is there.
  for (const b of late) {
    const { age, one } = TOOLS[b.dataset.tool];
    b.hidden =
      societyOf(state).age < AGES.indexOf(age) || Boolean(one && state.things.some((t) => t.kind === b.dataset.tool));
  }
  badge($("open-works"), $("works").hidden ? missing.roof + missing.house : 0);
  const gold = state.golden > state.now;
  $("bloom").hidden = state.bloom === undefined;
  if (state.bloom !== undefined) {
    $("bloom").firstElementChild.style.width = `${gold ? 100 : Math.round(state.bloom * 100)}%`;
    $("bloom").setAttribute(
      "aria-label",
      gold ? "Estação dourada" : `Flor da macieira: ${Math.round(state.bloom * 100)}%`,
    );
  }
  $("year").classList.toggle("gold", gold);
  const fresh = state.facts.filter((f) => f.n >= seen);
  const season = Math.floor(state.now / SEASON);
  // What happens in this valley is not drawn on the people of the other one.
  const sight = layer === "alone" ? null : stage;
  if (sight) voiced(fresh);
  for (const f of fresh) {
    if (f.what === "year") blows = new Map();
    bruise(f);
    if (f.what === "hurt") {
      hurts.set(f.family, performance.now());
      sight?.float(f.family, "hurt", performance.now() / 1000);
    }
    if (f.what in sound.FOR && f.on !== false) sound.play(sound.FOR[f.what], happens(f));
    if (f.what === "gift") sight?.gift?.(performance.now() / 1000);
    if (f.what === "bud") sight?.effect("born", f.family, performance.now() / 1000);
    if (f.what === "cracked" || (f.what === "hurt" && f.again !== undefined))
      sight?.effect("gore", f.family, performance.now() / 1000, { power: 0.25, cause: "hurt" });
    if (f.what === "grew") {
      const grown = state.things[f.thing];
      if (grown) sight?.burst(grown.x, grown.y, performance.now() / 1000, "bloom");
    }
    if (f.what === "healed") {
      sight?.effect("healed", f.family, performance.now() / 1000);
      sight?.float(f.family, "heart", performance.now() / 1000);
    }
    if (f.what === "saw")
      for (const family of f.families) {
        hurts.set(family, performance.now());
        sight?.float(family, "hurt", performance.now() / 1000);
        sight?.startle?.(family, performance.now() / 1000);
      }
    // The same rain on the same seed is news once in a season.
    const again = f.what === "hurt" && wetted.get(f.family) === season;
    if (f.what === "hurt") wetted.set(f.family, season);
    const text = f.n >= hushed && !again && news(f, named);
    const said = f.what === "healed" && !f.wronged ? `${text} +${PEACE_SEEDS} de orvalho` : text;
    if (text) inform(said, f.family, follow.about(f));
  }
  if (fresh.some((f) => f.what === "lost" && f.cause !== "left")) seal(DEAD);
  mine.follows(follow.kept);
  if (fresh.length) {
    // A death, who saw it and what they make of it are one piece of news.
    const told = fresh.filter((f) => f.n >= hushed && f.what !== "belief");
    const { turns, many } = faith(fresh);
    const text = [
      turns.length || told.some((f) => f.what === "saw") || told.filter((f) => f.what === "answered").length > 1
        ? outcome([...told, ...turns], named, { hides })
        : "",
      many ? MOST_HATE : "",
    ];
    const of =
      told.find((f) => f.what === "lost" && follow.about(f)) ?? told.find((f) => f.what === "lost") ?? turns[0];
    if (text.some(Boolean)) inform(text.filter(Boolean).join(" "), of?.family, Boolean(of) && follow.about(of));
  }
  // society
  const open = !$("card").hidden && chosen?.family !== undefined ? shown().state.dwellers[chosen.family] : null;
  const covered = layer === "alone" || held !== null || !$("intro").hidden || Boolean(film.playing) || scenes.on;
  story.update(mine, {
    of: shown(),
    d: open,
    hides: covered,
    waits: scenes.on,
    says: said.first && performance.now() < said.until,
  });
  trials.update(mine);
  follow.update(state, performance.now(), covered);
  follow.card(layer === "alone" ? null : open);
  watch(fresh.some((f) => f.what === "crows"));
  seen = state.told;
  if (performance.now() > read || layer === "alone" || held) $("news").hidden = true;
  document.body.classList.toggle("holding", held !== null);
  const urgent = state.dwellers.some(isLit) || state.crows.some((c) => c.gone === null);
  const speaks = performance.now() < said.until && !held && !urgent;
  set(
    $("advice"),
    layer === "alone"
      ? "O mesmo vale, com a mesma sorte, sem nenhum gesto seu."
      : bye?.left
        ? "O vale segue sem a sua mão."
        : speaks
          ? said.text
          : advice(mine, { held, tool, lifted, room: hints.length > 0, tip: rarely }, name),
  );

  heart.update(shown()); // hearts
  if (!chosen || $("card").hidden) return;
  let lines;
  let [one, why, past] = [null, [], []]; // hearts: whose meters, what is under them, and the second part
  const pen = $("card-face").getContext("2d");
  if (chosen.family === undefined) Object.assign($("card-face"), { width: 16, height: 16 }).dataset.key = ""; // hearts
  let offers = null;
  let cares = false;
  if (chosen.tree) {
    set($("card-name"), "A macieira do jardim");
    lines = garden(shown());
    pen.drawImage(picture(ICONS.tree), 0, 0);
    if (!handless() && state.fruit) offers = { text: "Colher o fruto", cost: 0 };
  } else if (chosen.thing !== undefined) {
    const t = shown().state.things[chosen.thing];
    if (!t) {
      $("card").hidden = true;
      return;
    }
    const [title, text] = thing(t, shown());
    set($("card-name"), title);
    lines = text;
    pen.drawImage(picture(ICONS[t.kind]), 0, 0);
    offers = handless() ? null : action(t, mine);
  } else {
    const d = shown().state.dwellers[chosen.family];
    if (!d) {
      $("card").hidden = true;
      return;
    }
    set($("card-name"), name(d.family, d.life));
    // Who came from another island is new here, and not young.
    const young = (d.parent !== undefined || d.life > 1) && isNew(d, shown().state);
    const { now } = shown().state; // hearts: a line over the meters, and the others under them
    [lines, ...why] = person(d, now, called, young);
    lines = [lines];
    if (d.state === "dead" || isLit(d)) [lines, why] = [[...lines, ...why], []];
    why.push(...heart.causes(shown(), d));
    [one, past] = [d, roots(d, now, called)];
    if (!handless() && stage.someoneIs(d.family) && d.state !== "dead") offers = { text: "Pegar na mão", cost: 0 };
    cares = !handless() && d.state !== "dead";
    heart.paint($("card-face"), shown().state, d, stage.faceOf(d.family)); // hearts: the same body as in the list
  }
  $("card-do").hidden = !offers;
  $("card-care").hidden = !cares;
  if (offers) {
    set($("card-do"), offers.text);
    $("card-do").disabled = offers.cost > state.seeds;
  }
  for (const [id, text] of [
    ["card-text", lines],
    ["card-why", why],
  ]) {
    $(id).hidden = !text.length;
    if ($(id).dataset.key === text.join()) continue;
    $(id).dataset.key = text.join();
    $(id).replaceChildren(...text.map((l) => Object.assign(document.createElement("p"), { textContent: l })));
  }
  heart.heart(one); // hearts
  heart.past(past);
}

function yearEnds() {
  if (!$("stop").checked || bye?.left) return;
  pace(0);
  halted = performance.now();
  empty();
  endStroke();
  twin();
  report({ seed, mine, alone, track, ended: true });
}

// The valley is kept in this browser while it lives, and only when something changed. One copy at a time: who asks while
// another copy is being made waits for it, because that one is already old.
/** This page does not play the valley any more, or never did. The dialog covers everything, and only the button leaves it. */
function elsewhere(text) {
  pace(0);
  set($("elsewhere-text"), text);
  if (!$("elsewhere").open) $("elsewhere").showModal();
}
$("elsewhere").addEventListener("cancel", (e) => e.preventDefault());
$("play-here").addEventListener("click", async () => {
  $("play-here").disabled = true;
  set($("elsewhere-text"), TABS.waits);
  if (await tab.take()) return location.reload();
  set($("elsewhere-text"), TABS.refused);
  $("play-here").disabled = false;
});
const tab = device({
  seed,
  shapes: soul.SHAPES,
  read() {
    if (!mine || !$("intro").hidden) return null;
    twin();
    return { mine: mine.state, alone: alone.state, track, bye, follows: follow.kept };
  },
  say,
  lost: elsewhere,
});
const { save } = tab;
offline();
beforeReload(save);
/** The page goes to the back, for a call or for good: a phone may close it there without a word. Time stops, the sound rests,
 * the valley is kept, and what was in the hand goes back. */
let left = false;
function rest() {
  sound.rest?.();
  tab.rest();
  fingers.clear();
  [pinch, pan, grab] = [null, null, null];
  endStroke();
  empty();
  if (!speed || !$("intro").hidden || film.playing) return;
  pace(0);
  left = true;
}
addEventListener("pagehide", rest); // the swipe that goes back
document.addEventListener("visibilitychange", () => {
  if (document.hidden) return rest();
  if ($("intro").hidden) sound.start(); // and if the phone says no, the next press asks again
  if (left) say("O tempo parou enquanto você não estava.");
  left = false;
});
/** The screen stays on while there is something to watch, but not for a phone that was forgotten on a table. */
const FORGOTTEN = 15 * 60_000;
let lamp = null; // what keeps the screen on
let asksAt = 0; // not before this: a phone that saves its battery says no
function stayOn(now) {
  const on =
    !document.hidden && $("intro").hidden && Boolean(speed || film.playing) && performance.now() - touched < FORGOTTEN;
  if (!on) {
    lamp?.release();
    lamp = null;
    return;
  }
  if (lamp || now < asksAt || !navigator.wakeLock) return;
  asksAt = now + 20_000;
  navigator.wakeLock.request("screen").then(
    (given) => {
      lamp = given;
      // The phone takes it back when the page is hidden.
      given.addEventListener("release", () => {
        if (lamp !== given) return;
        lamp = null;
        asksAt = 0;
      });
    },
    () => {},
  );
}

/** One second of the valley. The one without the player has the same second on the next frame: both at once stop a phone. */
let owes = false;
function step() {
  twin();
  mine.second();
  owes = true;
}
/** Brings the valley without the player to the same second. Who reads or keeps both asks for this first. */
function twin() {
  if (!owes) return;
  owes = false;
  alone.second();
  const { now } = mine.state;
  if (now % 75 === 0) track = [...track, [now, calmOf(mine.state), calmOf(alone.state), people(mine.state).length]];
}

/** How much of the top and the bottom of the screen is out of focus: more from near, and nothing while the hand aims. */
let soft = 1;
function soften(passed) {
  const near = Math.min(1, Math.max(0, (cam.zoom / devicePixelRatio - 1.4) / 2.2));
  const aims = held || TOOLS[tool].power || !$("works").hidden;
  const to = !$("intro").hidden ? 1 : !$("blur").checked || aims ? 0 : near;
  soft += (to - soft) * Math.min(1, passed * 5);
  return soft < 0.02 ? 0 : soft;
}

let drawn = 0;
let away = 0; // for how long nothing was drawn: the opening goes on from where it was
/** When the player last touched anything, and last pressed something. */
let touched = 0;
let pressed = 0;
for (const kind of ["pointerdown", "pointermove", "keydown", "wheel"])
  addEventListener(
    kind,
    () => {
      touched = performance.now();
      if (kind !== "pointermove") pressed = touched;
    },
    { passive: true, capture: true },
  );
/** Has the player nothing in the hand, in mind or to save? Only then the camera may go to see something. */
function free() {
  const now = performance.now();
  if (!speed || layer === "alone" || !tab.here || !$("intro").hidden || film.playing || document.hidden) return false;
  if (held || grab !== null || pan || pinch || stroke || fingers.size || tool !== "hand" || !$("works").hidden)
    return false;
  if (now - pressed < 1500 || now - touched < 400 || story.titles() || !$("heirs").hidden) return false;
  if (trials.slows() || danger() || mine.state.dwellers.some(isLit)) return false;
  return WINDOWS.every((id) => $(id).hidden) && !document.querySelector("dialog[open]");
}
/** On a phone, the least time between two pictures: a screen of 120 Hz gets 60 in a second, and the battery lasts. */
const REST = matchMedia("(pointer: coarse)").matches ? 10 : 0;
/** The same when the time is stopped and nobody touches anything: then half of the pictures are enough. */
const IDLE = REST && 25;
function frame(now) {
  // Asked for first: one error must not stop the valley.
  requestAnimationFrame(frame);
  if (last !== null && now - last < (speed || film.playing || now - touched < 2000 ? REST : IDLE)) return;
  const passed = last === null ? 0 : Math.min(0.1, (now - last) / 1000);
  if (last !== null && now - last > 1000) away += now - last;
  last = now;
  twin();
  if (speed && !held && $("intro").hidden && !film.playing && !scenes.on) {
    owed += passed * speed;
    const until = performance.now() + 14;
    for (; owed >= 1 && speed; owed--) {
      step();
      if (mine.state.now % YEAR === 0) yearEnds();
      if (performance.now() > until) owed = 1; // a slow device lives slower, and never skips
    }
  }
  eyes.glide(passed);
  edge(passed);
  lead();
  pulse(passed);
  again(now);
  holdUp(held || (pan?.moved && tool === "hand") ? "closed" : tool === "hand" ? "open" : tool);
  const view = corner();
  const power = TOOLS[tool].power;
  const why =
    hover && tool !== "hand"
      ? power
        ? mine.forbids(tool, target(hover, aim))
        : mine.refusal(tool, hover.x, hover.y)
      : null;
  // They look at the hand that is over them.
  const at =
    handless() || held || !$("intro").hidden ? null : pointer ? point(pointer) : hover && project(hover.x, hover.y);
  const shot = {
    view,
    size: eyes.size,
    zoom: cam.zoom,
    focus: soften(passed),
    gore: $("gore").checked,
    face,
    feels: (d) => moods.get(d.family),
    look: reading,
    sings: sound.mouth,
    hears: layer === "alone" ? null : overhears,
    time: now / 1000,
    chosen: chosen?.family ?? null,
    held,
    hand: at && { x: at.x, y: at.y, harm: tool === "fire" || tool === "rock" },
    hover,
    tool,
    power,
    aim,
    refusal: why,
    hints,
    lead:
      (tool === "sign" && layer !== "alone" ? (marked ?? led()) : null) ??
      (!lifted && $("intro").hidden && !held && tool === "hand" && !handless()
        ? (mine.state.dwellers.find((d) => stage.someoneIs(d.family))?.family ?? null)
        : null),
    layer,
    still,
    blows,
    bonds: story.bonds(), // society
    follows: layer === "alone" ? null : follow.has,
  };
  stage.draw(...film.frame(shown(), scenes.frame(shot, now), now - away));
  magnify();
  backCloses();
  stayOn(now);
  film.after();
  words();
  const over = genesis.over(mine.state);
  if (over && !ended && !film.playing && $("intro").hidden) finale();
  ended = over;
  if (!bye && !over && !scenes.on && calls(passed)) parting();
  scenes.see(mine, now, free);
  sound.around(light(mine.state).night);
  calm(now);
  const silent = layer === "alone" || held !== null || !$("intro").hidden;
  sound.sing({
    state: mine.state,
    seed,
    speed: silent ? 0 : speed,
    awake: (d) => moods.get(d.family) !== "asleep",
    throat,
  });
  sound.follow(scored(now));
  if (now - drawn > 200) {
    drawn = now;
    bank = river();
    stage.miniature(
      $("mini"),
      shown(),
      {
        left: view.x,
        top: view.y,
        right: view.x + eyes.size.w,
        bottom: view.y + eyes.size.h,
      },
      layer === "alone" ? undefined : follow.has,
    );
  }
}

/** A phone that is turned shows the same place, with the same window, and who it speaks of beside it. */
let upright = innerHeight > innerWidth;
addEventListener("resize", () => {
  eyes.resized();
  uncover();
  if (upright === innerHeight > innerWidth) return;
  upright = !upright;
  // Under a finger that did not move there is now another place: who is in the hand stays in it.
  if (held?.family !== undefined && fingers.size && pointer) lift(pointer, false);
  if (held || !slipped || performance.now() - slipped.at > 2000) return;
  ({ held, hints } = slipped);
  slipped = null;
  say("Ainda na sua mão. Toque onde quer soltar.");
});
$("seeds").before(picture(ICONS.dew));
for (const id of ["worship", "hate"]) {
  $(id).replaceChildren(picture(ICONS[id]), "0");
  $(id).title = id === "worship" ? "Veneram você" : "Odeiam você";
}
$("adviser").getContext("2d").drawImage(YOUNG.AWAKE, 0, 0);
async function enter(fresh) {
  raise(true);
  if (!$("whole-first").parentElement.hidden) remember("valley-whole", "asked");
  if ($("whole-first").checked) whole();
  $("intro").hidden = true;
  document.body.classList.remove("before");
  Object.assign(cam, project(map.home.x, map.home.y));
  eyes.fit();
  if (fresh) handed();
  if (fresh && !genesis.seen()) await opening(mine.state);
  else film.cancel();
  sound.start();
  canvas.focus();
  pace(12);
  if (!fresh && old.fell) say(TELLS[old.fell]);
  save(); // if this browser keeps nothing, it is said now
}
/** The film of the beginning. Who is touched at its end is the first one that the player takes care of. */
function opening(state, again = false) {
  const touched = (family) => {
    pick("care");
    wield({ family });
    pick("hand");
  };
  return film.open({ cam, state, again, touched: again ? undefined : touched });
}
async function finale() {
  pace(0);
  empty();
  only(null);
  if (layer === "alone") look("alone");
  const next = await film.close({ cam, state: mine.state, left: bye?.left });
  if (next === "again") sail(seed + 1);
}
/** The goodbye waits for a quiet moment: time goes on, and for some seconds no window is open and nobody is in the hand. */
let waited = 0;
function calls(passed) {
  const free =
    speed &&
    !held &&
    !pan &&
    !film.playing &&
    layer !== "alone" &&
    $("intro").hidden &&
    $("age").hidden &&
    performance.now() - died > 4000 &&
    !WINDOWS.some((id) => !$(id).hidden) &&
    !story.danger() &&
    !trials.slows() &&
    quiet(mine.state);
  waited = free ? waited + passed : 0;
  return waited > 2.5;
}
/** The last age, and a god who is not needed any more. Who goes can come back: what changes is only if there is a hand. */
async function parting() {
  const was = usual;
  pace(0);
  empty();
  only(null);
  if (layer === "alone") look("alone");
  twin();
  $("news").hidden = true;
  bye ??= { at: mine.state.now, left: false };
  const where = (d) => alone.spot(d) ?? (d.world && alone.where(d));
  const what = await film.part({ cam, state: mine.state, alone: alone.state, where });
  bye = { ...bye, left: what === "go" };
  handed();
  tab.now();
  canvas.focus();
  pace(was);
}
/** What the page shows to who only watches. */
function handed() {
  const left = bye?.left === true;
  pick("hand");
  document.body.classList.toggle("twin", handless());
  document.body.classList.toggle("left", left);
  for (const id of ["come-back", "go-on-island"]) $(id).hidden = !left;
  if (left) remember("valley-left", String(seed));
  else if (setting("valley-left") === String(seed)) remember("valley-left", "");
}
$("open-farewell").addEventListener("click", parting);
$("come-back").addEventListener("click", () => {
  bye = { ...bye, left: false };
  handed();
  tab.now();
  say("Você voltou ao vale.");
});
$("go-on-island").addEventListener("click", async () => {
  await save();
  sail(seed + 1, mine.state);
});
$("open-film").addEventListener("click", async () => {
  const was = speed;
  pace(0);
  only(null);
  await opening(start, true);
  canvas.focus();
  pace(was);
});
let old = null; // the valley that was kept
$("start").addEventListener("click", () => {
  if (!old) return enter(true);
  // To begin again is to lose the other one, so it takes two presses in two places.
  set($("sure"), `O jardim guardado, do ano ${date(old.mine.now).year}, será apagado.`);
  $("sure").hidden = false;
  $("over").hidden = false;
  $("start").hidden = true;
  $("over").disabled = true;
  setTimeout(() => {
    $("over").disabled = false;
  }, 500);
});
$("over").addEventListener("click", () => enter(true));
$("sound").checked = sound.on();
$("sound").addEventListener("change", sound.toggle);
for (const box of document.querySelectorAll("[data-level]")) {
  box.value = sound.levels[box.dataset.level];
  box.addEventListener("input", () => sound.level(box.dataset.level, Number(box.value)));
}
// Each thing that can be pressed answers. The valley under the finger has its own sounds.
document.addEventListener("click", (e) => e.target.closest?.("button, label, summary") && sound.play("press"));
$("bring").hidden = false;
/** The valley that comes would take the place of one that is here. */
const swap = ({ year, there }) =>
  new Promise((done) => {
    set(
      $("swap-asks"),
      `Esta ilha já existe aqui, no ano ${there}. A que chega está no ano ${year} e toma o lugar dela.`,
    );
    $("swap").hidden = false;
    $("swap-no").focus();
    for (const [id, yes] of [
      ["swap-yes", true],
      ["swap-no", false],
    ])
      $(id).onclick = () => {
        $("swap").hidden = true;
        done(yes);
      };
  });
$("bring").addEventListener("click", async () => {
  $("sure").hidden = true;
  const { seed: came, why } = await parcel.bring(swap);
  if (came !== undefined) sail(came, old?.mine);
  else if (why) {
    set($("sure"), why);
    $("sure").hidden = false;
  }
});
/** The ways back: to the island that was played before, and to the last valley that was left alone. */
$("other").addEventListener("click", () => sail(seed + 1, old?.mine));
const alive = Number(setting("valley-left")) || seed;
if (alive !== seed)
  newest(alive)
    .then((kept) => {
      $("visit-left").hidden = !kept;
    })
    .catch(() => {});
$("visit-left").addEventListener("click", () => sail(alive, old?.mine));
const [isle, isleYear] = (setting("valley-before") ?? "").split(" ").map(Number);
if (isle && isle !== seed && isle !== alive) {
  set($("back-to"), `Voltar à ilha do ano ${isleYear}`);
  $("back-to").hidden = false;
  $("back-to").addEventListener("click", () => sail(isle, old?.mine));
}
eyes.fit();
pick("hand");
list();
qualities();

// The island is there before its people.
alone = begin(soul, seed, { start: first(soul, seed, []) });
mine = alone;
requestAnimationFrame(frame);

const dwellers = [];
for (let family = 0; family < FAMILIES; family++) {
  dwellers.push(settle(soul, seed, family));
  set($("start"), `Chamando as almas: ${family + 1} de ${FAMILIES}`);
  await new Promise((done) => setTimeout(done));
}
const start = first(soul, seed, dwellers);
mine = begin(soul, seed, { start });
alone = begin(soul, seed, { start });
if (!(await tab.hold())) elsewhere(TABS.taken);
old = await recall(seed, soul.SHAPES, renew).catch((error) => {
  console.warn("No saved valley could be read.", error);
  if (error.fell) set($("sure"), TELLS[error.fell]);
  $("sure").hidden = !error.fell;
});
if (old) {
  const now = date(old.mine.now);
  set($("resume"), `Continuar do ano ${now.year}, ${now.season.toLowerCase()}`);
  $("resume").hidden = false;
  $("resume").addEventListener("click", () => {
    mine.load(old.mine);
    alone.load(old.alone);
    story.forget(); // what was told before is not news
    track = old.track ?? [];
    bye = old.bye ?? null;
    handed();
    follow.load(old.follows, old.mine);
    scenes.forget();
    seen = old.mine.told;
    for (const f of old.mine.facts) bruise(f);
    believed();
    tab.read(old.mine);
    enter(false);
  });
}
$("start").disabled = false;
set($("start"), old ? "Começar de novo" : "Começar");
(old ? $("resume") : $("start")).focus({ preventScroll: true });
eyes.fit();
raise();
/** For the tests, and for the curious: where a tile is on the screen, and the two valleys. */
window.valley = {
  film,
  scenes,
  follow,
  get way() {
    return stage.way;
  },
  get mine() {
    return mine;
  },
  get alone() {
    return alone;
  },
  save,
  step,
  /** Put a tile in the middle of the screen. */
  look(x, y) {
    Object.assign(cam, project(x, y));
    keep();
  },
  screen(x, y, up = 0) {
    const p = project(x, y);
    return eyes.onScreen({ x: p.x, y: p.y - up });
  },
  /** The tile that a point of the screen means, or null for the air. */
  under: (clientX, clientY) => tileAt(point({ clientX, clientY })),
  /** What is in the middle of the screen, in pixels of the drawing. */
  centre: () => ({ x: cam.x, y: cam.y, zoom: cam.to ?? cam.zoom }),
  /** The middle of someone on the screen, or null. */
  someone(family) {
    const at = stage.whereIs(family);
    return at && eyes.onScreen({ x: at.x, y: at.y - 6 });
  },
};
