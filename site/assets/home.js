// The page around her: input, the frames and the words. What she feels comes
// from soul.js, compiled from site/live and the soul in src/viva. The rules of
// the game are in game/visit.js, which can only change the world around her.
import * as soul from "./soul.js";
import { lacking, lowest } from "./game/body.js";
import { TRUSTS } from "./game/journal.js";
import * as notebook from "./game/notebook.js";
import { atRisk, SLOW } from "./game/pace.js";
import { visit } from "./game/visit.js";
import { draw, HEIGHT, PLACE_X, WORLD_WIDTH } from "./world.js";

const text = JSON.parse(document.getElementById("text").textContent);
const $ = (id) => document.getElementById(id);
const canvas = $("world");
const still = matchMedia("(prefers-reduced-motion: reduce)");

const TRACE = 300; // simulated seconds
const PACES = [0, 5, 30];

const storage = (() => {
  try {
    return localStorage;
  } catch {
    return null; // blocked by the browser
  }
})();

const game = visit(soul, Math.floor(Math.random() * 1e6) + 1, { page: notebook.load(storage), told });
let view = game.view;
let trace = [];
let owed = 0; // simulated seconds not lived yet
let scale = 4;
let camera = 0;
let shown = true;
let last = 0;
const HATCH = 1.9; // real seconds until she is out of the egg
let hatching = still.matches ? 0 : HATCH;
let died = 0;
let clock = 0; // drives the animation, stops with the pause
const her = { x: PLACE_X[view.place], target: PLACE_X[view.place], flip: false };
const flash = { hurt: 0, bolt: 0, kind: 0, apple: 0 };

const fill = (sentence, values) => sentence.replace(/\{(\w+)\}/g, (_, key) => values[key]);
const point = document.documentElement.lang.startsWith("pt") ? "," : ".";
const decimal = (x, digits) => x.toFixed(digits).replace(".", point);
const signed = (x) => (Math.abs(x) < 0.005 ? decimal(0, 2) : `${x < 0 ? "−" : "+"}${decimal(Math.abs(x), 2)}`);
const span = (seconds) =>
  seconds < 60 ? fill(text.seconds, { n: Math.round(seconds) }) : fill(text.minutes, { n: Math.floor(seconds / 60) });

function live(seconds) {
  owed += seconds;
  const { pace } = game;
  // Stop at the second a crisis begins: what is left of a fast frame belongs to the slower clock.
  while (owed >= 1 && !view.dead && game.pace >= pace) {
    owed -= 1;
    game.second();
  }
  if (view.dead || game.pace < pace) owed = 0;
}

// Every step of her life comes through here, whoever caused it.
function told({ before, after, by, lines, was, page }) {
  view = after;
  const storm = lines.some((line) => line.kind === "storm");
  if (storm || by === "hurt") flash.hurt = 1.1;
  if (storm) flash.bolt = 0.3;
  if (by === "world" && after.event === "kind") flash.kind = 1.1;
  if (after.place !== before.place) walk(after.place);
  if (by === "world") remember(storm, after.place !== before.place);
  if (by === "hurt" && trace.length) Object.assign(trace.at(-1), { v: after.pleasure, hurt: true });
  if (page.phase === "answered" && was.phase !== "answered") notebook.save(storage, page);
  stale ||= page !== was;

  // Read aloud what the visitor caused, a death, a crisis, a page that opens or ends and a change of trust. One of
  // them, the most important, and never every second.
  if (after.dead && !before.dead) say(join(ending(), cause()));
  else if (page.phase !== was.phase && page.phase !== "waiting") say(pageText(page));
  else if (atRisk(after) && !atRisk(before)) say(warning());
  else if (lines.length && by !== "world") say(lines.map(sentence).join(text.space));
  else if (lines.some((line) => line.kind === "trust")) say(join(history(), words.freed));
  else if (storm && after.harms_here === 1) say(history());
}

// One point per second she lived.
function remember(hurt, moved) {
  trace.push({ v: view.pleasure, hurt, moved });
  if (trace.length > TRACE) trace.shift();
}

function walk(place) {
  her.target = PLACE_X[place] + Math.round(Math.random() * 8 - 4);
}

function say(sentence) {
  $("said").textContent = sentence;
}

function face(beat) {
  if (hatching > 0) return hatching > 0.7 ? "EGG" : "CRACK";
  if (view.dead) return "GHOST";
  if (flash.hurt > 0) return "HURT";
  if (flash.apple > 0) return beat % 2 ? "CHEW" : "EAT";
  if (view.activity === "sleeping") return "BLINK";
  if (view.activity === "foraging" && view.place % 2 === 1) return beat % 2 ? "CHEW" : "EAT";
  if (view.pleasure < -0.25) return "SAD";
  if (view.harms_here + view.harms_before > 0 && view.trust > 0.5) return "HEALED";
  return beat % 13 === 0 ? "BLINK" : "AWAKE";
}

function feeling() {
  if (hatching > 0) return text.hatching;
  if (view.dead) return ending();
  if (view.activity === "sleeping") return text.sleeping;
  if (view.activity === "foraging") return view.place % 2 === 1 ? text.eating : text.starving;
  if (view.pleasure < -0.25) return text.low;
  if (view.pleasure > 0.35) return text.high;
  return text.awake;
}

function history() {
  if (hatching > 0 || view.dead) return "";
  if (view.harms_here + view.harms_before === 0) return view.dread > 0.03 ? text.inherited : text.unhurt;
  const taken = [];
  if (view.harms_here > 0) taken.push(fill(text.blows, { n: view.harms_here }));
  if (view.harms_before > 0) taken.push(fill(text.blows_before, { n: view.harms_before }));
  const trust = view.trust > 0.95 ? text.trusts : view.trust > 0.3 ? text.softens : text.fears;
  return [...taken, fill(text.calm_time, { ago: span(view.calm_here) }), trust].join(text.space);
}

const words = text.game;
const join = (...parts) => parts.filter(Boolean).join(text.space);
const percent = (x) => Math.round(x * 100);
const exact = (seconds) =>
  seconds < 60 ? span(seconds) : fill(words.exact, { m: Math.floor(seconds / 60), s: Math.round(seconds) % 60 });

const ending = () => fill(words.ended, { life: view.life, age: span(view.age) });
/** The needs under 30%, which are what makes stress grow. */
const lack = () => {
  const needs = lacking(view);
  return (needs.length ? needs : [lowest(view)])
    .map((need) => fill(words.short, { need: words.needs[need], level: percent(view[need]) })).join(", ");
};

// She dies right past a limit, so these round away from it: "70.0%, over 70%" would explain nothing.
function cause() {
  // Stress falls slowly, so it can end her after every need is back above 30%.
  const told = view.cause === "body" && lacking(view).length === 0 ? "body_late" : view.cause;
  return fill(text.died[told], {
    pleasure: `−${decimal(Math.ceil(-view.pleasure * 1000) / 1000, 3)}`,
    stress: decimal(Math.ceil(view.stress * 1000) / 10, 1),
    wellbeing: decimal(Math.floor(view.wellbeing * 1000) / 10, 1),
    lack: lack(), age: span(view.age),
  });
}

const slowed = () => (game.chosen > SLOW || game.boost ? fill(words.slowed, { speed: game.boost ? 30 : game.chosen }) : "");
const warning = () => join(fill(words.alarm[lacking(view).length ? "body" : "easing"], { stress: percent(view.stress), lack: lack() }), slowed());

function pageText(page) {
  const named = page.guess === null ? words.no_guess : words.guesses[page.guess];
  switch (page.phase) {
    case "rescue": return words.rescue;
    case "asking": return page.retry ? join(words.retry, words.question) : words.question;
    case "watching": return fill(words.task[notebook.missing(view, game)], { guess: named });
    case "answered": {
      const { guess, calm } = page.answer;
      const told = guess === null ? words.unguessed : guess === notebook.bandOf(calm) ? words.right : words.wrong;
      const free = page.note === "healed" && !game.stay && !game.calm;
      return join(fill(told, { time: exact(calm), guess: named }), free && words.freed);
    }
    default:
      if (page.note === "rescued") return words.rescued;
      if (page.marked) return words.waiting_marked;
      if (page.quiet) return words.waiting_quiet;
      if (page.note === "long") return words.waiting_long;
      return game.calm ? words.waiting_calm : words.waiting;
  }
}

function sentence({ kind, place, from, gap, chance, pleasure, need, level, satiety, calm }) {
  const line = kind === "left" && gap < 0.005 ? "left_level" : kind;
  return fill(words.diary[line], {
    at: words.at[place], to: words.to[place], from: words.from[from ?? place],
    gap: gap !== undefined && decimal(gap, 2), chance: chance && percent(chance), pleasure: pleasure !== undefined && signed(pleasure),
    need: words.needs[need], level: level !== undefined && percent(level), satiety: satiety && percent(satiety),
    calm: calm && exact(calm),
  });
}

// Newest first, with her age when it happened. Untouched when nothing is new.
function list(id, entries) {
  const key = entries.map((entry) => `${entry.age}${entry.kind}`).join();
  if ($(id).dataset.key === key) return;
  $(id).dataset.key = key;
  $(id).replaceChildren(...entries.map((entry) => {
    const line = document.createElement("li");
    const age = document.createElement("b");
    age.textContent = exact(entry.age);
    line.append(age, " ", sentence(entry));
    return line;
  }));
}

const put = (id, sentence) => {
  if ($(id).textContent !== sentence) $(id).textContent = sentence;
};

let shownPhase = game.page.phase;
function writePage() {
  const { page } = game;
  const { phase } = page;
  const watching = phase === "watching";
  const answered = phase === "answered";
  const held = $("notebook").contains(document.activeElement) ? document.activeElement : null;
  // A decision opened: who plays with the keyboard is somewhere past it, so Tab would miss it.
  const opened = phase !== shownPhase && ["rescue", "asking"].includes(phase);
  if (opened && $("panel").contains(document.activeElement)) $("page-title").focus({ preventScroll: true });
  shownPhase = phase;
  put("page-text", pageText(page));
  $("panel").classList.toggle("paged", phase !== "waiting");
  document.querySelectorAll("[data-phase]").forEach((part) => (part.hidden = part.dataset.phase !== phase));
  $("shelter").hidden = !(phase === "asking" || watching) || notebook.missing(view, game) === "";
  $("rescue").hidden = phase !== "rescue";
  $("urgent").hidden = !["rescue", "asking"].includes(phase) && !(watching && page.urgent);
  put("slowed", !page.urgent || game.chosen === 0 ? "" : slowed() || words.unhurried);
  $("progress").hidden = !(watching && !page.urgent) && !answered;
  $("hasten").hidden = !watching || game.crisis || game.boost || game.chosen === 30;
  // Away from the brambles nothing counts, so the last numbers stay.
  if (answered || (watching && view.place === notebook.BRAMBLES)) {
    const calm = answered ? page.answer.calm : view.calm_here;
    const trust = answered ? TRUSTS : view.trust;
    put("calm-time", exact(calm));
    put("trust", `${percent(trust)}%`);
    $("trust-bar").style.setProperty("--size", `${trust * 100}%`);
    $("track").style.setProperty("--at", `${Math.min(1, calm / 1200) * 100}%`);
    if (watching) put("missed", fill(words.missed, { n: Math.floor(notebook.missedBlows(view)) }));
  }
  $("missed").hidden = answered;
  $("track").querySelectorAll("i").forEach((band, i) => band.classList.toggle("guess", i === page.guess));
  if (answered) put("rule", fill(words.rule, { lived: exact(page.answer.lived), blows: page.answer.blows }));
  // What had the focus is gone: go on from the next step, or from the title.
  if (held && !opened && !held.checkVisibility()) {
    (["shelter", "hasten"].map($).find((button) => button.checkVisibility()) ?? $("page-title")).focus({ preventScroll: true });
  }
}

let written = 0;
let stale = true; // the visitor did something, so write at once
function write(now, at_once = stale) {
  if (now - written < 250 && !at_once) return;
  stale = false;
  written = now;
  const lines = [feeling(), history()];
  if ($("feeling").textContent !== lines[0]) $("feeling").textContent = lines[0];
  if ($("history").textContent !== lines[1]) $("history").textContent = lines[1];
  $("life").hidden = view.dead;
  $("life").textContent = fill(text.life, { life: view.life, age: span(view.age) });
  for (const key of ["pleasure", "arousal", "dominance"]) {
    $(key).textContent = signed(view[key]);
    const bar = $(`${key}-bar`);
    bar.style.setProperty("--from", `${50 + Math.min(0, view[key]) * 50}%`);
    bar.style.setProperty("--size", `${Math.abs(view[key]) * 50}%`);
  }
  for (const key of ["stress", "satiety", "energy", "rest"]) {
    $(key).textContent = `${Math.round(view[key] * 100)}%`;
    $(`${key}-bar`).style.setProperty("--size", `${view[key] * 100}%`);
  }
  document.querySelectorAll("[data-place]").forEach((button) =>
    button.setAttribute("aria-pressed", String(Number(button.dataset.place) === view.place)),
  );
  $("stay").setAttribute("aria-pressed", String(game.stay));
  $("calm").setAttribute("aria-pressed", String(game.calm));
  const shownPace = view.dead ? game.chosen : game.pace;
  paces.forEach((button) => button.setAttribute("aria-pressed", String(PACES[button.dataset.pace] === shownPace)));
  $("alarm").hidden = !atRisk(view);
  if (atRisk(view)) put("alarm-text", warning());
  $("feed-now").hidden = !lacking(view).includes("satiety");
  $("diary-empty").hidden = game.diary.length > 0;
  list("diary", game.diary.slice(-5).reverse());
  writePage();
  if (view.dead === $("death").hidden) {
    // Show the new button before hiding the old ones, so focus has a place to go.
    const held = $("panel").contains(document.activeElement);
    if (view.dead) {
      put("cause", cause());
      list("last", game.diary.slice(-3).reverse());
      $("lapsed").hidden = game.page.note !== "died";
      $("death").hidden = false;
      if (held) $("rebirth").focus({ preventScroll: true });
    }
    $("panel").classList.toggle("over", view.dead);
    $("care").hidden = $("notebook").hidden = $("diary-part").hidden = view.dead;
    if (!view.dead) $("death").hidden = true;
  }
}

function frame(now) {
  requestAnimationFrame(frame);
  if (now - last < 80) return;
  const passed = Math.min(0.25, (now - last) / 1000);
  last = now;
  if (!shown || document.hidden) return;

  // Paused, nothing moves by itself; what the visitor does shows as stills.
  const running = game.pace;
  const frozen = still.matches || running === 0;
  if (running > 0) {
    clock += passed * 1000;
    if (hatching > 0) hatching -= passed;
    else live(passed * running);
    for (const key in flash) flash[key] = Math.max(0, flash[key] - passed);
  }

  const beat = frozen ? 1 : Math.floor(clock / 260);
  const distance = her.target - her.x;
  let lift = 0;
  if (Math.abs(distance) > 0.5) {
    const step = frozen ? Infinity : passed * 44 * Math.max(1, running / 8);
    her.x += Math.sign(distance) * Math.min(step, Math.abs(distance));
    her.flip = distance > 0;
    if (!frozen) lift = Math.floor(clock / 130) % 2 ? 2 : 0;
  }
  if (view.dead) {
    if (!frozen) died += passed;
    lift = frozen ? 14 : Math.min(18, died * 7) + Math.round(Math.sin(clock / 500) * 1.5);
  }
  const room = WORLD_WIDTH - canvas.width;
  const wanted = room > 0 ? Math.max(0, Math.min(room, her.x - canvas.width / 2)) : room / 2;
  camera = Math.round(Math.abs(wanted - camera) < 1 || frozen ? wanted : camera + (wanted - camera) * 0.3);

  draw(canvas, {
    camera, trace, calm: game.calm, beat,
    traceLength: TRACE,
    her: { x: her.x, face: face(beat), lift: Math.round(lift), flip: her.flip },
    bolt: flash.bolt > 0,
    heart: flash.kind > 0 ? (frozen ? 2 : Math.round((1.1 - flash.kind) * 5)) : null,
    apple: flash.apple > 1 ? 0 : null,
    sleep: !view.dead && hatching <= 0 && view.activity === "sleeping",
  });
  write(now);
}

function fit() {
  const width = document.documentElement.clientWidth;
  const free = innerHeight - 24.5 * parseFloat(getComputedStyle(document.documentElement).fontSize);
  // On a short phone the picture gives way to the words and the buttons under it.
  scale = width < 720 ? Math.max(3, Math.min(Math.floor(width / 92), Math.floor(innerHeight / 270))) : Math.max(4, Math.min(12, Math.floor(free / HEIGHT)));
  canvas.width = Math.ceil(width / scale);
  canvas.height = HEIGHT;
  canvas.style.width = `${canvas.width * scale}px`;
  canvas.style.height = `${HEIGHT * scale}px`;
  last = 0; // resizing clears the canvas
  document.documentElement.style.setProperty("--art", `${scale}px`);
}

const press = (id, action) => $(id).addEventListener("click", (event) => {
  action(event);
  stale = true;
});
function feed() {
  game.act("feed");
  flash.apple = 1.8;
}
press("feed", feed);
press("feed-now", feed);
press("hurt", () => game.act("hurt"));
press("stay", () => game.act("stay", !game.stay));
press("calm", () => game.act("calm", !game.calm));
press("rebirth", () => {
  game.rebirth();
  view = game.view;
  died = 0;
  her.x = her.target = PLACE_X[view.place];
  trace = [];
  hatching = still.matches ? 0 : HATCH;
  say(fill(text.said.reborn, { n: view.memories }));
  stale = true;
  write(performance.now());
  $("feed").focus({ preventScroll: true });
});
document.querySelectorAll("[data-place]").forEach((button) =>
  button.addEventListener("click", () => {
    game.act("carry", Number(button.dataset.place));
    stale = true;
    say(history());
  }),
);

document.querySelectorAll("[data-guess]").forEach((button) =>
  button.addEventListener("click", () => turn(() => game.guess(Number(button.dataset.guess)))),
);
// A step of the page the visitor took: write it at once, and say where it led.
function turn(step) {
  step();
  write(performance.now(), true);
  say(pageText(game.page));
}
$("shelter").addEventListener("click", () => turn(game.shelter));
$("rescue").addEventListener("click", () => turn(game.shelter));
$("later").addEventListener("click", () => turn(game.later));
$("again").addEventListener("click", () => turn(game.again));
press("hasten", game.hasten);

const paces = document.querySelectorAll("[data-pace]");
function setPace(index) {
  game.choose(PACES[index]);
  stale = true;
}
paces.forEach((button) => button.addEventListener("click", () => setPace(Number(button.dataset.pace))));
// Her life moves the page, so who asked for less motion starts it.
if (still.matches) setPace(0);
still.addEventListener("change", () => still.matches && setPace(0));

$("copy").addEventListener("click", async (event) => {
  const button = event.currentTarget;
  try {
    await navigator.clipboard.writeText($("commands").textContent.trim());
    button.textContent = text.copied;
  } catch {
    getSelection().selectAllChildren($("commands"));
    button.textContent = text.selected;
  }
  setTimeout(() => (button.textContent = text.copy), 2500);
});

new IntersectionObserver(([entry]) => (shown = entry.isIntersecting)).observe(document.querySelector(".place"));
addEventListener("resize", fit);
fit();
document.documentElement.classList.add("alive");
requestAnimationFrame(frame);

// Opens again without a connection. Only on the site itself: on localhost it would keep old files around.
if (location.protocol === "https:") navigator.serviceWorker?.register(new URL("../sw.js", import.meta.url));
