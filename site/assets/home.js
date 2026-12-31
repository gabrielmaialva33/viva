// The page around her: input, the frames and the words. What she feels comes
// from soul.js, compiled from site/live and the soul in src/viva. The rules of
// the game are in game/visit.js, which can only change the world around her.
import * as soul from "./soul.js";
import { lacking } from "./game/body.js";
import { TRUSTS } from "./game/journal.js";
import * as notebook from "./game/notebook.js";
import { atRisk, clock as ticker, FAST } from "./game/pace.js";
import { visit } from "./game/visit.js";
import { draw, HEIGHT, PLACE_X, WORLD_WIDTH } from "./world.js";

const text = JSON.parse(document.getElementById("text").textContent);
const $ = (id) => document.getElementById(id);
const canvas = $("world");
const still = matchMedia("(prefers-reduced-motion: reduce)");

const TRACE = 300; // simulated seconds
const PACES = [0, 5, 30];
const HORIZON = 62; // rows of the picture in game mode: the ground she walks on, without the graph under it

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
let scale = 4;
let camera = 0;
let drawn = ""; // what the picture shows, to draw it again only when that changes
let moments = 0; // changes in the graph
let ringing = ""; // the danger already announced
let truced = false;
let struck = false; // the last second raised her stress
let shown = true;
const tick = ticker();
let redraw = true;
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

// Every step of her life comes through here, whoever caused it.
function told({ before, after, by, lines, was, page }) {
  view = after;
  const storm = lines.some((line) => line.kind === "storm");
  if (storm || by === "hurt") flash.hurt = 1.1;
  if (storm) flash.bolt = 0.3;
  if (by === "world" && after.event === "kind") flash.kind = 1.1;
  if (after.place !== before.place) walk(after.place);
  if (by === "world") remember(storm, after.place !== before.place);
  if (by === "hurt" && trace.length) {
    Object.assign(trace.at(-1), { v: after.pleasure, hurt: true });
    moments++;
  }
  if (page.phase === "answered" && was.phase !== "answered") notebook.save(storage, page);
  stale ||= page !== was;
  if (by === "world") struck = after.stress > before.stress;
  const danger = dangerOf(after);
  const alarmed = danger && danger !== ringing && (!ringing || danger === "mood");
  ringing = danger;
  const over = truced && !game.truce && by === "world";
  truced = game.truce;

  // Read aloud what the visitor caused, a death, a crisis, a page that opens or ends and a change of trust. One of
  // them, the most important, and never every second.
  if (after.dead && !before.dead) say(join(ending(), cause()));
  else if (page.phase !== was.phase && page.phase !== "waiting") say(pageText(page));
  else if (alarmed) say(warning());
  else if (lines.length && by !== "world") say(lines.map(sentence).join(text.space));
  else if (lines.some((line) => line.kind === "trust")) say(join(history(), game.truce ? words.truce : words.freed));
  else if (over) say(words.freed);
  else if (storm && after.harms_here === 1) say(history());
}

// One point per second she lived.
function remember(hurt, moved) {
  trace.push({ v: view.pleasure, hurt, moved });
  if (trace.length > TRACE) trace.shift();
  moments++;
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
const lack = () => lacking(view).map((need) => fill(words.short, { need: words.needs[need], level: percent(view[need]) })).join(words.and);

// She dies right past a limit, so these round away from it: "70.0%, over 70%" would explain nothing.
function cause() {
  // Stress falls slowly, so it can end her after every need is back above 30%.
  const told = view.cause === "body" && lacking(view).length === 0 ? "body_late" : view.cause;
  const last_blow = view.cause === "body" && game.diary.at(-1)?.kind === "storm" && text.died.blow; // a blow by hand adds no stress
  return join(fill(text.died[told], {
    pleasure: `−${decimal(Math.ceil(-view.pleasure * 1000) / 1000, 3)}`,
    stress: decimal(Math.ceil(view.stress * 1000) / 10, 1),
    wellbeing: decimal(Math.floor(view.wellbeing * 1000) / 10, 1),
    lack: lack(), age: span(view.age),
  }), last_blow);
}

/** What the page warns about: "mood", "body" (a need raises her stress), "blow" (a storm just did), "easing" (it goes down) or "". */
const dangerOf = (her) => (game.sinking ? "mood" : !atRisk(her) ? "" : lacking(her).length ? "body" : struck ? "blow" : "easing");
const warning = () =>
  fill(words.alarm[dangerOf(view)], { stress: percent(view.stress), lack: lack(), pleasure: signed(view.pleasure) });

function pageText(page) {
  const named = page.guess === null ? words.no_guess : words.guesses[page.guess];
  switch (page.phase) {
    case "rescue": return words.rescue;
    case "asking": return page.retry ? join(words.retry, words.question) : words.question;
    case "watching": return fill(words.task[notebook.missing(view, game)], { guess: named });
    case "answered": {
      const { guess, calm } = page.answer;
      const told = guess === null ? words.unguessed : guess === notebook.bandOf(calm) ? words.right : words.wrong;
      const free = page.note === "healed" && !game.stay && (game.truce ? words.truce : !game.calm && words.freed);
      return join(fill(told, { time: exact(calm), guess: named }), free);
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
  document.querySelectorAll("[data-phase]").forEach((part) => (part.hidden = part.dataset.phase !== phase));
  $("panel").classList.toggle("waiting", phase === "waiting" && !view.dead);
  const missing = notebook.missing(view, game);
  $("shelter").hidden = !(phase === "asking" || watching) || missing === "";
  $("rescue").hidden = phase !== "rescue";
  $("later").hidden = !["rescue", "asking"].includes(phase) && !(watching && page.urgent);
  $("again").hidden = !answered;
  $("hasten").hidden = !watching || missing !== "" || game.most < FAST || game.boost || game.chosen === FAST;
  // Away from the brambles nothing counts, so there is nothing to show.
  const counting = watching && !page.urgent && view.place === notebook.BRAMBLES;
  $("progress").hidden = !counting && !answered;
  $("trust-part").hidden = answered;
  if (answered || counting) {
    const calm = answered ? page.answer.calm : view.calm_here;
    put("calm-time", exact(calm));
    put("trust", `${percent(view.trust)}%`);
    $("trust-bar").style.setProperty("--size", `${view.trust * 100}%`);
    $("track").style.setProperty("--at", `${Math.min(1, calm / 1200) * 100}%`);
  }
  $("track").querySelectorAll("i").forEach((band, i) => band.classList.toggle("guess", i === page.guess));
  if (answered) put("rule", fill(words.rule, { lived: exact(page.answer.lived), blows: page.answer.blows }));
  // What had the focus is gone: go on from the next step, or from the title.
  if (held && !opened && !held.checkVisibility()) {
    // In game mode a page that ends is put away whole, so there it is the first of the controls.
    ["shelter", "hasten", "page-title", "feed"].map($).find((node) => node.checkVisibility())?.focus({ preventScroll: true });
  }
}

let written = 0;
let stale = true; // the visitor did something, so write at once
function write(now, at_once = stale) {
  if (now - written < 250 && !at_once) return;
  stale = false;
  written = now;
  put("feeling", feeling());
  put("history", history());
  put("life", view.dead ? "" : fill(text.life, { life: view.life, age: span(view.age) }));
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
  const asked = game.boost ? FAST : game.chosen;
  paces.forEach((button) => button.setAttribute("aria-pressed", String(PACES[button.dataset.pace] === asked)));
  put("now", view.dead || game.pace === asked ? "" : fill(words.now, { speed: String(game.pace).replace(".", point) }));
  const danger = dangerOf(view);
  $("panel").classList.toggle("alarmed", danger !== "");
  $("alarm").hidden = !danger;
  if (danger) put("alarm", warning());
  $("feed").classList.toggle("urge", danger !== "" && lacking(view).includes("satiety"));
  $("calm").classList.toggle("urge", danger === "mood");
  $("diary-empty").hidden = game.diary.length > 0;
  list("diary", game.diary.slice(-5).reverse());
  writePage();
  if (view.dead === $("death").hidden) {
    // Show the new button before hiding the old ones, so focus has a place to go.
    const held = $("panel").contains(document.activeElement);
    if (view.dead) {
      put("cause", cause());
      $("lapsed").hidden = game.page.note !== "died" || game.page.marked;
      $("death").hidden = false;
      if (held) $("rebirth").focus({ preventScroll: true });
    }
    $("panel").classList.toggle("over", view.dead);
    $("notebook").hidden = view.dead;
    if (!view.dead) $("death").hidden = true;
  }
}

function frame(now) {
  requestAnimationFrame(frame);
  const passed = tick(now, redraw);
  if (passed === null) return;
  if (!shown || document.hidden) return;
  redraw = false;

  // Paused, nothing moves by itself; what the visitor does shows as stills.
  const running = game.pace;
  const frozen = still.matches || running === 0;
  if (running > 0) {
    clock += passed * 1000;
    if (hatching > 0) hatching -= passed;
    else game.pass(passed);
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
  camera = Math.abs(wanted - camera) < 0.5 || frozen ? wanted : wanted + (camera - wanted) * 0.011 ** passed;

  const picture = {
    camera: Math.round(camera), trace, calm: game.calm, beat,
    traceLength: TRACE,
    her: { x: Math.round(her.x), face: face(beat), lift: Math.round(lift), flip: her.flip },
    bolt: flash.bolt > 0,
    heart: flash.kind > 0 ? (frozen ? 2 : Math.round((1.1 - flash.kind) * 5)) : null,
    apple: flash.apple > 1 ? 0 : null,
    sleep: !view.dead && hatching <= 0 && view.activity === "sleeping",
  };
  const { trace: _, beat: at, ...rest } = picture;
  const key = JSON.stringify([rest, moments, rest.sleep && at % 4]);
  if (key !== drawn) draw(canvas, picture);
  drawn = key;
  write(now);
}

const playing = () => document.documentElement.classList.contains("play");
const phone = matchMedia("(max-width: 719px)");

/**
 * Give what changes by itself the room of its longest version, so a storm or an alarm moves no button. Each one is
 * measured on a copy, laid out where the real one is and gone before the browser paints. Returns the height of the
 * question, which has to fit on the first screen.
 */
function reserve() {
  const panel = $("panel");
  const copies = [];
  /** Copies of `node`, one for each state. The function it returns gives the height of the tallest, after all are in place. */
  const measure = (node, states) => {
    const mine = states.map((state) => {
      const copy = node.cloneNode(true);
      copy.hidden = false;
      copy.style.cssText = "position: absolute; visibility: hidden; --feeling: 0px; --status: 0px; --history: 0px; --page: 0px;";
      if (!node.matches(".card")) copy.style.width = "100%";
      if (node.matches(".status")) copy.style.display = "block";
      for (const [id, value] of Object.entries(state)) {
        const part = copy.id === id ? copy : copy.querySelector(`#${id}`);
        part.hidden = value === false;
        if (typeof value === "string") part.textContent = value;
      }
      return copy;
    });
    copies.push(...mine);
    return () => Math.max(...mine.map((copy) => copy.offsetHeight));
  };
  const wide = {
    n: 88, m: 88, s: 88, life: 88, age: "88 min", ago: "88 min", stress: "88", time: fill(words.exact, { m: 88, s: 88 }),
    pleasure: `−0${point}888`, wellbeing: "28", speed: 30, guess: words.guesses.reduce((a, b) => (b.length > a.length ? b : a)),
    lack: Object.values(words.needs).map((need) => fill(words.short, { need, level: 28 })).join(words.and),
  };
  const says = (sentence) => fill(sentence, wide);

  const moods = ["hatching", "awake", "low", "high", "sleeping", "eating", "starving"].map((key) => text[key]);
  const feelings = measure($("feeling"), [...moods, says(words.ended)].map((feeling) => ({ feeling })));

  const life = says(text.life);
  const alarms = Object.values(words.alarm).map(says);
  const past = [text.unhurt, text.inherited, ...[text.fears, text.softens, text.trusts].map((trust) =>
    join(says(text.blows), says(text.blows_before), says(text.calm_time), trust))];
  const status = measure(document.querySelector(".status"), phone.matches
    ? [{ history: false, alarm: false, life }, ...alarms.map((alarm) => ({ history: false, life: false, alarm }))]
    : [...(playing() ? [""] : past).map((history) => ({ history, life, alarm: false })), ...alarms.map((alarm) => ({ history: false, life, alarm }))]);

  const memories = phone.matches && !playing() ? measure($("history"), past.map((history) => ({ history }))) : () => 0;

  const parts = ["guesses", "progress", "trust-part", "shelter", "rescue", "hasten", "again", "later", "why"];
  const page = (sentence, ...shown) => ({
    ...Object.fromEntries(parts.map((id) => [id, shown.includes(id)])), "page-text": says(sentence), "calm-time": wide.time,
  });
  const { storm, elsewhere, loose, "": settled } = words.task;
  const asking = page(join(words.retry, words.question), "guesses", "shelter", "later");
  const states = [
    ...["waiting", "waiting_calm", "waiting_quiet", "waiting_long", "waiting_marked", "rescued"].map((key) => page(words[key])),
    page(words.rescue, "rescue", "later"),
    asking,
    page(storm, "shelter", "later"), page(elsewhere, "shelter", "later"),
    page(storm, "progress", "trust-part", "shelter"), page(loose, "progress", "trust-part", "shelter"),
    page(settled, "progress", "trust-part", "hasten"),
    ...[words.right, words.wrong, words.unguessed].flatMap((told) =>
      [words.truce, words.freed].map((free) => page(join(told, free), "progress", "again", "why"))),
  ];
  const pages = measure($("notebook"), states);
  const question = measure($("notebook"), [asking]);
  // On a phone the card of a death also takes the row of the buttons she no longer needs.
  const care = $("feed").parentElement;
  const row = phone.matches ? care.offsetHeight + parseFloat(getComputedStyle(care).marginTop) : 0;
  const death = measure($("death"), [
    ...["body", "body_late"].map((key) => ({ cause: join(says(text.died[key]), text.died.blow), lapsed: true })),
    ...["despair", "age"].map((key) => ({ cause: says(text.died[key]), lapsed: true })),
  ]);
  // All of them in one layout, which matters on a slow phone.
  copies.forEach((copy) => copy.querySelector("#why")?.removeAttribute("open"));
  panel.append(...copies);
  const heights = {
    feeling: feelings(), status: status(), history: memories(), row, page: Math.max(pages(), death() - row), question: question(),
  };
  copies.forEach((copy) => copy.remove());
  panel.parentElement.style.setProperty("--page", `${heights.page}px`);
  panel.style.setProperty("--feeling", `${heights.feeling}px`);
  panel.style.setProperty("--status", `${heights.status}px`);
  panel.style.setProperty("--history", `${heights.history}px`);
  panel.style.setProperty("--row", `${row}px`);
  return heights.question;
}

let measured = "";
function fit() {
  const width = document.documentElement.clientWidth;
  const play = playing();
  // The bar of a phone's browser comes and goes with the scroll. That is no reason to move everything.
  const size = `${width} ${play} ${phone.matches ? innerWidth > innerHeight : innerHeight}`;
  if (size === measured) return;
  measured = size;
  canvas.height = 1; // out of the way of the measures
  canvas.style.height = "1px";
  const question = reserve();
  if (play) {
    document.documentElement.style.setProperty("--art", "3px");
    const free = document.querySelector(".scene").offsetHeight;
    const card = parseFloat($("panel").parentElement.style.getPropertyValue("--page"));
    const most = Math.floor(width / (phone.matches ? 92 : 150));
    scale = Math.max(3, Math.min(most, Math.floor(free / HORIZON), Math.floor((free - card - 80) / 22)));
  } else if (phone.matches) scale = Math.max(3, Math.min(Math.floor(width / 92), Math.floor(innerHeight / 270)));
  else {
    const under = Math.max(question, $("feed").getBoundingClientRect().bottom - $("panel").getBoundingClientRect().top) + 16;
    const free = innerHeight - document.querySelector(".scene").offsetTop - under;
    scale = Math.max(innerHeight < 800 ? 3 : 4, Math.min(12, Math.floor(free / HEIGHT)));
  }
  canvas.width = Math.ceil(width / scale);
  canvas.height = play ? HORIZON : HEIGHT;
  canvas.style.width = `${canvas.width * scale}px`;
  canvas.style.height = `${canvas.height * scale}px`;
  redraw = true; // resizing clears the canvas
  drawn = "";
  document.documentElement.style.setProperty("--art", `${scale}px`);
  $("panel").style.setProperty("--scene", `${document.querySelector(".scene").offsetHeight}px`);
}

/** Write what a control did before the next frame, so it answers under the finger. */
function respond() {
  redraw = true;
  write(performance.now(), true);
}
const press = (id, action) => $(id).addEventListener("click", (event) => {
  action(event);
  respond();
});
function feed() {
  game.act("feed");
  flash.apple = 1.8;
}
press("feed", feed);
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
  respond();
  $("feed").focus({ preventScroll: true });
});
document.querySelectorAll("[data-place]").forEach((button) =>
  button.addEventListener("click", () => {
    game.act("carry", Number(button.dataset.place));
    respond();
    say(history());
  }),
);

document.querySelectorAll("[data-guess]").forEach((button) =>
  button.addEventListener("click", () => turn(() => game.guess(Number(button.dataset.guess)))),
);
// A step of the page the visitor took: write it at once, and say where it led.
function turn(step) {
  step();
  respond();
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
  respond();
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

// Game mode puts the rest of the page away. It is one more step in the browser's history, at the same address, so "back"
// leaves it. Nothing about her changes: it is the same picture, the same buttons and the same life.
let left = null; // where the visitor was
let leaving = false;
const enter = $("mode").textContent;
function mode(play) {
  if (play === playing()) return;
  // After a reload only the history knows where the page was.
  if (play) left = { top: window.history.state?.top ?? scrollY, focus: document.activeElement === document.body ? $("mode") : document.activeElement };
  document.documentElement.classList.toggle("play", play);
  $("mode").textContent = play ? words.leave : enter;
  fit();
  write(performance.now(), true);
  scrollTo({ top: play ? 0 : left.top, behavior: "instant" });
  if (play) say(words.played);
  else if (left.focus?.isConnected) left.focus.focus({ preventScroll: true });
  leaving = false;
}
function leave() {
  if (leaving) return;
  leaving = true;
  window.history.back();
}
$("mode").addEventListener("click", (event) => {
  if (event.detail > 1) return; // the second half of a double click would undo the first
  if (playing()) return leave();
  window.history.pushState({ play: true, top: scrollY }, "");
  mode(true);
});
addEventListener("popstate", () => mode(Boolean(window.history.state?.play)));
addEventListener("keydown", (event) => event.key === "Escape" && playing() && !event.defaultPrevented && leave());

new IntersectionObserver(([entry]) => (shown = entry.isIntersecting)).observe(document.querySelector(".place"));
document.documentElement.classList.add("alive");
fit();
if (window.history.state?.play) mode(true); // reloaded in the middle of a game
addEventListener("resize", fit);
document.fonts?.addEventListener("loadingdone", () => {
  measured = ""; // the letters changed size
  fit();
});
requestAnimationFrame(frame);

// Opens again without a connection. Only on the site itself: on localhost it would keep old files around.
if (location.protocol === "https:") navigator.serviceWorker?.register(new URL("../sw.js", import.meta.url));
