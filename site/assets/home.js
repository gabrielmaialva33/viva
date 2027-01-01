// The page around her: input, the frames and the words. What she feels comes
// from soul.js, compiled from site/live and the soul in src/viva. The rules of
// the game are in game/visit.js, which can only change the world around her.

import { lacking } from "./game/body.js";
import { hurtHere, TRUSTS } from "./game/journal.js";
import * as notebook from "./game/notebook.js";
import { atRisk, FAST, PACES, clock as ticker } from "./game/pace.js";
import { visit } from "./game/visit.js";
import { BRAMBLES, hasFood, hostile } from "./places.js";
import { phone } from "./screen.js";
import * as soul from "./soul.js";
import { SMALL } from "./sprites.js";
import { draw, HEIGHT, PLACE_X, stamp, WORLD_WIDTH } from "./world.js";

const text = JSON.parse(document.getElementById("text").textContent);
const $ = (id) => document.getElementById(id);
const canvas = $("world");
const graph = $("graph");
const still = matchMedia("(prefers-reduced-motion: reduce)");

const TRACE = 300; // simulated seconds
const STEP = 1 / 60; // seconds between two positions of what moves on the picture
const WALK = 60; // pixels of the picture a second: one a step, so every frame shows her in a new place
// Rows of the picture in game mode, where the graph under the ground is put away: on a large screen and on a small one.
const HORIZON = { wide: 62, small: 58 };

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
let tick = ticker();
let redraw = true;
const SECOND_TAP = 500; // milliseconds in which a tap can still be the second half of the one before
const HATCH = 1.9; // real seconds until she is out of the egg
let hatching = still.matches ? 0 : HATCH;
let died = 0;
let moved = 0; // seconds of motion not drawn yet
let clock = 0; // drives the animation, stops with the pause
const her = { x: PLACE_X[view.place], target: PLACE_X[view.place], flip: false };
const flash = { hurt: 0, bolt: 0, kind: 0, apple: 0, drop: 0 };
const calmFlash = () => Object.keys(flash).forEach((key) => (flash[key] = 0));

const fill = (sentence, values) => sentence.replace(/\{(\w+)\}/g, (_, key) => values[key]);
const point = document.documentElement.lang.startsWith("pt") ? "," : ".";
const decimal = (x, digits) => x.toFixed(digits).replace(".", point);
const signed = (x) => (Math.abs(x) < 0.005 ? decimal(0, 2) : `${x < 0 ? "−" : "+"}${decimal(Math.abs(x), 2)}`);
const span = (seconds) =>
  seconds < 60 ? fill(text.seconds, { n: Math.round(seconds) }) : fill(text.minutes, { n: Math.floor(seconds / 60) });

let rang = ""; // the warning that the last step of her life started, for whoever reads the page aloud

// Every step of her life comes through here, whoever caused it.
function told({ before, after, by, lines, was, page }) {
  view = after;
  const storm = lines.some((line) => line.kind === "storm");
  if (storm || by === "hurt") flash.hurt = 1.1;
  if (storm) flash.bolt = 0.3;
  if (by === "world" && after.event === "kind") flash.kind = 1.1;
  if (after.place !== before.place) walk(after.place);
  // Taken by hand, she is there already: she can eat or be hurt in the next second, so the picture can't lag behind.
  if (by === "carry") {
    her.x = her.target;
    camera = cameraAt(her.x);
    flash.drop = 0.2;
  }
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
  rang = alarmed ? warning() : "";
  const over = truced && !game.truce && by === "world";
  truced = game.truce;

  // Read aloud what the visitor caused, a death, a crisis, a page that opens or ends and a change of trust. One of
  // them, the most important, and never every second.
  if (after.dead && !before.dead) say(join(ending(), cause()));
  else if (page.phase !== was.phase && page.phase !== "waiting") say(join(rang, pageText(page)));
  else if (rang) say(rang);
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
  if (view.activity === "foraging" && hasFood(view.place)) return beat % 2 ? "CHEW" : "EAT";
  if (view.pleasure < -0.25) return "SAD";
  if (hurtHere(view) > 0 && view.trust > 0.5) return "HEALED";
  return beat % 13 === 0 ? "BLINK" : "AWAKE";
}

function feeling() {
  if (hatching > 0) return text.hatching;
  if (view.dead) return ending();
  if (view.activity === "sleeping") return text.sleeping;
  if (view.activity === "foraging") return hasFood(view.place) ? text.eating : text.starving;
  if (view.pleasure < -0.25) return text.low;
  if (view.pleasure > 0.35) return text.high;
  return text.awake;
}

function history() {
  if (hatching > 0 || view.dead) return "";
  if (hurtHere(view) === 0) return view.dread > 0.03 ? text.inherited : text.unhurt;
  const taken = [];
  if (view.harms_here > 0) taken.push(fill(text.blows, { n: view.harms_here }));
  if (view.harms_before > 0) taken.push(fill(text.blows_before, { n: view.harms_before }));
  const trust = view.trust > TRUSTS ? text.trusts : view.trust > 0.3 ? text.softens : text.fears;
  return [...taken, fill(text.calm_time, { ago: span(view.calm_here) }), trust].join(text.space);
}

const words = text.game;
const join = (...parts) => parts.filter(Boolean).join(text.space);
const percent = (x) => Math.round(x * 100);
const exact = (seconds) =>
  seconds < 60 ? span(seconds) : fill(words.exact, { m: Math.floor(seconds / 60), s: Math.round(seconds) % 60 });

const ending = () => fill(words.ended, { life: view.life, age: span(view.age) });
// The needs under 30%, which are what makes stress grow. Rounded down: "food at 30%" would not look like a danger that
// starts under 30%.
const lack = () =>
  lacking(view)
    .map((need) => fill(words.short, { need: words.needs[need], level: Math.floor(view[need] * 100) }))
    .join(words.and);

// She dies right past a limit, so these round away from it: "70.0%, over 70%" would explain nothing.
function cause() {
  // Stress falls slowly, so it can end her after every need is back above 30%.
  const told = view.cause === "body" && lacking(view).length === 0 ? "body_late" : view.cause;
  const last_blow = view.cause === "body" && game.diary.at(-1)?.kind === "storm" && text.died.blow; // a blow by hand adds no stress
  return join(
    fill(text.died[told], {
      pleasure: `−${decimal(Math.ceil(-view.pleasure * 1000) / 1000, 3)}`,
      stress: decimal(Math.ceil(view.stress * 1000) / 10, 1),
      wellbeing: decimal(Math.floor(view.wellbeing * 1000) / 10, 1),
      lack: lack(),
      age: span(view.age),
    }),
    last_blow,
  );
}

/** What the page warns about: "mood" (one more blow can end her life), "wary" (the same, from a safe place), "body" (a need raises her stress), "blow" (a storm just did), "easing" (it goes down) or "". */
const dangerOf = (her) =>
  game.sinking
    ? hostile(her.place)
      ? "mood"
      : "wary"
    : !atRisk(her)
      ? ""
      : lacking(her).length
        ? "body"
        : struck
          ? "blow"
          : "easing";
const warning = (from = words.alarm) =>
  fill(from[dangerOf(view)], { stress: percent(view.stress), lack: lack(), pleasure: signed(view.pleasure) });

function pageText(page, brief = false) {
  const named = page.guess === null ? words.no_guess : words.guesses[page.guess];
  switch (page.phase) {
    case "rescue":
      return words.rescue;
    case "asking":
      return page.retry ? join(words.retry, words.question_short) : brief ? words.question_short : words.question;
    case "watching":
      return fill(words.task[notebook.missing(view, game)], { guess: named });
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
    at: words.at[place],
    to: words.to[place],
    from: words.from[from ?? place],
    gap: gap !== undefined && decimal(gap, 2),
    chance: chance && percent(chance),
    pleasure: pleasure !== undefined && signed(pleasure),
    need: words.needs[need],
    level: level !== undefined && percent(level),
    satiety: satiety && percent(satiety),
    calm: calm && exact(calm),
  });
}

// Newest first, with her age when it happened. Untouched when nothing is new.
function list(id, entries) {
  const key = entries.map((entry) => `${entry.age}${entry.kind}`).join();
  if ($(id).dataset.key === key) return;
  $(id).dataset.key = key;
  $(id).replaceChildren(
    ...entries.map((entry) => {
      const line = document.createElement("li");
      const age = document.createElement("b");
      age.textContent = exact(entry.age);
      line.append(age, " ", sentence(entry));
      return line;
    }),
  );
}

const put = (id, sentence) => {
  if ($(id).textContent !== sentence) $(id).textContent = sentence;
};

// Only what changed is written, so a quiet second costs no layout.
const size = (id, name, percentage) => {
  const value = `${percentage.toFixed(1)}%`;
  if ($(id).style.getPropertyValue(name) !== value) $(id).style.setProperty(name, value);
};
const setPressed = (button, on) => {
  if (button.getAttribute("aria-pressed") !== String(on)) button.setAttribute("aria-pressed", String(on));
};

// The bar is divided where the guesses are.
{
  const [first, last] = notebook.MARKS;
  $("progress").style.setProperty("--bands", `${first}fr ${last - first}fr ${notebook.BAR - last}fr`);
  $("progress")
    .querySelectorAll(".scale span")
    .forEach((mark, i) => (mark.textContent = fill(text.minutes, { n: notebook.MARKS[i] })));
}

let shownPhase = game.page.phase;
function writePage() {
  const { page } = game;
  const { phase } = page;
  const watching = phase === "watching";
  const answered = phase === "answered";
  $("panel").classList.toggle("waiting", phase === "waiting" && !view.dead); // before the focus: it hides the card
  const held = $("notebook").contains(document.activeElement) ? document.activeElement : null;
  // A decision opened: who plays with the keyboard is somewhere past it, so Tab would miss it.
  const opened = phase !== shownPhase && ["rescue", "asking"].includes(phase);
  if (opened && $("panel").contains(document.activeElement)) $("page-title").focus({ preventScroll: true });
  shownPhase = phase;
  put("page-text", pageText(page, compact()));
  document.querySelectorAll("[data-phase]").forEach((part) => (part.hidden = part.dataset.phase !== phase));
  const missing = notebook.missing(view, game);
  $("shelter").hidden = !(phase === "asking" || watching) || missing === "";
  $("notebook").classList.toggle("deciding", !$("shelter").hidden);
  $("rescue").hidden = phase !== "rescue";
  $("later").hidden = !["rescue", "asking"].includes(phase) && !(watching && page.urgent);
  $("again").hidden = !answered;
  $("hasten").hidden = !watching || missing !== "" || game.most < FAST || game.boost || game.chosen === FAST;
  // Away from the brambles nothing counts, so there is nothing to show.
  const counting = watching && !page.urgent && view.place === BRAMBLES;
  $("progress").hidden = !counting && !answered;
  $("trust-part").hidden = answered;
  if (answered || counting) {
    const calm = answered ? page.answer.calm : view.calm_here;
    put("calm-time", exact(calm));
    put("trust", `${percent(view.trust)}%`);
    size("trust-bar", "--size", view.trust * 100);
    size("track", "--at", Math.min(1, calm / (notebook.BAR * 60)) * 100);
  }
  $("track")
    .querySelectorAll("i")
    .forEach((band, i) => band.classList.toggle("guess", i === page.guess));
  if (answered) put("rule", fill(words.rule, { lived: exact(page.answer.lived), blows: page.answer.blows }));
  // What had the focus is gone: go on from the next step, or from the title.
  if (held && !opened && !held.checkVisibility()) {
    // In game mode a page that ends is put away whole, so there it is the first of the controls.
    ["shelter", "hasten", "page-title", "feed"]
      .map($)
      .find((node) => node.checkVisibility())
      ?.focus({ preventScroll: true });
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
    put(key, signed(view[key]));
    size(`${key}-bar`, "--from", 50 + Math.min(0, view[key]) * 50);
    size(`${key}-bar`, "--size", Math.abs(view[key]) * 50);
  }
  for (const key of ["stress", "satiety", "energy", "rest"]) {
    put(key, `${key === "stress" ? percent(view.stress) : Math.floor(view[key] * 100)}%`); // the same numbers as in `lack`
    size(`${key}-bar`, "--size", view[key] * 100);
    $(key).parentElement.classList.toggle(
      "low",
      !view.dead && (key === "stress" ? atRisk(view) : lacking(view).includes(key)),
    );
  }
  document
    .querySelectorAll("[data-place]")
    .forEach((button) => setPressed(button, Number(button.dataset.place) === view.place));
  setPressed($("stay"), game.stay);
  setPressed($("calm"), game.calm);
  const asked = game.boost ? FAST : game.chosen;
  paces.forEach((button) => setPressed(button, PACES[button.dataset.pace] === asked));
  put("now", view.dead || game.pace === asked ? "" : fill(words.now, { speed: String(game.pace).replace(".", point) }));
  const danger = dangerOf(view);
  $("panel").classList.toggle("alarmed", danger !== "");
  $("alarm").hidden = !danger;
  if (danger) put("alarm", warning(compact() ? words.alarm_short : words.alarm));
  // Sleep turns food into energy, so with little left to digest an apple is what helps her tiredness too.
  $("feed").classList.toggle("urge", danger !== "" && lacking(view).length > 0 && view.satiety < 0.5);
  $("calm").classList.toggle("urge", danger === "mood" || danger === "wary");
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

const cameraAt = (x) => {
  const room = WORLD_WIDTH - canvas.width;
  return room > 0 ? Math.max(0, Math.min(room, x - canvas.width / 2)) : room / 2;
};

// Frames are asked for only while time goes by on a picture somebody can see. In a pause, one draws what the visitor did.
let coming = false;
function wake() {
  if (coming || !shown || document.hidden) return;
  coming = true;
  requestAnimationFrame(frame);
}
function rest() {
  tick = ticker(); // the time nobody saw is not owed
}
function frame(now) {
  coming = false;
  if (!shown || document.hidden) return rest();
  const passed = tick(now, redraw);
  if (passed !== null) paint(passed, now);
  if (game.pace > 0) wake();
  else rest();
}

function paint(passed, now) {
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

  // Motion goes in steps of one size, however many frames the screen shows.
  moved += passed;
  const steps = Math.round(moved / STEP);
  moved -= steps * STEP;
  const beat = frozen ? 1 : Math.floor(clock / 260);
  let lift = 0;
  if (her.x !== her.target) {
    const distance = her.target - her.x;
    const way = frozen ? Infinity : steps * STEP * WALK * Math.max(1, running / 8);
    her.x = Math.abs(distance) <= way + 0.5 ? her.target : her.x + Math.sign(distance) * way;
    her.flip = distance > 0;
    if (!frozen) lift = Math.floor(clock / 130) % 2 ? 2 : 0;
  }
  if (flash.drop > 0 && !frozen) lift = flash.drop * 40;
  if (view.dead) {
    if (!frozen) died += passed;
    lift = frozen ? 14 : Math.min(18, died * 7) + Math.round(Math.sin(clock / 500) * 1.5);
  }
  const wanted = cameraAt(her.x);
  camera = Math.abs(wanted - camera) < 0.5 || frozen ? wanted : wanted + (camera - wanted) * 0.011 ** (steps * STEP);

  const picture = {
    camera: Math.round(camera),
    trace,
    calm: game.calm,
    beat,
    traceLength: TRACE,
    her: { x: Math.round(her.x), face: face(beat), lift: Math.round(lift), flip: her.flip },
    bolt: flash.bolt > 0,
    heart: flash.kind > 0 ? (frozen ? 2 : Math.round((1.1 - flash.kind) * 5)) : null,
    apple: flash.apple > 1 ? 0 : null,
    sleep: !view.dead && hatching <= 0 && view.activity === "sleeping",
  };
  const { trace: _, beat: at, ...shape } = picture;
  const key = JSON.stringify([shape, moments, shape.sleep && at % 4]);
  if (key !== drawn) {
    draw(canvas, picture);
    if (compact() && !playing()) {
      const pen = graph.getContext("2d");
      pen.clearRect(0, 0, graph.width, graph.height);
      pen.drawImage(canvas, 0, -HORIZON.small); // the same drawing, from the ground down
    }
  }
  drawn = key;
  write(now);
}

// The three ways to look after her have a drawing on the phone, where there is room for one.
const FENCE = ["t..t..t", "ntnntnn", "t..t..t", "ntnntnn", "t..t..t", "t..t..t"]; // it shows on the light button and on the dark one
for (const [id, rows] of Object.entries({ feed: SMALL.bigApple, calm: SMALL.bolt, stay: FENCE })) {
  $(id).style.setProperty("--icon", `url(${stamp(rows).toDataURL()})`);
}

const playing = () => document.documentElement.classList.contains("play");
const lying = matchMedia("(max-height: 500px) and (orientation: landscape)"); // the same in home.css
const small = matchMedia("(max-width: 1199px), (max-height: 800px)"); // where game mode is laid out for thumbs
const compact = () => document.documentElement.classList.contains("compact"); // the layout of a phone, on the page or in game mode

/**
 * Give what changes by itself the room of its longest version, so a storm or an alarm moves no button. Each one is
 * measured on a copy, laid out where the real one is and gone before the browser paints. Returns the height of the
 * question, which has to fit on the first screen, or in game mode that of the tallest page, which can't cover her.
 */
function reserve() {
  const panel = $("panel");
  const brief = compact();
  const copies = [];
  /** Copies of `node`, one for each state. The function it returns gives the height of the tallest, after all are in place. */
  const measure = (node, states) => {
    const mine = states.map((state) => {
      const copy = node.cloneNode(true);
      copy.hidden = false;
      copy.style.cssText =
        "position: absolute; visibility: hidden; --feeling: 0px; --status: 0px; --history: 0px; --page: 0px; --row: 0px; --lead: 0px; min-height: 0; max-height: none;";
      copy.classList.add("copy");
      if (!node.matches(".card")) copy.style.width = `${node.offsetWidth || $("feeling").offsetWidth}px`;
      else if (lying.matches && !playing()) copy.style.width = `${$("feeling").offsetWidth - 8}px`; // its column
      if (node.matches(".status")) copy.style.display = "block";
      for (const [id, value] of Object.entries(state)) {
        const part = copy.id === id ? copy : copy.querySelector(`#${id}`);
        part.hidden = value === false;
        if (typeof value === "string") part.textContent = value;
      }
      return copy;
    });
    copies.push(...mine);
    return (height = (copy) => copy.offsetHeight) => Math.max(...mine.map(height));
  };
  const wide = {
    n: 88,
    m: 88,
    s: 88,
    life: 88,
    age: "88 min",
    ago: "88 min",
    stress: "88",
    time: fill(words.exact, { m: 88, s: 88 }),
    pleasure: `−0${point}888`,
    wellbeing: "28",
    speed: 30,
    guess: words.guesses.reduce((a, b) => (b.length > a.length ? b : a)),
    lack: Object.values(words.needs)
      .map((need) => fill(words.short, { need, level: 28 }))
      .join(words.and),
  };
  const says = (sentence) => fill(sentence, wide);

  const moods = ["hatching", "awake", "low", "high", "sleeping", "eating", "starving"].map((key) => text[key]);
  const feelings = measure(
    $("feeling"),
    [...moods, says(words.ended)].map((feeling) => ({ feeling })),
  );

  const life = says(text.life);
  const alarms = Object.values(brief ? words.alarm_short : words.alarm).map(says);
  const past = [
    text.unhurt,
    text.inherited,
    ...[text.fears, text.softens, text.trusts].map((trust) =>
      join(says(text.blows), says(text.blows_before), says(text.calm_time), trust),
    ),
  ];
  const status = brief
    ? measure($("life"), [{ life }])
    : measure(
        document.querySelector(".status"),
        (playing() ? [""] : past).map((history) => ({ history, life })),
      );

  const warnings = measure(
    $("alarm"),
    alarms.map((alarm) => ({ alarm })),
  );

  const memories =
    brief && !playing()
      ? measure(
          $("history"),
          past.map((history) => ({ history })),
        )
      : () => 0;

  const parts = ["guesses", "progress", "trust-part", "shelter", "rescue", "hasten", "again", "later", "why"];
  const page = (sentence, ...shown) => ({
    ...Object.fromEntries(parts.map((id) => [id, shown.includes(id)])),
    "page-text": says(sentence),
    "calm-time": wide.time,
  });
  const { storm, elsewhere, loose, "": settled } = words.task;
  const [asking, retrying] = [
    brief ? words.question_short : words.question,
    join(words.retry, words.question_short),
  ].map((question) => page(question, "guesses", "shelter", "later"));
  // Everything the shelter button can be under. It stays put when a storm brings the question back.
  const sheltering = [
    retrying,
    page(storm, "shelter", "later"),
    page(elsewhere, "shelter", "later"),
    page(storm, "progress", "trust-part", "shelter"),
    page(loose, "progress", "trust-part", "shelter"),
  ];
  const states = [
    ...["waiting", "waiting_calm", "waiting_quiet", "waiting_long", "waiting_marked", "rescued"].map((key) =>
      page(words[key]),
    ),
    page(words.rescue, "rescue", "later"),
    page(settled, "progress", "trust-part", "hasten"),
    ...[words.right, words.wrong, words.unguessed].flatMap((told) =>
      [words.truce, words.freed].map((free) => page(join(told, free), "progress", "again", "why")),
    ),
  ];
  const pages = measure($("notebook"), states);
  const [questions, decisions] = [[asking], sheltering].map((list) => measure($("notebook"), list));
  // On a phone the card of a death also takes the row of the buttons she no longer needs.
  const { marginTop, marginBottom } = getComputedStyle($("feed"));
  const row = brief && !playing() ? $("feed").offsetHeight + parseFloat(marginTop) + parseFloat(marginBottom) : 0;
  const death = measure($("death"), [
    ...["body", "body_late"].map((key) => ({ cause: join(says(text.died[key]), text.died.blow), lapsed: true })),
    ...["despair", "age"].map((key) => ({ cause: says(text.died[key]), lapsed: true })),
  ]);
  // All of them in one layout, which matters on a slow phone.
  copies.forEach((copy) => copy.querySelector("#why")?.removeAttribute("open"));
  panel.append(...copies);
  const above = (copy) => copy.querySelector(".lead").offsetHeight;
  const under = (copy) => copy.offsetHeight - above(copy);
  const lead = Math.max(questions(above), decisions(above));
  const question = lead + questions(under);
  const feeling = brief && !(lying.matches && !playing()) ? feelings() : Math.max(feelings(), warnings()); // on a phone a warning covers her age too, unless it lies down
  const heights = {
    "--feeling": feeling,
    "--status": Math.max(status(), warnings() - feeling),
    "--history": memories(),
    "--row": row,
    "--lead": lead,
    "--page": Math.max(pages(), question, lead + decisions(under), brief && playing() ? 0 : death() - row), // on a small screen the death takes the place of the controls
  };
  copies.forEach((copy) => copy.remove());
  for (const [name, height] of Object.entries(heights)) panel.parentElement.style.setProperty(name, `${height}px`);
  return playing() ? heights["--page"] : question;
}

let measured = "";
function fit() {
  const width = document.documentElement.clientWidth;
  const play = playing();
  document.documentElement.classList.toggle("compact", phone.matches || lying.matches || (play && small.matches));
  // The bar of a phone's browser comes and goes with the scroll. That is no reason to move everything.
  const shape = `${width} ${play} ${compact() && !play ? innerWidth > innerHeight : innerHeight}`;
  if (shape === measured) return;
  measured = shape;
  canvas.height = 1; // out of the way of the measures
  canvas.style.height = "1px";
  const question = reserve();
  const scene = document.querySelector(".scene");
  let rows = HEIGHT;
  let across = width;
  if (play) {
    // As large as it can be with the question open over the sky and her still in sight under it.
    document.documentElement.style.setProperty("--art", "3px");
    rows = compact() ? HORIZON.small : HORIZON.wide;
    across = scene.clientWidth;
    const free = scene.offsetHeight;
    const over = parseFloat(getComputedStyle($("notebook")).getPropertyValue("--over"));
    const most = [
      Math.floor(across / (compact() ? 72 : 150)),
      Math.floor(free / rows),
      Math.floor((free - question - over) / 22),
    ];
    scale = Math.max(3, Math.min(...most));
  } else if (lying.matches) {
    // Beside the question, with the bars and the clock under it.
    across = scene.clientWidth;
    const under = document.querySelector(".body").offsetHeight + document.querySelector(".time").offsetHeight + 20;
    scale = Math.max(
      3,
      Math.min(Math.floor(across / 72), Math.floor((innerHeight - scene.offsetTop - under) / HORIZON.small)),
    );
  } else if (phone.matches) {
    // The question and its buttons go under the bars and the care, on the first screen.
    const under =
      document.querySelector(".body").getBoundingClientRect().bottom -
      $("panel").getBoundingClientRect().top +
      parseFloat($("panel").parentElement.style.getPropertyValue("--row")) +
      question +
      16;
    const free = Math.min(innerHeight * 0.36, innerHeight - scene.offsetTop - under);
    scale = Math.max(3, Math.min(Math.floor(width / 72), Math.floor(free / HORIZON.small)));
  } else {
    const under =
      Math.max(question, $("feed").getBoundingClientRect().bottom - $("panel").getBoundingClientRect().top) + 16;
    const free = innerHeight - scene.offsetTop - under;
    scale = Math.max(innerHeight < 800 ? 3 : 4, Math.min(12, Math.floor(free / HEIGHT)));
  }
  canvas.width = Math.ceil(across / scale);
  canvas.height = rows;
  canvas.style.width = `${canvas.width * scale}px`;
  graph.width = canvas.width;
  graph.style.width = canvas.style.width;
  canvas.style.height = `${canvas.height * scale}px`;
  redraw = true; // resizing clears the canvas
  drawn = "";
  document.documentElement.style.setProperty("--art", `${scale}px`);
  document.documentElement.style.setProperty("--scene", `${scene.offsetHeight}px`);
  camera = cameraAt(her.x);
  wake();
}

/** Write what a control did before the next frame, so it answers under the finger. */
function respond() {
  redraw = true;
  write(performance.now(), true);
  wake();
}
const press = (id, action) =>
  $(id).addEventListener("click", (event) => {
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
  calmFlash();
  view = game.view;
  died = 0;
  her.x = her.target = PLACE_X[view.place];
  trace = [];
  hatching = still.matches ? 0 : HATCH;
  say(fill(text.said.reborn, { n: view.memories }));
  respond();
  $("feed").focus({ preventScroll: true });
});
document
  .querySelectorAll("[data-place]")
  .forEach((button) =>
    button.addEventListener("click", () => aloud(() => game.act("carry", Number(button.dataset.place)), history)),
  );

document
  .querySelectorAll("[data-guess]")
  .forEach((button) => button.addEventListener("click", () => turn(() => game.guess(Number(button.dataset.guess)))));
// What the visitor did: write it at once, and say where it led, after the warning it may have started.
function aloud(step, outcome) {
  rang = "";
  step();
  respond();
  say(join(rang, outcome()));
}
const turn = (step) => aloud(step, () => pageText(game.page));
let sheltered = -Infinity;
const shelter = () => {
  sheltered = performance.now();
  turn(game.shelter);
};
$("shelter").addEventListener("click", shelter);
$("rescue").addEventListener("click", shelter);
$("later").addEventListener("click", () => turn(game.later));
$("again").addEventListener("click", () => turn(game.again));
press("hasten", () => performance.now() - sheltered > SECOND_TAP && game.hasten()); // it comes up where the shelter was

const paces = document.querySelectorAll("[data-pace]");
function setPace(index) {
  game.choose(PACES[index]);
  if (index === 0) calmFlash(); // or a pause would hold a bolt in the air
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
  if (play)
    left = {
      top: window.history.state?.top ?? scrollY,
      focus: document.activeElement === document.body ? $("mode") : document.activeElement,
    };
  document.documentElement.classList.toggle("play", play);
  $("mode").textContent = play ? words.leave_short : enter;
  if (play) {
    const more = document.createElement("span");
    more.textContent = words.leave.slice(words.leave_short.length);
    $("mode").append(more);
    $("mode").setAttribute("aria-label", words.leave); // small screens show only the first word
  } else $("mode").removeAttribute("aria-label");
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

new IntersectionObserver(([entry]) => {
  shown = entry.isIntersecting;
  wake();
}).observe(document.querySelector(".place"));
document.addEventListener("visibilitychange", () => (document.hidden ? rest() : wake()));
document.documentElement.classList.add("alive");
fit();
if (window.history.state?.play) mode(true); // reloaded in the middle of a game
addEventListener("resize", fit);
document.fonts?.addEventListener("loadingdone", () => {
  measured = ""; // the letters changed size
  fit();
});
wake();

// Opens again without a connection. Only on the site itself: on localhost it would keep old files around.
if (location.protocol === "https:") navigator.serviceWorker?.register(new URL("../sw.js", import.meta.url));
