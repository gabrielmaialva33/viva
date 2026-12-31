// The page around her: input, the clock and the words. What she feels comes
// from soul.js, compiled from site/live and the soul in src/viva. The game reads
// her through game/life.js and can only change the world around her.
import * as soul from "./soul.js";
import { lowest } from "./game/body.js";
import { happened, TRUSTS } from "./game/journal.js";
import { begin } from "./game/life.js";
import * as notebook from "./game/notebook.js";
import { danger, SLOW, speed } from "./game/pace.js";
import { draw, HEIGHT, PLACE_X, WORLD_WIDTH } from "./world.js";

const text = JSON.parse(document.getElementById("text").textContent);
const $ = (id) => document.getElementById(id);
const canvas = $("world");
const still = matchMedia("(prefers-reduced-motion: reduce)");

const TRACE = 300; // simulated seconds
const PACES = [0, 5, 30];

const DIARY = 30; // entries kept, for this visit only
const storage = (() => {
  try {
    return localStorage;
  } catch {
    return null; // blocked by the browser
  }
})();

const life = begin(soul, Math.floor(Math.random() * 1e6) + 1);
let view = life.view;
let trace = [];
let chosen = 5; // the speed the visitor asked for
let page = notebook.load(storage);
let risk = ""; // the danger she is in now
let insisted = false; // the visitor chose a speed during this danger
let diary = [];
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
const flash = { hurt: 0, kind: 0, apple: 0 };

const fill = (sentence, values) => sentence.replace(/\{(\w+)\}/g, (_, key) => values[key]);
const signed = (x) => (Math.abs(x) < 0.005 ? "0.00" : `${x < 0 ? "−" : "+"}${Math.abs(x).toFixed(2)}`);
const span = (seconds) =>
  seconds < 60 ? fill(text.seconds, { n: Math.round(seconds) }) : fill(text.minutes, { n: Math.floor(seconds / 60) });

const pace = () => speed(chosen, { asking: page.stopped, danger: risk, insisted });

function live(seconds) {
  owed += seconds;
  const before = pace();
  while (owed >= 1 && !view.dead && pace() >= before) {
    owed -= 1;
    const seen = view;
    see(life.second(), "world");
    remember(seen);
    tell(seen);
  }
  if (view.dead || pace() < before) owed = 0;
}

// Everything the page learns about her comes through here, one step at a time.
function see(next, by) {
  const before = view;
  view = next;
  if (by === "world" || by === "hurt") {
    if (next.event === "hurt") flash.hurt = 1.1;
    if (next.event === "kind") flash.kind = 1.1;
  }
  if (next.place !== before.place) walk(next.place);
  diary = [...diary, ...happened(before, next, by)].slice(-DIARY);

  const wasAt = risk;
  risk = danger(next, risk);
  if (risk !== wasAt) insisted = false;
  if (risk && risk !== wasAt) say(warning());
  if (next.dead && !before.dead) {
    died = 0;
    say([ending(), cause()].join(text.space));
  }
  turn(notebook.see(page, before, next, by));
}

function act(deed, value) {
  see(life.act(deed, value), deed);
}

// The page of the notebook changed. Focus moves only if it was on something that is going away.
function turn(next) {
  const opened = next.phase !== page.phase;
  page = next;
  if (!opened) return;
  if (page.phase === "asking") say([question(), $("stopped").textContent].join(text.space));
  if (page.phase === "answered") {
    notebook.save(storage, page);
    say([game.healed, verdict()].join(text.space));
  }
  stale = true;
}

// One point per second she lived.
function remember(before) {
  trace.push({ v: view.pleasure, hurt: view.event === "hurt", moved: view.place !== before.place });
  if (trace.length > TRACE) trace.shift();
}

function walk(place) {
  her.target = PLACE_X[place] + Math.round(Math.random() * 8 - 4);
}

// Read aloud: what the visitor caused, a death, the first blow in a place and a
// change of trust. Never every second.
function tell(before) {
  if (view.dead || view.place !== before.place || page.phase !== "waiting") return;
  const first = view.harms_here === 1 && before.harms_here === 0;
  const healed = view.trust > 0.95 && before.trust <= 0.95 && view.harms_here + view.harms_before > 0;
  if (first || healed) say(history());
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
  if (view.dead) return ""; // the card says it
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

const game = text.game;
const percent = (x) => Math.round(x * 100);
const exact = (seconds) =>
  seconds < 60 ? span(seconds) : fill(game.exact, { m: Math.floor(seconds / 60), s: Math.round(seconds) % 60 });

const ending = () => fill(game.ended, { life: view.life, age: span(view.age) });

// She dies right past a limit, so these round away from it: "70.0%, over 70%" would explain nothing.
function cause() {
  const need = lowest(view);
  return fill(text.died[view.cause], {
    pleasure: `−${(Math.ceil(-view.pleasure * 1000) / 1000).toFixed(3)}`,
    stress: (Math.ceil(view.stress * 1000) / 10).toFixed(1),
    wellbeing: (Math.floor(view.wellbeing * 1000) / 10).toFixed(1),
    need: game.needs[need], level: percent(view[need]), age: span(view.age),
  });
}

function warning() {
  const need = lowest(view);
  const values = { stress: percent(view.stress), need: game.needs[need], level: percent(view[need]), pleasure: signed(view.pleasure) };
  const slowed = chosen > SLOW && !insisted ? [game.alarm.slowed] : [];
  return [fill(game.alarm[risk], values), ...slowed].join(text.space);
}

const question = () => fill(game.question, { at: game.at[page.place] });
const verdict = () => {
  const { guess, calm } = page.answer;
  return fill(guess === notebook.bandOf(calm) ? game.right : game.wrong, { time: exact(calm), guess: game.guesses[guess] });
};

function pageText() {
  if (page.phase === "waiting") return life.calm ? game.waiting_calm : game.waiting;
  if (page.phase === "asking") return question();
  if (page.phase === "answered") return verdict();
  return fill(game.task[notebook.missing(page, view, life)], { guess: game.guesses[page.guess], at: game.at[page.place] })
    + (page.place % 2 === 0 ? text.space + game.barren : "");
}

function sentence({ kind, place, from, gap, chance, pleasure, need, level, satiety, calm }) {
  const low = kind === "left" && gap < 0.005 ? "left_level" : kind;
  return fill(game.diary[low], {
    at: game.at[place], to: game.to[place], from: game.from[from ?? place],
    gap: gap?.toFixed(2), chance: chance && percent(chance), pleasure: pleasure !== undefined && signed(pleasure),
    need: game.needs[need], level: level !== undefined && percent(level), satiety: satiety && percent(satiety),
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

const put = (id, words) => {
  if ($(id).textContent !== words) $(id).textContent = words;
};

function writePage() {
  const { phase } = page;
  // Show what comes in before hiding what goes, so focus has a place to go.
  const held = $("notebook").contains(document.activeElement) ? document.activeElement : null;
  put("page-text", pageText());
  document.querySelector(".panel").classList.toggle("reading", phase === "asking" || phase === "watching");
  document.querySelectorAll("[data-phase]").forEach((part) => (part.hidden = !part.dataset.phase.split(" ").includes(phase)));
  // Nothing to measure while time is stopped.
  if (page.stopped) $("track").parentElement.hidden = $("missed").parentElement.hidden = true;
  const missing = phase === "watching" ? notebook.missing(page, view, life) : "";
  $("shelter").hidden = !missing;
  $("later").parentElement.hidden = !page.stopped;
  $("hasten").hidden = chosen === PACES[2];
  $("release").hidden = !life.stay;
  if (phase === "watching" || phase === "answered") {
    const there = view.place === page.place;
    const calm = phase === "answered" ? page.answer.calm : there ? view.calm_here : null;
    // Away from the place nothing counts, so the last numbers stay.
    if (calm !== null) {
      const trust = phase === "answered" ? TRUSTS : view.trust;
      put("calm-time", exact(calm));
      put("trust", `${percent(trust)}%`);
      $("trust-bar").style.setProperty("--size", `${trust * 100}%`);
      $("track").style.setProperty("--at", `${Math.min(1, calm / 1200) * 100}%`);
    }
    if (phase === "watching" && there) put("missed", fill(game.missed, { n: Math.floor(notebook.missedBlows(view)) }));
    [...$("track").querySelectorAll("i")].forEach((band, i) => band.classList.toggle("guess", i === page.guess));
  }
  if (phase === "answered") put("rule", fill(game.rule, { lived: exact(page.answer.lived), blows: page.answer.blows }));
  if (held && !held.checkVisibility()) ($("shelter").hidden ? $("page-title") : $("shelter")).focus({ preventScroll: true });
}

let written = 0;
let stale = true; // the visitor did something, so write at once
function write(now) {
  if (now - written < 250 && !stale) return;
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
  $("stay").setAttribute("aria-pressed", String(life.stay));
  $("calm").setAttribute("aria-pressed", String(life.calm));
  $("alarm").hidden = !risk;
  if (risk) put("alarm-text", warning());
  $("feed-now").hidden = risk !== "body" || lowest(view) !== "satiety";
  const shownPace = view.dead ? chosen : pace();
  paces.forEach((button) => button.setAttribute("aria-pressed", String(PACES[button.dataset.pace] === shownPace)));
  $("diary-empty").hidden = diary.length > 0;
  list("diary", diary.slice(-5).reverse());
  writePage();
  if (view.dead === $("death").hidden) {
    // Show the new button before hiding the old ones, so focus has a place to go.
    const held = ["care", "alarm", "notebook"].some((id) => $(id).contains(document.activeElement));
    if (view.dead) {
      put("death-title", ending());
      put("cause", cause());
      list("last", diary.slice(-3).reverse());
      $("lapsed").hidden = !page.lapsed;
      $("death").hidden = false;
      if (held) $("rebirth").focus({ preventScroll: true });
    }
    document.querySelector(".panel").classList.toggle("over", view.dead);
    $("care").hidden = $("notebook").hidden = document.querySelector(".diary").hidden = view.dead;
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
  const running = pace();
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
    camera, trace, calm: life.calm, beat,
    traceLength: TRACE,
    her: { x: her.x, face: face(beat), lift: Math.round(lift), flip: her.flip },
    bolt: flash.hurt > 0.8,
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
  act("feed");
  flash.apple = 1.8;
  say(sentence(diary.at(-1)));
}
press("feed", feed);
press("feed-now", feed);
press("hurt", () => {
  act("hurt");
  if (trace.length) Object.assign(trace.at(-1), { v: view.pleasure, hurt: true });
  if (!view.dead) say(sentence(diary.findLast((entry) => entry.kind === "hand")));
});
press("stay", () => act("stay", !life.stay));
press("calm", () => act("calm", !life.calm));
press("rebirth", () => {
  view = life.act("next");
  risk = "";
  diary = [];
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
    act("carry", Number(button.dataset.place));
    stale = true;
    say(history());
  }),
);

document.querySelectorAll("[data-guess]").forEach((button) =>
  button.addEventListener("click", () => {
    turn(notebook.guess(page, Number(button.dataset.guess)));
    stale = true;
    write(performance.now());
  }),
);
press("later", () => turn(notebook.later(page)));
// The threat ends in the world: the storm stops, and she is kept where it happened.
press("shelter", () => {
  if (view.place !== page.place) act("carry", page.place);
  if (!life.calm) act("calm", true);
  if (!life.stay) act("stay", true);
  turn(notebook.later(page));
  write(performance.now());
  say(pageText());
});
press("hasten", () => setPace(2));
press("release", () => act("stay", false));
press("again", () => turn(notebook.again(page)));

const paces = document.querySelectorAll("[data-pace]");
function setPace(index) {
  chosen = PACES[index];
  insisted = risk !== "";
  if (chosen > 0) turn(notebook.later(page)); // choosing a speed is also an answer to a stopped clock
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
