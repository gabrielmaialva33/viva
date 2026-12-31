// The page around her: input, the clock and the words. What she feels comes
// from soul.js, compiled from site/live and the soul in src/viva.
import * as soul from "./soul.js";
import { draw, HEIGHT, PLACE_X, WORLD_WIDTH } from "./world.js";

const text = JSON.parse(document.getElementById("text").textContent);
const $ = (id) => document.getElementById(id);
const canvas = $("world");
const still = matchMedia("(prefers-reduced-motion: reduce)");

const TRACE = 300; // simulated seconds
const PACES = [0, 5, 30];

let world = soul.new$(Math.floor(Math.random() * 1e6) + 1);
let view = soul.look(world);
let trace = [];
let pace = 5;
let owed = 0; // simulated seconds not lived yet
let stay = false;
let calm = false;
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

function live(seconds) {
  owed += seconds;
  while (owed >= 1 && !view.dead) {
    owed -= 1;
    world = soul.second(world, stay, calm);
    const before = view;
    note(soul.look(world));
    remember();
    tell(before);
  }
  if (view.dead) owed = 0;
}

function note(next) {
  if (next.event === "hurt") flash.hurt = 1.1;
  if (next.event === "kind") flash.kind = 1.1;
  if (next.place !== view.place) walk(next.place);
  if (next.dead && !view.dead) {
    died = 0;
    say(fill(text.died[next.cause], { life: next.life, age: span(next.age) }));
  }
  view = next;
}

// One point per second she lived.
function remember() {
  trace.push({ v: view.pleasure, hurt: view.event === "hurt" });
  if (trace.length > TRACE) trace.shift();
}

function walk(place) {
  her.target = PLACE_X[place] + Math.round(Math.random() * 8 - 4);
}

// Read aloud: what the visitor caused, a death, the first blow in a place and a
// change of trust. Never every second.
function tell(before) {
  if (view.dead || view.place !== before.place) return;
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
  if (view.dead) return fill(text.died[view.cause], { life: view.life, age: span(view.age) });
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

let written = 0;
let stale = true; // the visitor did something, so write at once
function write(now) {
  if (now - written < 250 && !stale) return;
  stale = false;
  written = now;
  const lines = [feeling(), history()];
  if ($("feeling").textContent !== lines[0]) $("feeling").textContent = lines[0];
  if ($("history").textContent !== lines[1]) $("history").textContent = lines[1];
  $("life").hidden = $("try").hidden = view.dead;
  $("life").textContent = fill(text.life, { life: view.life, age: span(view.age) });
  for (const key of ["pleasure", "arousal", "dominance"]) {
    $(key).textContent = signed(view[key]);
    const bar = $(`${key}-bar`);
    bar.style.setProperty("--from", `${50 + Math.min(0, view[key]) * 50}%`);
    bar.style.setProperty("--size", `${Math.abs(view[key]) * 50}%`);
  }
  for (const key of ["satiety", "energy", "rest"]) {
    $(key).textContent = `${Math.round(view[key] * 100)}%`;
    $(`${key}-bar`).style.setProperty("--size", `${view[key] * 100}%`);
  }
  document.querySelectorAll("[data-place]").forEach((button) =>
    button.setAttribute("aria-pressed", String(Number(button.dataset.place) === view.place)),
  );
  if (view.dead === $("rebirth").hidden) {
    // Show the new button before hiding the old ones, so focus has a place to go.
    const held = $("care").contains(document.activeElement);
    if (view.dead) {
      $("rebirth").hidden = false;
      if (held) $("rebirth").focus();
    }
    $("care").hidden = view.dead;
    if (!view.dead) $("rebirth").hidden = true;
  }
}

function frame(now) {
  requestAnimationFrame(frame);
  if (now - last < 80) return;
  const passed = Math.min(0.25, (now - last) / 1000);
  last = now;
  if (!shown || document.hidden) return;

  // Paused, nothing moves by itself; what the visitor does shows as stills.
  const frozen = still.matches || pace === 0;
  if (pace > 0) {
    clock += passed * 1000;
    if (hatching > 0) hatching -= passed;
    else live(passed * pace);
    for (const key in flash) flash[key] = Math.max(0, flash[key] - passed);
  }

  const beat = frozen ? 1 : Math.floor(clock / 260);
  const distance = her.target - her.x;
  let lift = 0;
  if (Math.abs(distance) > 0.5) {
    const step = frozen ? Infinity : passed * 44 * Math.max(1, pace / 8);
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
    camera, trace, calm, beat,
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
  scale = width < 720 ? Math.max(3, Math.floor(width / 92)) : Math.max(4, Math.min(12, Math.floor(free / HEIGHT)));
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
press("feed", () => {
  world = soul.feed(world);
  view = soul.look(world);
  flash.apple = 1.8;
  say(text.said.feed);
});
press("hurt", () => {
  world = soul.hurt(world);
  note(soul.look(world));
  if (trace.length) Object.assign(trace.at(-1), { v: view.pleasure, hurt: true });
  if (!view.dead) say(fill(text.said.hurt, { pleasure: signed(view.pleasure) }));
});
press("stay", (event) => {
  stay = !stay;
  event.currentTarget.setAttribute("aria-pressed", String(stay));
});
press("calm", (event) => {
  calm = !calm;
  event.currentTarget.setAttribute("aria-pressed", String(calm));
});
press("rebirth", () => {
  world = soul.next_life(world);
  view = soul.look(world);
  her.x = her.target = PLACE_X[view.place];
  trace = [];
  hatching = still.matches ? 0 : HATCH;
  say(fill(text.said.reborn, { n: view.memories }));
  stale = true;
  write(performance.now());
  $("feed").focus();
});
document.querySelectorAll("[data-place]").forEach((button) =>
  button.addEventListener("click", () => {
    world = soul.carry(world, Number(button.dataset.place));
    view = soul.look(world);
    walk(view.place);
    stale = true;
    say(history());
  }),
);
const paces = document.querySelectorAll("[data-pace]");
function setPace(chosen) {
  pace = PACES[chosen];
  paces.forEach((button) => button.setAttribute("aria-pressed", String(Number(button.dataset.pace) === chosen)));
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
