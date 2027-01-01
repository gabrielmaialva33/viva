// The playable page without pictures: text, buttons and a clock. The rules are in site/assets/village/, the words in
// words.js. `?seed=7` opens the village number 7.
import { clock as frames, NORMAL } from "../assets/game/pace.js";
import { BRAMBLES, THORNS } from "../assets/places.js";
import * as soul from "../assets/soul.js";
import { ahead } from "../assets/village/ahead.js";
import { mood } from "../assets/village/mood.js";
import { LENGTH } from "../assets/village/rules.js";
import { openFrom } from "../assets/village/sky.js";
import { story } from "../assets/village/story.js";
import { begin } from "../assets/village/village.js";
import {
  clock,
  ending,
  feeling,
  happened,
  LONGEST,
  LONGEST_OUTLOOK,
  longestFeeling,
  naming,
  outlook,
  rainy,
  refusal,
  score,
  status,
  total,
  weather,
} from "./words.js";

const $ = (id) => document.getElementById(id);
const MOST = 999_999;
/** Time a jump may take from each frame, so that the page still answers on a slow phone. */
const SLICE = 12;
/** After a jump the two buttons of the clock wait a moment: a second tap was meant for before, not for what just came up. */
const SETTLE = 500;
/** Their seconds between two looks at how everybody feels: three of ours, enough to read a word before it changes. */
const LOOK = 15;

let match;
let name;
let mode = "paused"; // "paused", "running" or "skipping"
let settling = false;
let owed = 0;
let told = 0;
const rows = new Map();
const tick = frames();

const show = (id) => {
  for (const section of ["wait", "failed", "match", "end"]) $(section).hidden = section !== id;
};
const write = (element, text) => {
  if (element.textContent !== text) element.textContent = text;
};

/** `again`: the player asked for it with a button that is gone now, so the focus goes to the first one of the match. */
function start(seed, again = false) {
  show("wait");
  // Two frames, so the message is on the screen before the page gets busy with the past of twelve people.
  requestAnimationFrame(() =>
    requestAnimationFrame(() => {
      try {
        match = begin(soul, seed);
      } catch (error) {
        console.error(error);
        return show("failed");
      }
      name = naming(seed);
      told = match.facts.length;
      owed = 0;
      mode = "paused";
      rows.clear();
      $("folk").replaceChildren();
      $("sky").replaceChildren(...[THORNS, BRAMBLES].map((place) => forecast(match.view.sky[place])));
      write($("said"), "O jogo está em pausa. Escolha quem vai primeiro para os três abrigos.");
      show("match");
      draw();
      if (again) $("pause").focus();
    }),
  );
}

/** One place: the sky now, which changes, and all its rains, which don't. */
function forecast(rains) {
  const item = document.createElement("li");
  const all = document.createElement("p");
  all.className = "unseen";
  all.textContent = rainy(rains);
  const strip = document.createElement("div");
  strip.className = "strip";
  strip.setAttribute("aria-hidden", "true");
  for (const [from, to] of rains) {
    const rain = document.createElement("i");
    rain.style.left = percent(from);
    rain.style.width = percent(to - from);
    strip.append(rain);
  }
  strip.append(document.createElement("b"));
  item.append(document.createElement("p"), strip, all);
  return item;
}
const percent = (seconds) => `${(100 * seconds) / LENGTH}%`;

/** A line of words that change, inside the room of the longest ones (play.css). */
function line() {
  const room = document.createElement("p");
  room.className = "room";
  return room.appendChild(document.createElement("span"));
}

function row(family) {
  const item = document.createElement("li");
  const words = document.createElement("div");
  const [who, how, next] = [line(), line(), line()];
  const [called, feels] = [document.createElement("strong"), document.createElement("span")];
  who.append(called, " ", feels);
  const button = document.createElement("button");
  button.type = "button";
  button.addEventListener("click", () => act(family));
  words.append(who.parentElement, how.parentElement, next.parentElement);
  item.append(words, button);
  item.tabIndex = -1;
  $("folk").append(item);
  return { item, who, called, feels, how, next, button, life: 0, mood: undefined, seen: 0 };
}

/** The button of a dweller does the one thing that makes sense now, or says why it can't. */
function act(family) {
  const { dwellers, shelters } = match.view;
  const who = dwellers.find((dweller) => dweller.family === family);
  const leaving = who.state === "inside";
  const { ok, why } = leaving ? match.order("leave", family) : match.order("shelter", family, shelters.indexOf(null));
  const called = name(family, who.life);
  if (!ok) write($("said"), `${called}: ${refusal(why, who.goal ?? who.fears?.place)}`);
  else write($("said"), leaving ? `${called} está voltando.` : `${called} foi para o abrigo.`);
  draw();
}

function draw() {
  const { now, sky, coming, shelters, dwellers } = match.view;
  write($("time"), `${clock(now)} de ${clock(LENGTH)}`);
  write($("road"), `Na estrada: ${coming || "ninguém"}.`);
  write($("pause"), mode === "paused" ? "Continuar" : "Pausar");
  $("pause").setAttribute("aria-disabled", String(settling));
  $("skip").setAttribute("aria-disabled", String(settling || mode === "skipping"));
  for (const [i, place] of [THORNS, BRAMBLES].entries()) {
    write($("sky").children[i].firstElementChild, weather(place, sky[place], now));
    $("sky").children[i].querySelector("b").style.left = percent(now);
  }
  const empty = shelters.filter((family) => family === null).length;
  write($("shelters"), `Abrigos vazios: ${empty} de ${shelters.length}.`);
  for (const who of dwellers) {
    if (!rows.has(who.family)) rows.set(who.family, row(who.family));
    const mine = rows.get(who.family);
    const { item, how, button } = mine;
    const called = name(who.family, who.life);
    const other = mine.life !== who.life;
    if (other || now - mine.seen >= LOOK || who.state === "dead")
      Object.assign(mine, { life: who.life, mood: mood(who.body, other ? undefined : mine.mood), seen: now });
    write(mine.called, called);
    write(mine.feels, feeling(mine.mood, who.old));
    // The time only shrinks, and an heir has no time to show: the room of the first words of a row is enough for all.
    mine.who.parentElement.dataset.longest ??= `${called} ${longestFeeling(who.old)}`;
    how.parentElement.dataset.longest ??= LONGEST;
    mine.next.parentElement.dataset.longest ??= LONGEST_OUTLOOK;
    write(how, status(who));
    write(mine.next, outlook(who, ahead(match.view, who), who.fears ? openFrom(sky[who.fears.place], now) - now : 0));
    const leaves = who.state === "inside";
    const idle = who.state === "dead" || (!who.fears && !leaves);
    if (idle && document.activeElement === button) item.focus({ preventScroll: true });
    button.hidden = idle;
    write(button, leaves ? "Chamar de volta" : who.state === "home" ? "Levar ao abrigo" : "A caminho");
    button.setAttribute("aria-label", `${button.textContent}: ${called}`);
    button.setAttribute("aria-disabled", String(!who.ready || (who.state === "home" && !empty)));
  }
}

/** What happened since the last time, in words. */
function tell() {
  const lines = match.facts.slice(told).map((fact) => happened(fact, name));
  told = match.facts.length;
  return lines.filter(Boolean);
}

function frame(time) {
  requestAnimationFrame(frame);
  const passed = tick(time);
  if (passed === null || !match || mode === "paused") return;
  let stops = [];
  if (mode === "running") {
    owed += passed * NORMAL;
    for (; owed >= 1; owed--) stops = [...stops, ...match.second()];
  } else {
    const until = performance.now() + SLICE;
    while (!stops.length && performance.now() < until) stops = match.skip(5);
    if (stops.length) land();
  }
  const lines = tell();
  if (stops.includes("dry")) lines.push("Parou de chover, e há abrigo vazio.");
  if (lines.length) write($("said"), lines.join(" "));
  else if (mode === "paused") write($("said"), "Abriu uma vaga no abrigo.");
  if (match.view.over) finish();
  else draw();
}

/** The end of a jump. */
function land() {
  mode = "paused";
  settling = true;
  setTimeout(() => {
    settling = false;
    if (!match.view.over) draw();
  }, SETTLE);
}

function finish() {
  mode = "paused";
  const result = story(match.facts, match.view);
  write($("score"), score(result));
  write($("total"), total(result));
  const families = [];
  for (const life of result.lives) {
    families[life.family] ??= [];
    families[life.family].push(life);
  }
  $("lives").replaceChildren(
    ...families.map((family) => {
      const item = document.createElement("li");
      const { lives, without } = ending(family, name);
      for (const { who, said } of lives) {
        const title = document.createElement("strong");
        title.textContent = who;
        const line = document.createElement("p");
        line.append(title, ` ${said}`);
        item.append(line);
      }
      const last = document.createElement("p");
      last.textContent = without;
      item.append(last);
      return item;
    }),
  );
  write($("copied"), "");
  show("end");
  $("score").focus();
}

const pause = () => {
  mode = "paused";
  if (match && !match.view.over) draw();
};
$("pause").addEventListener("click", () => {
  if (settling) return;
  mode = mode === "paused" ? "running" : "paused";
  draw();
});
$("skip").addEventListener("click", () => {
  if (settling) return;
  if (mode !== "skipping") owed = 0;
  mode = "skipping";
  draw();
});
document.addEventListener("visibilitychange", () => document.hidden && pause());
const another = () => 1 + Math.floor(Math.random() * MOST);
$("other").addEventListener("click", () => start(another(), true));
$("same").addEventListener("click", () => start(match.view.seed, true));
$("copy").addEventListener("click", async () => {
  const text = JSON.stringify(match.record());
  const done = await navigator.clipboard?.writeText(text).then(
    () => true,
    () => false,
  );
  write($("copied"), done ? "Partida copiada. Cole numa mensagem para mandar." : text);
});

const asked = Number(new URLSearchParams(location.search).get("seed"));
start(Number.isInteger(asked) && asked >= 1 && asked <= MOST ? asked : another());
requestAnimationFrame(frame);
