// The playable page without pictures: text, buttons and a clock. The rules are in site/assets/village/, the words in
// words.js. `?seed=7` opens the village number 7.
import { clock as frames, NORMAL } from "../assets/game/pace.js";
import { BRAMBLES, THORNS } from "../assets/places.js";
import { LENGTH } from "../assets/village/rules.js";
import { story } from "../assets/village/story.js";
import { begin } from "../assets/village/village.js";
import { clock, ending, happened, naming, rainy, refusal, status, weather } from "./words.js";

const $ = (id) => document.getElementById(id);
const MOST = 999_999;
/** Time a jump may take from each frame, so that the page still answers on a slow phone. */
const SLICE = 12;

let soul;
let match;
let name;
let mode = "paused"; // "paused", "running" or "skipping"
let owed = 0;
let told = 0;
const rows = new Map();
const tick = frames();

const show = (id) => {
  for (const section of ["wait", "match", "end"]) $(section).hidden = section !== id;
};
const write = (element, text) => {
  if (element.textContent !== text) element.textContent = text;
};

function failed(error) {
  console.error(error);
  show("wait");
  write($("wait-text"), "O vilarejo não carregou.");
  $("retry").hidden = false;
}

function start(seed) {
  show("wait");
  write($("wait-text"), "Preparando o vilarejo…");
  // Two frames, so the message is on the screen before the page gets busy with the past of twelve people.
  requestAnimationFrame(() =>
    requestAnimationFrame(() => {
      try {
        match = begin(soul, seed);
      } catch (error) {
        return failed(error);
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
    }),
  );
}

/** One place: the sky now, which changes, and all its rains, which don't. */
function forecast(rains) {
  const item = document.createElement("li");
  const all = document.createElement("p");
  all.textContent = rainy(rains);
  item.append(document.createElement("p"), all);
  return item;
}

function row(family) {
  const item = document.createElement("li");
  const words = document.createElement("div");
  const [who, how] = [document.createElement("p"), document.createElement("p")];
  const button = document.createElement("button");
  button.type = "button";
  button.addEventListener("click", () => act(family));
  words.append(who, how);
  item.append(words, button);
  item.tabIndex = -1;
  $("folk").append(item);
  return { item, who, how, button };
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
  $("skip").setAttribute("aria-disabled", String(mode === "skipping"));
  for (const [i, place] of [THORNS, BRAMBLES].entries())
    write($("sky").children[i].firstElementChild, weather(place, sky[place], now));
  const empty = shelters.filter((family) => family === null).length;
  write($("shelters"), `Abrigos vazios: ${empty} de ${shelters.length}.`);
  for (const who of dwellers) {
    if (!rows.has(who.family)) rows.set(who.family, row(who.family));
    const { item, who: title, how, button } = rows.get(who.family);
    const called = name(who.family, who.life);
    write(title, who.old === null ? called : `${called}: tem mais ${clock(who.old)} de vida`);
    write(how, status(who));
    const leaves = who.state === "inside";
    const idle = who.state === "dead" || (!who.fears && !leaves);
    if (idle && document.activeElement === button) item.focus();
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
    if (stops.length) mode = "paused";
  }
  const lines = tell();
  if (stops.includes("dry")) lines.push("Parou de chover, e há abrigo vazio.");
  if (lines.length) write($("said"), lines.join(" "));
  else if (mode === "paused") write($("said"), "Abriu uma vaga no abrigo.");
  if (match.view.over) finish();
  else draw();
}

function finish() {
  mode = "paused";
  const { peace, of, lives } = story(match.facts, match.view);
  write($("score"), `${peace} de ${of} vidas terminaram em paz`);
  $("lives").replaceChildren(
    ...lives.map((life) => {
      const item = document.createElement("li");
      const { said, without } = ending(life, name);
      const title = document.createElement("strong");
      title.textContent = name(life.family, life.life);
      const [first, second] = [document.createElement("p"), document.createElement("p")];
      first.append(title, ` ${said}`);
      second.textContent = without;
      item.append(first, second);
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
  mode = mode === "paused" ? "running" : "paused";
  draw();
});
$("skip").addEventListener("click", () => {
  if (mode !== "skipping") owed = 0;
  mode = "skipping";
  draw();
});
document.addEventListener("visibilitychange", () => document.hidden && pause());
const another = () => 1 + Math.floor(Math.random() * MOST);
$("other").addEventListener("click", () => start(another()));
$("same").addEventListener("click", () => start(match.view.seed));
$("copy").addEventListener("click", async () => {
  const text = JSON.stringify(match.record());
  const done = await navigator.clipboard?.writeText(text).then(
    () => true,
    () => false,
  );
  write($("copied"), done ? "Partida copiada. Cole numa mensagem para mandar." : text);
});
$("retry").addEventListener("click", () => location.reload());

try {
  soul = await import("../assets/soul.js");
  const asked = Number(new URLSearchParams(location.search).get("seed"));
  start(Number.isInteger(asked) && asked >= 1 && asked <= MOST ? asked : another());
  requestAnimationFrame(frame);
} catch (error) {
  failed(error);
}
