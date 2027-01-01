// The home page: one life, and what a visitor can do. What she feels comes from soul.js, compiled from site/live and the
// soul in src/viva. The rules of the game are in game/visit.js, which can only change the world around her. What the page
// shows is in home/.

import * as notebook from "./game/notebook.js";
import { PACES } from "./game/pace.js";
import { visit } from "./game/visit.js";
import { $ } from "./home/dom.js";
import { createLayout } from "./home/layout.js";
import { createMode } from "./home/mode.js";
import { createPanel } from "./home/panel.js";
import { createScene } from "./home/scene.js";
import { fill, history, pageText, text } from "./home/sentences.js";
import { createVoice } from "./home/voice.js";
import { still } from "./screen.js";
import * as soul from "./soul.js";

const SECOND_TAP = 500; // milliseconds in which a tap can still be the second half of the one before

const storage = (() => {
  try {
    return localStorage;
  } catch {
    return null; // blocked by the browser
  }
})();

const game = visit(soul, Math.floor(Math.random() * 1e6) + 1, { page: notebook.load(storage), told });
const voice = createVoice(game);
const scene = createScene(game, (now) => panel.write(now));
const panel = createPanel(game, scene, voice);
const fit = createLayout(scene.resized);

// Every step of her life comes through here, whoever caused it.
function told(step) {
  scene.show(step);
  if (step.page.phase === "answered" && step.was.phase !== "answered") notebook.save(storage, step.page);
  voice.hear(step);
}

/** Write what a control did before the next frame, so it answers under the finger. */
function respond() {
  panel.write(performance.now(), true);
  scene.refresh();
}
const press = (id, action) =>
  $(id).addEventListener("click", () => {
    action();
    respond();
  });
const pressEach = (selector, action) =>
  document.querySelectorAll(selector).forEach((button) => button.addEventListener("click", () => action(button)));
/** A control that is answered aloud too. */
const aloud = (action, outcome) => {
  const step = () => {
    action();
    respond();
  };
  voice.answer(step, outcome);
};
const turn = (action) => aloud(action, () => pageText(game));

press("feed", () => game.act("feed"));
press("hurt", () => game.act("hurt"));
press("stay", () => game.act("stay", !game.stay));
press("calm", () => game.act("calm", !game.calm));
pressEach("[data-place]", ({ dataset }) =>
  aloud(
    () => game.act("carry", Number(dataset.place)),
    () => (scene.hatching ? "" : history(game.view)),
  ),
);
$("rebirth").addEventListener("click", () => {
  game.rebirth();
  scene.reborn();
  voice.say(fill(text.said.reborn, { n: game.view.memories }));
  respond();
  $("feed").focus({ preventScroll: true });
});

// The notebook.
let sheltered = -Infinity;
pressEach("#shelter, #rescue", () => {
  sheltered = performance.now();
  turn(game.shelter);
});
pressEach("[data-guess]", ({ dataset }) => turn(() => game.guess(Number(dataset.guess))));
$("later").addEventListener("click", () => turn(game.later));
$("again").addEventListener("click", () => turn(game.again));
press("hasten", () => performance.now() - sheltered > SECOND_TAP && game.hasten()); // it comes up where the shelter was

// The clock.
function setPace(index) {
  game.choose(PACES[index]);
  if (index === 0) scene.settle();
  respond();
}
pressEach("[data-pace]", ({ dataset }) => setPace(Number(dataset.pace)));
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

document.documentElement.classList.add("alive");
fit();
const mode = createMode(() => {
  fit();
  panel.write(performance.now(), true);
}, voice.say);
if (window.history.state?.play) mode(true); // reloaded in the middle of a game
scene.wake();

// Opens again without a connection. Only on the site itself: on localhost it would keep old files around.
if (location.protocol === "https:") navigator.serviceWorker?.register(new URL("../sw.js", import.meta.url));
