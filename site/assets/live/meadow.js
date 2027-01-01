// The field on the home page: thousands of souls living at once.
import { phone } from "../screen.js";
import { Crowd } from "./crowd.js";
import { calm, fit, whileSeen } from "./figure.js";
import { herd } from "./herd.js";
import { VALUE } from "./view.js";

const $ = (id) => document.getElementById(id);
const say = JSON.parse($("text").textContent).meadow;
const number = new Intl.NumberFormat(document.documentElement.lang);
const canvas = $("meadow");
const PACE = 10; // simulated seconds per second

let souls = phone.matches ? 500 : 2000;
let now = null;
let playing = !calm.matches;
let owed = 0;
let speed = 0;
let told = 0;

const crowd = new Crowd(canvas, souls, 44);
const { plant, live } = herd(
  ({ seconds, took, crowds }) => {
    const first = now === null;
    [now] = crowds;
    document.documentElement.classList.add("meadow");
    if (seconds) {
      const rate = (souls * seconds) / (took / 1000);
      speed = speed ? speed * 0.9 + rate * 0.1 : rate;
    }
    if (first) {
      paint(0, true);
      tell();
    }
    wake();
  },
  (error) => {
    console.warn("The field did not start.", error);
    $("meadow-part").hidden = true;
  },
);

function start(count) {
  souls = count;
  crowd.resize(souls);
  now = null;
  owed = speed = told = 0;
  plant({ arms: [{ seed: 1 + Math.floor(Math.random() * 1e6), souls, rebirth: true }] });
  document
    .querySelectorAll("[data-souls]")
    .forEach((node) => (node.ariaPressed = Number(node.dataset.souls) === souls));
}

function paint(passed, jump) {
  if (!now) return;
  crowd.draw(now.view, now.stride, passed, jump);
  // An event lasts one answer, even when the next one is late.
  for (let at = VALUE.event; at < now.view.length; at += now.stride) now.view[at] = 0;
}

const wake = whileSeen(
  canvas,
  () => playing && now !== null,
  (passed) => {
    owed = Math.min(owed + passed * PACE, 5);
    const seconds = Math.floor(owed);
    if (seconds && live(seconds)) owed -= seconds;
    paint(passed, false);
    told += passed;
    if (told > 0.5) {
      told = 0;
      tell();
    }
  },
);

function tell() {
  const lines = [say.alive.replace("{n}", number.format(souls)), say.reborn.replace("{n}", number.format(now.deaths))];
  if (Number.isFinite(speed) && speed)
    lines.push(say.speed.replace("{n}", number.format(Number(speed.toPrecision(2)))));
  $("meadow-state").textContent = lines.join(" ");
  const here = [0, 0, 0, 0];
  for (let at = VALUE.place; at < now.view.length; at += now.stride) here[now.view[at]]++;
  document
    .querySelectorAll("[data-count]")
    .forEach((node) => (node.textContent = number.format(here[node.dataset.count])));
}

function toggle() {
  playing = !playing;
  $("meadow-pause").textContent = say[playing ? "pause" : "play"];
  wake();
}

document
  .querySelectorAll("[data-souls]")
  .forEach((node) => node.addEventListener("click", () => start(Number(node.dataset.souls))));
$("meadow-pause").addEventListener("click", toggle);
$("meadow-pause").textContent = say[playing ? "pause" : "play"];
calm.addEventListener("change", () => calm.matches && playing && toggle());
fit(canvas, phone.matches ? 190 : 640, 180, () => paint(0, true));
start(souls);
