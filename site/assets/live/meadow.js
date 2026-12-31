// The field on the home page: thousands of souls living at once.
import { Crowd, VALUE } from "./crowd.js";
import { calm, fit, whileSeen } from "./figure.js";

const $ = (id) => document.getElementById(id);
const say = JSON.parse($("text").textContent).meadow;
const number = new Intl.NumberFormat(document.documentElement.lang);
const canvas = $("meadow");
const PACE = 10; // simulated seconds per second

let souls = innerWidth < 720 ? 500 : 2000;
let round = 0;
let latest = null;
let waiting = true;
let playing = !calm.matches;
let owed = 0;
let fresh = true;
let deaths = 0;
let speed = 0;
let told = 0;

const crowd = new Crowd(canvas, souls, 44);
const worker = new Worker(new URL("./meadow-worker.js", import.meta.url), { type: "module" });
const ask = (message) => {
  waiting = true;
  worker.postMessage({ round, ...message });
};

function plant(count) {
  souls = count;
  crowd.resize(souls);
  round++;
  latest = null;
  deaths = owed = speed = 0;
  fresh = true;
  ask({ plant: { seed: 1 + Math.floor(Math.random() * 1e6), souls }, seconds: 0 });
  document.querySelectorAll("[data-souls]").forEach((node) => (node.ariaPressed = Number(node.dataset.souls) === souls));
}

worker.onmessage = ({ data }) => {
  if (data.error) return fail(data.error);
  if (data.round !== round) return;
  waiting = false;
  latest = data;
  document.documentElement.classList.add("meadow");
  if (data.seconds) {
    const rate = (souls * data.seconds) / (data.took / 1000);
    speed = speed ? speed * 0.9 + rate * 0.1 : rate;
    for (let at = VALUE.event; at < data.view.length; at += data.stride) deaths += data.view[at] === 5;
  }
  if (fresh) paint(0, true);
  fresh = false;
  wake();
};
worker.onerror = (event) => fail(event.message);
function fail(why) {
  console.warn("The field did not start.", why);
  $("meadow-part").hidden = true;
}

function paint(passed, jump) {
  if (!latest) return;
  crowd.draw(latest.view, latest.stride, passed, jump);
  // An event lasts one answer, even when the next one is late.
  for (let at = VALUE.event; at < latest.view.length; at += latest.stride) latest.view[at] = 0;
}

const wake = whileSeen(canvas, () => playing && latest !== null, (passed) => {
  owed = Math.min(owed + passed * PACE, 5);
  const seconds = Math.floor(owed);
  if (seconds && !waiting) {
    owed -= seconds;
    ask({ seconds });
  }
  paint(passed, false);
  told += passed;
  if (told > 0.5) {
    told = 0;
    tell();
  }
});

function tell() {
  const lines = [say.alive.replace("{n}", number.format(souls)), say.reborn.replace("{n}", number.format(deaths))];
  if (speed) lines.push(say.speed.replace("{n}", number.format(Number(speed.toPrecision(2)))));
  $("meadow-state").textContent = lines.join(" ");
}

document.querySelectorAll("[data-souls]").forEach((node) => node.addEventListener("click", () => plant(Number(node.dataset.souls))));
$("meadow-pause").addEventListener("click", (event) => {
  playing = !playing;
  event.currentTarget.ariaPressed = !playing;
  wake();
});
$("meadow-pause").ariaPressed = !playing;
fit(canvas, innerWidth < 720 ? 190 : 640, 180, () => paint(0, true));
plant(souls);
