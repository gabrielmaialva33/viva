// How large the picture is: a whole number of screen pixels for each of its own, the most that leaves every decision on the
// first screen.
import { compact, lying, phone, playing, small } from "../screen.js";
import { HEIGHT, HORIZON } from "../world.js";
import { $ } from "./dom.js";
import { reserve } from "./reserve.js";

const root = document.documentElement;
const scene = document.querySelector(".scene");
const height = (selector) => document.querySelector(selector).offsetHeight;
const box = (node) => node.getBoundingClientRect();

// Each one answers {scale, across, rows}: the size of a pixel, the width of the picture on the screen and its rows.

// As large as it can be with the question open over the sky and her still in sight under it.
function inGameMode(question) {
  root.style.setProperty("--art", "3px");
  const rows = compact() ? HORIZON.small : HORIZON.wide;
  const across = scene.clientWidth;
  const free = scene.offsetHeight;
  const over = parseFloat(getComputedStyle($("notebook")).getPropertyValue("--over"));
  const scale = Math.min(
    Math.floor(across / (compact() ? 72 : 150)),
    Math.floor(free / rows),
    Math.floor((free - question - over) / 22),
  );
  return { scale: Math.max(3, scale), across, rows };
}

// Beside the question, with the bars and the clock under it.
function onPhoneLying() {
  const across = scene.clientWidth;
  const under = height(".body") + height(".time") + 20;
  const free = innerHeight - scene.offsetTop - under;
  const scale = Math.min(Math.floor(across / 72), Math.floor(free / HORIZON.small));
  return { scale: Math.max(3, scale), across, rows: HEIGHT };
}

// The question and its buttons go under the bars and the care, on the first screen.
function onPhone(question) {
  const across = root.clientWidth;
  const row = parseFloat($("panel").parentElement.style.getPropertyValue("--row"));
  const under = box(document.querySelector(".body")).bottom - box($("panel")).top + row + question + 16;
  const free = Math.min(innerHeight * 0.36, innerHeight - scene.offsetTop - under);
  const scale = Math.min(Math.floor(across / 72), Math.floor(free / HORIZON.small));
  return { scale: Math.max(3, scale), across, rows: HEIGHT };
}

function onLargeScreen(question) {
  const under = Math.max(question, box($("feed")).bottom - box($("panel")).top) + 16;
  const free = innerHeight - scene.offsetTop - under;
  const scale = Math.min(12, Math.floor(free / HEIGHT));
  return { scale: Math.max(innerHeight < 800 ? 3 : 4, scale), across: root.clientWidth, rows: HEIGHT };
}

/** `resized` is called after the canvas changes size. Returns `fit`, which does nothing if the screen is the same. */
export function createLayout(resized) {
  const canvas = $("world");
  const graph = $("graph");
  let measured = "";

  function fit() {
    const play = playing();
    root.classList.toggle("compact", phone.matches || lying.matches || (play && small.matches));
    // The bar of a phone's browser comes and goes with the scroll. That is no reason to move everything.
    const shape = `${root.clientWidth} ${play} ${compact() && !play ? innerWidth > innerHeight : innerHeight}`;
    if (shape === measured) return;
    measured = shape;
    canvas.height = 1; // out of the way of the measures
    canvas.style.height = "1px";
    const question = reserve();
    const choose = play ? inGameMode : lying.matches ? onPhoneLying : phone.matches ? onPhone : onLargeScreen;
    const { scale, across, rows } = choose(question);
    canvas.width = Math.ceil(across / scale);
    canvas.height = rows;
    canvas.style.width = `${canvas.width * scale}px`;
    canvas.style.height = `${canvas.height * scale}px`;
    graph.width = canvas.width;
    graph.style.width = canvas.style.width;
    root.style.setProperty("--art", `${scale}px`);
    root.style.setProperty("--scene", `${scene.offsetHeight}px`);
    resized();
  }

  addEventListener("resize", fit);
  document.fonts?.addEventListener("loadingdone", () => {
    measured = ""; // the letters changed size
    fit();
  });
  return fit;
}
