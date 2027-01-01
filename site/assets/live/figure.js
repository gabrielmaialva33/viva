// Turns `<!-- live: healing -->` in a report into a living figure. GitHub shows nothing there.
// The recipe for a new experiment is in site/README.md.

import { field } from "./field.js";
import { reproduce } from "./reproduce.js";
import { twins } from "./twins.js";

const FIGURES = { twins, field };

export const make = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};
export const button = (textContent, onclick, props = {}) =>
  make("button", { className: "button", type: "button", textContent, onclick, ...props });

const fetchJson = async (path) => {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path}: ${response.status}`);
  return response.json();
};

/** Replace every marker inside `article` with its figure. */
export async function mount(article, lang) {
  const walker = document.createTreeWalker(article, NodeFilter.SHOW_COMMENT);
  const markers = [];
  while (walker.nextNode()) {
    const name = walker.currentNode.data.match(/^\s*live:\s*([\w-]+)\s*$/)?.[1];
    if (name) markers.push([walker.currentNode, name]);
  }
  for (const [marker, name] of markers) {
    const words = (await fetchJson(new URL("./words.json", import.meta.url)))[lang];
    const say = (key, values = {}) => (words[key] ?? key).replace(/\{(\w+)\}/g, (_, k) => values[k]);
    const box = make("section", { className: "live" });
    marker.replaceWith(box);
    const attempt = (work) =>
      Promise.resolve()
        .then(work)
        .catch((error) => {
          console.error(error);
          box.append(make("p", { className: "broken", textContent: say("broken", { why: error.message }) }));
        });
    await attempt(async () => {
      const plan = await fetchJson(`experiments/${name}/live.json`);
      Object.assign(words, plan.words[lang]);
      const stage = make("div", { className: "stage" });
      box.append(make("h2", { textContent: say("title"), id: "live" }), make("p", { textContent: say("text") }), stage);
      // The figure may need something this browser lacks. Repeating the experiment does not.
      await attempt(() => FIGURES[plan.figure](stage, plan, say, lang));
      box.append(reproduce(plan, `experiments/${name}/${plan.csv}`, say, lang));
    });
  }
}

/**
 * Call `frame(seconds since the last one)` while `node` is on screen and `running()` holds. With `from`, the first time
 * waits until that share of it is visible. The function it returns starts again after a change, without that wait.
 */
export function whileSeen(node, running, frame, from = 0) {
  let seen = false,
    inside = false,
    begun = !from,
    last = 0,
    asked = false;
  const tick = (now) => {
    asked = false;
    const passed = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (running()) frame(passed);
    wake();
  };
  const wake = () => {
    if (asked || !seen || !running()) return;
    asked = true;
    requestAnimationFrame(tick);
  };
  new IntersectionObserver(
    ([entry]) => {
      inside = entry.isIntersecting;
      begun ||= inside && entry.intersectionRatio >= from;
      seen = inside && begun;
      last = performance.now();
      wake();
    },
    { threshold: [0, from] },
  ).observe(node);
  return ({ now = false } = {}) => {
    if (now) begun = true;
    seen = inside && begun;
    last = performance.now();
    wake();
  };
}

export const calm = matchMedia("(prefers-reduced-motion: reduce)");

/** Give the canvas `width` art pixels or fewer, each one a whole number of screen pixels. */
export function fit(canvas, width, height, draw) {
  const resize = () => {
    const room = canvas.parentElement.clientWidth;
    const scale = Math.max(1, Math.round(room / width));
    canvas.width = Math.floor(room / scale);
    canvas.height = height;
    canvas.style.width = `${canvas.width * scale}px`;
    canvas.style.height = `${height * scale}px`;
    canvas.parentElement.style.setProperty("--art", `${scale}px`);
    draw();
  };
  new ResizeObserver(resize).observe(canvas.parentElement);
  resize();
}
