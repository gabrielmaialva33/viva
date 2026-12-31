// The page in a real browser: nothing moves under a finger, every decision is on the first screen, the controls answer at
// once, and game mode comes and goes without touching her. Needs the built site and playwright-core, which is not a
// dependency of this repository:
//   PLAYWRIGHT=/path/to/playwright-core/index.mjs node site/test/page.mjs <built site> [folder for pictures]
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { extname, join, normalize } from "node:path";

const [dist, pictures] = process.argv.slice(2);
const { chromium } = await import(process.env.PLAYWRIGHT ?? "playwright-core");
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml", ".wasm": "application/wasm", ".json": "application/json", ".woff2": "font/woff2" };
const server = createServer(async ({ url }, answer) => {
  let path = normalize(decodeURIComponent(new URL(url, "http://x").pathname));
  if (path.endsWith("/")) path += "index.html";
  try {
    const body = await readFile(join(dist, path));
    answer.writeHead(200, { "content-type": TYPES[extname(path)] ?? "text/plain" }).end(body);
  } catch {
    answer.writeHead(404).end();
  }
});
await new Promise((ready) => server.listen(0, "127.0.0.1", ready));
const base = `http://127.0.0.1:${server.address().port}/`;
const browser = await chromium.launch({ executablePath: process.env.CHROME });
const ok = (what) => console.log(`ok  ${what}`);

/** A page with her dice fixed. `fake` also stops the clock, which then runs only when told. */
async function open(path, { width, height, fake = true, seed = 77, ...more }) {
  const context = await browser.newContext({ viewport: { width, height }, hasTouch: width < 720, isMobile: width < 720, ...more });
  const page = await context.newPage();
  page.setDefaultTimeout(5000);
  page.errors = [];
  page.on("pageerror", (error) => page.errors.push(String(error)));
  page.on("console", (line) => line.type() === "error" && page.errors.push(line.text()));
  await page.addInitScript((x) => (Math.random = () => ((x = (x * 16807) % 2147483647) - 1) / 2147483646), seed);
  if (fake) await page.clock.install();
  await page.goto(base + path);
  await page.waitForSelector("html.alive");
  await page.evaluate(() => Promise.all(['600 16px "Bricolage Grotesque"', '500 16px "Pixelify Sans"', '500 16px "Fusion Pixel"'].map((font) => document.fonts.load(font, "a信"))));
  page.run = async (ms) => {
    for (; ms > 0; ms -= 1000) await page.clock.runFor(Math.min(ms, 1000));
  };
  page.press = (selector) => page.evaluate((s) => document.querySelector(s).click(), selector);
  page.until = async (selector, tries = 300) => {
    for (let i = 0; i < tries; i++) {
      if (await page.locator(selector).isVisible()) return;
      await page.clock.runFor(500);
    }
    throw new Error(`never: ${selector}`);
  };
  page.end = async () => {
    assert.deepEqual(page.errors, []);
    await context.close();
  };
  return page;
}

/** Where every control of hers is, in the document. */
const places = (page) => page.evaluate(() => Object.fromEntries(
  [...document.querySelectorAll("#panel button:not(.card *), #mode")].filter((node) => node.checkVisibility({ visibilityProperty: true })).map((node) => {
    const box = node.getBoundingClientRect();
    return [node.id || JSON.stringify(node.dataset), [box.left + scrollX, box.top + scrollY, box.width, box.height]];
  }),
));
const bottom = (page, selector) => page.evaluate((s) => document.querySelector(s).getBoundingClientRect().bottom + scrollY, selector);
const wide = (page) => page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth);

/** One whole visit: a storm, a guess, the wait, the answer, a crisis, a death and a new life. */
async function visit(path, width, height, play) {
  const at = `${path || "en/"} ${width}x${height}${play ? " in game mode" : ""}`;
  const page = await open(path, { width, height });
  await page.run(2500);
  if (play) await page.press("#mode");
  await page.run(300);
  const first = await places(page);
  assert(Object.keys(first).length > 9);
  const tall = height >= (play || width > 720 ? 700 : 800);
  const look = async (name, ...decisions) => {
    await page.run(300);
    const now = await places(page);
    for (const [id, place] of Object.entries(now)) {
      const moved = first[id] && place.map((x, i) => x - first[id][i]);
      assert(!moved?.some((x) => Math.abs(x) > 1), `${at}, ${name}: ${id} moved by ${moved}`);
    }
    assert.equal(await wide(page), 0, `${at}, ${name}: wider than the screen`);
    if (tall) for (const id of decisions) assert(await bottom(page, id) <= height, `${at}, ${name}: ${id} ends at ${await bottom(page, id)}`);
    if (pictures) await page.screenshot({ path: join(pictures, `${path.replace("/", "") || "en"}-${width}x${height}${play ? "-play" : ""}-${name}.png`) });
  };
  await look("1-waiting", "#feed", "#mode");
  await page.press('[data-place="3"]');
  await page.press('[data-pace="2"]');
  await page.until('[data-guess="2"]');
  await look("2-asking", '[data-guess="0"]', '[data-guess="2"]', "#shelter", "#later", "#feed");
  await page.press('[data-guess="1"]');
  await look("3-guessed", "#shelter");
  await page.press("#shelter");
  await page.run(5000);
  await look("4-watching", "#progress");
  await page.until("#again");
  await look("5-answered", "#page-text");
  await page.press("#again");
  await page.press('[data-place="2"]');
  await page.until("#rescue");
  await look("6-thorns", "#rescue");
  await page.press("#rescue");
  await look("7-rescued");
  // Hunger with the fence closed again and again: the only way to keep her where there is no food.
  await page.press('[data-place="0"]');
  await page.evaluate(() => setInterval(() => {
    const fence = document.querySelector("#stay");
    if (fence.ariaPressed === "false" && document.querySelector("#death").hidden) fence.click();
  }, 200));
  await page.until("#alarm");
  await look("8-crisis", "#alarm", "#feed");
  await page.until("#rebirth");
  await look("9-death", "#cause", "#rebirth");
  await page.press("#rebirth");
  await look("10-reborn", "#feed");
  await page.end();
}

/** Game mode opened far from the top and left in every way there is. The page has to come back as it was. */
async function mode(width, height, more = {}) {
  const page = await open("pt-br/", { width, height, ...more });
  await page.run(2500);
  if (more.reducedMotion) assert.equal(await page.getAttribute('[data-pace="0"]', "aria-pressed"), "true");
  await page.press("#experiment summary");
  await page.evaluate(() => scrollTo({ top: 90, behavior: "instant" }));
  await page.focus("#mode", { preventScroll: true });
  const state = () => page.evaluate(() => {
    const seen = (node) => node.checkVisibility({ visibilityProperty: true });
    const boxes = [...document.querySelectorAll("body *")].filter((node) => seen(node) && !node.closest("#panel, #meadow-part") && node.tagName !== "SOURCE").map((node) => {
      const { x, y, width, height } = node.getBoundingClientRect();
      return [node.tagName, node.id, x, y, width, height].join();
    });
    return JSON.stringify([scrollY, location.href, document.title, document.querySelector("#experiment").open, document.activeElement.id, document.querySelector("#mode").textContent, boxes]);
  });
  const age = () => page.textContent("#life");
  await page.press('[data-pace="0"]'); // so her age shows a life started over, or lived twice
  const [before, lived, steps] = [await state(), await age(), await page.evaluate(() => history.length)];
  const ways = { "its button": () => page.press("#mode"), Escape: () => page.keyboard.press("Escape"), "the browser's back": () => page.evaluate(() => history.back()) };
  for (const [way, leave] of Object.entries(ways)) {
    await page.keyboard.press("Enter");
    await page.run(300);
    assert.equal(await page.evaluate(() => document.documentElement.classList.contains("play")), true, way);
    const inside = await page.evaluate(() => {
      const seen = (selector) => [...document.querySelectorAll(selector)].filter((node) => node.checkVisibility({ visibilityProperty: true })).length;
      return { away: seen(".top a, .intro h1, .intro p, main *, footer *, .diary, .skip"), top: scrollY, focus: document.activeElement.id, label: document.querySelector("#mode").textContent, url: location.href, pictures: document.querySelectorAll("#world").length };
    });
    assert(inside.top === 0, `${width}, ${way}: game mode starts at ${inside.top}`);
    assert.deepEqual([inside.away, inside.top, inside.focus, inside.label, inside.url, inside.pictures], [0, 0, "mode", "Sair do modo jogo", `${base}pt-br/`, 1]);
    assert.equal(await age(), lived);
    // With the keyboard alone, nothing that was put away gets the focus.
    for (let i = 0; i < 12; i++) {
      await page.keyboard.press("Tab");
      assert(await page.evaluate(() => document.activeElement === document.body || Boolean(document.activeElement.closest("#panel, #mode"))), "focus went to something hidden");
    }
    await leave();
    await page.waitForFunction(() => !document.documentElement.classList.contains("play"));
    await page.run(300);
    assert.equal(await state(), before, `${way}: the page came back different`);
    assert.equal(await age(), lived, `${way}: her life changed`);
  }
  assert.equal(await page.evaluate(() => history.length), steps + 1, "it takes one step of the history, however often it is used");
  // Forward goes in again, and a reload stays in.
  await page.evaluate(() => history.forward());
  await page.waitForSelector("html.play");
  if (!more.reducedMotion) await page.press('[data-pace="1"]');
  await page.reload();
  await page.waitForSelector("html.play.alive");
  await page.run(300);
  await page.press("#mode");
  await page.waitForFunction(() => !document.documentElement.classList.contains("play"));
  await page.run(300);
  assert.deepEqual(await page.evaluate(() => [scrollY, document.activeElement.id]), [90, "mode"], "a reload in game mode forgot the page");
  await page.end();
}

/** With the keyboard, a page that ends in game mode is put away with the button that ended it. The focus goes on. */
async function hands() {
  const page = await open("pt-br/", { width: 1440, height: 900 });
  await page.run(2500);
  await page.dblclick("#mode");
  await page.run(300);
  assert.equal(await page.evaluate(() => document.documentElement.classList.contains("play")), true, "a double click goes in and stays in");
  await page.press('[data-place="3"]');
  await page.until("#later");
  await page.focus("#later");
  await page.keyboard.press("Enter");
  await page.run(300);
  assert.equal(await page.isVisible("#notebook"), false);
  assert.equal(await page.evaluate(() => document.activeElement.id), "feed", "the focus was lost with the page");
  await page.end();
}

/** On the real clock: from a press to the page showing it on screen, and how often the picture changes as she walks. */
async function answers(width, height) {
  const page = await open("pt-br/", { width, height, fake: false });
  await page.waitForTimeout(2300);
  const { late, drawings } = await page.evaluate(async () => {
    const late = [];
    const $ = (selector) => document.querySelector(selector);
    const pressed = (selector) => $(selector).getAttribute("aria-pressed");
    for (let i = 0; i < 48; i++) {
      const selector = ['[data-place="0"]', '[data-pace="2"]', "#calm", '[data-place="1"]', '[data-pace="1"]', "#stay"][i % 6];
      const was = pressed(selector);
      const start = performance.now();
      $(selector).click();
      if (pressed(selector) === was) late.push(Infinity);
      else late.push(await new Promise((done) => requestAnimationFrame(() => setTimeout(() => done(performance.now() - start)))));
      await new Promise((done) => setTimeout(done, 20 + ((i * 37) % 60)));
    }
    const pen = $("#world").getContext("2d");
    const clear = pen.clearRect.bind(pen);
    let drawings = 0;
    pen.clearRect = (...box) => (drawings++, clear(...box));
    $('[data-place="2"]').click();
    await new Promise((done) => setTimeout(done, 2000));
    return { late: late.sort((a, b) => a - b), drawings: drawings / 2 };
  });
  await page.end();
  return { worst: late.at(-1), median: late[late.length / 2], drawings };
}

const sizes = [[320, 568], [390, 844], [390, 853], [768, 1024], [1024, 768], [1440, 853], [1440, 900]];
const visits = sizes.flatMap(([width, height]) => [false, true].map((play) => ["pt-br/", width, height, play]));
visits.push(["", 390, 844, false], ["zh-cn/", 390, 844, false], ["", 1440, 900, true], ["zh-cn/", 320, 568, true], ["pt-br/", 360, 740, true]);
try {
  // The clock first, with nothing else running.
  for (const [width, height] of [[390, 844], [1440, 900]]) {
    const { worst, median, drawings } = await answers(width, height);
    assert(worst < 50, `${width}: a control took ${worst} ms`);
    assert(drawings > 20, `${width}: ${drawings} drawings a second`);
    ok(`${width}x${height}: controls answer in ${median.toFixed(0)} ms, ${worst.toFixed(0)} at worst; ${drawings.toFixed(0)} drawings a second as she walks`);
  }
  const jobs = [
    ...visits.map((job) => () => visit(...job)),
    ...[[320, 568], [390, 844], [1440, 900]].map(([w, h]) => () => mode(w, h)),
    () => mode(390, 844, { reducedMotion: "reduce" }),
    hands,
  ];
  const failures = [];
  await Promise.all(Array.from({ length: 5 }, async () => {
    while (jobs.length) await jobs.shift()().catch((error) => failures.push(error.message.split("\n").slice(0, 12).join("\n")));
  }));
  failures.forEach((failure) => console.log(`NOT ok  ${failure}`));
  assert.equal(failures.length, 0, `${failures.length} failures`);
  ok(`${visits.length} visits: no control moves, every decision is on the first screen, nothing wider than the screen`);
  ok("game mode comes and goes by button, Escape, back, forward and reload, and gives the page back as it was");
} finally {
  await browser.close();
  server.close();
}
