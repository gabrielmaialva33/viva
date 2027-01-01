// The page in a real browser: nothing moves under a finger, every decision is on the first screen, the controls answer at
// once, and game mode comes and goes without touching her. Needs the built site and playwright-core, which is not a
// dependency of this repository:
//   PLAYWRIGHT=/path/to/playwright-core/index.mjs node site/test/page.mjs <built site> [folder for pictures]
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { extname, join, normalize } from "node:path";

const [dist, pictures] = process.argv.slice(2);
const { chromium } = await import(process.env.PLAYWRIGHT ?? "playwright-core");
const TYPES = {
  ".html": "text/html",
  ".js": "text/javascript",
  ".mjs": "text/javascript",
  ".css": "text/css",
  ".svg": "image/svg+xml",
  ".wasm": "application/wasm",
  ".json": "application/json",
  ".woff2": "font/woff2",
};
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
  const context = await browser.newContext({
    viewport: { width, height },
    hasTouch: width < 720 || height < 500,
    isMobile: width < 720 || height < 500,
    ...more,
  });
  const page = await context.newPage();
  page.setDefaultTimeout(5000);
  page.errors = [];
  page.on("pageerror", (error) => page.errors.push(String(error)));
  page.on("console", (line) => line.type() === "error" && page.errors.push(line.text()));
  await page.addInitScript((x) => (Math.random = () => ((x = (x * 16807) % 2147483647) - 1) / 2147483646), seed);
  if (fake) await page.clock.install();
  await page.goto(base + path);
  await page.waitForSelector("html.alive");
  await page.evaluate(() =>
    Promise.all(
      ['600 16px "Bricolage Grotesque"', '500 16px "Pixelify Sans"', '500 16px "Fusion Pixel"'].map((font) =>
        document.fonts.load(font, "a信"),
      ),
    ),
  );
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
const places = (page) =>
  page.evaluate(() =>
    Object.fromEntries(
      [...document.querySelectorAll("#panel button:not(.card *), #mode")]
        .filter((node) => node.checkVisibility({ visibilityProperty: true }))
        .map((node) => {
          const box = node.getBoundingClientRect();
          return [
            node.id || JSON.stringify(node.dataset),
            [box.left + scrollX, box.top + scrollY, box.width, box.height],
          ];
        }),
    ),
  );
const bottom = (page, selector) =>
  page.evaluate((s) => document.querySelector(s).getBoundingClientRect().bottom + scrollY, selector);
/** What is wrong with game mode as a finger finds it: a button off the screen, under something or too small, or her out of sight. */
const reach = (page) =>
  page.evaluate(() => {
    const wrong = [];
    const seen = (node) => node.checkVisibility({ visibilityProperty: true });
    for (const button of [...document.querySelectorAll("button")].filter(seen)) {
      const { left, top, right, bottom, width, height } = button.getBoundingClientRect();
      const name = button.id || JSON.stringify(button.dataset);
      if (top < 0 || left < 0 || bottom > innerHeight + 0.5 || right > innerWidth + 0.5)
        wrong.push(`${name} is off the screen`);
      else {
        // Its middle and its four corners.
        const spots = [
          [(left + right) / 2, (top + bottom) / 2],
          ...[left + 3, right - 3].flatMap((x) => [
            [x, top + 3],
            [x, bottom - 3],
          ]),
        ];
        if (!spots.every(([x, y]) => button.contains(document.elementFromPoint(x, y))))
          wrong.push(`${name} is covered`);
      }
      if (button.scrollWidth > button.clientWidth + 1) wrong.push(`${name} is too narrow for its words`);
      if (Math.min(width, height) < 43.5) wrong.push(`${name} is ${width} x ${height}`);
    }
    const ground = document.querySelector("#world").getBoundingClientRect();
    const card = [...document.querySelectorAll(".card")].find(seen)?.getBoundingClientRect();
    const art = parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--art"));
    if (card && card.top < ground.bottom && card.left < ground.right && card.bottom > ground.bottom - 22 * art + 1)
      wrong.push("the page covers her");
    return wrong;
  });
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
  const look = async (name, ...decisions) => {
    await page.run(300);
    if (pictures)
      await page.screenshot({
        path: join(pictures, `${path.replace("/", "") || "en"}-${width}x${height}${play ? "-play" : ""}-${name}.png`),
      });
    const now = await places(page);
    for (const [id, place] of Object.entries(now)) {
      const moved = first[id] && place.map((x, i) => x - first[id][i]);
      assert(!moved?.some((x) => Math.abs(x) > 1), `${at}, ${name}: ${id} moved by ${moved}`);
    }
    assert.equal(await wide(page), 0, `${at}, ${name}: wider than the screen`);
    for (const id of decisions)
      assert((await bottom(page, id)) <= height, `${at}, ${name}: ${id} ends at ${await bottom(page, id)}`);
    if (play) assert.deepEqual(await reach(page), [], `${at}, ${name}`);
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
  await page.evaluate(() =>
    setInterval(() => {
      const fence = document.querySelector("#stay");
      if (fence.ariaPressed === "false" && document.querySelector("#death").hidden) fence.click();
    }, 200),
  );
  // The blow of a storm gives a short warning too. This one is of her body, and it points to the apple.
  await page.until("#feed.urge");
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
  // Not page.focus: it scrolls to the button, slowly, and the place kept below would be one on the way.
  await page.evaluate(() => document.querySelector("#mode").focus({ preventScroll: true }));
  const state = () =>
    page.evaluate(() => {
      const seen = (node) => node.checkVisibility({ visibilityProperty: true });
      const boxes = [...document.querySelectorAll("body *")]
        .filter((node) => seen(node) && !node.closest("#panel, #meadow-part") && node.tagName !== "SOURCE")
        .map((node) => {
          const { x, y, width, height } = node.getBoundingClientRect();
          return [node.tagName, node.id, x, y, width, height].join();
        });
      return JSON.stringify([
        scrollY,
        location.href,
        document.title,
        document.querySelector("#experiment").open,
        document.activeElement.id,
        document.querySelector("#mode").textContent,
        boxes,
      ]);
    });
  const age = () => page.textContent("#life");
  await page.press('[data-pace="0"]'); // so her age shows a life started over, or lived twice
  const [before, lived, steps] = [await state(), await age(), await page.evaluate(() => history.length)];
  const ways = {
    "its button": () => page.press("#mode"),
    Escape: () => page.keyboard.press("Escape"),
    "the browser's back": () => page.evaluate(() => history.back()),
  };
  for (const [way, leave] of Object.entries(ways)) {
    await page.keyboard.press("Enter");
    await page.run(300);
    assert.equal(await page.evaluate(() => document.documentElement.classList.contains("play")), true, way);
    const inside = await page.evaluate(() => {
      const seen = (selector) =>
        [...document.querySelectorAll(selector)].filter((node) => node.checkVisibility({ visibilityProperty: true }))
          .length;
      return {
        away: seen(".top a, .intro h1, .intro p, main *, footer *, .diary, .skip"),
        top: scrollY,
        focus: document.activeElement.id,
        label: document.querySelector("#mode").textContent,
        url: location.href,
        pictures: document.querySelectorAll("#world").length,
      };
    });
    assert(inside.top === 0, `${width}, ${way}: game mode starts at ${inside.top}`);
    assert.deepEqual(
      [inside.away, inside.top, inside.focus, inside.label, inside.url, inside.pictures],
      [0, 0, "mode", "Sair do modo jogo", `${base}pt-br/`, 1],
    );
    assert.equal(await age(), lived);
    // With the keyboard alone, nothing that was put away gets the focus.
    for (let i = 0; i < 12; i++) {
      await page.keyboard.press("Tab");
      assert(
        await page.evaluate(
          () => document.activeElement === document.body || Boolean(document.activeElement.closest("#panel, #mode")),
        ),
        "focus went to something hidden",
      );
    }
    await leave();
    await page.waitForFunction(() => !document.documentElement.classList.contains("play"));
    await page.run(300);
    assert.equal(await state(), before, `${way}: the page came back different`);
    assert.equal(await age(), lived, `${way}: her life changed`);
  }
  assert.equal(
    await page.evaluate(() => history.length),
    steps + 1,
    "it takes one step of the history, however often it is used",
  );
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
  assert.deepEqual(
    await page.evaluate(() => [scrollY, document.activeElement.id]),
    [90, "mode"],
    "a reload in game mode forgot the page",
  );
  await page.end();
}

/** With the keyboard, a page that ends in game mode is put away with the button that ended it. The focus goes on. */
async function hands() {
  const page = await open("pt-br/", { width: 1440, height: 900 });
  await page.run(2500);
  await page.dblclick("#mode");
  await page.run(300);
  assert.equal(
    await page.evaluate(() => document.documentElement.classList.contains("play")),
    true,
    "a double click goes in and stays in",
  );
  await page.press('[data-place="3"]');
  await page.focus('[data-pace="2"]');
  await page.until("#later");
  await page.run(300);
  assert.equal(
    await page.evaluate(() => document.activeElement.id),
    "page-title",
    "the question opened away from the focus",
  );
  await page.keyboard.press("Tab");
  assert.equal(
    await page.evaluate(() => document.activeElement.dataset.guess),
    "0",
    "the next stop is the first answer",
  );
  await page.focus("#later");
  await page.keyboard.press("Enter");
  await page.run(300);
  assert.equal(await page.isVisible("#notebook"), false);
  assert.equal(await page.evaluate(() => document.activeElement.id), "feed", "the focus was lost with the page");
  await page.end();
}

/** The question comes back with every storm. The way to help her stays under the finger, and "Why?" covers no control. */
async function again(width, height, play) {
  const at = `${width}x${height}${play ? " in game mode" : ""}`;
  const page = await open("pt-br/", { width, height, seed: 5 });
  await page.run(2500);
  if (play) await page.press("#mode");
  await page.press('[data-place="3"]');
  await page.press("#stay");
  await page.press('[data-pace="2"]');
  await page.until('[data-guess="2"]');
  const shelter = () =>
    page.evaluate(() => {
      const { x, y } = document.querySelector("#shelter").getBoundingClientRect();
      return [x, y + scrollY];
    });
  const first = await shelter();
  await page.focus('[data-guess="1"]');
  await page.press('[data-guess="1"]');
  const near = async (name) =>
    (await shelter()).forEach((x, i) =>
      assert(Math.abs(x - first[i]) <= 1, `${at}, ${name}: the shelter moved from ${first} to ${x}`),
    );
  await near("guessed");
  await page.until('[data-guess="2"]');
  await near("asked again");
  assert.match(await page.textContent("#page-text"), /^Outro golpe/, `${at}: nothing says why the question is back`);
  if (pictures) await page.screenshot({ path: join(pictures, `again-${width}x${height}${play ? "-play" : ""}.png`) });
  if (play) assert.deepEqual(await reach(page), [], `${at}, asked again`);
  await page.press('[data-guess="1"]');
  await page.press("#shelter");
  await page.until("#again");
  if (await page.isVisible("#why summary")) await page.press("#why summary");
  await page.run(300);
  if (play) assert.deepEqual(await reach(page), [], `${at}, "Why?" open`);
  await page.end();
}

/** Taken by hand, she is drawn there at once: she eats or is hurt there in the very next second. */
async function carried() {
  const page = await open("pt-br/", { width: 390, height: 844 });
  await page.run(2500);
  await page.press('[data-pace="0"]');
  await page.run(300);
  const picture = () => page.evaluate(() => document.querySelector("#world").toDataURL());
  for (const place of [3, 0, 2, 1]) {
    await page.press('[data-pace="1"]');
    await page.press(`[data-place="${place}"]`);
    await page.press('[data-pace="0"]');
    await page.run(50);
    const soon = await picture();
    await page.run(4000);
    assert.equal(await picture(), soon, `she was still on her way to ${place}`);
  }
  await page.end();
}

/** In a pause nothing runs: no frame is asked for, nothing is drawn and nothing is written. */
async function paused() {
  const page = await open("pt-br/", { width: 390, height: 844, fake: false });
  await page.waitForTimeout(2300);
  await page.press('[data-pace="0"]');
  await page.waitForTimeout(400);
  const work = await page.evaluate(async () => {
    const work = { frames: 0, writes: 0, drawings: 0 };
    const ask = requestAnimationFrame;
    globalThis.requestAnimationFrame = (what) => (what.name === "frame" && work.frames++, ask(what));
    new MutationObserver((list) => (work.writes += list.length)).observe(document.querySelector(".place"), {
      subtree: true,
      childList: true,
      characterData: true,
      attributes: true,
    });
    const pen = document.querySelector("#world").getContext("2d");
    const clear = pen.clearRect.bind(pen);
    pen.clearRect = (...box) => (work.drawings++, clear(...box));
    await new Promise((done) => setTimeout(done, 1500));
    return work;
  });
  assert.deepEqual(work, { frames: 0, writes: 0, drawings: 0 });
  await page.press("#feed");
  await page.waitForTimeout(100);
  await page.end();
}

/** The field of thousands lives in a worker of its own. If it can't start, the page hides it and says nothing. */
async function field(width, height, souls) {
  const page = await open("", { width, height, fake: false });
  await page.waitForSelector("html.meadow", { state: "attached", timeout: 20_000 });
  const there = await page.evaluate(() =>
    [...document.querySelectorAll("[data-count]")].reduce((sum, node) => sum + Number(node.textContent), 0),
  );
  assert.equal(there, souls, `${width}x${height}: souls in the four places of the field`);
  assert(await page.isVisible("#meadow"), `${width}x${height}: the field is hidden`);
  await page.end();
}

/** A cold load on a slow network and a slow phone: nothing on the screen jumps when the scene lights up. */
async function load(width, height) {
  const context = await browser.newContext({
    viewport: { width, height },
    hasTouch: width < 900,
    isMobile: width < 900,
  });
  const page = await context.newPage();
  const wire = await context.newCDPSession(page);
  await page.addInitScript(() => {
    globalThis.jumps = [];
    new PerformanceObserver((list) =>
      list.getEntries().forEach((entry) => entry.hadRecentInput || jumps.push(entry.value)),
    ).observe({ type: "layout-shift", buffered: true });
  });
  await wire.send("Network.enable");
  await wire.send("Network.emulateNetworkConditions", {
    offline: false,
    latency: 150,
    downloadThroughput: 2e5,
    uploadThroughput: 9e4,
  });
  await wire.send("Emulation.setCPUThrottlingRate", { rate: 4 });
  await page.goto(`${base}pt-br/`);
  await page.waitForSelector("html.alive", { timeout: 20_000 });
  await page.waitForTimeout(1200);
  const jump = (await page.evaluate(() => jumps)).reduce((sum, x) => sum + x, 0);
  assert(jump <= 0.02, `${width}x${height}: the page jumped by ${jump} as it loaded`);
  await context.close();
}

/** On the real clock: from a press to the page showing it on screen, and how often the picture changes as she walks. */
async function answers(width, height) {
  const page = await open("pt-br/", { width, height, fake: false });
  await page.waitForTimeout(2300);
  const { late, drawings, gap } = await page.evaluate(async () => {
    const late = [];
    const $ = (selector) => document.querySelector(selector);
    const pressed = (selector) => $(selector).getAttribute("aria-pressed");
    for (let i = 0; i < 48; i++) {
      const selector = ['[data-place="0"]', '[data-pace="2"]', "#calm", '[data-place="1"]', '[data-pace="1"]', "#stay"][
        i % 6
      ];
      const was = pressed(selector);
      const start = performance.now();
      $(selector).click();
      if (pressed(selector) === was) late.push(Infinity);
      else
        late.push(
          await new Promise((done) => requestAnimationFrame(() => setTimeout(() => done(performance.now() - start)))),
        );
      await new Promise((done) => setTimeout(done, 20 + ((i * 37) % 60)));
    }
    const pen = $("#world").getContext("2d");
    const clear = pen.clearRect.bind(pen);
    // She goes for a walk by herself. Its first second is counted at 5×.
    let drawn = [];
    pen.clearRect = (...box) => (drawn.push(performance.now()), clear(...box));
    if (pressed("#calm") === "false") $("#calm").click();
    if (pressed("#stay") === "true") $("#stay").click();
    $('[data-pace="2"]').click();
    const place = () => $('[data-place][aria-pressed="true"]').dataset.place;
    const from = place();
    for (let i = 0; i < 1000 && from === place(); i++) await new Promise((done) => setTimeout(done, 10));
    // From the tree to the flowers she takes 50 steps, less than a second. Count only while she is still on her way.
    const x = { 1: 38, 0: 88, 3: 142, 2: 208 }; // PLACE_X of world.js
    const span = 1000 * Math.min(1, (0.75 * Math.abs(x[place()] - x[from])) / 60);
    $('[data-pace="1"]').click();
    drawn = [];
    await new Promise((done) => setTimeout(done, span));
    const gap = Math.max(...drawn.slice(1).map((at, i) => at - drawn[i]));
    return { late: late.sort((a, b) => a - b), drawings: (drawn.length * 1000) / span, gap };
  });
  await page.end();
  return { worst: late.at(-1), median: late[late.length / 2], drawings, gap };
}

const sizes = [
  [320, 568],
  [390, 844],
  [390, 853],
  [768, 1024],
  [1024, 768],
  [1440, 853],
  [1440, 900],
];
/** Her question open at the brambles. */
async function asked(width, height, play, path = "pt-br/") {
  const page = await open(path, { width, height });
  await page.run(2500);
  if (play) await page.press("#mode");
  await page.press('[data-place="3"]');
  await page.press('[data-pace="2"]');
  await page.until('[data-guess="2"]');
  await page.run(300);
  return page;
}

/** On a screen lower than any phone in use the page scrolls: each control can still be brought up and pressed. */
async function low(width, height) {
  const page = await asked(width, height, true);
  const wrong = await page.evaluate(() =>
    [...document.querySelectorAll("button")]
      .filter((node) => node.checkVisibility({ visibilityProperty: true }))
      .filter((button) => {
        button.scrollIntoView({ block: "center" });
        const { left, top, right, bottom } = button.getBoundingClientRect();
        return ![0.1, 0.5, 0.9].every((part) =>
          button.contains(document.elementFromPoint((left + right) / 2, top + (bottom - top) * part)),
        );
      })
      .map((button) => button.id || JSON.stringify(button.dataset)),
  );
  assert.deepEqual(wrong, [], `${width}x${height}: covered`);
  await page.end();
}

/** Two quick taps on the shelter shelter her, and nothing else: "Skip" is not under the second one. */
async function twice(path, width, height, play) {
  const page = await asked(width, height, play, path);
  await page.locator("#shelter").scrollIntoViewIfNeeded();
  const { x, y, width: across, height: down } = await page.locator("#shelter").boundingBox();
  for (const part of [0.1, 0.5, 0.9]) {
    const [at, to] = [x + across * part, y + down / 2];
    if (part === 0.1) await page.mouse.dblclick(at, to);
    else await page.mouse.click(at, to);
  }
  await page.run(300);
  assert(
    await page.isVisible('[data-guess="2"]'),
    `${path} ${width}x${height}${play ? " in game mode" : ""}: a second tap on the shelter skipped the life`,
  );
  await page.end();
}

/** After a guess the shelter starts the count, and the fast-forward comes up where it was. A second tap doesn't start that too. */
async function hurried(width, height, play) {
  const at = `${width}x${height}${play ? " in game mode" : ""}`;
  const page = await asked(width, height, play);
  const fast = () => page.getAttribute('[data-pace="2"]', "aria-pressed");
  await page.press('[data-pace="1"]');
  await page.press('[data-guess="1"]');
  await page.locator("#shelter").scrollIntoViewIfNeeded();
  const { x, y, width: across, height: down } = await page.locator("#shelter").boundingBox();
  await page.press("#shelter");
  await page.run(50);
  for (const part of [0.1, 0.5, 0.9]) await page.mouse.click(x + across * part, y + down / 2);
  assert(await page.isVisible("#hasten"), `${at}: the count did not start`);
  assert.equal(await fast(), "false", `${at}: a second tap on the shelter went on to 30×`);
  await page.run(1000);
  await page.press("#hasten");
  assert.equal(await fast(), "true", `${at}: the fast-forward does not answer`);
  // The figures of the answer are in the font of the text: in the font of the titles 5 looks like 8.
  const fonts = await page.evaluate(() =>
    ["calm-time", "feeling"].map((id) => getComputedStyle(document.getElementById(id)).fontFamily),
  );
  assert(
    fonts.every((font) => !font.includes("Pixelify Sans")),
    `${at}: ${fonts}`,
  );
  await page.end();
}

/** A warning that her next blow can be the last is read aloud before anything else the same press changed. */
async function warned() {
  const page = await open("pt-br/", { width: 390, height: 844 });
  await page.run(2500);
  for (const selector of ['[data-pace="0"]', "#stay", "#hurt", "#hurt", "#mode", '[data-place="2"]'])
    await page.press(selector);
  const [said, shown] = await page.evaluate(() =>
    ["said", "alarm"].map((id) => document.getElementById(id).textContent),
  );
  assert.match(shown, /pode matá-la/);
  assert.match(said, /^O prazer dela caiu/, `the warning is not read: ${said}`);
  await page.end();
}

const visits = sizes.flatMap(([width, height]) => [false, true].map((play) => ["pt-br/", width, height, play]));
visits.push(
  ["pt-br/", 360, 640, false],
  ["pt-br/", 375, 667, false],
  ["pt-br/", 360, 720, false],
  ["pt-br/", 360, 640, true],
  ...["pt-br/", "", "zh-cn/"].flatMap((lang) => [
    [lang, 568, 320, false],
    [lang, 667, 375, false],
    [lang, 844, 390, false],
    [lang, 932, 430, false],
  ]),
  ["", 320, 568, false],
  ["zh-cn/", 320, 568, false],
  ["", 568, 320, true],
  ["pt-br/", 568, 320, true],
  ["zh-cn/", 667, 375, true],
  ["pt-br/", 820, 1180, true],
  ["pt-br/", 1180, 820, true],
  ...["pt-br/", "", "zh-cn/"].flatMap((lang) => [
    [lang, 844, 390, true],
    ...(lang === "pt-br/" ? [] : [[lang, 320, 568, true]]),
  ]),
  ["", 390, 844, false],
  ["zh-cn/", 390, 844, false],
  ["", 1440, 900, true],
  ["pt-br/", 360, 740, true],
);
try {
  // The clock first, with nothing else running.
  for (const [width, height] of [
    [390, 844],
    [1440, 900],
  ]) {
    // A busy machine loses frames of its own, so a bad one gets two more tries.
    let measured = await answers(width, height);
    for (let i = 0; i < 2 && (measured.worst >= 50 || measured.drawings < 55 || measured.gap > 50); i++)
      measured = await answers(width, height);
    const { worst, median, drawings, gap } = measured;
    assert(worst < 50, `${width}: a control took ${worst} ms`);
    assert(drawings >= 55 && gap <= 50, `${width}: ${drawings} drawings in a second, one ${gap} ms after the other`);
    ok(
      `${width}x${height}: controls answer in ${median.toFixed(0)} ms, ${worst.toFixed(0)} at worst; ${drawings.toFixed(0)} drawings a second as she walks, never more than ${gap.toFixed(0)} ms apart`,
    );
  }
  await paused();
  ok("in a pause no frame is asked for, nothing is drawn and nothing is written");
  await Promise.all([load(390, 844), load(844, 390), load(568, 320), load(320, 568), load(1440, 900)]);
  ok("a slow load moves nothing on the screen");
  await Promise.all([field(390, 844, 500), field(1440, 900, 2000)]);
  ok("the field of thousands starts, with everyone in one of the four places");
  const jobs = [
    ...visits.map((job) => () => visit(...job)),
    ...[
      [320, 568],
      [390, 844],
      [844, 390],
      [1440, 900],
    ].map(
      ([w, h]) =>
        () =>
          mode(w, h),
    ),
    () => mode(390, 844, { reducedMotion: "reduce" }),
    hands,
    carried,
    warned,
    ...[
      [320, 480],
      [568, 264],
      [844, 270],
    ].map((job) => () => low(...job)),
    ...["pt-br/", "", "zh-cn/"].flatMap((lang) =>
      [
        [320, 568, true],
        [390, 844, true],
        [390, 844, false],
        [568, 320, true],
        [1440, 900, false],
      ].map((job) => () => twice(lang, ...job)),
    ),
    ...[
      [320, 568, true],
      [568, 320, true],
      [568, 320, false],
      [390, 844, false],
    ].map((job) => () => hurried(...job)),
    ...[
      [844, 390, false],
      [320, 568, false],
      [1440, 853, false],
      [390, 844, false],
      [390, 844, true],
      [320, 568, true],
      [844, 390, true],
      [568, 320, true],
      [360, 640, false],
      [1024, 768, true],
    ].map((job) => () => again(...job)),
  ];
  const failures = [];
  await Promise.all(
    Array.from({ length: 8 }, async () => {
      while (jobs.length)
        await jobs
          .shift()()
          .catch((error) => failures.push(error.message.split("\n").slice(0, 12).join("\n")));
    }),
  );
  failures.forEach((failure) => console.log(`NOT ok  ${failure}`));
  assert.equal(failures.length, 0, `${failures.length} failures`);
  ok(`${visits.length} visits: no control moves, every decision is on the first screen, nothing wider than the screen`);
  ok("in game mode every control is on the screen, uncovered and 44 px wide or more, and the page never covers her");
  ok("the shelter stays put when a storm asks again; taken by hand, she is there at once");
  ok(
    "a second tap on the shelter skips nothing and hurries nothing, a lower screen scrolls and covers nothing, and the last warning is read first",
  );
  ok("game mode comes and goes by button, Escape, back, forward and reload, and gives the page back as it was");
} finally {
  await browser.close();
  server.close();
}
