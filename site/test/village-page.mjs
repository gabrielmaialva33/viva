// The playable village in a real browser. Needs playwright-core, which is not a dependency of this repository, and the
// folder that site/village/build.sh makes:
//   PLAYWRIGHT=/path/to/playwright-core/index.mjs node site/test/village-page.mjs build/village [folder for pictures]
import assert from "node:assert/strict";
import { join } from "node:path";

const [built, pictures] = process.argv.slice(2);
const { chromium } = await import(process.env.PLAYWRIGHT ?? "playwright-core");
const browser = await chromium.launch({ executablePath: process.env.CHROME });
const BASE = "https://village.test/";
const ok = (what) => console.log(`ok  ${what}`);

/** A page served from the folder itself. `missing`: a file that fails to load. `letters`: the text size of the browser. */
async function open(path, { width = 390, height = 844, missing, letters } = {}) {
  const phone = width < 720;
  const context = await browser.newContext({ viewport: { width, height }, hasTouch: phone, isMobile: phone });
  await context.route("**/*", (route) => {
    const file = new URL(route.request().url()).pathname.slice(1);
    return file === missing || file === "favicon.ico" ? route.abort() : route.fulfill({ path: join(built, file) });
  });
  const page = await context.newPage();
  page.setDefaultTimeout(10_000);
  page.errors = [];
  page.on("pageerror", (error) => page.errors.push(String(error)));
  page.devtools = await context.newCDPSession(page);
  if (letters) await page.devtools.send("Page.setFontSizes", { fontSizes: { standard: letters, fixed: letters } });
  await page.goto(BASE + path);
  await page.locator(missing ? "#retry" : "#match").waitFor();
  return page;
}
const text = (page, selector) => page.locator(selector).textContent();
const picture = (page, name) => pictures && page.screenshot({ path: join(pictures, `${name}.png`), fullPage: true });
const wide = (page) => page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
const focused = (page) => page.evaluate(() => document.activeElement.id || document.activeElement.tagName);
/** Where the bar ends and every row begins, on the page and not on the screen. */
const places = (page) =>
  page.evaluate(() => [
    document.querySelector("#bar").offsetHeight,
    ...[...document.querySelectorAll("#folk li")].slice(0, 8).map((row) => row.offsetTop),
  ]);
/** Lines whose words need more room than they have, so they lie over the next one. */
const spilled = (page) =>
  page.evaluate(() =>
    [...document.querySelectorAll(".room > span")]
      .filter((words) => words.scrollHeight > words.parentElement.clientHeight + 1)
      .map((words) => words.textContent),
  );
/** Jump, and wait until the page is paused again or the match is over. */
async function jump(page) {
  // Playwright scrolls the page when it has to insist on a button, and here the scroll is measured.
  await page.locator("#skip[aria-disabled=false]").waitFor();
  await page.locator("#skip").click();
  await page.waitForFunction(
    () => document.querySelector("#match").hidden || document.querySelector("#pause").textContent === "Continuar",
  );
}
const ABLE = '#folk button[aria-disabled=false][aria-label^="Levar"]';
/** Whoever can go, goes. */
async function send(page) {
  while (await page.locator(ABLE).count()) await page.locator(ABLE).first().click();
}

const TESTS = [
  async function orders() {
    const page = await open("village/play.html?seed=7");
    assert.equal(await page.locator("#folk li").count(), 8, "four of the twelve come later");
    assert.ok((await wide(page)) <= 0, "nothing is wider than the phone");
    const before = await text(page, "#time");
    await page.waitForTimeout(600);
    assert.equal(await text(page, "#time"), before, "it waits for the player");
    await picture(page, "start");
    ok("it starts paused, and fits on a phone");

    const label = await page.locator(ABLE).first().getAttribute("aria-label");
    const row = page.locator("#folk li", { hasText: label.split(": ")[1] });
    const at = await places(page);
    await row.locator("button").dblclick();
    assert.deepEqual(await places(page), at, "no button moves");
    assert.match(await row.textContent(), /Indo para/);
    assert.match(await text(page, "#shelters"), /2 de 3/, "a double tap is one order");
    assert.match(await text(page, "#said"), /espere chegar/);
    ok("a double tap is one order, and the page says why the second did nothing");

    await page.locator("#pause").click();
    await page.waitForFunction((was) => document.querySelector("#time").textContent !== was, before);
    await page.locator("#pause").click();
    const paused = await text(page, "#time");
    await page.waitForTimeout(400);
    assert.equal(await text(page, "#time"), paused);
    ok("the clock runs and stops");

    const hide = (hidden) =>
      page.evaluate((value) => {
        Object.defineProperty(document, "hidden", { configurable: true, value });
        document.dispatchEvent(new Event("visibilitychange"));
      }, hidden);
    await page.locator("#pause").click();
    await hide(true);
    assert.equal(await text(page, "#pause"), "Continuar");
    await hide(false);
    assert.equal(await text(page, "#pause"), "Continuar", "it does not run by itself when the player comes back");
    const left = await page.evaluate(() => {
      document.querySelector("#skip").click();
      Object.defineProperty(document, "hidden", { configurable: true, value: true });
      document.dispatchEvent(new Event("visibilitychange"));
      return document.querySelector("#time").textContent;
    });
    await page.waitForTimeout(300);
    assert.equal(await text(page, "#time"), left, "a jump stops too");
    await hide(false);
    ok("leaving the page pauses the match, even in the middle of a jump");
    assert.deepEqual(page.errors, []);
  },

  async function jumps() {
    const page = await open("village/play.html?seed=11");
    // The second tap of a double tap comes when the jump is already over, on "Pular" or on what was "Pausar".
    for (const second of ["#skip", "#pause"]) {
      await page.locator("#skip").click();
      const landed = await page.evaluate(async (again) => {
        while (document.querySelector("#pause").textContent !== "Continuar") await new Promise(requestAnimationFrame);
        document.querySelector(again).click();
        return document.querySelector("#time").textContent;
      }, second);
      await page.waitForTimeout(400);
      assert.equal(await text(page, "#pause"), "Continuar");
      assert.equal(await text(page, "#time"), landed, `a late tap on ${second} does nothing`);
    }
    const before = await text(page, "#time");
    await jump(page);
    assert.notEqual(await text(page, "#time"), before, "and half a second later the button answers again");
    ok("a double tap never jumps over a choice");
  },

  async function healing() {
    const page = await open("village/play.html?seed=7");
    const button = page.locator(ABLE).first();
    const label = await button.getAttribute("aria-label");
    const mine = page.locator("#folk li", { hasText: label.split(": ")[1] }).locator("button");
    await mine.click();
    const at = await places(page);
    await page.evaluate(() => scrollTo(0, document.body.scrollHeight));
    const scrolled = await page.evaluate(() => scrollY);
    assert.ok(scrolled > 100);
    for (let count = 0; await mine.isVisible(); count++) {
      assert.ok(count < 60, "they heal");
      assert.deepEqual(await places(page), at);
      await jump(page);
    }
    assert.equal(
      await page.evaluate(() => document.activeElement.closest("li") !== null || document.activeElement.id),
      "skip",
    );
    assert.deepEqual(await places(page), at, "the rows stay where they are when someone heals");
    assert.equal(await page.evaluate(() => scrollY), scrolled, "and the page does not scroll by itself");
    ok("when someone heals, nothing moves");
  },

  async function focus() {
    const page = await open("village/play.html?seed=7");
    const button = page.locator(ABLE).first();
    const label = await button.getAttribute("aria-label");
    const mine = page.locator("#folk li", { hasText: label.split(": ")[1] }).locator("button");
    await mine.click();
    await page.evaluate(() => scrollTo(0, document.body.scrollHeight));
    const scrolled = await page.evaluate(() => scrollY);
    // The clock runs with the focus on that button: here the jump is asked for without taking it away.
    for (let count = 0; await mine.isVisible(); count++) {
      assert.ok(count < 60, "they heal");
      await page.locator("#skip[aria-disabled=false]").waitFor();
      await page.evaluate(() => document.querySelector("#skip").dispatchEvent(new MouseEvent("click")));
      await page.waitForFunction(() => document.querySelector("#pause").textContent === "Continuar");
    }
    assert.equal(await focused(page), "LI", "the row takes the focus of its button");
    assert.equal(await page.evaluate(() => scrollY), scrolled, "without scrolling to it");

    const desk = await open("village/play.html?seed=7", { width: 1280, height: 500 });
    await desk.locator("#folk button").last().focus();
    for (let row = 0; row < 7; row++) {
      await desk.keyboard.press("Shift+Tab");
      const gap = await desk.evaluate(
        () =>
          document.activeElement.getBoundingClientRect().top -
          document.querySelector("#bar").getBoundingClientRect().bottom,
      );
      assert.ok(gap >= 0, `the bar covers ${Math.round(-gap)} px of the button with the focus`);
    }
    ok("the focus is never lost, nor under the bar");
  },

  async function widths() {
    for (const width of [320, 344, 360, 375, 390, 412, 600, 800]) {
      const page = await open("village/play.html?seed=7", { width });
      const at = await places(page);
      await page.locator("#pause").click();
      assert.equal(await text(page, "#pause"), "Pausar");
      assert.deepEqual(await places(page), at, `the buttons move on a screen of ${width} px`);
      await page.locator("#pause").click();
      for (let count = 0; count < 5; count++) {
        await send(page);
        assert.deepEqual(await spilled(page), [], `words over words on a screen of ${width} px`);
        await jump(page);
      }
      assert.ok((await wide(page)) <= 0);
      await page.context().close();
    }
    ok("the bar keeps its size on every phone");
  },

  async function letters() {
    for (const [width, size] of [
      [360, 24],
      [390, 32],
    ]) {
      const page = await open("village/play.html?seed=7", { width, height: 740, letters: size });
      assert.equal(await page.evaluate(() => getComputedStyle(document.body).fontSize), `${size}px`);
      for (let count = 0; count < 4; count++) {
        await send(page);
        const over = await page.evaluate(() => {
          const box = (node) => {
            const range = document.createRange();
            range.selectNodeContents(node);
            return range.getBoundingClientRect();
          };
          const rows = [...document.querySelectorAll("#folk li")].filter((row) => {
            const button = row.querySelector("button").getBoundingClientRect();
            return [...row.querySelectorAll("p")].some((words) => box(words).bottom > button.top + 1);
          });
          const [words, buttons] = ["#bar > p", "#bar .buttons"].map((part) => document.querySelector(part));
          if (box(words).bottom > buttons.getBoundingClientRect().top + 1) rows.push(words);
          return rows.map((row) => row.textContent);
        });
        assert.deepEqual(await spilled(page), []);
        assert.deepEqual(over, [], `text of ${size} px runs over the buttons`);
        await jump(page);
      }
      assert.ok((await wide(page)) <= 0);
      const bar = await page.evaluate(() => [getComputedStyle(document.querySelector("#bar")).position]);
      assert.deepEqual(bar, ["static"], "a bar this tall does not follow the scroll");
      await picture(page, `letters-${size}`);
    }
    ok("large text pushes the buttons instead of covering them");
  },

  async function match() {
    const page = await open("village/play.html?seed=7");
    for (let count = 0; await page.locator("#match").isVisible(); count++) {
      assert.ok(count < 80, "the match ends");
      await send(page);
      assert.deepEqual(await spilled(page), []);
      if (count === 3) await picture(page, "middle");
      await jump(page);
    }
    assert.match(await text(page, "#score"), /^\d+ de 16 vidas terminaram em paz$/);
    assert.equal(await page.locator("#lives li").count(), 12, "one story for each family");
    assert.equal(await page.locator("#lives strong").count(), 16, "with every life in it");
    assert.match(await text(page, "#total"), /^Sem você, seriam 0\./);
    assert.equal(await focused(page), "score");
    assert.ok((await wide(page)) <= 0);
    await picture(page, "end");
    ok("a whole match can be played with the buttons, and every life is told");

    await page.locator("#copy").click();
    await page.waitForFunction(() => document.querySelector("#copied").textContent !== "");
    await page.locator("#same").click();
    await page.locator("#match").waitFor();
    assert.match(await text(page, "#time"), /^0:00/);
    assert.equal(await page.locator("#folk li").count(), 8);
    assert.equal(await focused(page), "pause");
    ok("the record can be copied, and the same village opens again");
    assert.deepEqual(page.errors, []);
  },

  async function missing() {
    for (const file of ["assets/soul.js", "assets/village/story.js", "village/play.js"]) {
      const page = await open("village/play.html", { missing: file });
      assert.match(await text(page, "main"), /não carregou/);
      assert.equal(await page.locator("#wait").isVisible(), false);
      await page.context().close();
    }
    ok("if any file does not load, the page says so and offers another try");
  },
];

const results = await Promise.allSettled(TESTS.map((test) => test()));
for (const [i, { reason }] of results.entries())
  if (reason) console.error(`\nFAILED  ${TESTS[i].name}:`, reason.message);

// Alone, because it measures time. A seed that is not one opens another village, and a phone six times slower than this
// computer still answers.
{
  const page = await open("village/play.html?seed=-3");
  await page.devtools.send("Emulation.setCPUThrottlingRate", { rate: 6 });
  await page.evaluate(() => {
    let last = performance.now();
    window.longest = 0;
    requestAnimationFrame(function watch(now) {
      window.longest = Math.max(window.longest, now - last);
      last = now;
      requestAnimationFrame(watch);
    });
  });
  await jump(page);
  const longest = await page.evaluate(() => window.longest);
  assert.ok(longest < 200, `the page stops for ${Math.round(longest)} ms`);
  assert.deepEqual(page.errors, []);
  ok("a jump does not freeze a slow phone");
}

await browser.close();
if (results.some(({ reason }) => reason)) process.exitCode = 1;
