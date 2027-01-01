// The playable village in a real browser: a whole match with the buttons, on a phone. Needs playwright-core, which is not
// a dependency of this repository, and the folder that site/village/build.sh makes:
//   PLAYWRIGHT=/path/to/playwright-core/index.mjs node site/test/village-page.mjs build/village [folder for pictures]
import assert from "node:assert/strict";
import { join } from "node:path";

const [built, pictures] = process.argv.slice(2);
const { chromium } = await import(process.env.PLAYWRIGHT ?? "playwright-core");
const browser = await chromium.launch({ executablePath: process.env.CHROME });
const BASE = "https://village.test/";
const ok = (what) => console.log(`ok  ${what}`);

/** A page served from the folder itself. `missing`: a file that fails to load. */
async function open(path, { width = 390, height = 844, missing } = {}) {
  const context = await browser.newContext({
    viewport: { width, height },
    hasTouch: width < 720,
    isMobile: width < 720,
  });
  await context.route("**/*", (route) => {
    const file = new URL(route.request().url()).pathname.slice(1);
    return file === missing || file === "favicon.ico" ? route.abort() : route.fulfill({ path: join(built, file) });
  });
  const page = await context.newPage();
  page.setDefaultTimeout(10_000);
  page.errors = [];
  page.on("pageerror", (error) => page.errors.push(String(error)));
  await page.goto(BASE + path);
  return page;
}
const text = (page, selector) => page.locator(selector).textContent();
const picture = (page, name) => pictures && page.screenshot({ path: join(pictures, `${name}.png`), fullPage: true });
const wide = (page) => page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
/** Wait for a jump to end: the page is paused again, or the match is over. */
const landed = (page) =>
  page.waitForFunction(
    () => document.querySelector("#match").hidden || document.querySelector("#pause").textContent === "Continuar",
  );

{
  const page = await open("village/play.html?seed=7");
  await page.locator("#match").waitFor();
  assert.equal(await page.locator("#folk li").count(), 8, "four of the twelve come later");
  assert.ok((await wide(page)) <= 0, "nothing is wider than the phone");
  const before = await text(page, "#time");
  await page.waitForTimeout(600);
  assert.equal(await text(page, "#time"), before, "it waits for the player");
  await picture(page, "start");
  ok("it starts paused, and fits on a phone");

  const first = page.locator("#folk button[aria-disabled=false]").first();
  const label = await first.getAttribute("aria-label");
  const called = label.split(": ")[1];
  const row = page.locator("#folk li", { hasText: called });
  const button = row.locator("button");
  const last = page.locator("#folk button").last();
  const spot = [await button.boundingBox(), await last.boundingBox()];
  await button.dblclick();
  assert.deepEqual([await button.boundingBox(), await last.boundingBox()], spot, "no button moves");
  assert.match(await row.textContent(), /Indo para/);
  assert.match(await text(page, "#shelters"), /2 de 3/, "a double tap is one order");
  assert.match(await text(page, "#said"), /espere chegar/);
  ok("a double tap is one order, and the page says why the second did nothing");

  await page.locator("#pause").click();
  await page.waitForFunction((was) => document.querySelector("#time").textContent !== was, before);
  assert.ok(await button.evaluate((element) => element.isConnected), "the rows stay, and only their words change");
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

  // Whoever has the focus keeps it, or hands it to their row, when their button goes away.
  await button.focus();
  for (let jumps = 0; (await button.isVisible()) && jumps < 60; jumps++) {
    await page.evaluate(() => document.querySelector("#skip").dispatchEvent(new MouseEvent("click")));
    await landed(page);
  }
  assert.equal(await page.evaluate(() => document.activeElement.closest("li") !== null), true);
  ok("the focus is not lost when a button goes away");

  // The rest of the match, as someone in a hurry: whoever can go, goes.
  const able = page.locator('#folk button[aria-disabled=false][aria-label^="Levar"]');
  for (let jumps = 0; await page.locator("#match").isVisible(); jumps++) {
    assert.ok(jumps < 80, "the match ends");
    while (await able.count()) await able.first().click();
    if (jumps === 3) await picture(page, "middle");
    await page.locator("#skip").click();
    await landed(page);
  }
  assert.match(await text(page, "#score"), /^\d+ de 16 vidas terminaram em paz$/);
  assert.equal(await page.locator("#lives li").count(), 16);
  assert.equal(await page.evaluate(() => document.activeElement.id), "score");
  assert.ok((await wide(page)) <= 0);
  await picture(page, "end");
  ok("a whole match can be played with the buttons, and every life is told");

  await page.locator("#copy").click();
  await page.waitForFunction(() => document.querySelector("#copied").textContent !== "");
  await page.locator("#same").click();
  await page.locator("#match").waitFor();
  assert.match(await text(page, "#time"), /^0:00/);
  assert.equal(await page.locator("#folk li").count(), 8);
  ok("the record can be copied, and the same village opens again");
  assert.deepEqual(page.errors, []);
}

{
  // A seed that is not one opens another village, and a phone six times slower than this computer still answers.
  const page = await open("village/play.html?seed=-3");
  await page.locator("#match").waitFor();
  const phone = await page.context().newCDPSession(page);
  await phone.send("Emulation.setCPUThrottlingRate", { rate: 6 });
  await page.evaluate(() => {
    let last = performance.now();
    window.longest = 0;
    requestAnimationFrame(function watch(now) {
      window.longest = Math.max(window.longest, now - last);
      last = now;
      requestAnimationFrame(watch);
    });
  });
  await page.locator("#skip").click();
  await landed(page);
  const longest = await page.evaluate(() => window.longest);
  assert.ok(longest < 200, `the page stops for ${Math.round(longest)} ms`);
  assert.deepEqual(page.errors, []);
  ok("a jump does not freeze a slow phone");
}

{
  const page = await open("village/play.html", { missing: "assets/soul.js" });
  await page.locator("#retry").waitFor();
  assert.match(await text(page, "#wait-text"), /não carregou/);
  ok("if the soul does not load, the page says so and offers another try");
}

await browser.close();
