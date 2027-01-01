// The valley in the built site, under /viva/ as on GitHub Pages: nothing is missing, it plays in the three sizes of picture,
// a game is kept and it opens without a connection. Needs playwright-core, which is not a dependency of this repository:
//   PLAYWRIGHT=/path/to/playwright-core/index.mjs node site/test/valley-page.mjs <built site> [folder for pictures]
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { extname, join, normalize } from "node:path";

const [dist, pictures] = process.argv.slice(2);
const { chromium } = await import(process.env.PLAYWRIGHT ?? "playwright-core");
const TYPES = {
  ".html": "text/html",
  ".js": "text/javascript",
  ".css": "text/css",
  ".png": "image/png",
  ".ogg": "audio/ogg",
  ".woff2": "font/woff2",
  ".webmanifest": "application/manifest+json",
};
const missing = [];
const MADE = new Date().toUTCString();
const server = createServer(async ({ url }, answer) => {
  const { pathname } = new URL(url, "http://x");
  try {
    assert(pathname.startsWith("/viva/"), "nothing outside /viva/ exists");
    let path = normalize(decodeURIComponent(pathname.slice("/viva".length)));
    if (path.endsWith("/")) path += "index.html";
    const body = await readFile(join(dist, path));
    const type = TYPES[extname(path)] ?? "text/plain";
    answer.writeHead(200, { "content-type": type, "content-length": body.length, "last-modified": MADE }).end(body);
  } catch {
    missing.push(pathname);
    answer.writeHead(404).end();
  }
});
await new Promise((done) => server.listen(0, "127.0.0.1", done));
const base = `http://127.0.0.1:${server.address().port}/viva/`;
const browser = await chromium.launch({
  executablePath: process.env.CHROME ?? "/usr/bin/google-chrome-stable",
  args: ["--use-angle=gl", "--ignore-gpu-blocklist"],
});
const PHONE = { hasTouch: true, isMobile: true, deviceScaleFactor: 2 };

async function open(options, quality) {
  const context = await browser.newContext({ viewport: { width: 1280, height: 800 }, ...options });
  const page = await context.newPage();
  page.errors = [];
  page.on("pageerror", (error) => page.errors.push(String(error)));
  page.on("console", (line) => line.type() === "error" && page.errors.push(line.text()));
  page.on("request", (request) => {
    const url = request.url();
    if (!/^(data|blob):/.test(url) && !url.startsWith(base)) page.errors.push(`outside: ${url}`);
  });
  await page.addInitScript((quality) => {
    if (location.protocol === "about:") return;
    localStorage.setItem("valley-genesis", "yes"); // the film of the beginning was seen
    if (quality) localStorage.setItem("valley-quality", quality);
  }, quality);
  return page;
}
const visit = async (page) => {
  await page.goto(`${base}valley/`);
  await page.waitForFunction(() => window.valley && !document.getElementById("start").disabled, null, {
    timeout: 40_000,
  });
};
const now = (page) => page.evaluate(() => window.valley.mine.state.now);

await Promise.all(
  [
    ["computer", {}],
    ["computer-2x", {}, "2"],
    ["computer-3x", {}, "3"],
    ["phone", { viewport: { width: 390, height: 844 }, ...PHONE }],
    ["phone-sideways", { viewport: { width: 844, height: 390 }, ...PHONE }],
  ].map(async ([name, options, quality]) => {
    const page = await open(options, quality);
    await visit(page);
    await page.click("#start");
    await page.waitForTimeout(4000);
    const at = await now(page);
    assert(at > 0, `${name}: time goes by`);
    if (pictures) await page.screenshot({ path: join(pictures, `public-${name}.png`) });
    // The page writes the game as it closes.
    await page.goto("about:blank");
    await visit(page);
    await page.click("#resume");
    assert((await now(page)) >= at, `${name}: the game is still there`);
    assert.deepEqual(page.errors, [], name);
    console.log(`ok  ${name}: it plays, and the game is there after closing`);
    await page.context().close();
  }),
);

const page = await open({ viewport: { width: 390, height: 844 }, ...PHONE });
await visit(page);
await page.evaluate(async () => (await import("./device.js")).offline(true)); // by itself only over https
// waitForFunction does not wait for a promise, so this asks again until the whole copy is there.
const kept = () =>
  page.evaluate(async () => {
    for (const name of await caches.keys())
      if (await (await caches.open(name)).match("/viva-valley-whole")) return true;
    return false;
  });
const patience = Date.now() + 40_000;
while (!(await kept())) {
  assert(Date.now() < patience, "the valley is kept for later");
  await page.waitForTimeout(500);
}
server.close();
server.closeAllConnections();
await visit(page);
await page.click((await page.isVisible("#resume")) ? "#resume" : "#start");
await page.waitForTimeout(2000);
assert((await now(page)) > 0);
console.log("ok  it opens and plays without a connection");
assert.deepEqual(missing, []);
console.log("ok  no file is missing");
await browser.close();
