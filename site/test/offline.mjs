// The valley without a connection: the worker of the site with a small browser and a small server made here. What the rest of
// the site asks of it is in worker.mjs. node --test site/test/offline.mjs
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { beforeEach, test } from "node:test";

const source = await readFile(new URL("../sw.js", import.meta.url), "utf8");
const SITE = "https://example.test";
const PAGE = `${SITE}/viva/valley/`;
const FILES = ["play.js", "stage.js", "art.png"].map((name) => PAGE + name);
const DAY = 86_400_000;
const dayOf = (version) => version * DAY;

/** The server: `version` of everything, and what is broken. */
let server;
let shelves;
let seen;
beforeEach(() => {
  server = { version: 1, online: true, gone: new Set(), slow: false, asked: 0, each: () => {} };
  shelves = new Map();
  seen = new Map();
});
async function network(request, { cache } = {}) {
  const url = request.url ?? request;
  server.asked += 1;
  server.each(url);
  if (server.slow) return new Promise(() => {});
  if (!server.online) throw new TypeError("no connection");
  const status = server.gone.has(url) ? 404 : 200;
  const headers = { "last-modified": new Date(dayOf(server.version)).toUTCString() };
  const response = new Response(`${url.split("/").pop()} ${server.version}`, { status, headers });
  if (url.startsWith(PAGE)) assert.equal(cache, "no-cache", url);
  return response;
}
const caches = {
  async open(name) {
    if (!shelves.has(name)) shelves.set(name, new Map());
    const shelf = shelves.get(name);
    const key = (request) => request.url ?? request;
    return {
      match: async (request, { ignoreSearch } = {}) => {
        const url = ignoreSearch ? key(request).split("?")[0] : key(request);
        return shelf.get(url)?.clone();
      },
      put: async (request, response) => void shelf.set(key(request), response),
    };
  },
  keys: async () => [...shelves.keys()],
  delete: async (name) => shelves.delete(name),
};
/** The worker, as it is when the browser wakes it up: it remembers nothing but the shelves. */
function wake({ hurry = false } = {}) {
  const heard = {};
  const self = {
    addEventListener: (name, run) => (heard[name] = run),
    clients: { get: async (id) => seen.get(id) },
  };
  const clock = hurry ? (run, _, ...given) => setTimeout(run, 5, ...given) : setTimeout;
  new Function("self", "caches", "fetch", "console", "setTimeout", source)(self, caches, network, { warn() {} }, clock);
  const ask = async (event) => {
    let answer;
    heard.fetch({ waitUntil() {}, respondWith: (given) => (answer = given), ...event });
    return answer;
  };
  let ids = 0;
  return {
    async open(url = `${PAGE}?seed=7`) {
      const id = `${++ids} ${Math.random()}`;
      const response = await ask({
        request: { url, method: "GET", mode: "navigate" },
        clientId: "",
        resultingClientId: id,
      });
      seen.set(id, { url });
      return { id, text: await response.text() };
    },
    async file(id, url) {
      const response = await ask({ request: { url, method: "GET", mode: "cors" }, clientId: id });
      return response.type === "error" ? "missing" : response.text();
    },
    async keep(files = FILES, made = dayOf(server.version)) {
      let done;
      heard.message({ data: { keep: { page: PAGE, made, files } }, waitUntil: (work) => (done = work) });
      await done;
    },
  };
}
const sets = () => [...shelves.keys()].filter((name) => name.startsWith("viva-valley"));

test("after one visit the valley opens without a connection, for any seed", async () => {
  await wake().keep();
  server.online = false;
  const worker = wake();
  const { id, text } = await worker.open();
  assert.equal(text, " 1");
  for (const url of FILES) assert.equal(await worker.file(id, url), `${url.split("/").pop()} 1`);
  assert.equal(await worker.file(id, `${PAGE}2x/art.png`), "missing");
});

test("with a connection the network wins", async () => {
  await wake().keep();
  server.version = 2;
  const worker = wake();
  const { id, text } = await worker.open();
  assert.equal(text, "?seed=7 2");
  assert.equal(await worker.file(id, FILES[0]), "play.js 2");
});

test("a visit never mixes two versions", async () => {
  await wake().keep();
  // It opened with the new one, and then the connection fell: nothing is better than an old file.
  server.version = 2;
  const worker = wake();
  const online = await worker.open();
  server.online = false;
  await assert.rejects(worker.file(online.id, FILES[0]));
  // It opened without a connection, and then the connection came back.
  const offline = await worker.open();
  server.online = true;
  assert.equal(await worker.file(offline.id, FILES[0]), "play.js 1");
  // With the same version, the set can help a weak connection.
  server.version = 1;
  const weak = await worker.open();
  server.online = false;
  assert.equal(await worker.file(weak.id, FILES[1]), "stage.js 1");
});

test("a new version takes the place of the old one, whole, and the old files go", async () => {
  await wake().keep();
  server.version = 2;
  await wake().keep();
  assert.equal(sets().length, 1);
  server.online = false;
  const worker = wake();
  const { id } = await worker.open();
  assert.equal(await worker.file(id, FILES[2]), "art.png 2");
});

test("what is not whole is not kept, and the old set stays", async () => {
  await wake().keep();
  const before = sets();
  server.version = 2;
  server.gone.add(FILES[1]);
  await wake().keep();
  server.gone.clear();
  // Published again while it was being kept.
  let count = 0;
  server.each = () => (server.version = ++count > 3 ? 3 : 2);
  await wake().keep(FILES, dayOf(2));
  server.each = () => {};
  // And a page that is older than the site keeps nothing.
  await wake().keep(FILES, dayOf(1));
  assert.deepEqual(sets(), before);
  // A worker that was stopped in the middle left a set that says nothing.
  (await caches.open("viva-valley 9999999999999")).put(PAGE, new Response("half"));
  server.online = false;
  const worker = wake();
  assert.equal((await worker.open()).text, " 1");
  server.online = true;
  server.version = 4;
  await wake().keep();
  assert.equal(sets().length, 1);
});

test("the same version only gets what is new, as the files of another quality", async () => {
  await wake().keep();
  const asked = server.asked;
  await wake().keep();
  assert.equal(server.asked, asked + 1);
  await wake().keep([...FILES, `${PAGE}2x/art.png`]);
  assert.equal(sets().length, 1);
  server.online = false;
  const worker = wake();
  const { id } = await worker.open();
  assert.equal(await worker.file(id, `${PAGE}2x/art.png`), "art.png 1");
  assert.equal(await worker.file(id, FILES[0]), "play.js 1");
});

test("a network that never answers does not hold the valley, and with nothing kept it is waited for", async () => {
  await wake().keep();
  server.slow = true;
  assert.equal((await wake({ hurry: true }).open()).text, " 1");
  shelves.clear();
  const waits = wake({ hurry: true }).open();
  assert.equal(await Promise.race([waits, new Promise((done) => setTimeout(done, 60, "waits"))]), "waits");
});

test("the files of the valley are not kept twice, and the rest of the site is as before", async () => {
  const worker = wake();
  const { id } = await worker.open();
  await worker.file(id, FILES[0]);
  assert.ok(!shelves.get("viva")?.size);
  seen.set("home", { url: `${SITE}/viva/` });
  await worker.file("home", `${SITE}/viva/assets/home.js`);
  server.online = false;
  assert.equal(await worker.file("home", `${SITE}/viva/assets/home.js`), "home.js 1");
});
