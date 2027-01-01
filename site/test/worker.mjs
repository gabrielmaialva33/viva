// The offline worker, in a small world of its own: what it keeps, and what it gives back without a connection.
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";

const source = await readFile(new URL("../sw.js", import.meta.url), "utf8");

/** The worker with a network that answers `reply`, and a cache that refuses a part of a file, as browsers do. */
function start(reply) {
  const heard = {};
  const kept = new Map();
  const cache = {
    match: async (request) => kept.get(request.url),
    put: async (request, response) => {
      if (response.status === 206) throw new TypeError("a part cannot be kept");
      kept.set(request.url, response);
    },
  };
  const self = { addEventListener: (name, run) => (heard[name] = run), skipWaiting() {}, clients: {} };
  new Function("self", "caches", "fetch", source)(self, { open: async () => cache }, async () => reply());
  return async (url) => {
    const after = [];
    let answer;
    heard.fetch({
      request: { url, method: "GET" },
      respondWith: (given) => (answer = given),
      waitUntil: (work) => after.push(work),
    });
    const response = await answer;
    await Promise.all(after);
    return { response, kept };
  };
}

test("a part of a song passes, is not kept, and ends in no error", async () => {
  const ask = start(() => new Response("la", { status: 206 }));
  const { response, kept } = await ask("https://example.test/song.ogg");
  assert.equal(response.status, 206);
  assert.equal(kept.size, 0);
});

test("a whole file is kept, and opens without a connection", async () => {
  let online = true;
  const ask = start(() => {
    if (!online) throw new TypeError("no connection");
    return new Response("page", { status: 200 });
  });
  await ask("https://example.test/");
  online = false;
  assert.equal(await (await ask("https://example.test/")).response.text(), "page");
});

test("a page that does not exist is not kept", async () => {
  const ask = start(() => new Response("no", { status: 404 }));
  assert.equal((await ask("https://example.test/x")).kept.size, 0);
});
