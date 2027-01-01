// Keeps what was opened, so it opens again without a connection. With a connection the network always wins, so nobody
// is left on an old version.
//
// The valley (/valley/) is a program of many files that only work with each other, so it is kept apart, as a whole set: the
// files that a visit used, all of one version. The version is the date of its page, which is new each time that the site is
// published. A visit is either of the network or of a set, and never a mixture.
const CACHE = "viva";
const SETS = "viva-valley ";
/** In each set, the last thing that is written: { page, made }. A set without it is not whole. */
const WHOLE = "/viva-valley-whole";
/** Milliseconds that the network has to open the valley, when there is a set that could open it. */
const PATIENCE = 6000;
const inValley = (url) => /\/valley\/[^/]*$/.test(new URL(url).pathname);

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (event) => event.waitUntil(self.clients.claim()));

self.addEventListener("fetch", (event) => {
  const { request } = event;
  if (request.method !== "GET" || !request.url.startsWith("http")) return;
  event.respondWith(
    (async () => {
      if (request.mode === "navigate" && inValley(request.url)) return openValley(event);
      const client = event.clientId && (await self.clients.get(event.clientId));
      if (client && inValley(client.url)) return forValley(event);
      const cache = await caches.open(CACHE);
      try {
        const response = await fetch(request);
        // Not response.ok: a song comes in parts (206), and the cache refuses a part.
        if (response.status === 200) event.waitUntil(cache.put(request, response.clone()));
        return response;
      } catch (error) {
        const kept = await cache.match(request);
        if (kept) return kept;
        throw error;
      }
    })(),
  );
});

/** What each open valley is made of: { set } or { made }. The browser can stop this worker and then it is forgotten, but never
 * while the files of a page are on their way. */
const visits = new Map();
const madeOf = (response) => Date.parse(response.headers.get("last-modified"));
/** Ask the server if the copy that the browser has is still the one. Without this, files of ten minutes ago mix with new ones. */
const fresh = (url, more) => fetch(url, { cache: "no-cache", ...more });

/** The browser keeps a script that it has just run, and would use it again with the page of another version without asking here.
 * A file that is not to be trusted for later is always asked for. */
function ask(response) {
  if (response.status !== 200) return response;
  const headers = new Headers(response.headers);
  headers.set("cache-control", "no-cache");
  return new Response(response.body, { headers });
}

/** The newest set that is whole: { cache, name, page, made }, or null. */
async function lastSet() {
  const names = (await caches.keys()).filter((name) => name.startsWith(SETS)).sort();
  for (const name of names.reverse()) {
    const cache = await caches.open(name);
    const whole = await cache.match(WHOLE);
    if (whole) return { cache, name, ...(await whole.json()) };
  }
  return null;
}
const keptIn = (set, url) => set.cache.match(url, { ignoreSearch: true });

async function openValley(event) {
  const set = await lastSet();
  let clock;
  const late = new Promise((_, fail) => {
    if (set) clock = setTimeout(fail, PATIENCE, new Error("The network is too slow."));
  });
  try {
    // "manual": the browser itself follows /valley to /valley/.
    const response = await Promise.race([fresh(event.request.url, { redirect: "manual" }), late]);
    visits.set(event.resultingClientId, { made: madeOf(response) });
    return ask(response);
  } catch (error) {
    const page = set && (await keptIn(set, set.page));
    if (!page) throw error;
    visits.set(event.resultingClientId, { set });
    return ask(page);
  } finally {
    clearTimeout(clock);
  }
}

async function forValley({ request, clientId }) {
  const visit = visits.get(clientId);
  // What the set does not have is missing until the next visit: the network may have another version of it.
  if (visit?.set) {
    const kept = await keptIn(visit.set, request.url);
    return kept ? ask(kept) : Response.error();
  }
  try {
    return ask(await fetch(request, { cache: "no-cache" }));
  } catch (error) {
    const set = await lastSet();
    const kept = set && (!visit || visit.made === set.made) && (await keptIn(set, request.url));
    if (kept) return ask(kept);
    throw error;
  }
}

/** The page says what it used (device.js), when it has been still for a moment. One at a time. */
let keeping = Promise.resolve();
self.addEventListener("message", (event) => {
  const { keep } = event.data ?? {};
  if (!keep) return;
  keeping = keeping.then(() => keepValley(keep)).catch((error) => console.warn("The valley was not kept.", error));
  event.waitUntil(keeping);
});

async function keepValley({ page, made, files }) {
  const stillMade = async () => {
    const response = await fresh(page);
    return response.status === 200 && madeOf(response) === made ? response : null;
  };
  // The site was published while the page was open: what it used is not there any more. The next visit is kept.
  const first = await stillMade();
  if (!first) return;
  const old = await lastSet();
  const same = old?.made === made && old.page === page;
  const after = Number(old?.name.slice(SETS.length) ?? 0) + 1;
  const name = same ? old.name : `${SETS}${Math.max(Date.now(), after)}`;
  const cache = await caches.open(name);
  try {
    const missing = [];
    for (const url of new Set(files)) if (url !== page && !(same && (await cache.match(url)))) missing.push(url);
    if (same && !missing.length) return;
    if (!same) await cache.put(page, first);
    await Promise.all(
      missing.map(async (url) => {
        const response = await fresh(url);
        if (response.status !== 200) throw new Error(`${response.status} ${url}`);
        await cache.put(url, response);
      }),
    );
    if (!(await stillMade())) throw new Error("The site was published in the middle.");
    await cache.put(WHOLE, new Response(JSON.stringify({ page, made })));
  } catch (error) {
    await caches.delete(name);
    throw error;
  }
  // Only now, and also what a stopped worker left half done.
  for (const other of await caches.keys()) if (other.startsWith(SETS) && other !== name) await caches.delete(other);
}
