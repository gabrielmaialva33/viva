// The valley is there tomorrow: the copies of keep.js, the file of parcel.js and the turn of each page in device.js, with a
// small browser made here: node --test site/test/keep.mjs (after `gleam build` in site/live). Real browsers are tried apart.
import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { beforeEach, test } from "node:test";
import { begin, first } from "../assets/valley/valley.js";
import * as live from "../live/build/dev/javascript/viva_live/viva_live.mjs";

const SEED = 52;
const start = first(live, SEED);
const after = (time, from = start) => {
  const m = begin(live, SEED, { start: from });
  while (m.state.now < time) m.second();
  return m.state;
};
const shapes = {};
const seen = new Set();
for (const left = [0, 400, 700, 1100, 1500, 2600].map((time) => after(time)); left.length; ) {
  const node = left.pop();
  if (!node || typeof node !== "object" || seen.has(node)) continue;
  seen.add(node);
  if (![Array.prototype, Object.prototype].includes(Object.getPrototypeOf(node)))
    shapes[node.constructor.name] = node.constructor;
  left.push(...Object.values(node));
}
// The bundle of the site, made from the same classes.
globalThis.testSoul = { ...live, SHAPES: shapes };
const names = [...Object.keys(live), "SHAPES"].filter((name) => /^[\w$]+$/.test(name));
const bundle = `data:text/javascript,${encodeURIComponent(`export const { ${names.join(", ")} } = globalThis.testSoul;`)}`;
registerHooks({
  resolve: (what, context, next) =>
    what.endsWith("/soul.js") ? { url: bundle, shortCircuit: true } : next(what, context),
});
globalThis.FileReader = class {
  readAsDataURL(blob) {
    blob.arrayBuffer().then((bytes) => {
      this.result = `data:;base64,${Buffer.from(bytes).toString("base64")}`;
      this.onload();
    });
  }
};
const keep = await import("../valley/keep.js");
const parcel = await import("../valley/parcel.js");
/** Another page: the same file again, with a memory of its own. */
let pages = 0;
const page = () => import(`../valley/keep.js?page=${++pages}`);

/** The shelf of a browser: what was asked in a transaction comes in order, and is kept whole or not at all. */
let disk;
let room;
let fails;
function fake() {
  const data = { kept: new Map() };
  let line = Promise.resolve();
  const weigh = (map) => [...map].reduce((sum, [, v]) => sum + JSON.stringify(v).length, 0);
  const transaction = () => {
    const whole = { error: null };
    const own = new Map();
    const waiting = [];
    let over = false;
    let given = false;
    const ask = (run) => {
      if (given || over) throw Object.assign(new Error("over"), { name: "TransactionInactiveError" });
      const request = {};
      waiting.push(() => {
        request.result = run();
        if (!data.dead) request.onsuccess?.();
      });
      return request;
    };
    const now = (key) => (own.has(String(key)) ? own.get(String(key)) : data.kept.get(String(key)));
    const shelf = {
      get: (key) => ask(() => structuredClone(now(key))),
      put: (value, key) => {
        const copy = structuredClone(value);
        return ask(() => void own.set(String(key), copy));
      },
      delete: (key) => ask(() => void own.set(String(key), undefined)),
    };
    whole.objectStore = () => shelf;
    whole.commit = () => {
      given = true;
    };
    whole.abort = () => {
      over = true;
    };
    line = line.then(async () => {
      do {
        waiting.shift()?.();
        await new Promise((done) => setImmediate(done));
      } while (waiting.length && !over);
      const next = new Map(data.kept);
      for (const [key, value] of own) value === undefined ? next.delete(key) : next.set(key, value);
      if (!over && weigh(next) > room) {
        whole.error = Object.assign(new Error("full"), { name: "QuotaExceededError" });
        over = true;
      }
      if (data.dead && !given) over = true; // a page that is gone ends nothing
      if (over) return whole.onabort?.();
      over = true;
      data.kept = next;
      whole.oncomplete?.();
    });
    return whole;
  };
  let sick = 0;
  data.sick = (times) => (sick = times);
  const open = [];
  data.shut = () => {
    for (const base of open) base.onclose?.();
  };
  globalThis.indexedDB = {
    open() {
      const base = {
        close() {},
        transaction() {
          if (sick-- > 0) throw Object.assign(new Error("closing"), { name: "InvalidStateError" });
          return transaction();
        },
      };
      open.push(base);
      const request = { result: base };
      queueMicrotask(() => (fails ? ((request.error = new Error("private")), request.onerror()) : request.onsuccess()));
      return request;
    },
  };
  return data;
}
console.warn = () => {};
beforeEach(() => {
  disk?.shut();
  room = Number.POSITIVE_INFINITY;
  fails = false;
  disk = fake();
});
const same = (state) => state;
const at = async (k, time) => {
  const state = after(time);
  return k.store(SEED, { mine: state, alone: state, track: [[75, 1, 1, 8]] }, shapes);
};
const years = async () => (await (await page()).recall(SEED, shapes, same))?.mine.now;
const order = () => disk.kept.get(`${SEED} head`).order;
const change = (slot, how) => disk.kept.set(`${SEED} ${slot}`, how(disk.kept.get(`${SEED} ${slot}`)));
const torn = (copy) => ({ ...copy, mine: { ...copy.mine, clouds: [] } });

test("three copies are kept, and a damaged one gives its place to the one before", async () => {
  const k = await page();
  assert.equal(await k.recall(SEED, shapes, same), null);
  for (const time of [10, 20, 30, 40]) assert.ok(await at(k, time));
  assert.deepEqual([...disk.kept.keys()].sort(), ["52 0", "52 1", "52 2", "52 head"]);
  const [a, b, c] = order();
  const whole = await (await page()).recall(SEED, shapes, same);
  assert.equal(whole.fell, null);
  assert.equal(whole.mine.now, 40);
  assert.deepEqual(whole.track, [[75, 1, 1, 8]]);
  change(a, torn);
  const back = await page();
  const second = await back.recall(SEED, shapes, same);
  assert.equal(second.mine.now, 30);
  assert.equal(second.fell, "damaged");
  // What is damaged is the first to be written over, and the copy that opened stays.
  await at(back, 50);
  assert.equal(order()[0], a);
  assert.ok(order().includes(b));
  disk.kept.delete(`${SEED} ${a}`);
  change(b, (copy) => ({ ...copy, alone: 3 }));
  assert.equal(await years(), 20);
  change(c, torn);
  await assert.rejects((await page()).recall(SEED, shapes, same), { fell: "lost" });
});

test("the copy that a visit began with is there until the next visit", async () => {
  const one = await page();
  await one.recall(SEED, shapes, same);
  await at(one, 10);
  await at(one, 20);
  const two = await page();
  assert.equal((await two.recall(SEED, shapes, same)).mine.now, 20);
  for (const time of [30, 40, 50, 60, 70]) await at(two, time);
  const left = order().map((slot) => disk.kept.get(`${SEED} ${slot}`).mine.now);
  assert.deepEqual([left[0], left.includes(20)], [70, true]);
});

test("the soul of who can be called back is kept with the others", async () => {
  const k = await page();
  await k.recall(SEED, shapes, same);
  const state = after(700);
  const [d, ...others] = state.dwellers;
  const gone = { at: 690, by: [], ties: [], world: d.world };
  const dead = { ...state, dwellers: [{ ...d, state: "dead", world: null, gone }, ...others] };
  await k.store(SEED, { mine: dead, alone: state, track: [] }, shapes);
  const back = await (await page()).recall(SEED, shapes, same);
  const { world } = back.mine.dwellers[0].gone;
  assert.deepEqual(live.look(world), live.look(d.world));
  assert.ok(live.next_life(world), "it is a soul again, and not its text");
});

test("a copy of a newer game is not opened and not lost", async () => {
  const k = await page();
  await k.recall(SEED, shapes, same);
  await at(k, 10);
  await at(k, 20);
  change(order()[0], (copy) => ({ ...copy, version: 99 }));
  const old = await page();
  const back = await old.recall(SEED, shapes, same);
  assert.deepEqual([back.mine.now, back.fell], [10, "newer"]);
  for (const time of [30, 40, 50]) await at(old, time);
  assert.equal(disk.kept.get(`${SEED} aside`).version, 99);
});

test("what the first version of the game kept still opens", async () => {
  const k = await page();
  await k.recall(SEED, shapes, same);
  await at(k, 10);
  const copy = disk.kept.get(`${SEED} ${order()[0]}`);
  disk.kept = new Map([
    ["52", torn(copy)],
    ["52 good", copy],
  ]);
  const now = await page();
  assert.equal((await now.recall(SEED, shapes, same)).mine.now, 10);
  assert.ok(await at(now, 20));
  assert.ok(disk.kept.has("52 good"));
  assert.ok(await at(now, 30));
  assert.ok(!disk.kept.has("52") && !disk.kept.has("52 good"));
  assert.equal(await years(), 30);
});

test("who did not write the last copy does not write over it", async () => {
  const [a, b] = [await page(), await page()];
  await a.recall(SEED, shapes, same);
  await b.recall(SEED, shapes, same);
  assert.ok(await at(a, 10));
  assert.equal(await b.isOurs(SEED), false);
  assert.equal(await at(b, 20), false);
  assert.equal(await years(), 10);
  // The browser threw everything away while the page was open: it is kept again.
  disk.kept.clear();
  assert.ok(await at(a, 30));
});

test("a broken valley is never kept, and a full disk keeps the newest two or says no and loses nothing", async () => {
  const k = await page();
  await k.recall(SEED, shapes, same);
  const good = after(10);
  await assert.rejects(k.store(SEED, { mine: { ...good, clouds: [] }, alone: good }, shapes), /broken/);
  for (const time of [10, 20, 30]) await at(k, time);
  room = 2.4 * JSON.stringify(disk.kept.get(`${SEED} ${order()[0]}`)).length;
  assert.ok(await at(k, 40));
  assert.equal(order().length, 2);
  assert.equal(await years(), 40);
  room = 10;
  await assert.rejects(at(k, 50), { name: "QuotaExceededError" });
  room = Number.POSITIVE_INFINITY;
  assert.equal(await years(), 40);
});
test("a page that closes saves in the same moment, and the slow save before it does not come after", async () => {
  const k = await page();
  await k.recall(SEED, shapes, same);
  const [old, now] = [after(10), after(20)];
  const slow = k.store(SEED, { mine: old, alone: old }, shapes);
  const quick = k.store(SEED, { mine: now, alone: now }, shapes, { now: true });
  assert.ok((await slow) && (await quick));
  assert.equal(await years(), 20);
  assert.equal(order().length, 1);
  // It goes on, and dies with the next one in the air: no answer comes any more.
  const last = after(30);
  const other = await page();
  await other.recall(SEED, shapes, same);
  other.store(SEED, { mine: last, alone: last }, shapes, { now: true });
  disk.dead = true;
  await new Promise((done) => setTimeout(done, 20));
  disk.dead = false;
  assert.equal((await keep.newest(SEED)).mine.now, 30);
  assert.equal(await years(), 30);
  assert.ok(!disk.kept.has("52 last"));
});

test("a page that closes never puts its valley over what another page wrote", async () => {
  const [a, b] = [await page(), await page()];
  await a.recall(SEED, shapes, same);
  assert.ok(await at(a, 10));
  await b.recall(SEED, shapes, same);
  assert.ok(await at(b, 50));
  const old = after(20);
  await a.store(SEED, { mine: old, alone: old }, shapes, { now: true });
  assert.equal(await a.isOurs(SEED), false);
  assert.equal(await years(), 50);
});

test("a database that the phone closed is opened again, and no database at all is an error that can be told", async () => {
  const k = await page();
  await k.recall(SEED, shapes, same);
  disk.sick(1);
  assert.ok(await at(k, 10));
  fails = true;
  const other = await page();
  await assert.rejects(other.recall(SEED, shapes, same), /private/);
  await assert.rejects(at(other, 20), /private/);
});

const copyAt = async (time) => {
  const k = await page();
  await k.recall(SEED, shapes, same);
  await at(k, time);
  return k.newest(SEED);
};
const bytes = async (text) => new Blob([text]).stream().pipeThrough(new CompressionStream("gzip"));
const packed = async (inside) =>
  `jardim-viva 1 x\n${Buffer.from(await new Response(await bytes(inside)).arrayBuffer()).toString("base64")}`;
const insideOf = ({ mine, alone, track, version }) => ({ seed: SEED, version, mine, alone, track });

test("a valley that travels is the same one, and lives the same", async () => {
  // With who the player goes along with, without one who does not live there.
  const { family, life } = (await copyAt(700)).mine.dwellers.find((d) => d.state === "home");
  const follows = [
    [family, life],
    [family + 500, 1],
  ];
  const text = await parcel.wrap(SEED, { ...(await copyAt(700)), follows });
  assert.match(text, /^jardim-viva 1 · VIVA: O Jardim, ano 1/);
  const came = await parcel.unwrap(`\uFEFF${text.replaceAll("\n", "\r\n")}`);
  assert.equal(came.seed, SEED);
  // The goodbye was not said yet, and what was decided in it travels too.
  assert.equal(came.bye, null);
  const bye = { at: 400, left: true };
  assert.deepEqual((await parcel.unwrap(await parcel.wrap(SEED, { ...(await copyAt(700)), bye }))).bye, bye);
  assert.deepEqual(came.follows, [[family, life]]);
  const { mine: stayed } = await keep.recall(SEED, shapes, same);
  const { random } = Math;
  try {
    const lives = (state) => {
      let n = 1;
      Math.random = () => (n = (n * 48271) % 2147483647) / 2147483647;
      return JSON.stringify(after(1500, state));
    };
    assert.ok(lives(came.mine) === lives(stayed));
    assert.ok(lives(came.mine) !== lives(after(600)));
  } finally {
    Math.random = random;
  }
});

test("what is not a whole valley does not come in", async () => {
  const inside = insideOf(await copyAt(400));
  const why = (text) =>
    parcel.unwrap(text).then(
      () => null,
      (error) => error.why,
    );
  const good = await packed(JSON.stringify(inside));
  assert.equal(await why(good), null);
  assert.equal(await why("hello"), "strange");
  assert.equal(await why(""), "strange");
  assert.equal(await why("jardim-viva 1\n???"), "hurt");
  assert.equal(await why(good.slice(0, good.length / 2)), "hurt");
  assert.equal(await why(`${good.slice(0, 5000)}${good[5000] === "A" ? "B" : "A"}${good.slice(5001)}`), "hurt");
  const other = async (change) => why(await packed(JSON.stringify({ ...inside, ...change })));
  assert.equal(await other({ version: 99 }), "newer");
  assert.equal(await other({ version: "9" }), "hurt");
  assert.equal(await other({ seed: 1.5 }), "strange");
  assert.equal(await other({ mine: null }), "hurt");
  assert.equal(await other({ alone: { ...inside.alone, clouds: [] } }), "hurt");
  const people = (world) => ({ ...inside.mine, dwellers: inside.mine.dwellers.map((d) => ({ ...d, world })) });
  assert.equal(await other({ mine: people("[[],[[-1]]]") }), "hurt");
  assert.equal(await other({ mine: people({ state: 1 }) }), "hurt");
  assert.equal(await other({ mine: people('[[["World","__proto__"]],[[0,"r0"]]]') }), "hurt");
  assert.equal(
    await why(await packed(JSON.stringify(inside).replace('"seed":', '"__proto__":{"a":1},"seed":'))),
    "strange",
  );
  assert.equal({}.a, undefined);
  assert.equal(await why(await packed("[".repeat(5e6))), "hurt");
  // 60 MB of nothing in 60 KB.
  assert.equal(await why(await packed(" ".repeat(60e6))), "large");
  assert.deepEqual(await parcel.admit({ size: 13e6 }), { why: parcel.SAYS.large });
});

test("what comes in takes the place only with a yes, and the one that was here is set aside", async () => {
  const text = await parcel.wrap(SEED, await copyAt(400));
  const k = await page();
  await k.recall(SEED, shapes, same);
  await at(k, 90);
  const file = new File([text], "x.txt");
  const asked = [];
  const answer = (yes) => async (what) => (asked.push(what), yes);
  assert.deepEqual(await parcel.admit(file, answer(false)), {});
  assert.equal(await years(), 90);
  assert.deepEqual(await parcel.admit(file, answer(true)), { seed: SEED });
  assert.deepEqual(asked[0], { seed: SEED, year: 1, there: 1 });
  assert.equal(await years(), 400);
  // The page that still has the old one can't write over it.
  assert.equal(await at(k, 100), false);
  assert.deepEqual(await k.aside(SEED), { now: 90 });
  assert.ok(await k.swap(SEED));
  assert.equal(await years(), 90);
  assert.deepEqual(await k.aside(SEED), { now: 400 });
  // What this page knows of one valley says nothing of another.
  await keep.recall(SEED, shapes, same);
  const copies = order();
  const moved = new File(
    [
      text.replace(/\n.*/s, "") +
        (await packed(JSON.stringify({ ...insideOf(await keep.newest(SEED)), seed: 7 }))).slice(15),
    ],
    "y.txt",
  );
  assert.deepEqual(await parcel.admit(moved, answer(true)), { seed: 7 });
  assert.deepEqual(order(), copies);
  assert.deepEqual(disk.kept.get("7 head").order, [0]);
  room = 10;
  assert.deepEqual(await parcel.admit(file, answer(true)), { why: parcel.SAYS.full });
  room = Number.POSITIVE_INFINITY;
  assert.equal(await years(), 90);
});
