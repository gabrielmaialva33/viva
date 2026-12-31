// node test/parity.mjs [--all <folder of [[job, metrics], ...] references>]
import assert from "node:assert/strict";
import { existsSync } from "node:fs";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { gzipSync } from "node:zlib";
import { load } from "../kernel.mjs";

const [, , mode, folder] = process.argv;
if (mode !== undefined && (mode !== "--all" || !folder)) {
  throw Error("usage: node test/parity.mjs [--all folder]");
}
const binary = new URL("../target/wasm32-unknown-unknown/release/viva_kernel.wasm", import.meta.url);
const bytes = await readFile(binary);
const kernel = await load(bytes);
console.log(`viva_kernel.wasm: ${bytes.length} bytes raw, ${gzipSync(bytes).length} gzip`);

// The page needs only the first channel. Check the second one at the ABI too.
const { instance: { exports: raw } } = await WebAssembly.instantiate(bytes, { Math });
const scratch = raw.memory.grow(1) * 65536;
const traces = new Float64Array(raw.memory.buffer, scratch, 3120);
const jobs = {
  healing: kernel.healingRun,
  modules: kernel.modulesRun,
  lives: kernel.livesRun,
  twins: kernel.twin,
};

function same(actual, expected, label) {
  if (Array.isArray(expected)) {
    assert.ok(Array.isArray(actual), `${label}: expected an array`);
    assert.equal(actual.length, expected.length, `${label}: length`);
    for (let i = 0; i < expected.length; ++i) same(actual[i], expected[i], `${label}[${i}]`);
  } else if (!Object.is(actual, expected)) {
    assert.fail(`${label}: got ${actual}, expected ${expected}`);
  }
}

function check(kind, rows) {
  let ms = 0;
  for (const [args, expected] of rows) {
    const label = `${kind}(${args})`;
    const start = performance.now();
    const actual = jobs[kind](...args);
    ms += performance.now() - start;
    if (kind === "twins") {
      assert.ok(actual instanceof Float64Array);
      assert.equal(actual.length, 1560);
      assert.equal(expected.length, actual.length);
      raw.twin(...args, scratch);
      for (let i = 0; i < actual.length; ++i) {
        same(actual[i], expected[i][0], `${label}.own[${i}]`);
        same(traces[i + 1560], expected[i][1], `${label}.others[${i}]`);
      }
    } else {
      same(actual, expected, label);
    }
  }
  console.log(`${kind}: ${rows.length} exact, ${(ms / rows.length).toFixed(2)} ms/job`);
}

if (mode === "--all") {
  for (const [kind, count] of Object.entries({ healing: 480, modules: 340, lives: 160, twins: 160 })) {
    const file = join(folder, `${kind}.json`);
    if (kind === "twins" && !existsSync(file)) continue;
    const rows = JSON.parse(await readFile(file, "utf8"));
    assert.equal(rows.length, count, file);
    assert.equal(new Set(rows.map(([args]) => String(args))).size, count, `${file}: duplicate jobs`);
    check(kind, rows);
  }
} else {
  const lab = await import("../../live/build/dev/javascript/viva_live/viva_lab.mjs");
  const pairs = run => run.metrics.toArray();
  const sample = (kind, cases, reference) => check(kind, cases.map(args => [args, reference(...args)]));
  sample("healing", [[0, 0, 201], [1, 2, 222], [2, 1, 240], [3, 1, 207]],
    (...args) => pairs(lab.healing_run(...args)));
  sample("modules", [[0, 1], [7, 13], [8, 4], [15, 20], [16, 6]],
    (...args) => pairs(lab.modules_run(...args)));
  sample("lives", [[301]],
    seed => lab.lives_run(seed).toArray().map(([arm, run]) => [arm, pairs(run)]));
  sample("twins", [[201, false, false], [201, false, true], [201, true, false], [201, true, true]],
    (...args) => lab.twin(...args).toArray());
  const { checkField } = await import("./field.mjs");
  await checkField(kernel, lab);
}

for (const souls of [2000, 10000, 20000]) {
  const field = kernel.field({ seed: 201, souls, rebirth: true });
  field.advance(160);
  const times = [];
  for (let i = 0; i < 80; ++i) {
    const start = performance.now();
    field.advance(1);
    times.push(performance.now() - start);
  }
  times.sort((a, b) => a - b);
  console.log(`${souls} souls, 10 ticks + view: median ${times[40].toFixed(2)} ms, p95 ${times[75].toFixed(2)} ms`);
  field.free();
}
