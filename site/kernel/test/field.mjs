import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import { trust } from "../../live/build/dev/javascript/viva/viva/memory/safety.mjs";
import { toList } from "../../live/build/dev/javascript/viva_live/gleam.mjs";

// The protocol exports jobs, not individual seconds. Expose its private
// transitions on a test-only import without editing the generated files.
async function transitions() {
  const url = new URL(
    "../../live/build/dev/javascript/viva/viva/experiments/module_ablation.mjs?field",
    import.meta.url,
  );
  const hook = registerHooks({
    load(path, context, next) {
      const result = next(path, context);
      if (path !== url.href) return result;
      const source = Buffer.from(result.source).toString();
      return { ...result, source: `${source}\nexport { field_second, rebirth, settle };` };
    },
  });
  try {
    return await import(url);
  } finally {
    hook.deregister();
  }
}

function event(before, after, rebirth) {
  if (before.dead) return 0;
  if (after.dead) return rebirth ? 5 : 4;
  if (after.harms > before.harms) return 1;
  if (after.state.karma_bank.next_id !== before.state.karma_bank.next_id) return 2;
  return after.place === before.place ? 0 : 3;
}

function checkView(field, rows, events, now) {
  const { stride, view } = field;
  assert.equal(stride, 11);
  assert.ok(view instanceof Float32Array);
  for (const [i, { state, place, dead }] of rows.entries()) {
    const { pleasure, arousal, dominance } = state.emotional.pad;
    const { satiety, energy, rest } = state.body;
    const expected = [
      place,
      pleasure,
      arousal,
      dominance,
      satiety,
      energy,
      rest,
      trust(state.safety),
      state.safety.places.head.harms,
      Number(dead),
      events[i],
    ];
    for (let j = 0; j < stride; ++j) {
      const actual = view[i * stride + j];
      if (!Object.is(actual, Math.fround(expected[j]))) {
        assert.fail(`t=${now} soul=${i + 1} column=${j}: ${actual} != ${Math.fround(expected[j])}`);
      }
    }
  }
}

/** The rule of viva/utils/seeds at every door of the kernel: whole numbers up to 2^42, with the groups of a field. */
function checkSeeds(kernel) {
  const last = 2 ** 42;
  const doors = {
    healing: (seed) => kernel.healingRun(0, 1, seed),
    modules: (seed) => kernel.modulesRun(3, seed),
    lives: (seed) => kernel.livesRun(seed),
    twin: (seed) => kernel.twin(seed, true, true),
    field: (seed) => kernel.field({ seed, souls: 8 }).free(),
  };
  for (const [name, door] of Object.entries(doors)) {
    for (const bad of [0.5, NaN, Infinity, last + 1, -last - 1, 2 ** 47, 2 ** 53, "1", undefined])
      assert.throws(() => door(bad), RangeError, `${name}(${bad})`);
    for (const good of [0, -7, last, -last]) door(good);
  }
  assert.throws(() => kernel.field({ seed: last, souls: 9 }), RangeError);
  kernel.field({ seed: last - 1, souls: 16 }).free();

  // At the edge nobody lives the life of another: no two of these sixteen feel the same.
  const edge = kernel.field({ seed: last - 1, souls: 16, resonance: false });
  edge.advance(5);
  const moods = new Set(Array.from({ length: 16 }, (_, i) => edge.view[i * edge.stride + 1]));
  assert.equal(moods.size, 16);
  edge.free();
}

export async function checkField(kernel, lab) {
  checkSeeds(kernel);
  const p = await transitions();
  const seed = 301;
  const m = lab.healing_modules(1);
  const plan = new p.Plan(seed, 1, 1800, 8, false, 0.05);
  const heir = (d) => p.settle(p.rebirth(d.state, seed, m), d.world, m, true);
  const field = kernel.field({ seed, souls: 8 });
  const seen = new Set();
  let rows = p.settlers(plan, seed, m).toArray();
  checkView(
    field,
    rows,
    rows.map(() => 0),
    0,
  );
  for (const afterlife of [false, true]) {
    if (afterlife) {
      field.nextLife({ swapped: true, legacy: 32 });
      rows = rows.map(heir);
      checkView(
        field,
        rows,
        rows.map(() => 5),
        0,
      );
    }
    for (let now = 1; now <= 1800; ++now) {
      field.advance(1);
      const next = p.field_second(toList(rows), m, now, plan).toArray();
      const events = next.map((d, i) => event(rows[i], d, afterlife));
      for (const e of events) seen.add(e);
      rows = afterlife ? next.map((d) => (d.dead ? heir(d) : d)) : next;
      checkView(field, rows, events, now);
    }
  }
  assert.deepEqual(seen, new Set([0, 1, 2, 3, 4, 5]));

  // Reallocation, concurrent fields, grouped streams, partial last group,
  // batch advancement, slot reuse, and an automatically reborn population.
  const expected = field.view.slice();
  const big = kernel.field({ seed, souls: 19 });
  big.advance(1800);
  big.nextLife({ swapped: true, legacy: 32 });
  big.advance(1800);
  assert.deepEqual(field.view, expected);
  assert.deepEqual(big.view.slice(0, expected.length), expected);
  field.free();
  assert.throws(() => field.advance(1));
  for (const [group, souls] of [
    [1, 8],
    [2, 3],
  ]) {
    const small = kernel.field({ seed: seed + group, souls });
    small.advance(1800);
    small.nextLife({ swapped: true, legacy: 32 });
    small.advance(1800);
    const start = group * 8 * big.stride;
    assert.deepEqual(big.view.slice(start, start + small.view.length), small.view);
    small.free();
  }
  big.free();

  // Disable each switch in the JS bridge, then check the blind control.
  for (const index of [7, 11, 13, 14, 15, 16]) {
    const modules = lab.modules_of(index);
    const trial = kernel.field({ seed, ...modules, placeBlind: modules.place_blind });
    let previous = p.settlers(plan, seed, modules).toArray();
    for (let now = 1; now <= 120; ++now) {
      const next = p.field_second(toList(previous), modules, now, plan).toArray();
      trial.advance(1);
      checkView(
        trial,
        next,
        next.map((d, i) => event(previous[i], d, false)),
        now,
      );
      previous = next;
    }
    trial.free();
  }

  const options = { seed, souls: 8, legacy: 0, swapped: true, harmChance: 0.8, placeBlind: true };
  const staying = kernel.field(options);
  const cycling = kernel.field({ ...options, rebirth: true });
  for (let i = 0; i < 600; ++i) {
    staying.advance(1);
    cycling.advance(1);
    const died = staying.view.findIndex((x, j) => j % 11 === 10 && x === 4);
    if (died < 0) {
      assert.deepEqual(staying.view, cycling.view);
      continue;
    }
    assert.equal(cycling.view[died], 5);
    assert.equal(cycling.view[died - 1], 0);
    assert.equal(cycling.view[died - 2], 0);
    break;
  }
  assert.ok(staying.view.some((x, j) => j % 11 === 9 && x === 1));
  staying.free();
  cycling.free();
  console.log("field: 3600 seconds exact at Float32 precision, all six events, independent groups");
}
