const metrics = [
  "survival",
  "hostile_share",
  "harms_per_hour",
  "hungry_share",
  "mood",
  "left_before_harm",
  "late_hostile_share",
  "recovery_seconds",
  "lasting_harm",
  "contagion",
  "return_echo",
];
const lifeMetrics = [
  "early_hostile_share",
  "early_harms_per_hour",
  "hostile_share",
  "late_hostile_share",
  "harms_per_hour",
  "deaths_per_hour",
  "mood",
];
const page = 65536;
const stride = 11;

function integer(name, value, min, max) {
  if (!Number.isSafeInteger(value) || value < min || value > max) {
    throw new RangeError(`${name} must be an integer in [${min}, ${max}]`);
  }
  return value;
}

/** As `last_of_group` in viva/utils/seeds. Every derived seed stays exact, for groups of souls and for their lives. */
const LAST_SEED = 2 ** 42;

/** A seed, when it and the ones of the `more` groups after it are good. */
const good = (seed, more = 0) => integer("seed", seed, -LAST_SEED, LAST_SEED - more);

// Engine 1 imported these, and a cache may still have it. Engine 2 imports nothing.
const old = { Math };

async function instantiate(source) {
  if (typeof source === "string" || source instanceof URL) {
    const local = /^file:/i.test(source) || !/^[a-z][a-z0-9+.-]*:/i.test(source);
    if (local && globalThis.process?.versions?.node) {
      const { readFile } = await import("node:fs/promises");
      source = await readFile(/^file:/i.test(source) ? new URL(source) : source);
    } else {
      source = await fetch(source);
    }
  }
  if (typeof Response !== "undefined" && source instanceof Response) {
    if (!source.ok) throw new Error(`Loading VIVA kernel: HTTP ${source.status}`);
    if (source.headers.get("Content-Type") === "application/wasm" && WebAssembly.instantiateStreaming) {
      return WebAssembly.instantiateStreaming(source, old);
    }
    source = await source.arrayBuffer();
  }
  return WebAssembly.instantiate(source, old);
}

/** Load one independent instance from a URL, Response, Wasm bytes or compiled module. */
export async function load(source) {
  const result = await instantiate(source);
  const wasm = (result.instance ?? result).exports;
  const { memory } = wasm;
  // Jobs use one scratch page, copied out before the next call. Fields live
  // beyond it; first-fit reuses holes without moving any other live field.
  const scratch = memory.grow(1) * page;
  const fields = [];

  function reserve(size) {
    let start = scratch + page;
    let i = 0;
    while (i < fields.length && start + size > fields[i].start) {
      start = fields[i++].end;
    }
    const end = start + size;
    const extra = end - memory.buffer.byteLength;
    if (extra > 0) memory.grow(Math.ceil(extra / page));
    const span = { start, end };
    fields.splice(i, 0, span);
    return span;
  }

  function pairs(names, arm = 0) {
    const values = new Float64Array(memory.buffer, scratch + arm * names.length * 8, names.length);
    return names.flatMap((name, i) => (Number.isNaN(values[i]) ? [] : [[name, values[i]]]));
  }

  return {
    /**
     * Which numbers a seed gives: ENGINE in src/lib.rs. They are the same in every browser, and only with the same
     * engine. Keep it next to anything saved or shared that will be replayed. 1 is a kernel from before this number.
     */
    engine: wasm.engine_version?.() ?? 1,
    /** Worlds: stays@.05, stays@.01, ends@.05, ends@.01. Conditions: whole, healed, blind. */
    healingRun(world, condition, seed) {
      wasm.healing_run(world, condition, good(seed), scratch);
      return pairs(metrics);
    },
    /** Conditions 0..15 in factorial order, 16 for the place-blind control. */
    modulesRun(condition, seed) {
      wasm.modules_run(condition, good(seed), scratch);
      return pairs(metrics);
    },
    /** Each arm is [[swapped, legacy], [[name, value], ...]]. */
    livesRun(seed) {
      wasm.lives_run(good(seed), scratch);
      return [
        [false, 0],
        [false, 32],
        [true, 0],
        [true, 32],
      ].map((arm, i) => [arm, pairs(lifeMetrics, i)]);
    },
    /** First soul's pleasure, one double per second after warm-up. */
    twin(seed, healing, hurt) {
      wasm.twin(good(seed), Boolean(healing), Boolean(hurt), scratch);
      return new Float64Array(memory.buffer, scratch, 1560).slice();
    },
    /**
     * One independent group per eight souls, seeded seed, seed+1, ...
     * view: place, P, A, D, satiety, energy, rest, trust, blows, dead, event.
     * Events: 0 nothing, 1 hurt, 2 kind, 3 moved, 4 died, 5 reborn.
     * Only the last second is shown. Death or rebirth takes precedence
     * over a stimulus, which takes precedence over movement.
     * Read field.view again after creating another field (memory can grow).
     * Treat views as borrowed: copy with slice() to keep a frame past free().
     */
    field({
      seed,
      souls = 8,
      memory: remember = true,
      body = true,
      resonance = true,
      cusp = true,
      placeBlind = false,
      healing = true,
      harmChance = 0.05,
      swapped = false,
      legacy = 32,
      rebirth = false,
    }) {
      integer("souls", souls, 1, 20000);
      good(seed, Math.ceil(souls / 8) - 1);
      integer("legacy", legacy, 0, 0x7fffffff);
      if (!Number.isFinite(harmChance) || harmChance < 0 || harmChance > 1) {
        throw new RangeError("harmChance must be in [0, 1]");
      }
      const bits = (remember << 3) | (body << 2) | (resonance << 1) | Number(cusp) | (placeBlind << 4) | (healing << 5);
      let span = reserve(wasm.field_bytes(souls));
      const ptr =
        wasm.field_init(span.start, souls, seed, bits, harmChance, Boolean(swapped), rebirth ? legacy : -1) >>> 0;
      let view;

      function address() {
        if (!span) throw new Error("This field was freed");
        return span.start;
      }

      return {
        stride,
        get view() {
          address();
          if (view?.buffer !== memory.buffer) {
            view = new Float32Array(memory.buffer, ptr, souls * stride);
          }
          return view;
        },
        advance(seconds = 1) {
          wasm.field_advance(address(), integer("seconds", seconds, 0, 0xffffffff));
        },
        /** Start an afterlife for everyone, then immediately replace each death. */
        nextLife({ swapped: swap = swapped, legacy: count = legacy } = {}) {
          wasm.field_next_life(address(), Boolean(swap), integer("legacy", count, 0, 0x7fffffff));
          swapped = swap;
          legacy = count;
        },
        free() {
          if (!span) return;
          fields.splice(fields.indexOf(span), 1);
          span = view = null;
        },
      };
    },
  };
}
