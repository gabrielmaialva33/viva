// The contract of engine 2: test/math.txt, written by MPFR, and test/lives.txt, whole lives. Every runtime has to give
// these bits. src/engine_test.rs reads the same files in a native build, and runtimes.mjs runs this one in browsers.
// Nothing here is from Node, so that any shell with WebAssembly can import it.

const PAGE = 65536;
const NAN = "7ff8000000000000";
const real = new DataView(new ArrayBuffer(8));

const hex = (word) => (word >>> 0).toString(16).padStart(8, "0");

// One value for every NaN: neither WebAssembly nor DataView says which bits it has.
function bits(x) {
  if (Number.isNaN(x)) return NAN;
  real.setFloat64(0, x);
  return hex(real.getUint32(0)) + hex(real.getUint32(4));
}

function double(text) {
  real.setUint32(0, parseInt(text.slice(0, 8), 16));
  real.setUint32(4, parseInt(text.slice(8), 16));
  return real.getFloat64(0);
}

/** 64 bits that change with any bit of any double. */
function digest() {
  let a = 0x811c9dc5,
    b = 0x9747b28c;
  function word(w) {
    a = Math.imul(a ^ w, 0x01000193);
    a ^= a >>> 13;
    b = Math.imul(b ^ w, 0x5bd1e995);
    b ^= b >>> 15;
  }
  return {
    add(x) {
      if (Number.isNaN(x)) real.setBigUint64(0, BigInt(`0x${NAN}`));
      else real.setFloat64(0, x);
      word(real.getUint32(4));
      word(real.getUint32(0));
    },
    get text() {
      return hex(a) + hex(b);
    },
  };
}

// The inputs of a sweep, as in reference.py.
function* sweep(name, count) {
  let state = 0;
  const word = () => {
    state = (state + 0x9e3779b9) | 0;
    let t = Math.imul(state ^ (state >>> 16), 0x21f0aaad);
    t = Math.imul(t ^ (t >>> 15), 0x735a2d97);
    return (t ^ (t >>> 15)) >>> 0;
  };
  // Powers of two as literals: `**` may be the host's pow.
  const small = double("0000000400000000"); // 2^-1040
  const large = double("7e70000000000000"); // 2^1000
  for (let i = 0; i < count; i++) {
    const high = word();
    const u = ((high >>> 5) * 67108864 + (word() >>> 6)) / 9007199254740992;
    if (name === "exp") yield (u - 0.5) * (1 << (i % 12));
    else if (i % 8 < 3) yield u;
    else if (i % 8 === 3) yield 1 + (u - 0.5) / ((1 << ((i >> 3) % 32)) >>> 0);
    else yield u * [small, large, 8, 1024][(i % 8) - 4];
  }
}

function lines(text) {
  return text
    .split("\n")
    .filter((line) => line && !line.startsWith("#"))
    .map((line) => line.split(" "));
}

/** One line of lives.txt, without its digest, run on the exports of the kernel. */
function live(wasm, [kind, ...args]) {
  const sum = digest();
  const numbers = args.map(Number);
  if (kind === "field") {
    // One digest for all that anyone could see in every minute.
    const [seed, souls, seconds, legacy] = numbers;
    const start = wasm.memory.grow(Math.ceil(wasm.field_bytes(souls) / PAGE)) * PAGE;
    const view = wasm.field_init(start, souls, seed, 0b101111, 0.05, 0, legacy);
    for (let second = 0; second < seconds; second += 60) {
      wasm.field_advance(start, 60);
      new Float32Array(wasm.memory.buffer, view, souls * 11).forEach(sum.add);
    }
    return sum.text;
  }
  const [job, length] = {
    healing: [wasm.healing_run, 11],
    modules: [wasm.modules_run, 11],
    lives: [wasm.lives_run, 28],
    twin: [wasm.twin, 3120],
  }[kind];
  const out = wasm.memory.grow(1) * PAGE;
  job(...numbers, out);
  new Float64Array(wasm.memory.buffer, out, length).forEach(sum.add);
  return sum.text;
}

/** What differs, as text. An empty list is a pass. `module` is a compiled WebAssembly.Module. */
export function check(module, math, lives) {
  const wrong = [];
  const imports = WebAssembly.Module.imports(module);
  if (imports.length) wrong.push(`imports ${JSON.stringify(imports)}`);
  const wasm = new WebAssembly.Instance(module).exports;
  const functions = { exp: wasm.math_exp, log: wasm.math_log };
  let vectors = 0,
    runs = 0;
  for (const [name, ...cells] of lines(math)) {
    vectors++;
    if (name.endsWith("-sweep")) {
      const f = functions[name.slice(0, 3)],
        sum = digest();
      for (const x of sweep(name.slice(0, 3), Number(cells[0]))) sum.add(f(x));
      if (sum.text !== cells[1]) wrong.push(`${name}: ${sum.text}, expected ${cells[1]}`);
    } else {
      const got = bits(functions[name](double(cells[0])));
      if (got !== cells[1]) wrong.push(`${name}(${cells[0]}): ${got}, expected ${cells[1]}`);
    }
  }
  for (const [name, ...cells] of lines(lives)) {
    if (name === "engine") {
      if (wasm.engine_version() !== Number(cells[0]))
        wrong.push(`engine ${wasm.engine_version()}, expected ${cells[0]}`);
      continue;
    }
    runs++;
    const expected = cells.pop();
    const got = live(wasm, [name, ...cells]);
    if (got !== expected) wrong.push(`${name} ${cells.join(" ")}: ${got}, expected ${expected}`);
  }
  if (!vectors || !runs) wrong.push("nothing to compare with");
  return { wrong, vectors, runs };
}

/** lives.txt again. A digest may only change together with ENGINE. */
export function rewrite(module, lives) {
  const wasm = new WebAssembly.Instance(module).exports;
  const old = Number(/^engine (\d+)$/m.exec(lives)?.[1]);
  return lives
    .split("\n")
    .map((line) => {
      if (!line || line.startsWith("#")) return line;
      const cells = line.split(" ");
      if (cells[0] === "engine") return `engine ${wasm.engine_version()}`;
      const args = cells.filter((cell) => cell.length < 16);
      const now = live(wasm, args);
      if (old === wasm.engine_version() && args.length < cells.length && now !== cells.at(-1)) {
        throw Error(`${line}: now ${now}. The same seed gives another life, so raise ENGINE in src/lib.rs`);
      }
      return [...args, now].join(" ");
    })
    .join("\n");
}
