// One job at a time. The Rust kernel is fast; the Gleam build does the same job, bit for bit, where WebAssembly is off.
// The statistics always come from Gleam.
let gleam, kernel;

const lab = () => (gleam ??= import("../lab.js"));
const fast = () =>
  (kernel ??= import("../kernel.mjs")
    .then((m) => m.load(new URL("../kernel.wasm", import.meta.url)))
    .catch((error) => {
      console.warn("The WebAssembly kernel did not load, using JavaScript.", error);
      return null;
    }));

const metrics = (run) => run.metrics.toArray().map(([name, value]) => [name, value]);

const JOBS = {
  engine: async () => ((await fast()) ? "wasm" : "js"),
  async twin(seed, healing, hurt) {
    return (
      (await fast())?.twin(seed, healing, hurt) ??
      Float64Array.from((await lab()).twin(seed, healing, hurt).toArray(), (pair) => pair[0])
    );
  },
  async healing(world, condition, seed) {
    return (
      (await fast())?.healingRun(world, condition, seed) ?? metrics((await lab()).healing_run(world, condition, seed))
    );
  },
  async modules(condition, seed) {
    return (await fast())?.modulesRun(condition, seed) ?? metrics((await lab()).modules_run(condition, seed));
  },
  async lives(seed) {
    return (
      (await fast())?.livesRun(seed) ??
      (await lab())
        .lives_run(seed)
        .toArray()
        .map(([arm, run]) => [arm, metrics(run)])
    );
  },
  // `results` in the order of `plan(name)` in reproduce.js.
  csv: async (name, results) => (await import("./csv.js"))[name](await lab(), results),
};

self.onmessage = async ({ data: { name, args } }) => {
  try {
    postMessage({ result: await JOBS[name](...args) });
  } catch (error) {
    postMessage({ error: String(error?.message ?? error) });
  }
};
