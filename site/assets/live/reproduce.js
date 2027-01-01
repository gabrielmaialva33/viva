// "Run the whole experiment here": every job of the experiment in this browser, then the published CSV line by line.
import { button, make } from "./figure.js";
import { client } from "./pool.js";

const range = (from, count) => Array.from({ length: count }, (_, i) => from + i);

/** The jobs of each experiment in the order csv.js expects, and about how many hours of her life they add up to. */
const PLANS = {
  healing: {
    jobs: range(0, 4).flatMap((world) =>
      range(201, 40).flatMap((seed) => range(0, 3).map((condition) => [world, condition, seed])),
    ),
    hours: 5600,
  },
  modules: { jobs: range(1, 20).flatMap((seed) => range(0, 17).map((condition) => [condition, seed])), hours: 2600 },
  lives: { jobs: range(301, 160).map((seed) => [seed]), hours: 3200 },
};

/** CSV lines as {name, mean, error}. A line that starts a new table keeps its rows apart from the ones before. */
function read(lines) {
  let table = "";
  return lines.flatMap((line) => {
    const cells = line.split(",");
    const [mean, error] = cells.slice(-2);
    if (mean === "mean") {
      table = cells[0];
      return [];
    }
    return [{ key: `${table}:${cells.slice(0, -2)}`, name: cells.slice(0, -2).join(", "), mean, error }];
  });
}

const equal = (a, b) => a && b && Number(a.mean) === Number(b.mean) && Number(a.error) === Number(b.error);

export function reproduce(plan, csv, say, lang) {
  const { jobs, hours } = PLANS[plan.job];
  const number = new Intl.NumberFormat(lang === "zh-cn" ? "zh-CN" : lang);
  const facts = { runs: number.format(jobs.length), hours: number.format(hours) };
  const note = make("p", { textContent: say("redo_note", facts) });
  const cells = make("canvas", { className: "cells", hidden: true });
  const status = make("p", { className: "status" });
  status.role = "status";
  const result = make("div");
  // The same button starts and stops, so the keyboard stays where it is.
  const start = button(say("redo"), () => (running ? halt() : go()), { className: "button strong" });
  const { run, cancel } = client();
  let running = false;
  let stopped = false;
  function halt() {
    stopped = true;
    cancel();
  }

  // One square per run, filled as it ends.
  const columns = 60;
  const pen = cells.getContext("2d");
  function dot(i, color) {
    pen.fillStyle = color;
    pen.fillRect((i % columns) * 4, Math.floor(i / columns) * 4, 3, 3);
  }

  async function go() {
    stopped = false;
    running = true;
    start.textContent = say("stop");
    status.className = "status";
    cells.hidden = false;
    result.replaceChildren();
    cells.width = columns * 4 - 1;
    cells.height = Math.ceil(jobs.length / columns) * 4 - 1;
    jobs.forEach((_, i) => dot(i, "#f3c6ea"));
    const began = performance.now();
    let done = 0;
    let told = 0;
    try {
      const results = await Promise.all(
        jobs.map(async (job, i) => {
          const metrics = await run(plan.job, ...job);
          done++;
          dot(i, "#4a1241");
          const spent = (performance.now() - began) / 1000;
          if (spent - told > 0.5) {
            told = spent;
            status.textContent = `${say("progress", { done, runs: facts.runs })}, ${say("left", { s: Math.ceil((spent / done) * (jobs.length - done)) })}`;
          }
          return metrics;
        }),
      );
      const seconds = (performance.now() - began) / 1000;
      const [lines, engine, published] = await Promise.all([
        run("csv", plan.job, results),
        run("engine"),
        fetch(csv).then((r) => r.text()),
      ]);
      compare(read(published.trim().split("\n")), read(lines), number.format(Number(seconds.toPrecision(2))), engine);
    } catch (error) {
      cancel();
      status.textContent = stopped ? "" : say("broken", { why: error.message });
      cells.hidden = true;
    }
    running = false;
    start.textContent = say("redo");
  }

  function compare(there, here, s, engine) {
    const mine = new Map(here.map((row) => [row.key, row]));
    const matches = (row, key) => Number(row[key]) === Number(mine.get(row.key)?.[key]);
    const same = there.reduce((sum, row) => sum + matches(row, "mean") + matches(row, "error"), 0);
    const total = there.length * 2;
    const known = new Set(there.map((row) => row.key));
    const rows = [
      ...there.map((row) => [row.name, row, mine.get(row.key)]).sort((a, b) => equal(a[1], a[2]) - equal(b[1], b[2])),
      ...here.filter((row) => !known.has(row.key)).map((row) => [row.name, null, row]),
    ];
    const show = (row) => (row ? `${row.mean} ± ${row.error}` : say("new"));
    const counts = { same: number.format(same), n: number.format(total) };
    status.className = "status verdict";
    status.textContent = say(same === total ? "identical" : "different", counts);
    result.replaceChildren(
      ...(same === total || !plan.words[lang].differs ? [] : [make("p", { textContent: say("differs") })]),
      make("p", { textContent: say("took", { hours: facts.hours, s, engine: say(engine) }) }),
      make(
        "details",
        {},
        make("summary", { textContent: say("rows") }),
        make(
          "div",
          { className: "wide", tabIndex: 0 },
          make(
            "table",
            {},
            make(
              "thead",
              {},
              make("tr", {}, ...["row", "there", "here"].map((key) => make("th", { textContent: say(key) }))),
            ),
            make(
              "tbody",
              {},
              ...rows.map(([name, a, b]) =>
                make(
                  "tr",
                  { className: a && !equal(a, b) ? "differs" : "" },
                  make("td", { textContent: name }),
                  make("td", { textContent: show(a) }),
                  make("td", { textContent: b ? show(b) : "" }),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }

  return make(
    "div",
    { className: "reproduce" },
    note,
    make("p", { className: "controls" }, start),
    cells,
    status,
    result,
  );
}
