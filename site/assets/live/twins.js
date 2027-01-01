// Figure "twins": copies of her with the same random numbers, one of them never hurt. Under the ground, the difference
// in pleasure grows like a root, over the published average.
import { INK, SCENERY, SEED, SKY, SMALL, SOIL } from "../sprites.js";
import { stamp } from "../world.js";
import { button, calm, fit, make, whileSeen } from "./figure.js";
import { client } from "./pool.js";

const LENGTH = 1560; // seconds
const AWAY = 1200;
const BACK = 1500;
const STEP = 5; // seconds per point of the published line
const WIDTH = 224;
const GROUND = 46;
const HEIGHT = 120;
const DEEP = 0.48; // the difference at the bottom of the picture
const RED = "#a81c3a";
const GREEN = "#125934"; // the leaves are too light for a line on this soil
const LINES = { scarred: RED, healed: GREEN };
const PLACES = { spared: 0.2, scarred: 0.5, healed: 0.8 };

const art = Object.fromEntries(
  Object.entries({ ...SCENERY, ...SEED, ...SMALL }).map(([name, rows]) => [name, stamp(rows)]),
);

const two = (n) => String(n).padStart(2, "0");
const clock = (seconds) => `${two(Math.floor(seconds / 60))}:${two(seconds % 60)}`;

/** Mean of every STEP seconds, starting from zero, as in docs/assets/healing-trace.csv. */
const points = (gap) => [
  0,
  ...Array.from(
    { length: LENGTH / STEP },
    (_, i) => gap.subarray(i * STEP, (i + 1) * STEP).reduce((a, b) => a + b, 0) / STEP,
  ),
];

const jobs = client({ urgent: true });
async function live(seed) {
  const { run } = jobs;
  const [spared, scarred, healed] = await Promise.all([
    run("twin", seed, false, false),
    run("twin", seed, false, true),
    run("twin", seed, true, true),
  ]);
  const gap = (hurt) => hurt.map((value, i) => value - spared[i]);
  return { scarred: gap(scarred), healed: gap(healed) };
}

export async function twins(stage, plan, say, lang) {
  const published = (await fetch(plan.trace).then((r) => r.text()))
    .trim()
    .split("\n")
    .slice(1)
    .map((line) => line.split(",").map(Number));
  const known = { scarred: published.map((row) => row[1]), healed: published.map((row) => row[2]) };
  const [first, last] = plan.seeds;
  const number = new Intl.NumberFormat(lang === "zh-cn" ? "zh-CN" : lang, {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
    signDisplay: "negative",
  });
  const signed = (gap) => number.format(gap).replace("-", "−");

  const canvas = make("canvas", { role: "img", ariaLabel: say("text") });
  const names = make(
    "div",
    { className: "names" },
    ...Object.entries(PLACES).map(([who, at]) => {
      const name = make("span", { className: who }, say(who), make("b"));
      name.style.left = `${at * 100}%`;
      return name;
    }),
  );
  const ticks = make(
    "div",
    { className: "ticks" },
    ...[
      [0, "blows"],
      [AWAY, "leave"],
      [BACK, "back"],
    ].map(([seconds, key]) => {
      const tick = make("span", {}, make("b", { textContent: clock(seconds) }), " ", say(key));
      tick.style.left = `${(seconds / LENGTH) * 100}%`;
      return tick;
    }),
  );
  const picture = make("div", { className: "picture" }, canvas);
  const scrub = make("input", { type: "range", min: 0, max: LENGTH, step: STEP, value: 0, ariaLabel: say("scrub") });
  const minute = make("output");
  const status = make("p", { className: "status" });
  const play = button(say("play"), toggle, { className: "button strong" });
  const another = button(say("another"), () => show(seed === last ? first : seed + 1));
  const all = button(say("all", { n: last - first + 1 }), average);
  stage.append(
    names,
    picture,
    ticks,
    make(
      "p",
      { className: "key" },
      say("gap"),
      " ",
      make("span", { className: "dotted", textContent: say("published") }),
    ),
    make("div", { className: "scrub" }, scrub, minute),
    make("p", { className: "controls" }, play, another, all),
    status,
  );

  let seed = first;
  let lines = null;
  let time = 0;
  let playing = false;
  let shift = 0; // art pixels the ground has slid towards the other place
  let round = 0; // a newer request makes the older ones stale

  const wake = whileSeen(
    picture,
    () => playing || shift !== goal(),
    (passed) => {
      if (playing) {
        time = Math.min(LENGTH, time + passed * (time < 40 ? 8 : 70));
        if (time === LENGTH) playing = false;
      }
      const step =
        Math.sign(goal() - shift) * Math.min(Math.abs(goal() - shift), Math.max(1, Math.round(passed * 500)));
      shift += step;
      refresh();
    },
    0.6,
  );
  const goal = () => (time >= AWAY && time < BACK ? WIDTH : 0);

  function toggle() {
    if (!playing && time === LENGTH) time = 0;
    playing = !playing;
    refresh();
    wake({ now: true });
  }
  calm.addEventListener("change", () => calm.matches && playing && toggle());
  scrub.addEventListener("input", () => {
    playing = false;
    time = Number(scrub.value);
    shift = goal();
    refresh();
  });

  async function show(next, start = !calm.matches) {
    const mine = ++round;
    seed = next;
    jobs.cancel();
    status.textContent = say("waiting");
    const gaps = await live(seed).catch((error) => {
      if (mine === round) throw error;
    });
    if (mine !== round || !gaps) return;
    lines = { scarred: points(gaps.scarred), healed: points(gaps.healed) };
    status.textContent = say("seed", { seed });
    time = start ? 0 : LENGTH;
    shift = goal();
    playing = start;
    refresh();
    wake();
  }

  async function average() {
    const mine = ++round;
    jobs.cancel();
    playing = false;
    time = LENGTH;
    shift = goal();
    const total = { scarred: new Float64Array(LENGTH), healed: new Float64Array(LENGTH) };
    let done = 0;
    const count = last - first + 1;
    // Added in the order of the seeds: a sum of floats depends on it.
    const gaps = Array.from({ length: count }, (_, i) => live(first + i));
    gaps.forEach((gap) => gap.catch(() => {}));
    for (const gap of gaps) {
      const found = await gap.catch(() => null);
      if (mine !== round || !found) return;
      done++;
      for (const who of ["scarred", "healed"]) found[who].forEach((value, i) => (total[who][i] += value));
      lines = {
        scarred: points(total.scarred.map((v) => v / done)),
        healed: points(total.healed.map((v) => v / done)),
      };
      status.textContent = say("averaged", { n: done });
      refresh();
    }
    const all = known.scarred.length * 2;
    const wrong = ["scarred", "healed"].flatMap((who) =>
      known[who].filter((value, i) => Math.abs(value - lines[who][i]) > 0.0000501),
    ).length;
    status.textContent += `. ${say(wrong ? "other_line" : "same_line", { n: wrong || all, all })}`;
  }

  function refresh() {
    play.textContent = say(playing ? "pause" : time === LENGTH ? "again" : "play");
    scrub.value = time;
    const moment = Number(scrub.value); // the steps of the slider
    minute.textContent = clock(moment);
    scrub.ariaValueText = say("moment", { m: Math.floor(moment / 60), s: moment % 60 });
    for (const [i, who] of Object.keys(PLACES).entries()) {
      names.children[i].lastChild.textContent = signed(
        lines && who !== "spared" ? lines[who][Math.round(moment / STEP)] : 0,
      );
    }
    draw();
  }

  function draw() {
    const pen = canvas.getContext("2d");
    const { width } = canvas;
    pen.fillStyle = SKY;
    pen.fillRect(0, 0, width, GROUND);
    pen.fillStyle = SOIL;
    pen.fillRect(0, GROUND, width, HEIGHT - GROUND);
    const put = (name, x, y) => pen.drawImage(art[name], Math.round(x), Math.round(y));

    // The place she is in, then the other one to the right.
    put("cloud", width * 0.62, 3);
    for (const x of [-14, width * 0.27, width - 22]) put("tree", x - shift, GROUND - 39);
    for (const x of [6, width * 0.32, width - 34]) put("flowers", x + WIDTH - shift, GROUND - 13);

    const x = (seconds) => (seconds / LENGTH) * width;
    const y = (gap) => GROUND + 4 + Math.round((-gap / DEEP) * (HEIGHT - GROUND - 8));
    pen.fillStyle = "#f09fe2";
    pen.fillRect(Math.round(x(AWAY)), GROUND, Math.round(x(BACK) - x(AWAY)), HEIGHT - GROUND);
    pen.fillStyle = "#75406b";
    for (let i = 0; i < width; i += 4) pen.fillRect(i, y(0), 2, 1);

    const root = (values, color, until, dotted) => {
      pen.fillStyle = color;
      let before = null;
      for (let column = 0; column < width; column++) {
        const seconds = (column / width) * LENGTH;
        if (seconds > until) break;
        const at = y(values[Math.round(seconds / STEP)]);
        if (dotted ? column % 3 === 0 : true) {
          const top = before === null ? at : Math.min(at, before + Math.sign(at - before));
          const low = before === null ? at : Math.max(at, before + Math.sign(at - before));
          pen.fillRect(column, top, 1, dotted ? 1 : low - top + 1);
        }
        before = at;
      }
    };
    root(known.scarred, INK, LENGTH, true);
    root(known.healed, INK, LENGTH, true);
    if (lines) for (const who of ["scarred", "healed"]) root(lines[who], LINES[who], time);
    if (time < LENGTH) {
      pen.fillStyle = INK;
      pen.fillRect(Math.round(x(time)), GROUND, 1, HEIGHT - GROUND);
    }

    for (const [who, at] of Object.entries(PLACES)) {
      const gap = lines && who !== "spared" ? lines[who][Math.round(time / STEP)] : 0;
      const struck = who !== "spared" && time > 0 && time < 9;
      const face =
        struck || gap < -0.12 ? "HURT" : gap < -0.02 ? "SAD" : who === "healed" && time > 60 ? "HEALED" : "AWAKE";
      const left = Math.round(at * width) - 7;
      put(face, left, GROUND - 14 - (playing && face !== "HURT" && Math.floor(time / 35) % 2 ? 1 : 0));
      if (struck && Math.floor(time * 2) % 4 < 2) put("bolt", left + 5, GROUND - 30);
    }
  }

  fit(canvas, WIDTH, HEIGHT, draw);
  await show(first);
}
