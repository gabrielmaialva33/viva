// What each gesture leaves in the air and on the ground. Everything is counted in seconds since the gesture, never in frames.
// The stage takes care of the bodies, of the relief and of the rock.
import { pencil } from "./light.js";
import { GROUND_UP, LIT } from "./sheet.js";

const scatter = (i) => Math.abs(Math.sin(i * 12.9898 + 4.1) * 43758.5453) % 1;
const clamp = (t) => Math.min(1, Math.max(0, t));
const out = (t) => 1 - (1 - clamp(t)) ** 3;
const arc = (t) => 4 * t * (1 - t);
const turn = 2 * Math.PI;
const life = {
  step: 0.4,
  land: 0.8,
  splash: 1.24,
  crash: 1.55,
  quench: 1.27,
  care: 1.4,
  healed: 2.1,
  born: 1.45,
  bloom: 1.54,
  build: 0.92,
  leaf: 2.55,
  pollen: 2.2,
  gore: 1.52,
  drown: 1.85,
  fall: 1.38,
  smoulder: 1.3,
  crumble: 0.9,
};
/** A fire needs this long to be as large as it gets, in seconds. */
const CATCHES = 0.55;
/** How high the light of the god is, and how long it needs to open, in seconds of the screen and not of the valley. */
const BEAM = 150;
const OPENS = 0.4;
const ink = "#4a1241";
const milk = "#fff4e2";
const sun = "#ffd35c";
const foam = "#effcf9";
const sky = "#aee8ee";
const sap = "#a81c3a";
const red = "#df4a58";
const claret = "#5c0f2e";
const shine = "#ffdbb3";
const warm = [1, 0.72, 0.36];
const fire = [1, 0.42, 0.15];
const grass = ["#136b48", "#58b56b", "#beed79"];
const rose = ["#b73568", "#ff858e", "#fff0c5"];
const honey = ["#b25126", "#f69c35", "#ffe887"];
const stone = ["#533458", "#966391", "#e4abc6"];
const earth = ["#954453", "#db8e6e", "#ffcd94"];
const steam = ["#b69acc", "#e9d8ec", "#fbffff"];
const soot = ["#523653", "#775470", "#b88b99"];
const ash = ["#947a9e", "#bea6be", "#dfcddd"];
const shell = ["#80334a", "#e2a078", milk];
const pollen = ["#d28d46", "#ffdc76", "#ffffd9"];
const pulp = [claret, shine, milk];
const sapMist = [claret, sap, red];
/** Where a body burns, in the order in which it does: [x, y, width, height] from the middle of its feet. */
const CHARS = [
  ...[
    [-5, -3, 3, 2],
    [3, -4, 3, 3],
    [-1, -2, 3, 1],
    [-7, -6, 2, 3],
    [5, -8, 2, 3],
    [-6, -13, 3, 2],
    [2, -14, 4, 2],
  ],
  ...[
    [-2, -13, 3, 2],
    [-7, -10, 1, 3],
    [-3, -4, 3, 2],
    [1, -3, 3, 2],
    [6, -5, 1, 3],
    [-4, -12, 2, 2],
    [4, -12, 2, 2],
  ],
];
const heart = [4, 6, 7, 7, 7, 6, 5, 4, 3, 2, 1];

// A stone or a piece of shell jumps twice. The second jump is smaller, and ends on the same ground.
function flight(t) {
  if (t < 0.54) return arc(t / 0.54);
  if (t < 0.75) return arc((t - 0.54) / 0.21) * 0.16;
  return 0;
}

/** What cannot be drawn is left out, and the error is told once: one bad effect must never stop the picture. */
const failed = new Set();
export function attempt(draw) {
  try {
    draw();
  } catch (error) {
    const name = String(error?.message);
    if (failed.has(name)) return;
    failed.add(name);
    globalThis.reportError?.(error);
  }
}

/** Every shape is made of rows, so that each pixel of colour has its pixel of relief. */
export function create({ density = 1, still = false } = {}) {
  const pixel = 1 / density;
  const snap = (n) => Math.round(n * density) / density;
  const live = [];
  const frame = [];
  const stains = [];
  const kept = new Map();
  /** The fires on the ground that were seen in the last picture, by their number: when each one began, and where. */
  const fires = new Map();
  let round = 0;

  function emit(kind, at, time) {
    const continuous = kind === "burn";
    if (!continuous && !Object.hasOwn(life, kind)) return;
    if (continuous && !at.person) {
      const old = fires.get(at.id);
      // What already burns when the valley is opened does not begin again.
      const from = old?.from ?? (round && !still ? time : time - CATCHES);
      fires.set(at.id, { ...at, from, round });
      at = { ...at, grown: out((time - from) / CATCHES) };
    }
    const list = continuous ? frame : live;
    if (list.length >= 192) {
      // Steps never push out a gesture of the player.
      if (kind === "step") return;
      list.shift();
    }
    const place = Number.isFinite(at.id) ? at.id : at.x * 17 + at.y * 37;
    const seed = at.seed ?? scatter(place + (continuous || still ? 0 : time * 19)) * 1000;
    const event = { ...at, kind, time, seed };
    list.push(event);
    return event;
  }

  function stain(x, y, { seed = 0, size = 10, kind = "sap", age = 0, depth } = {}) {
    if (stains.length < 256) stains.push({ x, y, seed, size, kind, age: clamp(age), depth });
  }

  /** What does not change from one frame to the next is painted once, in colours and in relief, and then it is only two
   * pictures. `same` says what it depends on. What changes in every frame is painted as it is. */
  function keep({ pen, deep, dot }, name, same, paint) {
    const old = kept.get(name);
    if (!deep || old?.same !== same) {
      // Who has just changed may change again on the next frame.
      kept.set(name, { same, seen: round });
      return paint(dot);
    }
    old.seen = round;
    old.made ??= picture(paint);
    const { x, y, wide, high, drawing, relief } = old.made;
    pen.drawImage(drawing, x, y, wide, high);
    deep.drawImage(relief, x, y, wide, high);
  }
  /** The same for a flame, which takes another shape fourteen times a second: always on the same two pictures. The pens of the
   * card keep a copy of each picture, so there (`sheets` is false) a flame is painted as it is. */
  function flicker({ pen, deep, dot, sheets }, name, same, paint) {
    if (!sheets || !deep) return paint(dot);
    const old = kept.get(name);
    const now = old?.same === same ? old : { same, made: picture(paint, old?.made) };
    now.seen = round;
    kept.set(name, now);
    const { x, y, wide, high, drawing, relief } = now.made;
    pen.drawImage(drawing, x, y, wide, high);
    deep.drawImage(relief, x, y, wide, high);
  }
  function picture(paint, { drawing, relief } = {}) {
    const boxes = [];
    paint((colour, x, y, w = 1, h = 1, kind = "plain") => {
      const [left, top] = [Math.round(x * density), Math.round(y * density)];
      boxes.push([left, top, left + Math.round(w * density), top + Math.round(h * density), colour, kind]);
    });
    // The smallest stain has nothing to paint, and it is still a picture: without this the valley went on with a still screen.
    if (!boxes.length) boxes.push([0, 0, 1, 1, "#0000", "none"]);
    const edge = (side, far) => boxes.reduce((most, box) => far(most, box[side]), boxes[0][side]);
    const [left, top] = [edge(0, Math.min), edge(1, Math.min)];
    const size = { width: edge(2, Math.max) - left || 1, height: edge(3, Math.max) - top || 1 };
    [drawing, relief] = [drawing, relief].map((c) => Object.assign(c ?? document.createElement("canvas"), size));
    const [pen, deep] = [pencil(drawing), pencil(relief)];
    for (const [x, y, right, bottom, colour, kind] of boxes) {
      if (kind === "none") continue;
      pen.fillStyle = colour;
      deep.fillStyle = kind === "glows" ? LIT : GROUND_UP;
      for (const to of [pen, deep]) to.fillRect(x - left, y - top, right - x, bottom - y);
    }
    const [wide, high] = [size.width / density, size.height / density];
    return { x: left / density, y: top / density, wide, high, drawing, relief };
  }

  function draw(brush, { time, wind = 1, night = 0, season = 0, gore = true }) {
    round += 1;
    for (const mark of stains) {
      const { x, y, seed, size, kind, age } = mark;
      // The age only changes a few colours, and the length of some lights.
      const ages = [0.21, 0.35, 0.45, 0.52, 0.63].filter((a) => age > a).length;
      const lights = density > 1 && age < 0.45 ? [3, 6].map((i) => shineOf(age, blotOf(seed, size, i))) : "";
      const same = `${size} ${kind} ${ages} ${lights} ${gore}`;
      const spill = () => keep(brush, `${x} ${y} ${seed}`, same, (dot) => ground(dot, mark, gore));
      if (mark.depth === undefined) attempt(spill);
      else brush.put(mark.depth, spill);
    }
    stains.length = 0;
    // A fire that is not there any more goes out, and does not only disappear.
    for (const [id, f] of fires)
      if (f.round < round - 1) {
        fires.delete(id);
        if (!still) emit("smoulder", { x: f.x, y: f.y, depth: f.depth, wet: f.wet, seed: id }, time);
      }
    let count = 0;
    for (const event of live) {
      const age = (time - event.time) / life[event.kind];
      if (age >= 1) continue;
      live[count++] = event;
      if (age < 0) continue;
      const progress = still ? 0.36 : age;
      brush.put(event.depth ?? 984, () => paint(brush, event, progress, season, wind, night, gore));
    }
    live.length = count;
    for (const event of frame) {
      const elapsed = still ? 0.4 : time - (event.since ?? 0);
      brush.put(event.depth ?? 984, () => paint(brush, event, elapsed, season, wind, night, gore));
    }
    frame.length = 0;
    if (round % 60 === 0) for (const [name, { seen }] of kept) if (seen < round - 1) kept.delete(name);
  }

  function clear() {
    kept.clear();
    fires.clear();
    round = 0;
    live.length = 0;
    frame.length = 0;
    stains.length = 0;
  }

  function oval(dot, colour, x, y, rx, ry, kind = "plain") {
    if (rx < pixel / 2 || ry < pixel / 2) return;
    const wide = Math.max(pixel, snap(2 * rx));
    const high = Math.max(pixel, snap(2 * ry));
    const cut = snap(Math.min(ry * 0.55, rx * 0.46));
    if (!cut || high <= 2 * cut || wide <= 2 * cut || high <= 2 * pixel || wide <= 2 * pixel)
      return dot(colour, x - rx, y - ry, wide, high, kind);
    dot(colour, x - rx, y - ry + cut, wide, high - 2 * cut, kind);
    dot(colour, x - rx + cut, y - ry, wide - 2 * cut, cut, kind);
    dot(colour, x - rx + cut, y - ry + high - cut, wide - 2 * cut, cut, kind);
  }

  function glint(dot, x, y, reach, colour = sun) {
    const r = snap(reach);
    if (r < pixel) return;
    dot(colour, x - r, y, 2 * r + 1, 1, "glows");
    dot(colour, x, y - r, 1, 2 * r + 1, "glows");
    dot(milk, x, y, 1, 1, "glows");
    if (density > 1 && r > 2) {
      dot(milk, x + 0.5, y - r - 1, pixel, 2 * r + 3, "glows");
      if (density === 3) dot(foam, x - r + 1, y - 1.5, 2 * pixel, 2 * pixel, "glows");
    }
  }

  // The light takes the front edge first, and the circle breaks at the end.
  function ripple(dot, x, y, radius, t, colour, edge, height = 0.42) {
    if (t < 0 || t >= 1) return;
    const r = 1 + radius * (1 - (1 - t) ** 2);
    const rows = Math.max(1, Math.round(r * height * density));
    let prev = 0;
    for (let i = 0; i < rows; i++) {
      const far = snap(r * Math.sqrt(1 - ((rows - i - 0.5) / rows) ** 2));
      const width = Math.max(pixel, far - prev + pixel);
      const dy = (rows - i) * pixel;
      if (t < 0.58 || (i + 0.5) / rows > (t - 0.58) * 2.35) {
        for (let side = -1; side <= 1; side += 2) {
          const left = x + (side > 0 ? prev : -far);
          if (t < 0.78) dot(edge, left, y - dy, width, pixel);
          dot(colour, left, y + dy, width, pixel);
        }
      }
      prev = far;
    }
    if (density > 1 && t < 0.66) dot(colour, x - r / 2, y + rows * pixel + pixel, snap(r * 0.6), pixel);
  }

  function tuft(dot, x, y, r, tint, split, lean) {
    if (r < 0.45) return;
    const apart = (0.48 + split) * r;
    if (density === 1 && r < 1.9) {
      const w = Math.max(1, Math.round(r));
      dot(tint[0], x - w, y, 2 * w, w);
      dot(tint[1], x - apart - w, y - w + 1, w + 1, w);
      dot(tint[1], x + apart - 1, y - w + 1, w + 1, w);
      dot(tint[2], x - w + lean * r, y - w, w + 1, 1);
      return;
    }
    oval(dot, tint[0], x, y + r * 0.25, r * (1.2 - split), r * 0.72);
    oval(dot, tint[1], x + apart, y, r * 0.74, r * 0.65);
    oval(dot, tint[1], x - apart, y - r * 0.25, r * 0.7, r * 0.66);
    oval(dot, tint[2], x + lean * r, y - r * 0.64, r * 0.74, r * 0.61);
    if (density > 1 && r > 1.4) {
      oval(dot, tint[2], x - apart - 0.5, y - r * 0.6, r * 0.44, r * 0.26);
      if (density === 3) oval(dot, tint[0], x - r * 0.8, y + r * 0.6, r * 0.37, pixel);
    }
  }

  function petal(dot, x, y, size, tint, angle) {
    if (size < 0.4) return;
    const dx = Math.cos(angle) * size;
    const dy = Math.sin(angle) * size;
    const thick = Math.max(pixel, snap(size * (0.55 + 0.26 * Math.cos(angle * 2))));
    oval(dot, tint[0], x, y + pixel, thick, thick);
    oval(dot, tint[1], x + dx * 0.38, y + dy * 0.38, thick, thick);
    oval(dot, tint[2], x + dx * 0.77, y + dy * 0.77, thick * 0.68, thick * 0.68);
    if (density > 1) {
      dot(tint[0], x - dx * 0.75, y - dy * 0.75, pixel, 2 * pixel);
      if (size > 2) {
        dot(tint[0], x - dx * 0.46, y - dy * 0.46, pixel, pixel);
        dot(tint[2], x - dy * 0.36, y + dx * 0.36, 2 * pixel, pixel);
      }
      if (density === 3) dot(tint[2], x + dx * 0.23, y + dy * 0.23, 2 * pixel, pixel);
    }
  }

  function bead(dot, x, y, radius, wet, stretch = 0) {
    if (radius < pixel / 2) return;
    const tall = radius + stretch;
    if (density === 1 && radius < 1.85) {
      const h = Math.round(tall * 2);
      dot(wet ? claret : "#26609d", x - 1, y - tall, radius > 1.35 ? 3 : 2, h);
      dot(wet ? red : "#6cdfef", x - 1, y - tall + 1, 2, Math.max(1, h - 2));
      dot(wet ? shine : foam, x - 1, y - tall, 1, 1);
      return;
    }
    oval(dot, wet ? claret : "#26609d", x, y, radius, tall);
    oval(dot, wet ? red : "#6cdfef", x, y - pixel, radius * 0.8, tall * 0.8);
    dot(wet ? shine : foam, x - radius * 0.45, y - tall * 0.8, pixel, Math.max(pixel, snap(tall * 0.54)));
    if (density > 1 && radius > 1) dot(wet ? sap : "#349ac6", x, y + radius * 0.3, snap(radius * 0.7), pixel);
  }

  /** What was spilled, row by row: the edge goes in and out, and the light stays on the upper left. */
  function pool(dot, x, y, size, seed, dry, wet) {
    const rows = Math.max(2, Math.round(size * 0.42 * density));
    for (let j = -rows; j <= rows; j++) {
      const v = (j + 0.5) / (rows + 1);
      const reach = size * Math.sqrt(1 - v * v);
      const edge = (side) =>
        snap(reach * (0.8 + 0.05 * Math.sin(v * 4 + seed * side) + 0.09 * Math.sin(v * 11 - seed * 2 * side)));
      const [left, right] = [edge(1), edge(-1)];
      const top = y + j * pixel;
      dot(dry[0], x - left, top, left + right, pixel);
      if (j < rows - 1) dot(dry[1], x - left + pixel, top, Math.max(pixel, left + right - 2 * pixel), pixel);
      if (wet && v > -0.62 && v < 0.1) dot(dry[2], x - left * 0.7, top, snap(left * 0.9), pixel);
    }
    if (wet) dot(shine, x - size * 0.42, y - size * 0.2, Math.max(2 * pixel, snap(size * 0.24)), pixel);
  }

  /** How large each of the small drops around a stain is, and how long the light on it. */
  const blotOf = (seed, size, i) => size * (0.08 + scatter(seed - i) * 0.17);
  const shineOf = (age, r) => Math.max(pixel, snap(r * (0.52 - age)));

  function ground(dot, mark, gore) {
    const { x, y, seed, size, kind, age } = mark;
    const char = kind === "ash" || kind === "burned";
    const dry = char ? soot : [claret, age > 0.63 ? "#79203b" : sap, age > 0.35 ? sap : red];
    if (size < pixel * 0.5) return;
    if (gore) pool(dot, x, y, size, seed, dry, !char && age < 0.45);
    for (let i = gore ? 1 : 0; i < 7; i++) {
      const theta = i * 2.4 + seed;
      const far = i === 0 ? 0 : size * (0.95 + scatter(seed + i) * 0.5);
      const px = x + Math.cos(theta) * far;
      const py = y + Math.sin(theta) * far * 0.44;
      const r = i ? blotOf(seed, size, i) : size * 0.74;
      if (!gore) {
        petal(dot, px, py, Math.min(2, r * 0.63), i % 2 ? honey : shell, theta);
        continue;
      }
      if (density === 1 && i > 0) {
        const w = Math.max(1, Math.round(r * 1.8));
        const h = Math.max(1, Math.round(r));
        dot(dry[0], px - r, py, w, Math.max(1, Math.round(h / 2)));
        dot(dry[1], px - r, py - h / 2, w, h);
        if (h > 2 && !char && age < 0.52) dot(age < 0.21 ? shine : red, px - 1, py - h / 2, 2, 1);
        continue;
      }
      oval(dot, dry[0], px, py, r, r * 0.52);
      oval(dot, dry[1], px, py - pixel, r * 0.91, r * 0.42);
      if (r > 2) oval(dot, dry[2], px - r * 0.24, py - r * 0.26, r * 0.42, r * 0.16);
      if (!char && age < 0.45 && i % 3 === 0) dot(shine, px - r * 0.45, py - r * 0.4, shineOf(age, r), pixel);
    }
  }

  function paint(brush, event, t, season, wind, night, gore) {
    const { dot, light } = brush;
    const { kind, x, y, seed, cause, person } = event;
    const rand = (i) => scatter(seed + i * 17.23);
    const power = clamp(event.power ?? 1);
    const leaf = season === 2 ? honey : season === 3 ? steam : grass;
    const lit = (px, py, radius, colour, strength) => {
      if (strength > 0.02) light?.(px, py, radius, colour, strength * (0.85 + night * 0.35));
    };

    function dust(px, py, age, radius, count, tint) {
      if (age < 0 || age >= 1) return;
      for (let i = 0; i < count; i++) {
        const k = (age - rand(i) * 0.08) / (0.73 + rand(i + 8) * 0.19);
        if (k <= 0 || k >= 1) continue;
        const angle = ((i + rand(i + 16) * 0.4) * turn) / count;
        const r = radius * (0.22 + out(k) * 0.75);
        const size = (1.2 + radius * 0.17) * (0.72 + rand(i + 24) * 0.45) * out(k * 6) * (1 - k ** 1.45);
        tuft(dot, px + r * Math.cos(angle), py + r * 0.4 * Math.sin(angle) - 3 * k, size, tint, k, 0.2);
      }
    }

    function vapour(px, py, age, rise, size, tint, direction) {
      if (age <= 0 || age >= 1) return;
      const r = size * (0.25 + out(age * 1.7)) * (1 - age ** 1.6);
      const left = px + rise * age * age * wind * 0.31 + Math.sin(age * 6) * direction;
      tuft(dot, left, py - rise * age, r, tint, age, direction * 0.18);
      if (age > 0.5) oval(dot, tint[1], left - direction * 2, py - rise * age + 3, r * 0.44, r * 0.34);
    }

    function fragments(age, radius, count, broken) {
      for (let i = 0; i < count; i++) {
        const k = (age - rand(8 + i) * 0.055) / (0.83 + rand(i + 11) * 0.11);
        if (k < 0 || k >= 1) continue;
        const theta = ((i + rand(i) * 0.65) * turn) / count;
        const roll = 1 - (1 - Math.min(1, k / 0.82)) ** 2;
        const distance = radius * (0.57 + rand(i + 16) * 0.5) * roll;
        const px = x + Math.cos(theta) * distance + (broken ? (event.dx ?? 0) * 6 * roll : 0);
        const floor = y + Math.sin(theta) * distance * 0.42 + (broken ? (event.dy ?? 0) * 4 * roll : 0);
        const size = (1.2 + rand(i + 30) * 1.45) * clamp((1 - k) * 10);
        if (size < 0.45) continue;
        const lift = flight(k) * radius * (0.29 + rand(i + 23) * 0.61);
        const py = floor - lift - size * 0.65;
        const tint = broken ? (i === 0 ? honey : i % 2 ? shell : pulp) : stone;
        if (lift > 1) oval(dot, "#632c6c77", px, floor, size, 0.6);
        if (broken && !gore) petal(dot, px, py, size, i % 2 ? honey : rose, roll * 13);
        else if (density === 1) {
          const w = Math.round(size * 1.9);
          const h = Math.max(1, Math.round(size * 1.55));
          const left = px - w / 2;
          const top = py - h / 2;
          const chip = Math.sin(roll * 14 + theta) > 0 ? 1 : 0;
          dot(tint[0], left, top + 1, w, h);
          dot(tint[1], left + chip, top, Math.max(1, w - 1), h);
          dot(tint[2], left + chip, top, Math.max(1, w - 2), 1);
          if (broken && i === 0) dot(ink, px, py + 1, 1, 1);
        } else {
          const lean = Math.sin(roll * 14 + theta) * size * 0.5;
          oval(dot, tint[0], px, py, size, size * 0.85);
          oval(dot, tint[1], px + lean, py - pixel, size * 0.8, size * 0.65);
          dot(tint[2], px + lean - size * 0.55, py - size, Math.max(pixel, snap(size * 0.85)), pixel);
          if (broken && i % 2) dot(claret, px + lean, py + 0.5, pixel, 1);
          dot(tint[2], px + lean - size * 0.7, py - size, pixel, snap(size * 0.75));
        }
      }
    }

    function burst(age, force) {
      if (age < 0 || age >= 1) return;
      const reach = 8 + 19 * force;
      if (age < 0.14 && !person) {
        const r = reach * 0.44 * arc(age / 0.14);
        for (let i = 0; i < 5; i++) {
          const theta = (i * turn) / 5 + rand(5);
          const px = x + Math.cos(theta) * r * 0.77;
          const py = y - 5 + Math.sin(theta) * r * 0.64;
          oval(dot, gore ? sap : sun, px, py, r * 0.42, r * 0.34);
          oval(dot, gore ? red : milk, px, py - pixel, r * 0.31, r * 0.28);
        }
      }
      if (gore)
        ground(dot, { x, y: y + (person ? 4 : 0), seed, size: reach * 0.48 * out(age * 3), age: age * 0.5 }, true);
      else if (!person) dust(x, y, age, reach * 0.76, 4, earth);
      fragments(age, reach, Math.round(2 + force * (person ? 2 : 3)), true);
      if (!gore) return;
      for (let i = 0; i < 3 + (person ? 2 : 4) * force; i++) {
        const k = (age - 0.04 * rand(i)) / (0.4 + 0.19 * rand(i + 20));
        if (k <= 0) continue;
        const theta = (i + rand(i + 8) * 0.6) * 2.4;
        const far = reach * (0.54 + rand(i + 2) * 0.49);
        const dx = (Math.cos(theta) + (event.dx ?? 0) * 0.65) * far;
        const dy = (Math.sin(theta) * 0.35 + (event.dy ?? 0) * 0.5) * far;
        const high = (0.17 + rand(i + 10) * 0.59) * reach * (person || cause === "crushed" ? 0.58 : 1);
        const r = 0.78 + rand(i + 30) * 0.98;
        if (k >= 1) {
          oval(dot, claret, x + dx, y + dy, r * 1.34, r * 0.64);
          if (age < 0.68) dot(red, x + dx - 1, y + dy - 1, 2, 1);
          continue;
        }
        const px = x + dx * k;
        const py = y + dy * k - (1 - k) * 5 - arc(k) * high;
        for (let j = 1; j <= (density === 1 ? 1 : 3); j++) {
          const back = Math.max(0, k - j * 0.035);
          dot(sap, x + dx * back, y + dy * back - (1 - back) * 5 - arc(back) * high, 1, 1);
        }
        bead(dot, px, py, r, true, Math.abs(k - 0.5) * 1.4);
      }
    }

    function blaze(px, py, clock, size) {
      if (size < 0.06) return;
      const phase = Math.floor(clock * 14) / 14 + seed;
      const wave = Math.sin(phase * 12);
      const height = Math.max(2, Math.round((21 + wave * 3) * size * density));
      lit(px, py - 8 * size, 62 * size, fire, 1.14 + wave * 0.1);
      // Who burns moves, and a house does not.
      if (person) tongues(dot, px, py, phase, height, size);
      else
        flicker(brush, `flame ${px} ${py}`, `${phase} ${wind} ${size}`, (dot) =>
          tongues(dot, px, py, phase, height, size),
        );
    }
    // Each tongue is born inside the base. The wind moves its tip, never its foot.
    function tongues(dot, px, py, phase, height, size) {
      for (let tongue = -1; tongue <= 1; tongue++) {
        const rows = tongue === 0 ? height : Math.round(height * (0.53 + 0.18 * Math.sin(phase * 8 + tongue * 2)));
        const step = density === 1 && size > 0.72 ? 2 : 1;
        for (let row = 0; row < rows; row += step) {
          const k = row / rows;
          const bend = k * k * wind * 3.3 + Math.sin(k * 7 - phase * 9 + tongue) * k * 2.5;
          const cx = px + (tongue * (5 + k) + bend) * size;
          const h = Math.min(step, rows - row) * pixel;
          const cy = py - row * pixel - h + pixel;
          // The foot is round: a flame stands on a point and not on a board.
          const foot = Math.min(1, 0.62 + (row * pixel) / (5 * size));
          const radius =
            (tongue ? 3.5 : 6.2) * size * foot * (1 - k) ** 0.8 * (0.88 + 0.21 * Math.sin(k * 10 - phase * 6));
          dot("#e44627", cx - radius, cy, Math.max(pixel, snap(2 * radius)), h, "glows");
          if (k < 0.79) dot("#ff922f", cx - radius * 0.78, cy, Math.max(pixel, snap(1.54 * radius)), h, "glows");
          if (k < 0.5)
            dot(k < 0.23 ? "#fffbd2" : sun, cx - radius * 0.52, cy, Math.max(pixel, snap(radius)), h, "glows");
          if (density > 1 && !tongue && k > 0.12 && k < 0.6)
            dot("#ffe589", cx + Math.cos(k * 11 + phase * 9) * radius * 0.46, cy, pixel * 2, pixel, "glows");
        }
      }
    }

    function embers(px, py, clock, size) {
      for (let i = 0; i < 5; i++) {
        const k = (clock * (1.28 + rand(i + 9) * 0.6) + rand(i)) % 1;
        const left = px + size * ((rand(i + 2) - 0.5) * 15 + wind * 10 * k + Math.sin(6 * k + i) * 2);
        const top = py - size * (10 + k * (13 + rand(i + 15) * 15));
        dot(k < 0.45 ? sun : "#f37939", left, top, pixel, snap(2 - k), "glows");
        if (density > 1) dot(milk, left + pixel, top + pixel, pixel, pixel, "glows");
      }
    }

    /** What the fire has already eaten of a body: it begins at the feet and at the head, and leaves the face for the end. */
    function char(amount, top) {
      const many = Math.round(CHARS.length * amount);
      for (let i = 0; i < many; i++) {
        const [px, py, w, h] = CHARS[i];
        // What is over the face goes with the height of the body.
        const at = top + py - (py < -9 ? (event.tall ?? 0) : 0);
        dot(i % 3 ? "#371b3a" : "#251831", x + px, at, w, h);
        if (density > 1 || i % 4 === 1) dot("#e44627", x + px, at, pixel, pixel, "glows");
      }
    }

    if (kind === "burn" && person) {
      // The fire is behind the body, and in front of it there are only the small flames at the feet: the face has to be seen.
      if (event.part === "behind") {
        // It stands on the back and goes up over the head.
        const size = 0.5 + 0.65 * clamp(t * 4);
        blaze(x, y - 7 * size, t, size);
        return;
      }
      for (let i = 0; i < 3; i++) {
        const k = (t * 0.72 + i / 3 + rand(6)) % 1;
        vapour(x, y - 29, k, 15, 3.2, k < 0.42 ? soot : ash, i % 2 ? 2 : -2);
      }
      const high = y - (event.lift ?? 0);
      if (gore) char(0.15 + clamp(still ? 0.5 : (event.age ?? 0.6)) * 0.85, high);
      else {
        const k = (t * 1.35 + rand(0)) % 1;
        petal(dot, x + 5 + 6 * k * wind, y - 12 - k * 9, 1.9 * arc(k), honey, k * 7);
      }
      for (let side = -1; side <= 1; side += 2) {
        const phase = Math.floor(t * 14) / 14 + seed + side;
        tongues(dot, x + side * 5, y + 2, phase, Math.round((6 + 2 * Math.sin(phase * 11)) * density), 0.26);
      }
      // One on the head, which no tree hides, and which hides no face.
      const crown = Math.floor(t * 14) / 14 + seed;
      tongues(
        dot,
        x,
        high - 14 - (event.tall ?? 0),
        crown,
        Math.round((13 + 3 * Math.sin(crown * 12)) * density * (0.4 + 0.6 * clamp(t * 4))),
        0.5,
      );
      embers(x, y, t, 0.62);
    } else if (kind === "burn") {
      const size = event.grown ?? 1;
      for (let i = 0; i < 3; i++) {
        const k = (t * 0.72 + i / 3 + rand(6)) % 1;
        vapour(x, y - 12 * size, k, 32, 5.4 * size, k < 0.42 ? soot : ash, i % 2 ? 2 : -2);
      }
      // It jumps up when it catches.
      blaze(x, y, t, size < 1 ? size * (1 + 0.5 * arc(size)) : 1);
      embers(x, y, t, size);
    } else if (kind === "smoulder") {
      const left = 1 - t / 0.34;
      if (left > 0.1) blaze(x, y, t * life.smoulder, left);
      const tint = event.wet ? steam : ash;
      for (let i = 0; i < 5; i++) {
        const k = (t - i * 0.08) / (0.55 + rand(i + 4) * 0.13);
        const from = x + (rand(i) - 0.5) * 17;
        vapour(from, y - 2, k, 19 + 11 * rand(i + 8), 4.6, k < 0.3 && !event.wet ? soot : tint, i % 2 ? 2 : -2);
      }
      for (let i = 0; i < 6; i++) {
        if (t > 0.45 + rand(i + 3) * 0.5) continue;
        dot(t < 0.5 ? "#ff922f" : "#e44627", x + (rand(i) - 0.5) * 20, y + (rand(i + 7) - 0.5) * 7, 1, 1, "glows");
      }
    } else if (kind === "crumble") {
      // A rock that has fallen breaks where it lies.
      dust(x, y - 8, t * 1.4, 15, 5, stone);
      fragments(t, 21, 7, false);
    } else if (kind === "gore") {
      if (cause === "burned") vapour(x, y, t, 19, 4, soot, 2);
      if (cause === "drowned") ripple(dot, x, y, 14, t, foam, sky);
      burst((t - 0.025) / 0.975, power);
    } else if (kind === "fall") {
      const k = clamp(t / 0.71);
      const px = x + (event.dx ?? 1) * 7 * k;
      const py = y + k * k * (event.height ?? 46);
      if (k < 1 && !event.behind) {
        for (let i = 0; i < 4; i++) {
          const back = Math.max(0, k - i * 0.065);
          const left = px + Math.sin(i * 4) * (5 + i);
          const top = y + (event.height ?? 46) * back * back;
          if (gore) bead(dot, left, top, 1 + power * (i % 2) * 0.4, true, k * 2);
          else petal(dot, left, top, 1.6, honey, back * 12);
        }
      }
      dust(x, y, t * 1.5, 8, 3, earth);
      if (t >= 0.71 && !event.behind) dust(px, py, (t - 0.71) / 0.29, 11, 4, gore ? sapMist : earth);
    } else if (kind === "crash" || kind === "build" || kind === "land" || kind === "step") {
      const hit = kind === "crash";
      const small = kind === "step";
      // A stone in the hand of a viva does not do what a rock from the sky does.
      const reach = hit ? 9 + 16 * power : small ? 4 : kind === "land" ? 11 : 17;
      const age = (t - 0.04) / 0.96;
      if (event.wet && (small || kind === "land")) {
        ripple(dot, x, y, reach, t, foam, sky);
        for (let side = -1; side <= 1; side += 2) {
          const k = t * (side < 0 ? 1.42 : 1.73);
          if (k >= 1) continue;
          const left = x + side * (4 + k * reach * 0.6);
          bead(dot, left, y - arc(k) * (small ? 3 : 6), small ? 0.85 : 1.3, false, 0.6 * k);
        }
        return;
      }
      if (age < 0) return oval(dot, "#4a124159", x, y, reach * (0.5 - 4 * t), 2);
      if (hit && person) {
        burst(age, power * 0.86);
        if (gore) {
          const twitch = age < 0.54 ? Math.round(Math.max(0, Math.sin(age * 39)) * (1 - age) * 3) : 0;
          oval(dot, claret, x, y + 4, 12 * out(age * 12), 2.6);
          dot(ink, x + 10, y + 4, 6, 2);
          dot(ink, x + 15, y + 2 - twitch, 3, 4 + twitch);
          dot(milk, x + 15, y + 3 - twitch, 2, 1);
        }
      }
      if (hit && age < 0.023) {
        for (let side = -1; side <= 1; side += 2) {
          for (let i = 0; i < Math.round(reach / 3.6); i++) {
            const len = Math.round(reach) - 1 - i * 2;
            dot(milk, x + (side > 0 ? 0 : -len), y - 1 + i, len, 1, "glows");
          }
          glint(dot, x + side * reach * 0.72, y - 3, reach * 0.16);
        }
        lit(x, y, 2 * reach, warm, 1.24);
      }
      if (!small) ripple(dot, x, y, reach, age * 2.05, milk, "#e89b79");
      // The dust stays low over who was hit: what happened to them is what has to be seen.
      const clouds = small ? 1 : hit ? (person || power < 0.5 ? 3 : 5) : 4;
      dust(x, y, age, hit && person ? reach * 0.7 : reach, clouds, season === 3 ? steam : earth);
      if (hit && !event.breaks) fragments(age, reach, person ? 3 : 5, false);
      if (small || kind === "land") {
        for (let i = -1; i <= 1; i += 2) {
          const k = clamp(age * (i > 0 ? 1.18 : 1.36));
          const size = (small ? 1.25 : 2.1) * clamp(5 - 5 * k);
          petal(dot, x + i * (5 + out(k) * reach * 0.6), y - flight(k) * (small ? 3 : 4), size, leaf, i * k * 6);
        }
      }
    } else if (kind === "splash") {
      const wait = 0.045;
      if (t < wait) {
        oval(dot, "#255684", x, y, 6 - (t / wait) * 3, 2);
        return;
      }
      const age = (t - wait) / (1 - wait);
      const wide = 19;
      ripple(dot, x, y, wide, age, foam, sky);
      ripple(dot, x, y, wide * 0.7, (age - 0.19) * 1.48, sky, "#74cdea");
      for (let i = 0; i < 7; i++) {
        const k = (age - rand(i + 9) * 0.06) / (0.44 + rand(i + 21) * 0.31);
        if (k < 0 || k >= 1) continue;
        const side = i % 2 ? 1 : -1;
        const dx = wide * (0.32 + rand(i) * 0.8) * side;
        const dy = (rand(i + 3) - 0.5) * wide * 0.48;
        const high = wide * (0.4 + rand(i + 2) * 0.61);
        const px = x + dx * (0.23 + k * 0.77);
        const py = y + dy * k - high * arc(k);
        if (k < 0.45) {
          for (let n = 0; n < 5; n++) {
            const back = Math.max(0, k - n * 0.042);
            oval(dot, n < 2 ? foam : sky, x + dx * (0.23 + back * 0.77), y + dy * back - high * arc(back), 2, 1.5);
          }
        } else bead(dot, px, py, 0.85 + rand(i) * 0.72, false, k * 0.8);
      }
    } else if (kind === "drown") {
      const drift = event.dx ?? 1;
      for (let i = 0; i < 6; i++) {
        const k = (t - rand(i + 1) * 0.22) / (0.61 + rand(i) * 0.17);
        if (k <= 0 || k >= 1) continue;
        const px = x + drift * (k * 20 + rand(i + 12) * 8 - 4);
        const py = y + Math.sin(k * 4 + i) * 4;
        const r = arc(k) * (2 + rand(i + 5) * 4);
        if (gore) {
          oval(dot, "#a81c3a92", px, py, r * 1.4, r * 0.68);
          oval(dot, "#df4a5880", px + 1, py - 1, r, r * 0.47);
        } else petal(dot, px, py, r * 0.43, honey, k * 6);
        if (k < 0.6) {
          const by = py - k * (16 + 9 * rand(i + 7));
          oval(dot, foam, px, by, 1.7, 1.8);
          oval(dot, "#6fbadb", px + pixel, by + pixel, 1.2, 1.2);
        }
      }
      ripple(dot, x, y, 14, t, foam, sky);
    } else if (kind === "quench") {
      // Steam where there was water, and only smoke where there was none.
      const wet = event.wet ?? true;
      if (wet) ripple(dot, x, y, 12, t * 2, foam, sky);
      for (let i = 0; i < 5; i++) {
        const k = (t - i * 0.064) / (0.59 + rand(i + 4) * 0.15);
        const tint = wet ? steam : k < 0.35 ? soot : ash;
        vapour(x + (rand(i) - 0.5) * 15, y - 1, k, 21 + 9 * rand(i + 8), wet ? 5 : 4, tint, i % 2 ? 2 : -2);
      }
    } else if (kind === "care" || kind === "healed" || kind === "born") {
      const healed = kind === "healed";
      const born = kind === "born";
      const high = y - (born ? 8 : 14) - out(t) * (healed ? 17 : 5);
      const size = out((t - 0.05) * 5) * clamp((0.87 - t) * 3);
      lit(x, y - 7, healed ? 64 : 37, warm, size * (healed ? 1.48 : 0.92));
      ripple(dot, x, y, healed ? 21 : 13, t * 1.85, milk, sun);
      if (t < 0.19) glint(dot, x, y - 12, (healed ? 8 : 4) * arc(t / 0.19), sun);
      for (let i = 0; i < (healed ? 9 : born ? 4 : 6); i++) {
        const k = (t - rand(i + 6) * 0.13) / (0.68 + rand(i + 12) * 0.18);
        if (k < 0 || k >= 1) continue;
        const side = i % 2 ? -1 : 1;
        const angle = (0.18 + rand(i) * 0.78) * Math.PI;
        const far = (healed ? 21 : 13) * (0.72 + 0.26 * rand(i + 3));
        const px = x + side * (4 + far * (healed ? out(k * 2) : Math.sin(k * angle * 1.3)));
        const py = y + 2 - (healed ? 26 : 17) * flight(k) * (0.6 + rand(i + 14) * 0.64);
        petal(dot, px, py, (1.6 + rand(i)) * clamp(6 - k * 6), born ? grass : i % 3 ? rose : honey, k * 8 + i);
      }
      if (size < 0.15) return;
      if (healed) {
        // The two halves open together. Only a real cure has a heart.
        const r = size * (1 + 0.11 * Math.sin(t * 19));
        for (let side = -1; side <= 1; side += 2) {
          petal(dot, x + side * 9 * size, high + 2, 3.3 * size, honey, side < 0 ? 3.8 : -0.65);
          glint(dot, x + side * 14 * size, high - 6, 2.5 * size, milk);
        }
        const rows = Math.round(heart.length * r * density);
        const top = snap(high - 5 * r);
        for (let layer = 0; layer < 2; layer++) {
          for (let row = 0; row < rows; row++) {
            const index = (row * heart.length) / rows;
            const i = Math.floor(index);
            const next = heart[i + 1] ?? 0;
            const w = Math.max(pixel, snap((heart[i] + (density > 1 ? (next - heart[i]) * (index - i) : 0)) * r));
            const gap = Math.max(0, snap((2 - i) * r));
            const tint = !layer ? milk : i > 6 ? "#ce3152" : "#ff5370";
            const pad = layer ? 0 : Math.max(pixel, snap(0.84 * r));
            const py = top + row * pixel - pad;
            if (gap > pad) {
              const width = Math.max(pixel, w - gap + pad * 2);
              dot(tint, x - w - pad, py, width, pixel + pad * 2, layer ? "flat" : "glows");
              dot(tint, x + gap - pad, py, width, pixel + pad * 2, layer ? "flat" : "glows");
            } else dot(tint, x - w - pad, py, 2 * (w + pad), pixel + pad * 2, layer ? "flat" : "glows");
          }
        }
        dot(milk, x - 4 * r, high - 3 * r, Math.max(pixel, snap(2 * r)), Math.max(pixel, snap(2 * r)), "glows");
        if (density > 1) dot("#ffb29e", x + 3 * r, high - 4 * r, snap(3 * r), pixel, "flat");
      } else if (born) {
        dot(grass[0], x, high - 5 * size, 1, snap(5 * size));
        for (let side = -1; side <= 1; side += 2) {
          petal(dot, x + side * 3 * size, high - 5 * size, 3.5 * size, grass, side < 0 ? 3.68 : -0.54);
        }
        glint(dot, x + 3, high - 10, 2 * size);
      } else {
        for (let side = -1; side <= 1; side += 2) {
          glint(dot, x + side * (6 + 4 * size), high + (side === 1 ? 0 : 4), size * (side === 1 ? 3 : 2), sun);
        }
      }
    } else if (kind === "bloom") {
      const rise = event.height ?? 28;
      const top = out(t * 1.65);
      const bottom = out((t - 0.51) * 2.1);
      lit(x, y - rise * top, 29, warm, arc(t));
      dust(x, y, t * 2.2, 14, 4, earth);
      for (let side = -1; side <= 1; side += 2) {
        const step = density === 1 ? 2 : 1;
        for (let row = Math.ceil(rise * bottom * density); row < rise * top * density; row += step) {
          const k = row / (rise * density);
          const px = x + side * (10 + 5 * Math.sin(k * 4) - 6 * k ** 4);
          dot(grass[0], px, y - row * pixel, 2, step * pixel);
          dot(grass[2], px + pixel, y - row * pixel, 1, step * pixel);
          if (row % (7 * density) < step) petal(dot, px + side * 2, y - row * pixel, 2.6, leaf, side > 0 ? -0.7 : 3.85);
        }
        const tip = x + side * (10 + 5 * Math.sin(top * 4) - 6 * top ** 4);
        const r = 3.7 * clamp(t * 6) * clamp((1 - t) * 4);
        petal(dot, tip, y - top * rise, r, rose, -1.5 + side * 0.65);
        glint(dot, tip + side * 4, y - top * rise - 3, r * 0.57);
      }
    } else if (kind === "leaf") {
      const k = clamp(t / 0.74);
      const sway = Math.sin(k * 10 + rand(0) * 5) * 5 * Math.sin(k * Math.PI);
      const px = x + wind * (k * 14 + 2 * out((t - 0.74) * 10)) + sway;
      const floor = event.ground ?? y + 26;
      const py = y + (floor - y) * k - (t > 0.74 && t < 0.84 ? 1.5 * arc((t - 0.74) * 10) : 0);
      oval(dot, "#632c6c66", px, floor + 1, 2.5, pixel);
      petal(dot, px, py - 1, 3.2 * clamp((1 - t) * 9), leaf, k * 12.1);
    } else if (kind === "pollen") {
      for (let i = 0; i < 5; i++) {
        const k = (t - rand(i) * 0.21) / (0.61 + rand(i + 21) * 0.17);
        if (k <= 0 || k >= 1) continue;
        const px = x + k * wind * 13 + Math.sin(k * 7 + i * 4) * (i + 2);
        const py = y - k * (11 + rand(i + 13) * 14);
        if (i === 1) glint(dot, px, py, 2 * arc(k), sun);
        else petal(dot, px, py, arc(k) * (1 + rand(i + 6) * 0.7), pollen, k * 5);
      }
    }
  }

  /**
   * The light of the god: it falls from the sky and opens around a place. `since`: seconds of the screen since it was first
   * seen, so that it also opens while the time of the valley is stopped. `left`: how much of it is there, from 1 to 0.
   * Its sides are bright and its middle is clear: who stands in it is not painted over.
   */
  function beam({ pen, dot, light }, x, y, since, left, time) {
    const falls = still ? 1 : clamp(since / 0.16);
    const wide = 17 * left * (still ? 1 : 0.3 + 0.7 * out((since - 0.1) / OPENS));
    const [foot, top] = [Math.round(y), Math.round(y) - BEAM];
    const end = falls < 1 ? top + Math.round(BEAM * falls) : foot + Math.round(wide * 0.42);
    light?.(x, y - 10, 96 * left, [1, 0.8, 0.35], 1.5);
    const shape = (row) => {
      const k = (row - top) / BEAM;
      // It ends on the ground as round as what it lights there.
      const low = clamp((row + 1 - foot) / (wide * 0.42));
      const half = Math.max(1, snap(wide * (0.5 + 0.5 * Math.min(1, k)) * Math.sqrt(1 - low * low)));
      // Near the body only the sides are left.
      return [half, Math.min(1, Math.floor(k * 12) / 4 + 0.1), row > foot - 22, row < foot];
    };
    // Rows that are the same are one rectangle.
    for (let row = top, next = shape(top); row < end; ) {
      const [now, from] = [next, row];
      const [half, seen, body, over] = now;
      do {
        row += 2;
        next = shape(row);
      } while (row < end && next.every((v, i) => v === now[i]));
      const high = row - from;
      pen.fillStyle = "#ffcf4a";
      pen.globalAlpha = seen * (body ? 0.16 : 0.46);
      pen.fillRect(snap(x) - half, from, 2 * half, high);
      if (!body) {
        pen.fillStyle = "#fff3b8";
        pen.globalAlpha = seen * 0.5;
        const core = Math.max(1, snap(half * 0.42));
        pen.fillRect(snap(x) - core, from, 2 * core, high);
      }
      if (!over) continue;
      pen.globalAlpha = seen * 0.85;
      for (const side of [-half, half - 2]) dot("#ffb52e", snap(x) + side, from, 2, high, "glows");
      for (const side of [-half + 1, half - 2]) dot("#fff6c4", snap(x) + side, from, 1, high, "glows");
    }
    pen.globalAlpha = 1;
    if (falls < 1) return;
    // Gold goes up in it, never over the face.
    for (let i = 0; i < 10; i++) {
      const t = still ? i / 10 : (time * 0.3 + i * 0.37) % 1;
      const side = Math.sin(i * 2.4 + (still ? 0 : time * 0.7)) * wide * 0.7;
      const size = i % 3 ? 1 : 2;
      dot(i % 2 ? "#ffffff" : "#ffb52e", x + side, foot - 24 - t * 100, size, size, "glows");
    }
  }
  /** What it does on the ground, under the feet: a bright floor, a line around it, and one ring that goes out when it falls. */
  function floor({ pen, dot }, x, y, since, left) {
    const open = still ? 1 : out((since - 0.1) / OPENS);
    if (open <= 0) return;
    const wide = 19 * left * open;
    const high = Math.round(wide * 0.42);
    pen.fillStyle = "#ffe27a";
    pen.globalAlpha = 0.7;
    for (let row = -high; row < high; row++) {
      const half = snap(wide * Math.sqrt(1 - ((row + 0.5) / high) ** 2));
      pen.fillRect(snap(x) - half, Math.round(y) + row, 2 * half, 1);
    }
    pen.globalAlpha = 1;
    ripple(dot, x, y, wide, 0.5, "#fff6c4", "#ffb52e");
    if (!still) ripple(dot, x, y, 34, (since - 0.14) / 0.7, milk, sun);
  }

  return { emit, draw, stain, clear, beam, floor };
}
