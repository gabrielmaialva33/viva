// How each body looks: the seed of the site, with what its genes gave it. A shell is the cap of an acorn, wax shines, cork
// is a ring around the waist, feet are longer, and a shoot has flowers. Who ate the fruit has gold in the eyes.
import { COLORS } from "../assets/sprites.js";
import { bare, lay } from "./face.js";
import { PLAIN, pencil } from "./light.js";

/** The sprite has room around it, in original pixels: for the flowers above, the ring at both sides and the feet below. */
export const ROOM = { left: 2, top: 5, width: 18, height: 23 };
const SIDE = 14;
const rgb = (hex) => [1, 3, 5].map((i) => Number.parseInt(hex.slice(i, i + 2), 16));
/** The skin of each clan: who descends from the same one has the same. The first is the one of the site. */
const CLANS = ["#fff4e2", "#ffe0b8", "#ffd2cf", "#e9e6b4", "#e6d3ef", "#cfe6de", "#f3c9a0"].map(rgb);
const CAP = ["#6b2a2c", "#a3522f", "#d1813f"].map(rgb);
const CORK = ["#8a4a2c", "#d99a4e", "#f6cd83"].map(rgb);
const GOLD = rgb("#ffc93c");

export function wardrobe({ young, old, round, density }) {
  const made = new Map();
  const base = new Map();
  const size = { width: ROOM.width * density, height: ROOM.height * density };
  const canvas = () => Object.assign(document.createElement("canvas"), size);
  const pixels = (drawing) => {
    if (!base.has(drawing)) {
      const pen = canvas().getContext("2d", { willReadFrequently: true });
      pen.drawImage(drawing, ROOM.left * density, ROOM.top * density, SIDE * density, SIDE * density);
      base.set(drawing, pen.getImageData(0, 0, size.width, size.height));
    }
    const { data } = base.get(drawing);
    return new ImageData(new Uint8ClampedArray(data), size.width, size.height);
  };

  function make(mood, aged, genes, knows, clan) {
    const skin = pixels((aged ? old : young)[mood]);
    if (mood !== "GHOST") bare(skin, ROOM.left * density, ROOM.top * density, density);
    const bump = pixels(round[mood]);
    const outline = rgb(COLORS.o);
    const at = (x, y) => (y * size.width + x) * 4;
    const paint = (x, y, colour, flat = true) => {
      const i = at(x, y);
      skin.data.set([...colour, 255], i);
      if (flat) bump.data.set([128, 238, PLAIN, 255], i);
    };
    /** A rectangle in original pixels of the seed. */
    const block = (x, y, w, h, colour) => {
      for (let j = 0; j < h * density; j++)
        for (let i = 0; i < w * density; i++)
          paint(Math.round((ROOM.left + x) * density) + i, Math.round((ROOM.top + y) * density) + j, colour);
    };
    const tint = CLANS[clan % CLANS.length];
    for (let py = 0; py < size.height; py++)
      for (let px = 0; px < size.width; px++) {
        const i = at(px, py);
        if (!skin.data[i + 3]) continue;
        const [x, y] = [px / density - ROOM.left, py / density - ROOM.top];
        const [r, g, b] = skin.data.subarray(i, i + 3);
        const light = (r * 0.3 + g * 0.59 + b * 0.11) / 255;
        const pale = light > 0.72 && Math.max(r, g, b) - Math.min(r, g, b) < 90;
        if (y >= 4 && pale) {
          const shine = 0.16 * genes.wax;
          const k = [tint[0] / 255, tint[1] / 244, tint[2] / 226];
          [r, g, b].forEach((v, c) => {
            skin.data[i + c] = v * k[c] * (1 - shine) + [255, 250, 205][c] * shine;
          });
        }
        // The cap of an acorn comes down over the head as the shell grows.
        const brim = genes.shell ? 5 + genes.shell * 0.9 : 0;
        if (pale && y >= 4 && y < brim) {
          const scales = (Math.floor(x + (Math.floor(y) % 2)) + 20) % 2;
          paint(px, py, y > brim - 1 / density ? CAP[0] : scales ? CAP[1] : CAP[2], false);
        }
        if (knows && mood === "AWAKE" && y >= 8 && y < 9 && light < 0.25 && x > 2 && x < 11.5) {
          if (x % 1 < 0.67) paint(px, py, GOLD, false);
        }
      }
    if (genes.wax >= 2) {
      block(3, 6, 1, 1, [255, 255, 255]);
      if (genes.wax > 2) block(2, 7, 1, 2, [255, 255, 255]);
    }
    if (genes.cork) {
      // A ring to float around the waist: a band in front, and round where it goes behind the body at both sides.
      const out = Math.min(2, genes.cork - 1);
      const from = 1 - out;
      const row = (y, x, wide, colour, rim = outline) => {
        block(x, y, wide, 1, colour);
        block(x - 1, y, 1, 1, rim);
        block(x + wide, y, 1, 1, rim);
      };
      if (!out) block(3, 12, 8, 1, CORK[1]);
      else {
        row(11, from, 14 - 2 * from, CORK[2]);
        row(12, from + 1, 12 - 2 * from, CORK[1]);
        for (const [x, rim] of [
          [from + 1, from],
          [12, 13 - from],
        ]) {
          block(x, 10, out, 1, CORK[2]);
          block(rim, 10, 1, 1, outline);
          if (out > 1) block(x === 12 ? 13 : 0, 9, 1, 1, outline);
        }
        for (const x of [2, 11]) block(x, 11, 1, 2, CORK[0]);
      }
    }
    // Everyone has feet that can be seen, and the gene makes them longer.
    const legs = mood === "GHOST" ? 0 : 1 + genes.feet;
    if (legs) {
      for (const x of [3, 9]) {
        block(x, 13, 3, legs, tint);
        for (const side of [x - 0, x + 2]) block(side, 13, 1, legs, outline);
        block(x - (genes.feet > 2 ? 1 : 0), 13 + legs, genes.feet > 2 ? 4 : 3, 1, outline);
      }
    }
    const petals = [rgb(COLORS.p), rgb(COLORS.y)];
    const flower = (x, y) => {
      block(x, y + 1, 3, 1, petals[0]);
      block(x + 1, y, 1, 3, petals[0]);
      block(x + 1, y + 1, 1, 1, petals[1]);
    };
    if (genes.shoot && mood !== "GHOST") {
      block(5, -1, 1, 2, rgb(COLORS.g));
      if (genes.shoot === 1) block(6, -1, 2, 1, rgb(COLORS.l ?? COLORS.g));
      else flower(4, -3);
      if (genes.shoot > 2) flower(8, -2);
    }
    const [drawing, relief] = [canvas(), canvas()];
    pencil(drawing).putImageData(skin, 0, 0);
    pencil(relief).putImageData(bump, 0, 0);
    return { drawing, relief, legs };
  }
  return (mood, aged, genes, knows, clan) => {
    const key = `${mood} ${aged} ${Object.values(genes).join("")} ${knows} ${clan % CLANS.length}`;
    if (!made.has(key)) {
      if (made.size > 400) made.clear();
      made.set(key, make(mood, aged, genes, knows, clan));
    }
    return made.get(key);
  };
}

/** Draws a body in a pose with the middle of its feet at x, y. Everything lands on whole pixels. */
export function dress(to, drawing, legs, pose, x, y, { flip, density, face, knows, small }) {
  const d = density;
  const unit = (v) => Math.round(v * d);
  // A vivinha is two pixels lower and narrower, and has the same face, feet and shoot.
  const grows = small ? -2 : 0;
  const [tall, wide] = [unit(pose.tall + grows), unit(pose.wide + grows)];
  const foot = unit(y) - unit(pose.lift);
  const left = unit(ROOM.left);
  const top = unit(ROOM.top);
  const smooth = to.imageSmoothingEnabled;
  to.save();
  to.scale(1 / d, 1 / d);
  to.translate(unit(x) + unit(pose.dx), foot);
  if (flip !== pose.turn) to.scale(-1, 1);
  to.imageSmoothingEnabled = false;
  if (pose.sunk) {
    to.beginPath();
    to.rect(-12 * d, -40 * d, 24 * d, 40 * d);
    to.clip();
    to.translate(0, unit(pose.sunk));
  }
  /** From rows a to b of the seed, `high` pixels high, ending `up` pixels over the feet, and `push` pixels forward. */
  const slice = (a, b, high, up, push) => {
    const [sy, sh] = [top + a * d, (b - a) * d];
    if (high <= 0) return;
    if (!wide) return to.drawImage(drawing, 0, sy, 18 * d, sh, push - left - 7 * d, -up - high, 18 * d, high);
    const [l, r] = [push - 7 * d - Math.floor(wide / 2), push + 7 * d + Math.ceil(wide / 2)];
    to.drawImage(drawing, 0, sy, left + 5 * d, sh, l - left, -up - high, left + 5 * d, high);
    to.drawImage(drawing, left + 5 * d, sy, 4 * d, sh, l + 5 * d, -up - high, r - l - 10 * d, high);
    to.drawImage(drawing, left + 9 * d, sy, left + 5 * d, sh, r - 5 * d, -up - high, left + 5 * d, high);
  };
  const feet = (1 + legs) * d;
  for (const side of [0, 1]) {
    // A kicking foot goes up under the body.
    const up = pose.kick === side + 1 ? d : 0;
    const sx = side ? left + 7 * d : 0;
    to.drawImage(
      drawing,
      sx,
      top + 13 * d,
      left + 7 * d,
      feet,
      side ? 0 : -left - 7 * d,
      -feet - up,
      left + 7 * d,
      feet,
    );
  }
  let up = feet;
  // Who leans goes forward from the feet up, one whole step at a time.
  const lean = pose.lean ?? 0;
  const [belly, chest, head] = [unit(lean / 3), unit((lean * 2) / 3), unit(lean)];
  slice(8, 13, 5 * d, up, belly);
  slice(6, 8, 2 * d + tall, up + 5 * d, chest);
  if (pose.look && !face) {
    // The eyes go to one side: what is between the edges of the face moves, and its edges stay.
    const [sx, to_] = pose.look > 0 ? [3, 4] : [3, 2];
    const many = (pose.look > 0 ? 8 : 9) * d;
    const at = belly - 7 * d;
    to.drawImage(drawing, left + sx * d, top + 8 * d, many, 2 * d, at + to_ * d, -up - 5 * d, many, 2 * d);
  }
  if (pose.up && !face) {
    // The eyes go up by one, and the skin of the chin closes the place where they were.
    const row = (from, to_, high) =>
      to.drawImage(
        drawing,
        left + 4 * d,
        top + from * d,
        7 * d,
        high,
        belly - 3 * d,
        -up - (13 - to_) * d,
        7 * d,
        high,
      );
    row(8, 7, 2 * d);
    row(12, 9, d);
  }
  up += 5 * d + Math.max(0, 2 * d + tall);
  slice(4, 6, 2 * d, up, head);
  if (face) {
    const looks = pose.look || pose.up ? { ...face, gx: Math.sign(pose.look ?? 0), gy: pose.up ? -1 : 0 } : face;
    // The face of a vivinha is not narrower, or its eyes would touch.
    lay(to, looks, { up: feet, push: belly, wide: unit(pose.wide), density: d, knows });
  }
  up += 2 * d;
  // The shoot, with its flowers, has a life of its own.
  const high = top + 4 * d;
  to.drawImage(
    drawing,
    0,
    0,
    18 * d,
    high,
    head - left - 7 * d + unit(pose.sway),
    -up - high + unit(pose.nod),
    18 * d,
    high,
  );
  to.restore();
  to.imageSmoothingEnabled = smooth;
}
