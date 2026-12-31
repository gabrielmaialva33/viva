// Draws thousands of souls at once, straight into the pixels of a canvas. Shared by the figure "field" and the meadow.
import { SCENERY, SKY, SOIL, SOIL_DARK } from "../sprites.js";
import { stamp } from "../world.js";

/** Left to right: safe with food, safe, hostile with food, hostile. The numbers are the ones of the experiment. */
export const ORDER = [1, 0, 3, 2];
export const VALUE = { place: 0, pleasure: 1, satiety: 4, trust: 7, blows: 8, dead: 9, event: 10 };
const EVENT = { hurt: 1, kind: 2, moved: 3, died: 4, reborn: 5 };

const rgb = (hex) => (255 << 24) | (parseInt(hex.slice(5, 7), 16) << 16) | (parseInt(hex.slice(3, 5), 16) << 8) | parseInt(hex.slice(1, 3), 16);
const [INK, LEAF, RED, PALE, GHOST, GHOST_EYE] = ["#4a1241", "#1f8f4d", "#d8364a", "#e9c9e6", "#c79fc6", "#8a4f86"].map(rgb);
// Her body goes from mauve when she feels bad, through shell, to yellow when she feels good.
const MOOD = ["#b867ad", "#cd8cc4", "#e2b6d3", "#fff4e2", "#ffeab0", "#ffde7e", "#ffd35c"].map(rgb);
const shade = (pleasure) => MOOD[Math.max(0, Math.min(6, Math.round(3 + pleasure * 5)))];

const BIG = ["..l...", ".ll...", ".oooo.", "obbbbo", "obkbko", "obbbbo", ".oooo."];
const SMALL = [".l..", "obbo", "obbo", ".oo."];
const DOT = ["bb", "bb"];
const sizes = { big: BIG, small: SMALL, dot: DOT };
const pixels = Object.fromEntries(Object.entries(sizes).map(([name, rows]) => [name, rows.flatMap((row, y) => [...row].flatMap((letter, x) => (letter === "." ? [] : [[x, y, letter]])))]));

const scenery = Object.fromEntries(Object.entries(SCENERY).map(([name, rows]) => [name, stamp(rows)]));

/** A number between 0 and 1 that is always the same for the same soul. */
const lot = (id, salt) => {
  let h = Math.imul(id + 1, 0x9e3779b1) ^ Math.imul(salt, 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 15), 0x2c1b3c6d);
  return ((h ^ (h >>> 13)) >>> 0) / 4294967296;
};

export class Crowd {
  constructor(canvas, souls, sky = 26) {
    this.canvas = canvas;
    this.sky = sky;
    this.resize(souls);
  }

  resize(souls) {
    this.souls = souls;
    this.x = new Float32Array(souls).fill(-1);
    this.flash = new Float32Array(souls);
    this.backdrop = null;
  }

  /** The ground each place has, in art pixels. */
  measure() {
    const { width, height } = this.canvas;
    this.zone = width / 4;
    const room = (this.zone * (height - this.sky)) / (this.souls / 4);
    this.size = room > 90 ? "big" : room > 28 ? "small" : "dot";
    // Dots don't cover each other, so they need no rows.
    this.rows = this.size === "dot" ? 1 : Math.max(1, Math.floor((height - this.sky - 8) / (this.size === "big" ? 5 : 3)));
    this.backdrop = document.createElement("canvas");
    Object.assign(this.backdrop, { width, height });
    const pen = this.backdrop.getContext("2d");
    pen.fillStyle = SKY;
    pen.fillRect(0, 0, width, this.sky);
    pen.fillStyle = SOIL;
    pen.fillRect(0, this.sky, width, height - this.sky);
    pen.fillStyle = SOIL_DARK;
    for (let i = 1; i < 4; i++) for (let y = this.sky + 2; y < height; y += 4) pen.fillRect(Math.round(this.zone * i), y, 1, 2);
    const middle = (i) => this.zone * (i + 0.5);
    const put = (name, x, y) => pen.drawImage(scenery[name], Math.round(x), Math.round(y));
    pen.fillStyle = "#1f8f4d";
    for (let x = 0; x < width; x++) if (lot(x, 7) < 0.08) pen.fillRect(x, this.sky - 1, 1, 1);
    put("tree", middle(0) - 17, this.sky - 39);
    put("flowers", middle(1) - 13, this.sky - 13);
    put("bramble", middle(2) - 18, this.sky - 18);
    put("thorn", middle(3) - 16, this.sky - 14);
    put("thorn", middle(3) + 2, this.sky - 14);
    this.base = new Uint32Array(pen.getImageData(0, 0, width, height).data.buffer);
    this.frame = new ImageData(width, height);
    this.out = new Uint32Array(this.frame.data.buffer);
  }

  /** `passed` real seconds; `jump` puts everyone in place at once. */
  draw(view, stride, passed, jump = false) {
    const { width, height } = this.canvas;
    if (!this.backdrop || this.backdrop.width !== width || this.backdrop.height !== height) this.measure();
    this.out.set(this.base);
    const shape = pixels[this.size];
    const tall = sizes[this.size].length;
    const wide = sizes[this.size][0].length;
    const deep = height - this.sky - tall - 1;
    const glide = jump ? 1 : 1 - Math.exp(-passed * 5);
    // Row by row, so whoever is nearer covers whoever is behind.
    for (let row = 0; row < this.rows; row++) {
      for (let id = row; id < this.souls; id += this.rows) {
        const at = id * stride;
        const spot = ORDER.indexOf(view[at]) + 0.04 + lot(id, 3) * 0.9;
        const goal = spot * this.zone;
        this.x[id] = this.x[id] < 0 ? goal : this.x[id] + (goal - this.x[id]) * glide;
        const event = view[at + VALUE.event];
        if (event === EVENT.hurt) this.flash[id] = 0.5;
        else if (event === EVENT.reborn) this.flash[id] = -0.5;
        const left = Math.min(width - wide, Math.round(this.x[id]));
        const top = this.sky + 1 + Math.round(((row + lot(id, 5) * (this.rows > 1 ? 0.8 : 1)) / this.rows) * deep);
        const dead = view[at + VALUE.dead] > 0;
        const body = dead ? GHOST : this.flash[id] > 0 ? RED : this.flash[id] < 0 ? PALE : shade(view[at + VALUE.pleasure]);
        for (const [x, y, letter] of shape) {
          if (dead && letter === "l") continue;
          const place = (top + y) * width + left + x;
          this.out[place] = letter === "b" ? body : letter === "l" ? LEAF : dead ? GHOST_EYE : INK;
        }
        this.flash[id] -= Math.sign(this.flash[id]) * Math.min(Math.abs(this.flash[id]), passed);
      }
    }
    this.canvas.getContext("2d").putImageData(this.frame, 0, 0);
  }
}
