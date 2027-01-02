// The face of a seed. What it shows is what the kernel says that they feel (pleasure, arousal, dominance and the needs of
// the body), one part at a time: lids follow arousal, the mouth follows pleasure, brows follow dominance. Nothing here
// decides a feeling. What they think of the player changes only where they look and how they stand.
//
// Who knows more about faces than this file: Arellano and others, "Mood and its mapping onto facial expressions" (which
// part moves with which axis), Ruhland and others, "A review of eye gaze" (blinks, glances), Yan and others, 2013 (a
// micro-expression is shorter than half a second), and the talks about The Last Guardian and Red Dead (attention).
import { COLORS, INK } from "../assets/sprites.js";
import { pencil } from "./light.js";

// ---------------------------------------------------------------------------------------------------------------------
// The parts, for one, two and three pixels in each one of the seed. k ink, i iris, w light, l lid, p and q blush,
// r inside of the mouth, t tongue, z water. Eyes are the left one; what is not the same from both sides is turned around.
const INKS = {
  k: INK,
  i: INK,
  w: "#ffffff",
  l: "#8f5a7c",
  p: COLORS.p,
  q: "#ff6a7c",
  r: "#b3263f",
  t: "#ff8f9a",
  z: "#4fa9ee",
  y: "#bfe6ff",
};
const GOLD = "#ffc93c";
/** `n` empty rows, and then the drawn ones. */
const rows = (text, n = 0) => [...Array(n).fill(""), ...text.trim().split(/\s+/)];

/** An eye is a square of 3 pixels of the seed. */
const EYES = {
  1: {
    open: rows(".i. .k.", 1),
    tall: rows(".i. .k. .k."),
    sparkle: rows(".wk .kk .kk"),
    pin: rows("kkk kwk kkk"),
    half: rows("lll .k.", 1),
    low: rows("lkl", 2),
    shut: rows("kkk", 2),
    rest: rows("kkk", 2),
    glad: rows(".k. k.k", 1),
    squeeze: rows("k.. .k. k.."),
    wet: rows(".kk .kk .zz"),
  },
  2: {
    open: rows("..wi.. ..ii.. ..kk.. ..kk..", 2),
    tall: rows("..ii.. ..wi.. ..ii.. ..kk.. ..kk..", 1),
    sparkle: rows("..ii.. .wwii. .wwik. .kkkk. .kkwk. ..kk.."),
    pin: rows(".kkkk. kwwwwk kwkkwk kwkkwk kwwwwk .kkkk."),
    half: rows("llllll ..wi.. ..kk..", 3),
    low: rows("llllll ..kk..", 4),
    shut: rows("kkkkkk", 5),
    rest: rows("k....k kk..kk .kkkk.", 3),
    glad: rows("..kk.. .kkkk. kk..kk", 3),
    squeeze: rows("kk.... .kkk.. ...kk. .kkk.. kk....", 1),
    wet: rows(".iiii. .wwik. .wkkk. .kkwk. .zyzz."),
  },
  3: {
    open: rows("....i.... ...wii... ...wii... ...kkk... ...kkk... ....k....", 3),
    tall: rows("....i.... ...wii... ...wii... ...iik... ...kkk... ...kkk... ...kkk... ....k....", 1),
    sparkle: rows("...iii... ..iiiii.. .wwwiiii. .wwwiiki. .wwikkkk. .kkkkkkk. .kkkkwwk. ..kkkww.. ...kkk..."),
    pin: rows("..kkkkk.. .kwwwwwk. kwwwwwwwk kwwkkkwwk kwwkwkwwk kwwkkkwwk kwwwwwwwk .kwwwwwk. ..kkkkk.."),
    half: rows(".lllllll. lll...lll ...wii... ...kkk... ...kkk... ....k....", 3),
    low: rows(".lllllll. lll...lll ...kkk...", 6),
    shut: rows("kk.....kk .kkkkkkk.", 7),
    rest: rows("k.......k kk.....kk .kkk.kkk. ...kkk...", 4),
    glad: rows("...kkk... .kkk.kkk. kk.....kk k.......k", 4),
    squeeze: rows("kk....... kkkk..... ..kkkk... ....kkkk. ..kkkk... kkkk..... kk.......", 1),
    wet: rows("...iii... .iiiiiii. .wwwiiii. .wwikkkk. .wkkkkkk. .kkkkwwk. .kkkkwwk. .zzyyzzz. ..zzzzz.."),
  },
};
/** Eyes of one pixel for the other side, where turning one around would put its light on the wrong side. */
const OTHER = { sparkle: rows("wk. kk. kk."), wet: rows("kk. kk. zz.") };

/** A brow is 3 pixels wide and 2 high, over the eye. The left one: its inner end is at the right. */
const BROWS = {
  1: { worry: rows("..l ll."), angry: rows("kk. ..k"), arch: rows(".ll l.."), flat: rows("lll", 1) },
  2: {
    worry: rows("....ll ..lll. lll..."),
    angry: rows("kkk... .kkkk. ....kk"),
    arch: rows("..lll. .l...l"),
    flat: rows(".llll.", 1),
  },
  3: {
    worry: rows(".......ll .....lll. ..llll... .lll....."),
    angry: rows("kkk...... .kkkkk... ...kkkkk. ......kkk"),
    arch: rows("...llll.. ..ll..ll. .ll.....l"),
    flat: rows(".lllllll. .lllllll.", 1),
  },
};

/** A mouth is 6 pixels wide and up to 3 high. The one of a yawn begins one pixel higher. */
const MOUTHS = {
  1: {
    line: rows("..kk.."),
    flat: rows(".kkkk.", 1),
    smile: rows(".k..k. ..kk.."),
    smirk: rows("....k. ..kk.."),
    beam: rows(".kkkk. ..rr.."),
    laugh: rows(".kkkk. .krrk. ..tt.."),
    tongue: rows(".kkkk. ...tt."),
    shy: rows("..k..."),
    frown: rows("..kk.. .k..k."),
    wave: rows(".k.k.. ..k.k."),
    wail: rows("..kk.. .krrk."),
    o: rows("..kk.. ..kk.."),
    gasp: rows("..kk.. .krrk. ..kk.."),
    teeth: rows(".kkkk. .kwwk."),
    yawn: rows("..kk.. .krrk. .krrk. ..tt.."),
  },
  2: {
    line: rows("....kkkk...."),
    flat: rows("..kkkkkkkk.."),
    smile: rows("..kk....kk.. ...kkkkkk..."),
    smirk: rows("........kk.. ...kkkkkk..."),
    beam: rows("..kkkkkkkk.. ..krrrrrrk.. ...kttttk..."),
    laugh: rows(".kkkkkkkkkk. .kwwwwwwwwk. ..krrrrrrk.. ..krttttrk.. ...kkkkkk..."),
    tongue: rows("..kk....kk.. ...kkkkkk... .....kttk... ......tt...."),
    shy: rows("....k..k.... .....kk....."),
    frown: rows("....kkkk.... ..kkk..kkk.. ..k......k.."),
    wave: rows("..kk...kk... .k.kk.k.kk.. ....kkk..kk."),
    wail: rows("...kkkkkk... ..krrrrrrk.. ..krttttrk.. ..kk....kk.."),
    o: rows("....kkkk.... ....krrk.... ....kkkk...."),
    gasp: rows("....kkkk.... ...krrrrk... ...krrrrk... ...krttrk... ....kkkk...."),
    teeth: rows("..kkkkkkkk.. .kwwkwwkwwk. .kwwkwwkwwk. ..kkkkkkkk.."),
    yawn: rows("....kkkk.... ...krrrrk... ..krrrrrrk.. ..krrrrrrk.. ..krttttrk.. ...kttttk... ....kkkk...."),
  },
  3: {
    line: rows("......kkkkkk...... .......kkkk......."),
    flat: rows("....kkkkkkkkkk.... ....kkkkkkkkkk...."),
    smile: rows("....kk......kk.... ....kkkk..kkkk.... ......kkkkkk......"),
    smirk: rows("............kk.... ...........kkk.... .....kkkkkkk......"),
    beam: rows("...kkkkkkkkkkkk... ...kwwwwwwwwwwk... ....krrrrrrrrk.... .....kttttttk..... ......kkkkkk......"),
    laugh: rows(
      "..kkkkkkkkkkkkkk.. ..kwwwwwwwwwwwwk.. ..kkwwwwwwwwwwkk.. ...krrrrrrrrrrk... ...krrttttttrrk... ....krttttttrk.... .....kkkkkkkk.....",
    ),
    tongue: rows(
      "....kk......kk.... ....kkkk..kkkk.... ......kkkkkkkk.... ........kttttk.... ........kttttk.... .........kkkk.....",
    ),
    shy: rows("......kk..kk...... .......kkkk......."),
    frown: rows("......kkkkkk...... ....kkkkkkkkkk.... ...kkk......kkk... ...kk........kk..."),
    wave: rows("...kkk....kkk..... ..kkkkkk.kkkkkk... ..k...kkkkk..kkk.. .......kkk.....k.."),
    wail: rows(
      ".....kkkkkkkk..... ....krrrrrrrrk.... ...krrrrrrrrrrk... ...krrttttttrrk... ...krttttttttrk... ...kkk......kkk...",
    ),
    o: rows(".......kkkk....... ......krrrrk...... ......krrrrk...... .......kkkk......."),
    gasp: rows(
      ".......kkkk....... .....kkrrrrkk..... .....krrrrrrk..... .....krrrrrrk..... .....krttttrk..... .....kkttttkk..... .......kkkk.......",
    ),
    teeth: rows(
      "...kkkkkkkkkkkk... ..kwwwkwwwwkwwwk.. ..kwwwkwwwwkwwwk.. ..kkkkkkkkkkkkkk.. ..kwwwkwwwwkwwwk.. ...kkkkkkkkkkkk...",
    ),
    yawn: rows(
      ".......kkkk....... .....kkrrrrkk..... ....krrrrrrrrk.... ....krrrrrrrrk.... ....krrrrrrrrk.... ....krrttttrrk.... ....krttttttrk.... .....kttttttk..... ......kkkkkk......",
    ),
  },
};

/** Cheeks, a tear and a drop of sweat: where they are, in pixels of the density, and their rows. */
const CHEEKS = {
  1: [null, [3, 10, rows("p")], [2, 10, rows("qq")]],
  2: [null, [6, 20, rows("ppp .pp")], [4, 20, rows(".qqqq qqqqq .qqq.")]],
  3: [null, [8, 30, rows(".pppp. pppppp .pppp.")], [6, 29, rows("..qqqqq. .qqqqqqq qqqqqqqq .qqqqqq. ..qqqq..")]],
};
const TEAR = {
  1: [3, 10, rows("z")],
  2: [7, 19, rows(".z zyz zzz .z.")],
  3: [10, 29, rows("..z.. .zyz. zyyzz zyzzz .zzz.")],
};
const SWEAT = {
  1: [11, 6, rows("z")],
  2: [22, 11, rows(".z zy zz")],
  3: [32, 16, rows("..z. .zyz zyzz zzzz .zz.")],
};

/** A face lies over these rows of the seed, and the sheet has the mouth apart, under the rest. */
const TOP = 4;
const HIGH = 10;
const WIDE = 14;
const PARTS = new Map();

/** The drawing of a face, kept by what is in it. The eyes are over the mouth, which never gets wider with the body. */
function drawn(face, d, knows) {
  const { left, right, brows, mouth, blush, tear, sweat, gx, gy } = face;
  const key = `${d}${knows ? "g" : ""} ${left} ${right} ${brows[0]} ${brows[1]} ${mouth} ${blush} ${tear} ${sweat} ${gx} ${gy}`;
  const old = PARTS.get(key);
  if (old) return old;
  if (PARTS.size > 700) PARTS.clear();
  const canvas = Object.assign(document.createElement("canvas"), { width: WIDE * d, height: HIGH * 2 * d });
  const pen = pencil(canvas);
  const put = (drawing, x, y, turned) => {
    for (const [j, row] of drawing.entries())
      for (let i = 0; i < row.length; i++) {
        const mark = row[turned ? row.length - 1 - i : i];
        if (mark === ".") continue;
        pen.fillStyle = mark === "i" && knows ? GOLD : INKS[mark];
        pen.fillRect(x + i, y + j - TOP * d, 1, 1);
      }
  };
  /** The same thing on both cheeks. */
  const both = ([x, y, drawing]) => {
    put(drawing, x, y);
    put(drawing, WIDE * d - x - Math.max(...drawing.map((r) => r.length)), y, true);
  };
  if (blush) both(CHEEKS[d][blush]);
  // A glance moves the eyes by one pixel of the seed, or a little less when there are more of them.
  const [dx, dy] = [Math.round(gx * [1, 2, 2][d - 1]), Math.round(gy * [1, 2, 3][d - 1])];
  const pair = (side) => {
    const [name, brow] = side ? [right, brows[1]] : [left, brows[0]];
    const x = (side ? 8 : 3) * d + dx;
    const other = side && d === 1 && OTHER[name];
    put(other || EYES[d][name], x, 7 * d + dy, side && !other && name === "squeeze");
    if (!brow) return;
    // Brows go up with eyes that are wide, and come down on the eye of who is angry.
    const wide = brow === "arch" || name === "tall" || name === "sparkle" || name === "pin" || gy < 0;
    put(BROWS[d][brow], x, 5 * d + (brow === "angry" ? d : wide ? 0 : d - 1), !!side);
  };
  pair(0);
  pair(1);
  if (tear) {
    const [x, y, drawing] = TEAR[d];
    const fall = (tear - 1) % 3;
    put(drawing, x, y + fall * d);
    if (tear > 3) put(drawing, WIDE * d - x - drawing.at(-1).length, y + ((fall + 1) % 3) * d, true);
  }
  if (sweat) {
    const [x, y, drawing] = SWEAT[d];
    put(drawing, x, y + (sweat - 1) * d);
  }
  const turned = d > 1 ? Math.round(gx * (d - 1)) : 0;
  put(MOUTHS[d][mouth], 4 * d + turned, (HIGH + 10 - (mouth === "yawn" ? 1 : 0)) * d);
  PARTS.set(key, canvas);
  return canvas;
}

/** Takes the face away from the pixels of a seed (an ImageData), so that another one can be put there. */
export function bare(skin, left, top, d) {
  const { data, width } = skin;
  const colour = (hex) => [1, 3, 5].map((i) => Number.parseInt(hex.slice(i, i + 2), 16));
  const [clean, ...marks] = [COLORS.b, INK, COLORS.p].map(colour);
  for (let y = 7 * d; y < 12 * d + (d > 1 ? d - 1 : 0); y++)
    for (let x = 2 * d + (d > 1 ? 1 : 0); x < 12 * d - (d > 1 ? 1 : 0); x++) {
      const i = ((top + y) * width + left + x) * 4;
      if (marks.some((m) => m.every((v, c) => v === data[i + c]))) data.set(clean, i);
    }
}

/**
 * Puts a face on a body that `dress` is drawing: the origin is the middle of the feet and one unit is one real pixel.
 * `up` is where the bottom of the belly is, `push` how far forward it is, and `wide` how much wider than usual.
 */
export function lay(to, face, { up, push = 0, wide = 0, density: d, knows = false }) {
  const canvas = drawn(face, d, knows);
  const [half, high] = [7 * d, HIGH * d];
  const y = -up - (13 - TOP) * d;
  const [l, r] = [push - half - Math.floor(wide / 2), push + Math.ceil(wide / 2)];
  if (!wide) to.drawImage(canvas, 0, 0, 2 * half, high, l, y, 2 * half, high);
  else {
    to.drawImage(canvas, 0, 0, half, high, l, y, half, high);
    to.drawImage(canvas, half, 0, half, high, r, y, half, high);
  }
  to.drawImage(canvas, 0, high, 2 * half, high, push - half, y, 2 * half, high);
}

// ---------------------------------------------------------------------------------------------------------------------
// From what the kernel says to the parts.

/** The step of `v` in `cuts`. It stays in the step where it `was` until `v` is well out of it, so that nothing flickers. */
function step(v, cuts, was, margin = 0.05) {
  const at = cuts.findIndex((c, i) => v < c + (was === undefined ? 0 : was <= i ? margin : -margin));
  return at < 0 ? cuts.length : at;
}

/** Every step that the face has, each from one number of the kernel. `was` is the last answer. */
function steps(
  { pleasure, arousal, dominance, satiety, energy, rest, stress, wellbeing, habit, dread, age = 999 },
  was = {},
) {
  // What someone is used to says nothing while the life is new: it begins at zero.
  const gap = age < 240 ? 0 : pleasure - habit;
  return {
    p: step(pleasure, [-0.24, -0.1, 0.05, 0.26, 0.43, 0.58], was.p),
    a: step(arousal, [-0.32, -0.16, 0.16, 0.33, 0.6], was.a),
    d: step(dominance, [-0.22, -0.06, 0.16, 0.32], was.d),
    gap: step(gap, [-0.24, 0.28], was.gap),
    dread: step(dread, [0.03], was.dread, 0.015),
    sleepy: step(-Math.min(energy, rest), [-0.46, -0.425], was.sleepy, 0.01),
    full: step(satiety, [0.2, 0.87], was.full, 0.01),
    worn: step(Math.max(stress, 0.72 - wellbeing), [0.25], was.worn, 0.03),
  };
}
// The steps by name. P: awful, bad, low, even, good, happy, joy. A: still, calm, awake, lively, high, wild.
// D: tiny, small, even, strong, tall.

/** The parts of a face from its steps. `activity` is what the body does, and `pain` is true while something hurts. */
function parts(s, activity, pain) {
  const { p, a, d, gap, dread, sleepy, full, worn } = s;
  const f = { left: "open", right: "open", brows: ["", ""], mouth: "line", blush: 1, tear: 0, sweat: 0, state: "even" };
  const eyes = (left, right = left) => Object.assign(f, { left, right });
  const brows = (left, right = left) => (f.brows = [left, right]);
  const is = (state) => (f.state = state);

  if (activity === "sleeping") {
    eyes(p < 2 || dread ? "shut" : "rest");
    if (p < 2 || dread) brows("worry");
    f.mouth = p < 2 ? "frown" : dread ? "wave" : p > 4 ? "smile" : "shy";
    is(p < 2 || dread ? "bad dream" : p > 4 ? "sweet dream" : "asleep");
    return f;
  }
  // Lids: how awake they are. A glad eye closes from below, and a frightened one opens until the white is seen.
  eyes(["low", "half", "open", "tall", "tall", "pin"][a]);
  if (p >= 4 && a >= 3) eyes("sparkle");
  else if (p === 6) eyes(a < 2 ? "rest" : "glad");
  else if (p === 3 && a === 5) eyes("tall");
  if (p === 0 && a < 4) eyes("wet");

  // The mouth: its ends follow pleasure, and it opens with arousal.
  f.mouth = ["wail", "frown", "flat", "line", "smile", "smile", "beam"][p];
  if (a >= 3) f.mouth = ["wail", "frown", "wave", "o", "beam", "laugh", "laugh"][p];
  if (a >= 4 && p < 4) f.mouth = a === 5 || p < 2 ? "gasp" : "o";
  is(["weeping", "sad", "dull", "even", "content", "happy", "joyful"][p]);
  if (a < 2) is(["weeping", "gloomy", "bored", "idle", "serene", "serene", "blissful"][p]);
  if (a === 3) is(["weeping", "worried", "uneasy", "curious", "eager", "elated", "elated"][p]);
  if (a > 3) is(["frightened", "frightened", "alarmed", "surprised", "thrilled", "elated", "elated"][p]);

  // Brows: who feels small lifts the inner ends, and who feels strong brings them down.
  if (p < 3) brows(d < 3 ? (p < 2 || a > 2 || d < 2 ? "worry" : "") : p < 2 || a > 2 ? "angry" : "flat");
  else if (a === 4 || a === 5) brows("arch");
  else if (a === 3 && p === 3) brows("arch", "");
  if (p < 3 && d > 2) {
    eyes(a < 3 ? "half" : "open");
    f.mouth = a > 2 ? "teeth" : "flat";
    f.blush = a > 2 ? 2 : 1;
    is(a > 2 ? "angry" : "sullen");
  }
  if (p > 2 && p < 6 && a < 3) {
    if (d === 4) {
      eyes("half", a > 1 ? "open" : "half");
      brows("", "arch");
      f.mouth = "smirk";
      is("proud");
    } else if (d < 2) {
      f.mouth = "shy";
      f.blush = 2;
      is("shy");
    }
  }
  if (p > 4) f.blush = 2;
  if (p < 2 && a > 3) {
    f.blush = 0;
    if (a === 5 && d < 2) is("terrified");
  }
  if (p === 3 && a === 5) is("startled");
  if (p < 3 && a > 2 && d < 3) f.sweat = 1;
  if (p === 0 && a < 4) f.tear = a > 1 ? 4 : 1;

  // What changed: better or worse than they are used to.
  if (gap === 2 && p > 2 && a < 3 && d < 4) {
    eyes("rest");
    brows("arch");
    f.mouth = p > 3 ? "smile" : "o";
    is("relieved");
  } else if (gap === 0 && p > 1 && p < 4 && a < 3) {
    brows("worry", "");
    f.mouth = "flat";
    is("let down");
  }
  if (dread && a < 4) {
    eyes("half");
    brows("worry");
    f.mouth = p < 2 ? "frown" : "wave";
    is("haunted");
  }
  // The body speaks over the soul only while the soul is not louder.
  if (a < 4 && p > 0) {
    if (worn) {
      eyes("half", "low");
      brows("worry");
      Object.assign(f, { mouth: "wave", blush: 0, sweat: 1 });
      is("worn out");
    } else if (activity === "foraging" || !full) {
      if (!full) brows("worry");
      f.mouth = full ? (p > 2 ? "tongue" : "o") : "o";
      if (a < 2) eyes("open");
      f.blush = full ? 1 : 0;
      is(full ? "hungry" : "famished");
    } else if (sleepy) {
      eyes(sleepy > 1 ? "low" : "half");
      brows("");
      f.mouth = p > 3 ? "smile" : "shy";
      is("sleepy");
    } else if (full === 2 && p > 3 && a > 1 && d < 4 && gap < 2) {
      if (p < 6 && a < 3) eyes("glad", p > 4 ? "glad" : "open");
      f.mouth = "tongue";
      is("well fed");
    }
  }
  if (pain) {
    eyes("squeeze");
    brows("");
    f.mouth = d > 2 ? "teeth" : "gasp";
    f.tear = f.sweat = 0;
    is("in pain");
  }
  return f;
}

/** The face that belongs to one reading of the kernel (`look`), without time: no blink, no glance. */
export function still(view, { pain = false, gx = 0, gy = 0 } = {}) {
  return { ...parts(steps(view), view.activity, pain), gx, gy };
}

/** How the body stands because of what it feels: small numbers, in pixels of the seed, to put over its pose. */
function stance({ pleasure, arousal, dominance }, time, n) {
  const up = dominance > 0.34 ? 1 : dominance < -0.2 || pleasure < -0.2 ? -1 : 0;
  const shakes = arousal > 0.45 && pleasure < 0.1 ? Math.floor(time * 15 + n) % 2 : 0;
  return {
    tall: up,
    wide: up < 0 ? 1 : 0,
    nod: pleasure < -0.05 ? 1 : pleasure > 0.58 ? -1 : 0,
    sway: dominance < -0.2 ? 1 : 0,
    dx: shakes,
    lean: 0,
  };
}

/** Puts a stance over a pose. Who jumps, runs, hides or bows has no room for it. */
export function stand(pose, more) {
  if (!more || pose.step !== undefined || pose.lift || pose.sunk || pose.lean || Math.abs(pose.tall) > 1) return pose;
  const sum = { ...pose };
  for (const k of ["tall", "wide", "nod", "sway", "dx", "lean"]) sum[k] = (pose[k] ?? 0) + more[k];
  return sum;
}

// ---------------------------------------------------------------------------------------------------------------------
// Time: blinks, glances, yawns, and what escapes for a moment.

/** A fixed number from 0 to 1 for any two numbers. */
const dice = (a, b) => Math.abs(Math.sin(a * 12.9898 + b * 78.233 + 4.1) * 43758.5453) % 1;
const SQUARE = Math.SQRT1_2;
/** The eight sides, and straight ahead when it is near. Up and down count double, as the valley is seen from above. */
function toward(dx, dy) {
  if (Math.hypot(dx, dy * 2) < 9) return [0, 0];
  const turn = (Math.round(Math.atan2(dy * 1.6, dx) / (Math.PI / 4)) * Math.PI) / 4;
  return [Math.round(Math.cos(turn) / SQUARE), Math.round(Math.sin(turn) / SQUARE)].map((v) => Math.sign(v));
}
/** How much each thing is worth a look, and from how far. */
const WORTH = {
  rock: [90, 300],
  gone: [70, 130],
  crow: [45, 170],
  fire: [14, 90],
  cloud: [3, 110],
  hand: [5, 120],
  fight: [30, 110],
  body: [60, 130],
}; // society: fight, body
/** How much who thinks each thing of the player looks at the hand, and how long. */
const CREED = { worships: [9, 2.2], trusts: [3, 1.3], unaware: [0.8, 0.7], doubts: [3, 0.35], hates: [6, 1.6] };
const YAWN = 1.5;

/**
 * The attention and the face of everyone. Call `see` once a frame with what is there to look at, and `of` for each one.
 * With `calm`, for who asks for less motion, a face changes only when the feeling does.
 */
export function create({ calm = false } = {}) {
  const minds = new Map();
  let scene = { things: [] };
  let now = 0;

  /**
   * `things`: [{ kind, x, y, id? }] in pixels of the picture, with a kind of WORTH (`gone` is who has just died), and
   * { kind: "hand", x, y, harm } for the pointer of the player.
   */
  function see(time, things = []) {
    now = time;
    scene = { things };
    for (const [family, m] of minds) if (now - m.seen > 3 || m.seen > now) minds.delete(family);
  }

  const begin = (family, view, x, y) => ({
    family,
    view,
    soft: [view.pleasure, view.arousal, view.dominance],
    steps: steps(view),
    shown: null,
    leak: null,
    blink: now + 1 + dice(family, 3) * 3,
    blinks: 0,
    shuts: -9,
    shut: 0.1,
    look: { x: 0, y: 0, until: 0, since: now },
    looks: 0,
    yawn: -99,
    yawns: now + 4 + dice(family, 8) * 6,
    seen: now,
    x,
    y,
    pace: 0,
  });

  /** A new second of the kernel: if it is not like the last one, it shows at once, before the face has settled. */
  function news(m, view) {
    const was = m.view;
    const jump = Math.hypot(
      view.pleasure - was.pleasure,
      view.arousal - was.arousal,
      (view.dominance - was.dominance) * 0.7,
    );
    m.view = view;
    const told = view.event === "hurt" || view.event === "kind";
    if (jump < (told ? 0.16 : 0.3)) return;
    // Kindness comes often. Only something stronger may cut what is already showing.
    if (m.leak && now - m.leak.at < 5 && jump < m.leak.jump * 1.5) return;
    const harm = view.event === "hurt" || view.arousal - was.arousal > 0.3;
    m.leak = {
      at: now,
      jump,
      harm,
      long: Math.min(0.42, 0.18 + jump * 0.3),
      face: parts(steps(view), view.activity, false),
    };
    m.look.until = Math.min(m.look.until, now + 0.2);
    // After a blow nobody goes back to a smile: the way there would pass through feelings that they never had.
    if (harm) m.soft = [view.pleasure, view.arousal, view.dominance];
  }

  const near = (m, far) => {
    let [best, least] = [null, far];
    for (const o of minds.values()) {
      if (o === m || o.seen < now - 0.2) continue;
      const long = Math.hypot(o.x - m.x, (o.y - m.y) * 2);
      if (long < least) [best, least] = [o, long];
    }
    return best;
  };
  const peace = (m) => m.view.activity === "awake" && m.soft[0] > 0.2 && m.soft[1] < 0.3 && !m.pace;

  /** Where to look next, and until when. Who is excited looks at everything, and who is calm stays with one thing. */
  function choose(m, creed) {
    const [p, a, d] = m.soft;
    const n = ++m.looks;
    const roll = dice(m.family, n * 1.7);
    const long = (1.1 + dice(m.family, n * 2.9) * 2.4) * (1.25 - Math.min(0.9, Math.max(-0.4, a)));
    const look = { since: now, until: now + long, target: null, kind: "ahead" };
    // Who does not trust the hand takes one look at it, and then shows that they are looking at something else.
    if (m.look.kind === "hand" && (creed === "doubts" || (creed === "hates" && d < 0))) {
      const [dx] = toward(m.look.target.x - m.x, m.look.target.y - m.y);
      return { ...look, kind: "away", target: { dx: -dx || (roll < 0.5 ? 1 : -1), dy: roll < 0.5 ? 1 : 0 } };
    }
    const choices = [];
    const add = (kind, weight, target, stay) => weight > 0 && choices.push({ kind, weight, target, stay });
    for (const t of scene.things) {
      const [worth, far] = WORTH[t.kind] ?? [1, 80];
      const away = Math.hypot(t.x - m.x, (t.y - m.y) * 1.4);
      if (away > far) continue;
      const [more, stay] = t.kind === "hand" ? CREED[creed] : [1, undefined];
      const fresh = t.kind === "hand" && m.touched ? 8 : 1;
      add(t.kind, worth * more * (1.2 - away / far) * (t.harm ? 2 : 1) * fresh, t, stay);
    }
    for (const o of minds.values()) {
      if (o === m || o.seen < now - 0.2) continue;
      const away = Math.hypot(o.x - m.x, (o.y - m.y) * 1.4);
      if (away < 75) add(o.pace ? "passes" : "fellow", (o.pace ? 4 : 1.2) * (1.15 - away / 75), o);
    }
    // Nothing in particular. Who is low looks at the ground, and who knows the player looks out of the picture at them.
    add("down", p < 0.05 || d < -0.1 ? 4 : 0.5, { dx: roll < 0.5 ? -1 : 1, dy: 1 });
    add("aside", 1.6, { dx: roll < 0.5 ? -1 : 1, dy: (roll * 7) % 1 < 0.3 ? -1 : 0 });
    add("ahead", creed === "worships" || creed === "trusts" ? 4 : creed === "unaware" ? 2 : 0.6, { dx: 0, dy: 0 });
    let left = dice(m.family * 3.1, n) * choices.reduce((sum, c) => sum + c.weight, 0);
    const c =
      choices.find(({ weight }) => {
        left -= weight;
        return left < 0;
      }) ?? choices.at(-1);
    Object.assign(look, { target: c.target, kind: c.kind });
    if (c.stay) look.until = now + c.stay * (0.7 + roll * 0.6);
    m.touched = false;
    return look;
  }

  /** Something that nobody can miss takes the eyes from anything else, a moment after it is there. */
  function alarm(m) {
    let [best, most] = [null, 8];
    for (const t of scene.things) {
      const [worth, far] = WORTH[t.kind] ?? [0, 0];
      const away = Math.hypot(t.x - m.x, (t.y - m.y) * 1.4);
      if (t.kind !== "hand" && worth > most && away < far) [best, most] = [t, worth];
    }
    return best;
  }

  function gaze(m, creed) {
    // A hand that comes near is news, for whoever knows that someone is there.
    const hand = scene.things.find((t) => t.kind === "hand");
    const close = Boolean(hand) && Math.hypot(hand.x - m.x, (hand.y - m.y) * 1.4) < 90;
    if (close && !m.close) {
      m.touched = true;
      if (creed !== "unaware") m.look.until = Math.min(m.look.until, now + 0.1 + dice(m.family, m.looks) * 0.25);
    }
    m.close = close;
    const loud = alarm(m);
    if (loud) {
      const same = m.look.kind === loud.kind;
      if (!same && m.alarm?.kind !== loud.kind) m.alarm = { kind: loud.kind, at: now };
      if (same || now - m.alarm.at > 0.12 + dice(m.family, 21) * 0.28) {
        if (!same) m.look = { since: now, kind: loud.kind };
        Object.assign(m.look, { target: loud, until: now + 0.5 });
      }
    } else {
      m.alarm = null;
      // Two in peace side by side look at each other, one a moment after the other.
      if (now > (m.asks ?? 0)) {
        m.asks = now + 0.5;
        const friend = peace(m) ? near(m, 30) : null;
        m.friend = friend && near(friend, 30) === m ? friend : null;
      }
      const { friend } = m;
      const turn = friend && peace(m) && peace(friend) && friend.seen > now - 0.2;
      const pair = turn ? Math.min(m.family, friend.family) : 0;
      const t = turn ? (now + dice(pair, 5) * 9) % 9 : 9;
      const late = turn && m.family > pair ? 0.35 : 0;
      if (t > late && t < 2.6 + late && dice(pair, Math.floor((now + dice(pair, 5) * 9) / 9)) < 0.7) {
        if (m.look.kind !== "friend") m.look = { since: now, kind: "friend" };
        Object.assign(m.look, { target: friend, until: now + 0.1 });
      } else if (now >= m.look.until) m.look = choose(m, creed);
    }
    const { target } = m.look;
    if (!target) return [0, 0];
    if (target.dx !== undefined) return [target.dx, target.dy];
    return toward(target.x - m.x, target.y - m.y);
  }

  /**
   * The face of someone now. `view` is what `look` says of the soul, x and y are the feet in the picture, `creed` is the
   * answer of `belief`, `mirror` is true when the body is drawn turned around, and `pain` when something hurts right now.
   */
  function of(family, { view, x, y, creed = "unaware", mirror = false, pain = false, busy = false }) {
    const m = minds.get(family) ?? begin(family, view, x, y);
    minds.set(family, m);
    const passed = Math.min(0.1, Math.max(0, now - m.seen));
    if (passed) m.pace = Math.hypot(x - m.x, y - m.y) / passed > 7 ? 1 : 0;
    Object.assign(m, { x, y, seen: now });
    if (view !== m.view) news(m, view);
    // The face settles on what they feel: soon when they are awake, slowly when they are calm.
    const { soft } = m;
    const slow = calm ? 0.01 : Math.max(0.25, 1.1 - Math.max(soft[1], view.arousal) * 1.4);
    const k = 1 - Math.exp(-passed / slow);
    for (const [i, v] of [view.pleasure, view.arousal, view.dominance].entries())
      soft[i] += (v - soft[i]) * (calm ? 1 : k);
    const felt = { ...view, pleasure: soft[0], arousal: soft[1], dominance: soft[2] };
    m.steps = steps(felt, m.steps);
    let face = parts(m.steps, view.activity, pain);
    const before = m.shown;
    if (before !== face.state) {
      // A new face comes from behind a blink, unless there is no time for one.
      if (before && soft[1] < 0.4) Object.assign(m, { shuts: now, shut: 0.09 });
      m.shown = face.state;
    }
    const sleeps = view.activity === "sleeping";
    if (calm)
      return { ...face, gx: 0, gy: face.state === "haunted" || face.state === "sad" ? 1 : 0, hold: stance(felt, 0, 0) };

    const { leak } = m;
    const age = leak ? now - leak.at : 9;
    if (leak && age < leak.long && !pain && !sleeps) {
      // A blow: the eyes close before they open wide.
      face = { ...leak.face };
      if (leak.harm && age < 0.07) Object.assign(face, { left: "squeeze", right: "squeeze", brows: ["", ""] });
      face.leaks = true;
    }

    const was = m.look;
    let [gx, gy] = sleeps || pain ? [0, 0] : gaze(m, creed);
    // A large glance hides in a blink.
    if (m.look !== was && Math.abs(gx - (m.gx ?? 0)) > 1) Object.assign(m, { shuts: now, shut: 0.08 });
    m.gx = gx;
    if (!sleeps && !pain) {
      if (!m.look.target || m.look.kind === "aside" || m.look.kind === "ahead") {
        if (face.state === "shy" || face.state === "haunted") [gx, gy] = [family % 2 ? 1 : -1, 1];
        else if (["sad", "gloomy", "let down", "hungry"].includes(face.state)) gy = 1;
      }
      // Eyes open more for what is on its way, whatever they feel.
      if (WORTH[m.look.kind]?.[0] > 40)
        for (const side of ["left", "right"]) if (/open|half|low|glad|rest/.test(face[side])) face[side] = "tall";
      tire(m, face);
      if (now >= m.blink) {
        const drowsy = m.steps.sleepy || m.steps.a < 2;
        const twice = dice(family, ++m.blinks * 3.3) < 0.14;
        Object.assign(m, { shuts: now, shut: drowsy ? 0.24 : 0.1 });
        // From every five seconds for who is calm to every second and a half for who is not.
        const every = Math.max(1.4, 4.2 - soft[1] * 4.5);
        m.blink = now + (twice ? 0.24 : every * (0.5 + dice(family, m.blinks)));
      }
      const open = !["rest", "glad", "shut", "squeeze"].includes(face.left);
      if (open && !face.leaks && now - m.shuts < m.shut) face.left = face.right = "shut";
    }
    if (face.tear) face.tear += Math.floor(now * 2.2 + family) % 3;
    if (face.sweat) face.sweat = 1 + (Math.floor(now * 1.4 + family) % 3);
    if (sleeps && face.mouth === "shy" && (now / 4.6 + dice(family, 2)) % 1 < 0.45) face.mouth = "o";
    return { ...face, gx: mirror ? -gx : gx, gy, hold: busy ? null : stance(felt, now, family) };
  }

  /** Who is sleepy fights it: the lids come down, and open again at once. And a yawn goes from one to another. */
  function tire(m, face) {
    const t = now - m.yawn;
    if (t >= 0 && t < YAWN && !face.leaks && m.steps.a < 4) {
      const wide = t > 0.3 && t < 1.15;
      face.left = face.right = wide ? "shut" : "low";
      face.brows = ["", ""];
      face.mouth = wide ? "yawn" : "o";
      face.tear = 0;
      face.yawns = true;
      return;
    }
    if (face.state === "sleepy") {
      const u = (now / 4.4 + dice(m.family, 6)) % 1;
      const lids = u < 0.3 ? "half" : u < 0.6 ? "low" : u < 0.74 ? "shut" : u < 0.84 ? "tall" : "half";
      face.left = face.right = lids;
      if (u > 0.74 && u < 0.84) face.brows = ["arch", "arch"];
    }
    if (m.steps.a > 2 || now - m.yawn < 6) return;
    if (now >= m.yawns) {
      const n = ++m.looks;
      m.yawns = now + 8 + dice(m.family, n) * 9;
      if (m.steps.sleepy || m.steps.a === 0) m.yawn = now;
    } else if (now > (m.ears ?? 0)) {
      m.ears = now + 0.4;
      for (const o of minds.values()) {
        const since = now - o.yawn;
        if (o === m || since < 0.7 || since > 2.4 || m.caught === o.yawn) continue;
        if (Math.hypot(o.x - m.x, (o.y - m.y) * 1.5) > 70) continue;
        m.caught = o.yawn;
        if (dice(m.family, o.yawn) < (m.steps.sleepy ? 0.8 : 0.35)) m.yawn = now;
      }
    }
  }

  return { see, of, forget: () => minds.clear() };
}

/** A small picture of someone for a window: the seed of the site as it is drawn there, with this face. */
export function portrait(pen, drawing, face, x = 0, y = 0, knows = false) {
  const d = drawing.width / WIDE;
  const canvas = Object.assign(document.createElement("canvas"), { width: drawing.width, height: drawing.height });
  const own = canvas.getContext("2d");
  own.drawImage(drawing, 0, 0);
  const skin = own.getImageData(0, 0, canvas.width, canvas.height);
  bare(skin, 0, 0, d);
  own.putImageData(skin, 0, 0);
  const marks = drawn(face, d, knows);
  for (const from of [0, HIGH]) own.drawImage(marks, 0, from * d, WIDE * d, HIGH * d, 0, TOP * d, WIDE * d, HIGH * d);
  pen.drawImage(canvas, x, y);
}
