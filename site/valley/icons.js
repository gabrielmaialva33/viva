// Small drawings of the tools, as rows of letters. The colours are the ones of sprites.js.
import { COLORS, INK } from "../assets/sprites.js";

const grid = (text) => text.trim().split(/\s+/);
export const ICONS = {
  hand: grid(`
................ ......oo........ .....obbo....... .....obbooo..... .....obbobbo.... .....obbobboo... .....obbobbobo.. .oo..obbobbobbo.
obbo.obbbbbbbbo. obbboobbbbbbbbo. .obbbobbbbbbbbo. ..obbbbbbbbbbbo. ...obbbbbbbbbo.. ....obbbbbbbbo.. .....obbbbbbo... .....oooooooo...`),
  roof: grid(`
......oooo...... ....oolllloo.... ..oollllllllgo.. .ollllllllllggo. .oggggggggggggo. ..oooooooooooo.. ..obddddddddbo.. ..obddddddddbo..
..obddddddddbo.. ..osddddddddso.. ..oooooooooooo.. ..obddddddddbo.. ..obddddddddbo.. ..obddddddddbo.. ..osddddddddso.. ..oooooooooooo..`),
  house: grid(`
.......ogo...... ......oggo...... ....oooonooo.... ..oonntnntnnoo.. .onntnntnntnnno. .onnnnnnnnnnnno. .oooooooooooooo. ..obbbtttttttno.
..obbttttttttno. ..obttoooottnno. ..obtoddddotnno. ...ottodkkdotno. ...ottodkkdonno. ....otodkkdono.. .....oooooooo... ................`),
  tree: grid(`
.....oooooo..... ...oollllllo.... ..ollrrlllllgo.. ..ollrrllllllgo. .ollllllllrrlgo. .olllllllrrrlgo. .ollrrllllllggo. ..olrrlllllggo..
..oolllllgggo... ....oooooooo.... ......onno...... ......onno...... ......onno...... ......onno...... .....oonnoo..... ................`),
  mill: grid(`
.oo..........oo. obbo...oo...obbo .obbo.orro.obbo. ..obborrrrobbo.. ...obbooroobbo.. ....obbyybbo.... ....oobyyboo.... ...oobbobbobboo.
..obboobbbboobbo .obbo.obbbo..obbo obbo.obddbbo..oo .oo..obddbbo.... .....obddbbo.... ....obbddbbbo... ....ossddssso... ....ooooooooo...`),
  boat: grid(`
.....oooooo..... ...oorbrrbroo... ..orrbrrbrrbro.. ..orrbrrbrrbro.. ..orrbrrbrrbro.. ...orbrrbrrbo... ....oooooooo.... ....o......o....
....o......o.... .oo.o......o.oo. .onoooooooooono. .onnttttttttnno. ..onttttttttno.. ...onnnnnnnno... ....oooooooo.... ................`),
  road: grid(`
................ ................ .......oo....... .....oottoo..... ...oottttttoo... .oottttttttttoo. ottttttssttttsso .oottttttttttoo.
...oottttttoo... .....oottoo..... .......oo....... ................ ................ ................ ................ ................`),
  care: grid(`
................ ...ooo....ooo... ..orrro..orrro.. .orbbrroorrrrno. .orbrrrrrrrrrno. .orbrrrrrrrrrno. .orrrrrrrrrrrno. ..orrrrrrrrrno..
...orrrrrrrno... ....orrrrrno.... .....orrrno..... ......orno...... .......oo....... ................ ................ ................`),
  fire: grid(`
.......o........ ......oro....... ......orro...... .....orrro..o... ..o..orrrrooro.. .oro.orrrrorro.. .orroorryrrrro.. .orrrrryyrrrrro.
orrrryryyyrrrro. orrryyyyyyyrrro. orrryybbyyyrrro. .orryybbbyyrro.. .orryybbbyyrro.. ..orrybbbyrro... ...oorbbbroo.... .....ooooo......`),
  rock: grid(`
................ .....ooooo...... ...oobbbbsoo.... ..obbbbssssso... .obbbssssssddo.. .obbsssossssddo. obbsssosssssdddo obsssssosssdsddo
obssssssosdddddo osssssssssdsdddo osssdssssdddddko .osdddssddddddko .oddddddddddkko. ..oodddddddkoo.. ....oooooooo.... ................`),
  sign: grid(`
.......oo....... ......oyyo...... ..oooyywwyyooo.. ..oyywwwwwwyyo.. ...oywwwwwwyo... ....oywwwwyo.... ...oywwyywwyo... ...oyyooooyyo...
....oo.yy.oo.... ......yyyy...... .....yyyyyy..... ....yyyyyyyy.... ..ooyyyyyyyyoo.. .ollloyyyyolllo. ..oogllllllgoo.. ....oooooooo....`),
  pantry: grid(`
.......oo....... ......oaao...... .....ogllgo..... ...oollgllloo... ..ollglllgllgo.. .ollgllllgllggo. .oggogggoggoggo. ..ooooooooooooo.
..obtoooooootno. ..obowaaaaaotno. ..ottoaaaaootno. ..obtoaawaotnno. ..ottooaaoottno. ...onttttttnno.. ...oonnnnnnoo... ...oo......oo...`),
  altar: grid(`
.......oo....... ......oaao...... .....oawaao..... .....oaaaao..... ......oaao...... ..oooooooooooo.. .ossssssssssddo. .osslssssslsddo.
.oolloddddlloo.. ...oossssddoo... ....ossoosdo.... ....ossoosdo.... ...oosssssdoo... ..osssssssssddo. ..osssssssssddo. ..ooooooooooooo.`),
  works: grid(`
................ ....ooooooo..... ...osssssssoo... ..osbbbbbbbsdo.. ..osbbbbbbbsddo. ..oddddddddddo.. ...oooonnooooo.. ......onno......
......onno...... ......onno...... ......onno...... ......onno...... ......onno...... ......onno...... ......oooo...... ................`),
  undo: grid(`
................ ......oo........ .....oyo........ ....oyyo........ ...oyyyooooo.... ..oyyyyyyyyyoo.. .oyyyyyyyyyyyyo. ..oyyyyyyyyyyyo.
...oyyyooooyyyyo ....oyyo...oyyyo .....oyo...oyyyo ......oo..oyyyyo ....ooooooyyyyo. ....oyyyyyyyyo.. ....ooooooooo... ................`),
  toward: grid(
    "...oooo... ...oyyo... ...oyyo... ...oyyo... oooyyyyooo oyyyyyyyyo .oyyyyyyo. ..oyyyyo.. ...oyyo... ....oo....",
  ),
  whole: grid(
    "oooo..oooo oooo..oooo oo......oo oo......oo .......... .......... oo......oo oo......oo oooo..oooo oooo..oooo",
  ),
  menu: grid("oooooooooo oooooooooo .......... oooooooooo oooooooooo .......... oooooooooo oooooooooo"),
  // The hand over the valley: open, and closed on something.
  open: grid(`
.....oo.oo...... ....obbobboo.... ....obbobbobo... ....obbobbobbo.. .oo.obbobbobbo.. obbo.obbbbbbbo.. obbboobbbbbbbo.. .obbbobbbbbbbo..
..obbbbbbbbbo... ...obbbbbbbbo... ....obbbbbbo.... .....oooooo.....`),
  closed: grid(`
................ ................ ................ ....oo.oo.oo.... ...obbobbobbo... .ooobbobbobbbo.. obbobbbbbbbbbo.. obbbbbbbbbbbbo..
.obbbbbbbbbbbo.. ..obbbbbbbbbo... ...obbbbbbbo.... ....ooooooo.....`),
  dew: grid("..oo.. .oaao. oawaao oaaaao oaaaao .oooo."),
  fruit: grid("...g.. .oogo. orrwro orrrro orrrro .oooo."),
  sow: grid(`
................ ...ooo..ooo..... ..ollgoollgo.... ..olllgollgo.... ...ooogogoo..... .....ogo........ ....oooooo...... ...obbbbbbo.....
..obbbbbbbbo.oo. ..obkbbbkbbooyo. ..obkbbbkbboyyyo ..obbbkbbbbooyo. ...obbbbbbo..oo. ....oooooo...... ................ ................`),
  seed: grid(".oooo. obybbo obbbbo obbbbo obbybo .oooo."),
  /** Who the player goes along with. Only the player sees it. */
  star: grid("....o.... ...oyo... ...oyo... ooooyoooo oywyyyyyo .oyyyyyo. ..oyyyo.. .oyyoyyo. .oyo.oyo. .oo...oo."),
  /** Who worships the player, and who hates. */
  worship: grid("..oooo.. .oyyyyo. oyyooyyo oyo..oyo oyyooyyo .oyyyyo. ..oooo.."),
  hate: grid("o......o oro..oro orrrrrro orkrrkro orrrrrro .orrrro. ..oooo.."),
  pause: grid("oooo..oooo oooo..oooo oooo..oooo oooo..oooo oooo..oooo oooo..oooo oooo..oooo oooo..oooo"),
  play: grid("oo...... oooo.... oooooo.. oooooooo oooooooo oooooo.. oooo.... oo......"),
  fast: grid("oo....oo.... oooo..oooo.. oooooooooooo oooooooooooo oooo..oooo.. oo....oo...."),
  faster: grid("oo..oo..oo.. ooooooooooo. oooooooooooo oooooooooooo ooooooooooo. oo..oo..oo.."),
};

export function picture(rows, paint = {}) {
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(...rows.map((row) => row.length));
  canvas.height = rows.length;
  const pen = canvas.getContext("2d");
  rows.forEach((row, y) => {
    [...row].forEach((letter, x) => {
      if (letter === ".") return;
      pen.fillStyle = paint[letter] ?? COLORS[letter] ?? { a: "#4fb8d8" }[letter] ?? INK;
      pen.fillRect(x, y, 1, 1);
    });
  });
  return canvas;
}

// The two sides of the bar are one branch of the apple tree: alive on the left, burned on the right. Both have the same
// size, the same number of ornaments and the same places for them, and each one keeps a small mark of the other.
const BRANCH = {
  blessings: { o: INK, m: "#d99c6c", h: "#f6cd9c", n: "#a5553f", top: "#58b56b", edge: "#1f8f4d" },
  plagues: { o: "#260d27", m: "#4b2749", h: "#87607f", n: "#341536", top: "#cdb9cc", edge: "#87607f" },
};
/** v is an ember, and e is what glows around it. */
const PAINT = {
  a: "#4fb8d8",
  e: "#e0702c",
  v: "#ffb347",
  h: "#cdb9cc",
  i: "#87607f",
  u: "#260d27",
  m: "#4b2749",
  q: "#a5553f",
};
const ORNAMENTS = {
  blessings: {
    crown: grid(`
......ooo........ .....olllo..oo... .ooo.ollglooolo.. ollloolgloolllo.. olgllooglollglo.. .oggllooolggoo... ..ooggloollooooo.
....oooooolllllo. ........oggggoo.. .........oooo....`),
    hang: grid("ogo.. olgo. ollgo .olgo ..oo."),
    bud: grid(".oo. oppo oppo .oo."),
    open: grid(".oo.oo. obbobbo obbybbo .oyyyo. obbybbo obbobbo .oo.oo."),
    bead: grid(".a. awa aaa .a."),
    other: grid("...u... ..uu... ..umu.. u.umu.u uuummuu .uummu."),
  },
  plagues: {
    crown: grid(`
.......u......... ..u....uu....u... ..uu...umu..uu... ...umu.umu.umu... u..umuuummumu.... uu..ummuummuu..uu .uuuummmmmuu.uuu.
...uummiimmuumu.. .....uummmmmuu... .......uuuuu.....`),
    hang: grid("umu.. .umu. .umu. ..uu. ...u."),
    bud: grid(".uu. ueeu ueeu .uu."),
    open: grid(".u.e.u. uevveeu .evyve. evybyve .evyve. ueevveu .u.e.u."),
    bead: grid(".h. hhh hih .h."),
    other: grid(".oo.oo. ollollo .olgoo. ..ogo.. .hhgih. hhhhhih"),
  },
};
/** Where the ornaments open, one by one: along the branch from its outer end (0) to the hand (1), and on which edge. */
const PLACES = [
  [0.92, 0],
  [0.08, 1],
  [0.21, 0],
  [0.5, 1],
  [0.02, 0.5],
];
/** How far the branch goes outside of its box, in its own pixels. */
export const OUTSIDE = 8;
const rough = (n) => {
  const v = Math.sin(n * 127.1 + 31.7) * 43758.5453;
  return v - Math.floor(v);
};
/** Draw a side of the bar: `w` and `h` are its box, and `many` is how many ornaments the player has opened. */
export function branch(canvas, side, w, h, many) {
  const colours = BRANCH[side];
  const art = ORNAMENTS[side];
  const alive = side === "blessings";
  canvas.width = w + 2 * OUTSIDE;
  canvas.height = h + 2 * OUTSIDE;
  const pen = canvas.getContext("2d");
  // u goes from the outer end to the hand, on both sides.
  const dot = (u, y, colour) => {
    pen.fillStyle = colour;
    pen.fillRect(OUTSIDE + (alive ? u : w - 1 - u), OUTSIDE + y, 1, 1);
  };
  const put = (rows, u, y) => {
    const wide = rows[0].length;
    const x = alive ? u : w - u - wide;
    pen.drawImage(picture(rows, PAINT), OUTSIDE + x, OUTSIDE + y);
  };
  // Living wood swells and is round at its end. Burned wood is in splinters.
  const top = (u) => (alive ? (Math.sin(u / 5) > 0.3 ? -1 : 0) : rough(u >> 1) > 0.72 ? -2 : rough(u) > 0.5 ? -1 : 0);
  const low = (u) => (alive ? (Math.sin(u / 6 + 2) > 0.4 ? 1 : 0) : rough((u >> 1) + 90) > 0.75 ? 1 : 0);
  const end = (y) =>
    alive ? ([4, 2, 1, 1][Math.min(y, h - 1 - y)] ?? 0) : Math.floor(rough((y >> 1) + 7) * 4) - (y % 7 === 3 ? 2 : 0);
  const inside = (u, y) => u < w && y >= top(u) && y < h + low(u) && u >= end(Math.max(0, Math.min(h - 1, y)));
  /** The name of the side is cut here. */
  const smooth = (u, y) => y < 9 && u > w * 0.18 && u < w * 0.82;
  for (let u = -4; u < w; u++)
    for (let y = -3; y < h + 3; y++) {
      if (!inside(u, y)) continue;
      const rim = !inside(u - 1, y) || !inside(u, y - 1) || !inside(u, y + 1);
      const lit = !inside(u, y - 2);
      // Bark runs along the branch, and coal is cracked in squares.
      const line = alive
        ? (y + Math.round(Math.sin(u / 7) * 1.2)) % 4 === 0 && rough((u >> 3) + y * 5) > 0.45
        : (u + (y >> 2) * 3) % 7 === 0 || (y % 4 === 3 && rough((u >> 1) + y) > 0.3);
      dot(u, y, rim ? colours.o : lit ? colours.h : line && !smooth(u, y) ? colours.n : colours.m);
    }
  // Moss on one, ash on the other.
  for (let u = 3; u < w; u++) {
    const deep = rough((u >> 1) + 40) > 0.62 ? 2 : rough((u >> 2) + 3) > 0.4 ? 1 : 0;
    for (let i = 0; i < deep; i++) dot(u, top(u) + i, i ? colours.edge : colours.top);
  }
  put(art.crown, -6, -7);
  put(art.hang, -3, h - 8);
  put(art.other, Math.round(w * 0.5), -5);
  put(art.bead, 5, 3);
  for (const [i, [along, edge]] of PLACES.entries()) {
    if (i > many) break;
    const rows = i < many ? art.open : art.bud;
    const size = rows.length >> 1;
    put(rows, Math.round(along * (w - 6)) - size, Math.round(edge * (h - 1)) - size + (edge ? 0 : 2));
  }
}
