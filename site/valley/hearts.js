// The heart of each one: a window with everybody, and the meters in the window of someone. It only reads. Each number comes
// from the kernel (`look`, `places`) or from the rules, and each word changes where the kernel or a rule does something
// else: the numbers below say where. A feeling that they do not hold is never written here.
import * as soul from "../assets/soul.js";
import { asks } from "../assets/valley/asks.js";
import { company, feelings } from "../assets/valley/feelings.js";
import { DEVOUT, FAITH } from "../assets/valley/rules.js";
import { chronicle, intent, ties } from "../assets/valley/society.js";
import { belief, isLit, isOld, people } from "../assets/valley/valley.js";
import { HUNGRY } from "../assets/village/rules.js";
import { BOND, tells } from "./chronicle.js";
import { dress, ROOM, wardrobe } from "./coat.js";
import { still } from "./face.js";
import { ICONS, picture } from "./icons.js";
import { OLD, YOUNG } from "./sheet.js";
import { creed, feels, felt, lack, OF, paired, prayed, spare } from "./words.js";

/** From src/viva/embodied/embodiment.gleam: under UNMET a need wears the body out and under TIRED they fall
 * asleep. And from viva_live.gleam: with a pleasure under DESPAIR a life ends, and SHARP is how sharply they
 * tell a good moment from a bad one. */
const UNMET = 0.3;
const TIRED = 0.4;
const DESPAIR = -0.7;
const SHARP = 20;

const grid = (text) => text.trim().split(/\s+/);
const SIGNS = {
  ...ICONS,
  food: grid("....oogo.. .ooongoo.. orrrorrro. orwrrrrro. orrrrrrro. orrrrrrro. .orrrrro.. .orrorro.. ..oo.oo..."),
  sleep: grid("...oooo... ..oyyo.... .oyyo..... .oyyo..... .oyyyo..oo .oyyyyooyo ..oyyyyyo. ...ooooo.."),
  mood: grid("..oo..oo.. .orroorro. orwrrrrrro orrrrrrrro orrrrrrrro .orrrrrro. ..orrrro.. ...orro... ....oo...."),
  grudge: grid("..oo..oo.. .orrobrro. orrrobrrro orrobrrrro orrrobrrro .orrobrro. ..orobro.. ...oobo... ....oo...."),
  fear: grid("..oooooo.. .owwwwwwo. owwwoowwwo owwoddowwo owwoddowwo owwwoowwwo .owwwwwwo. ..oooooo.."),
  trusts: grid(".oo..oo. ollooggo ollllggo .oolgoo. ...oo... ...oo... ..oooo.."),
  doubts: grid("..oooo.. .oyyyyo. .oyooyo. ..ooyyo. ...oyo.. ...ooo.. ...oyo.. ...ooo.."),
  unaware: grid("oo.oo.oo oo.oo.oo"),
  flame: grid("....o..... ...oro.o.. ..orrooro. .orrrrrro. orryrrrrro orryyrryro oryyyyyyro .oyybbyyo. ..oooooo.."),
  crow: grid("...ooo.... ..ooooo... yyoowoo... ..ooooooo. ..oooooooo ...oooooo. ....oooo.. .....o.o.. ....oo.oo."),
  blow: grid("...oooo... .oobbsso.. .obbsssdo. obbsssdddo obsssddddo obssdddddo .oddddddo. ..oooooo.."),
  cloud: grid("...oooo... ..owwwwoo. .owwwwwwwo owwwwwwwwo .oooooooo. .a..a..a.. a..a..a..."),
  sun: grid(
    "....oo.... .o......o. ...oooo... ..oyyyyo.. o.oyyyyo.o o.oyyyyo.o ..oyyyyo.. ...oooo... .o......o. ....oo....",
  ),
  shade: grid("....oo.... ..oolloo.. .ollllggo. ollllllggo oooooooooo ..obbddo.. ..obbddo.. ..obbddo.. ..oooooo.."),
  hole: grid("..oooooo.. .onnnnnno. onkkkkkkno onkwkkwkno onkkkkkkno .onnnnnno. ..oooooo.."),
  gate: grid("ooooo..... obbbo.oo.. obbbo.oyo. obooooyyyo obooyyyyyo obooooyyyo obbbo.oyo. obbbo.oo.. ooooo....."),
  sprout: grid("..oo..oo.. .olloolgo. ..oolgoo.. ....oo.... ..oooooo.. .obbbbbbo. .obobbobo. .obbbbbbo. ..oooooo.."),
  peace: grid("......oooo ....oogllo ...ogglllo ..oggllgo. .ogglglgo. .ogllggo.. .ogggoo... oo.ooo.... o........."),
  feel: grid("..ooooo... .owwwwwo.. owwwwwwwo. owowowowo. owwwwwwwo. .owwwwwo.. ..ooooo... .oo....... o........."),
  grief: grid("...o.... ..oyo... ..oyo... ...o.... ..oooo.. ..owwo.. ..owwo.. ..owwo.. .oooooo."),
  sand: grid("oooooooo .obbbbo. .oyyyyo. ..oyyo.. ...oo... ..obyo.. .obbybo. .oyyyyo. oooooooo"),
};
const PRAYS = { roof: "shade", rain: "cloud", sun: "sun", apple: "food" };
/** What one of them lacks and does not ask for. */
const LACKS = { roof: "sem teto", rain: "à espera de chuva", sun: "à espera de sol", apple: "com fome" };
/** What can be seen that they are about to do to someone: how urgent it is, and how it is told. */
const DOES = {
  kill: [0, "blow", (who) => `vai matar ${who}`],
  quarrel: [4, "grudge", (who) => `vai brigar com ${who}`],
  steal: [4, "dew", (who) => `vai roubar ${who}`],
  feed: [7, "dew", (who) => `vai dividir com ${who}`],
  forgive: [7, "mood", (who) => `vai perdoar ${who}`],
};
/** How they see the player: the picture, the word of the list, and what a screen reader adds to it. */
const SEES = {
  worships: ["worship", "venera", " você"],
  trusts: ["trusts", "confia", " em você"],
  unaware: ["unaware", "não conhece", " você"],
  unsure: ["doubts", "em dúvida", " sobre você"],
  doubts: ["doubts", "desconfia", " de você"],
  hates: ["hate", "odeia", " você"],
};
const sees = (d) => {
  const now = belief(d);
  return SEES[now === "unaware" && d.deed && d.deed.what !== "told" ? "unsure" : now];
};
/** From here up it is something that the player can change. */
const NEEDS = 3;

/** The one thing that matters most now for someone: { rank, icon, text }. A lower rank needs the player sooner.
 * `view` is what the kernel says of them, `name(family, life)` what they are called, and `young` if their life is new. */
export function matters(m, d, view, name, young = false) {
  const { state } = m;
  const is = (rank, icon, text) => ({ rank, icon, text });
  if (d.state === "dead") return is(9, "peace", "morreu");
  if (isLit(d)) return is(0, "flame", "em chamas");
  if (m.outside(d) && state.crows.some((c) => c.prey === d.family && c.gone === null))
    return is(0, "crow", "o corvo escolheu");
  const at = state.dwellers.find((o) => {
    const wants = o.aim?.who === d.family && o.aim.life === d.life ? intent(m, o) : null;
    return wants?.what === "kill" && wants.does !== "broods";
  });
  if (at) return is(0, "blow", "corre perigo");
  const wants = intent(m, d);
  const whom = wants && name(wants.who, wants.life);
  if (wants && wants.does !== "broods") {
    const [rank, icon, tells] = DOES[wants.what];
    return is(rank, icon, tells(whom));
  }
  if (d.state === "leaving") return is(0, "gate", "vai embora");
  if (view.satiety < UNMET) return is(1, "food", "passa fome");
  if (wants) return is(1, "blow", state.dwellers[wants.who]?.mark ? "jurou vingança" : "jurou matar");
  if (d.asks) return is(2, PRAYS[d.asks.what], `pede ${prayed(d)}`);
  const lacks = m.lacks(d);
  if (lacks?.what === "rain" && lacks.side === undefined) return is(1, "flame", "perto do fogo");
  if (lacks) return is(3, PRAYS[lacks.what], LACKS[lacks.what]);
  if (d.state === "hiding")
    return is(4, "hole", d.path.length ? "foge" : (d.peeks ?? 0) > state.now ? "espia lá fora" : "se escondeu");
  if (d.offer) return is(4, "sprout", "pensa em brotar");
  if (d.waits) return is(4, "food", "espera sua mão");
  if (d.fears && d.state === "inside") return is(6, "shade", "perde o medo");
  if (d.fears) return is(5, "fear", d.wronged ? "medo por sua causa" : `medo ${OF[d.fears.place]}`);
  if (view.satiety < HUNGRY) return is(6, "food", "com fome");
  const [worst] = ties(d).filter((t) => t.bond === "grudge");
  if (worst) return is(6, "grudge", `${BOND.grudge} ${name(worst.who, worst.life)}`);
  if (company(state, d).grief) return is(6, "grief", "em luto");
  if (view.activity === "sleeping" && !d.path.length) return is(8, "sleep", "dorme em paz");
  if (d.state === "arriving") return is(7, "gate", "está chegando");
  if (isOld(d, state.now)) return is(7, "sand", "no fim da vida");
  if (young) return is(7, "sprout", "nasceu há pouco");
  if (d.state === "gathering") return is(8, "dew", "foi colher");
  if (d.state === "bringing") return is(8, "dew", "traz orvalho");
  const [most] = feelings(state, d, view);
  if (most) return is(8, "feel", felt(most));
  return is(8, "peace", "em paz");
}

/** The filters, in the order of the buttons. Who is afraid or hides may not need the player, and the other way round. */
const FILTERS = {
  all: ["Todas", () => true, "Ninguém vive aqui agora."],
  need: ["Precisam", (r) => r.rank <= NEEDS, "Ninguém precisa de você agora."],
  fear: ["Medo", (r) => Boolean(r.d.fears) || r.d.state === "hiding", "Ninguém tem medo agora."],
  hate: ["Odeiam", (r) => belief(r.d) === "hates", "Ninguém odeia você."],
  love: ["Veneram", (r) => belief(r.d) === "worships", "Ninguém venera você ainda."],
};
/** What the garden asks for is under the filter where those who ask are. */
const UNDER = { danger: "need", rain: "need", sun: "need", roof: "need", apple: "need", you: "fear", hides: "fear" };

const element = (tag, more, ...inside) => {
  const node = Object.assign(document.createElement(tag), more);
  node.append(...inside);
  return node;
};
const set = (node, text) => {
  if (node.textContent !== text) node.textContent = text;
};
const sign = (name) => {
  const canvas = picture(SIGNS[name]);
  canvas.style.width = `${canvas.width * 2}px`;
  canvas.setAttribute("aria-hidden", "true");
  return canvas;
};
/** Another picture in the same place, only when it is another one. */
const draw = (box, name) => {
  if (box.dataset.sign === name) return;
  box.dataset.sign = name;
  box.replaceChildren(sign(name));
};

/** At most this many lines about what is within someone. */
const LINES = 3;
/** Time between two looks at everybody, and at the one in the window, in milliseconds. */
const OFTEN = 1000;
const NEAR = 250;
/** Nobody changes place under a finger: the order waits until nothing was touched for this long. */
const QUIET = 3000;

/**
 * `reading(d)` is what the kernel says of someone, `name(family, life)` what they are called, `young(d, state)` if their life
 * is new, and `go(family)` takes the camera there and opens their window. `update(m)` and `card(m, d)` can be called on each frame.
 */
export function create({ $, reading, name, young, go, follows = () => false }) {
  const [box, list, filters, groups] = ["hearts", "hearts-list", "hearts-filters", "hearts-asks"].map($);
  const rows = new Map();
  let [filter, group] = ["all", null];
  let [looked, touched, sorted] = [0, 0, false];
  let valley = null; // the one of the last picture

  // --- Everybody ---

  const coat = wardrobe({ young: YOUNG, old: OLD, round: YOUNG, density: 1 });
  const STANDS = { tall: 0, wide: 0, dx: 0, lift: 0, turn: false };
  /** The first one of a family tree: the skin is the same. */
  const clan = ({ dwellers }, d) => {
    while (d.parent !== undefined) d = dwellers[d.parent];
    return d.family;
  };
  /** Their own body, with the face of now. `seen` is the one that they have in the valley, which blinks and looks around. */
  function paint(canvas, state, d, seen = null) {
    const dead = d.state === "dead";
    const face = dead || !d.world ? null : (seen ?? still(reading(d), { pain: isLit(d) }));
    const old = isOld(d, state.now);
    const key = `${JSON.stringify(face)} ${old} ${Object.values(d.genes)} ${d.knows}`;
    if (canvas.dataset.key === key) return;
    canvas.dataset.key = key;
    Object.assign(canvas, { width: ROOM.width, height: ROOM.height });
    const pen = canvas.getContext("2d");
    const knows = Boolean(d.knows);
    const { drawing, legs } = coat(dead ? "GHOST" : "AWAKE", old, d.genes, knows, clan(state, d));
    dress(pen, drawing, legs, STANDS, ROOM.width / 2, canvas.height, { flip: false, density: 1, face, knows });
  }

  function row(family) {
    const face = element("canvas");
    face.setAttribute("aria-hidden", "true");
    const parts = { face, who: element("b"), icon: element("i"), text: element("span"), eye: element("i") };
    parts.faith = element("span");
    const press = element(
      "button",
      { type: "button" },
      face,
      element("span", { className: "one" }, parts.who, element("span", { className: "sign" }, parts.icon, parts.text)),
      element("span", { className: "sign faith" }, parts.eye, parts.faith),
    );
    press.addEventListener("click", () => go(family));
    const li = element("li", {}, press);
    li.dataset.family = family;
    return { ...parts, family, press, li };
  }

  const buttons = Object.fromEntries(
    Object.entries(FILTERS).map(([key, [text]]) => {
      const many = element("b", { textContent: "0" });
      const button = element("button", { type: "button" }, many, " ", text);
      button.addEventListener("click", () => {
        [filter, group] = [key, null];
        again();
      });
      filters.append(button);
      return [key, { button, many }];
    }),
  );
  /** The player asked for another list: now, and from its beginning. */
  function again() {
    [looked, sorted] = [0, false];
    list.scrollTop = 0;
  }

  for (const kind of ["pointerdown", "pointermove", "keydown", "wheel"])
    box.addEventListener(kind, () => (touched = performance.now()), { passive: true });
  list.addEventListener("scroll", () => (touched = performance.now()), { passive: true });
  list.addEventListener("keydown", (e) => {
    const to = { ArrowDown: "nextElementSibling", ArrowUp: "previousElementSibling" }[e.key];
    const from = document.activeElement?.closest("li");
    const next = to ? from?.[to] : { Home: list.firstElementChild, End: list.lastElementChild }[e.key];
    if (!next) return;
    e.preventDefault();
    next.querySelector("button")?.focus();
  });

  /** What the garden asks for, as the sentences under a filter. Each one keeps only who asks for that. */
  function ask(m, many) {
    const found = asks(m).filter((f) => UNDER[f.what] === filter && lack(f));
    const shown = found.length > 1 || found.some((f) => f.count < many) ? found : [];
    const keyOf = (f) => `${f.what} ${f.side}`;
    const now = shown.find((f) => keyOf(f) === group);
    if (group && !now) group = null;
    const key = JSON.stringify([filter, group, shown.map((f) => [keyOf(f), f.count])]);
    if (groups.dataset.key !== key) {
      const at = [...groups.children].indexOf(document.activeElement?.closest("li"));
      groups.dataset.key = key;
      groups.hidden = !shown.length;
      groups.replaceChildren(
        ...shown.map((f) => {
          const button = element("button", { type: "button" }, element("b", { textContent: f.count }), ` ${lack(f)}`);
          button.setAttribute("aria-pressed", String(keyOf(f) === group));
          button.addEventListener("click", () => {
            group = group === keyOf(f) ? null : keyOf(f);
            again();
          });
          return element("li", {}, button);
        }),
      );
      // Who is here with the keyboard keeps the place.
      if (at >= 0) (groups.children[at]?.querySelector("button") ?? buttons[filter].button).focus();
    }
    return now && new Set(now.families);
  }

  /** Who is in the list and in which order. Who is equal stays in the order of the families. */
  function sort(all, only) {
    const [, fits, nobody] = FILTERS[filter];
    const here = all.filter((r) => (only ? only.has(r.d.family) : fits(r)));
    const star = ({ d }) => Number(follows(d.family, d.life));
    here.sort((a, b) => star(b) - star(a) || a.rank - b.rank || a.d.family - b.d.family);
    const next = here.map((r) => r.row.li);
    if (!next.length) next.push(element("li", { className: "none", textContent: nobody }));
    const was = list.children;
    if (was.length !== next.length || next.some((li, i) => li !== was[i])) list.replaceChildren(...next);
  }

  function update(m) {
    valley = m;
    if (box.hidden) return;
    const now = performance.now();
    if (now - looked < OFTEN) return;
    looked = now;
    const { state } = m;
    // Who died while the list is open keeps the line until the order is made again, so the others do not move.
    const gone = state.dwellers.filter((d) => d.state === "dead" && rows.get(d.family)?.li.isConnected);
    const all = [...people(state), ...gone].map((d) => {
      if (!rows.has(d.family)) rows.set(d.family, row(d.family));
      return { ...matters(m, d, d.world && reading(d), name, young(d, state)), d, row: rows.get(d.family) };
    });
    for (const { d, row, icon, text } of all) {
      paint(row.face, state, d);
      set(row.who, name(d.family, d.life));
      row.who.classList.toggle("star", follows(d.family, d.life));
      draw(row.icon, icon);
      set(row.text, text);
      const [eye, faith, more] = sees(d);
      draw(row.eye, eye);
      set(row.faith, faith);
      const label = `${name(d.family, d.life)}, ${text}, ${faith}${more}`;
      if (row.press.ariaLabel !== label) row.press.ariaLabel = label;
    }
    const alive = all.filter((r) => r.d.state !== "dead");
    for (const [key, { button, many }] of Object.entries(buttons)) {
      const count = alive.filter(FILTERS[key][1]).length;
      set(many, String(count));
      button.setAttribute("aria-pressed", String(key === filter));
    }
    const only = ask(m, alive.filter(FILTERS[filter][1]).length);
    const busy = now - touched < QUIET || list.scrollTop > 4 || list.contains(document.activeElement);
    if (sorted && busy) return;
    sorted = true;
    sort(alive, only);
  }

  // --- One of them ---

  const meter = (kind, text) => {
    const parts = { icon: element("i"), word: element("span"), note: element("small"), fill: element("i"), marks: [] };
    const bar = element("span", { className: "bar" }, parts.fill);
    bar.setAttribute("aria-hidden", "true");
    const label = element("span", { className: "unseen", textContent: `${text}: ` });
    const li = element(
      "li",
      { className: kind },
      parts.icon,
      element("span", { className: "word" }, label, parts.word),
      bar,
      parts.note,
    );
    $("heart").append(li);
    if (SIGNS[kind]) draw(parts.icon, kind); // faith has the one of what they think
    return { ...parts, bar, kind };
  };
  const [food, sleep, mood, fear, faith] = [
    ["food", "Comida"],
    ["sleep", "Sono"],
    ["mood", "Ânimo"],
    ["fear", "Medo"],
    ["faith", "Fé em você"],
  ].map((m) => meter(...m));
  /** `from` and `to` are the ends of what is full, and `marks` where something changes, all from 0 to 1. */
  function show(m, word, [from, to], marks = [], note = "") {
    set(m.word, word);
    set(m.note, note);
    m.note.hidden = !note;
    const key = [from, to, ...marks].map((v) => Math.round(v * 200)).join(" ");
    if (m.bar.dataset.key === key) return;
    m.bar.dataset.key = key;
    Object.assign(m.fill.style, { left: `${from * 100}%`, width: `${(to - from) * 100}%` });
    while (m.marks.length < marks.length) {
      m.marks.push(element("b"));
      m.bar.append(m.marks.at(-1));
    }
    for (const [i, v] of marks.entries()) m.marks[i].style.left = `${v * 100}%`;
  }
  const inside = (v) => Math.max(0, Math.min(1, v));

  /** A day is good or bad by what each one is used to, as the rules ask it. Near that line the word stays as it was. */
  let day = { key: "", good: true };
  function good(d, { pleasure, habit }) {
    const key = `${d.family} ${d.life}`;
    const gap = pleasure - habit;
    if (day.key !== key) day = { key, good: gap >= 0 };
    else if (Math.abs(gap) > 1 / SHARP) day.good = gap > 0;
    return day.good;
  }

  // What the numbers do not say: who shares a life with them, who they lost, and what they feel about what happened.
  const within = element("div", { id: "within", hidden: true });
  $("heart").before(within);
  function inward(d, view) {
    const { state } = valley;
    const all = [
      ...paired(company(state, d), state.now),
      ...feelings(state, d, view).map((f) => feels(f, state.now)),
    ].slice(0, LINES);
    within.hidden = !all.length;
    const key = JSON.stringify(all);
    if (within.dataset.key === key) return;
    within.dataset.key = key;
    const part = (of) => {
      if (typeof of === "string") return of;
      const text = name(of.who, of.life);
      // Who grew old is another one now: there is nobody to go to.
      if (of.plain || state.dwellers[of.who]?.life !== of.life) return text;
      const to = element("button", { type: "button", textContent: text });
      to.addEventListener("click", () => go(of.who));
      return to;
    };
    within.replaceChildren(
      ...all.map(([what, ...more]) => element("p", {}, element("b", { textContent: what }), ...more.map(part))),
    );
  }

  let card = { at: 0, world: null, key: "" };
  /** The meters of someone. Who burns or is gone has no time for them. */
  function heart(d) {
    const on = Boolean(d?.world) && d.state !== "dead" && !isLit(d);
    $("heart").hidden = !on;
    if (!on) within.hidden = true;
    if (!on) return;
    const now = performance.now();
    const key = `${d.family} ${d.life} ${d.faith} ${d.soothed} ${d.state}`;
    if (card.key === key && (card.world === d.world || now - card.at < NEAR)) return;
    card = { at: now, world: d.world, key };
    const view = reading(d);
    inward(d, view);
    const { satiety, energy, rest, pleasure, habit, activity } = view;
    const eats =
      satiety < UNMET
        ? "Passa fome"
        : satiety < HUNGRY
          ? "Com fome"
          : activity === "foraging"
            ? "Vai comer"
            : "Sem fome";
    show(food, eats, [0, satiety], [HUNGRY]);
    const force = Math.min(energy, rest);
    const rests =
      activity === "sleeping" ? "Dorme" : force < UNMET ? "Sem forças" : force < TIRED ? "Com sono" : "Sem sono";
    show(sleep, rests, [0, force], [TIRED]);
    const level = (v) => inside((v - DESPAIR) / (1 - DESPAIR));
    show(mood, good(d, view) ? "Dia bom" : "Dia ruim", [0, level(pleasure)], [level(habit)]);
    if (d.fears) {
      const { place, left } = d.fears;
      const known = soul
        .places(d.world)
        .toArray()
        .find((k) => k.place === place);
      const part = left / (left + (known?.calm ?? 0));
      show(fear, `Medo ${OF[place]}`, [0, part], [], spare(d));
    } else show(fear, "Sem medo", [0, 0]);
    fear.bar.hidden = !d.fears;
    const to = inside(0.5 + (d.faith ?? 0) / FAITH / 2);
    const edge = DEVOUT / FAITH / 2;
    const [says, why] = creed(d, name);
    draw(faith.icon, sees(d)[0]);
    faith.bar.classList.toggle("against", (d.faith ?? 0) < 0);
    show(faith, says, [Math.min(0.5, to), Math.max(0.5, to)], [0.5 - edge, 0.5, 0.5 + edge], why);
  }
  /** What the meters can not say: that the body is giving up, and who they swore to kill, and why. */
  function causes(m, d) {
    if (!d.world || d.state === "dead" || isLit(d)) return [];
    const wants = intent(m, d);
    const oath = wants?.does === "broods" && chronicle(m).find((e) => e.n === d.aim.n);
    return [
      reading(d).satiety < UNMET ? "Sem comida, o corpo está cedendo." : "",
      // The ties say why, when they hold the same one.
      oath &&
        (ties(d).some((t) => t.who === d.aim.who) ? `Jurou matar ${name(d.aim.who, d.aim.life)}.` : tells(oath, name)),
    ].filter(Boolean);
  }
  /** The second part: what changes little. It opens with a touch, and stays as the player left it. */
  function past(lines) {
    $("open-past").hidden = !lines.length;
    $("past").hidden = !lines.length || $("open-past").getAttribute("aria-expanded") !== "true";
    const key = lines.join("\n");
    if ($("past").dataset.key === key) return;
    $("past").dataset.key = key;
    $("past").replaceChildren(...lines.map((textContent) => element("p", { textContent })));
  }
  $("open-past").addEventListener("click", () => {
    const open = $("past").hidden;
    $("open-past").setAttribute("aria-expanded", String(open));
    $("past").hidden = !open;
    if (open) $("past").scrollIntoView({ block: "nearest" });
  });

  return {
    update,
    paint,
    heart,
    causes,
    past,
    /** The window was just opened. */
    open() {
      if (filter !== "all" && !Number(buttons[filter].many.textContent)) filter = "all";
      group = null;
      again();
    },
  };
}
