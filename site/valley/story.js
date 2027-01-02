// What the player reads of the life between them: the goal that is always in sight, the news, the mark at the edge of the
// screen when one goes to kill another one, the chronicle with its causes, and the ties in the card of someone.
// society.js keeps all of it, and chronicle.js has the words. play.js calls this at a few places, marked "society".
import { AGES, GOALS, SEASON } from "../assets/valley/rules.js";
import { chain, chronicle, goal, ties } from "../assets/valley/society.js";
import { AGE, BOND, gathered, ROAD, tells, turns, when, why } from "./chronicle.js";

const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;
/** What is missing for the next age: short, for the line that is always there, and whole, for the chronicle. */
const ROADS = {
  housed: [() => "se tiverem casa", (n) => `${n} vivas com casa.`],
  loved: [() => "se confiarem em você", (n) => `${n} vivas que confiam em você.`],
  feared: [() => "se temerem você", (n) => `${n} vivas que odeiam ou temem você.`],
  peace: [() => "estações sem se matarem", (n) => `${n} estações seguidas sem que uma mate outra.`],
};
/** Where a good tie began: it comes after "porque". The bad ones are in chronicle.js. */
const BEGAN = {
  kin: "uma brotou da outra",
  house: "moram na mesma casa",
  tree: "vivem debaixo da macieira",
  fed: "uma dividiu o que tinha",
  feast: "cantaram na mesma festa",
  forgave: "fizeram as pazes",
  // trials
  sign: "ficaram juntas na sua luz",
  again: "sobrou da outra vida",
  shares: "dividem a mesma macieira",
};
/** How much each thing matters as news. From 7 on it is always told. The others wait, so that it is never a flood. */
const MATTERS = {
  ...{ age: 9, murder: 9, stopped: 8, swears: 7, exile: 7, offering: 7, pushed: 7, attack: 7, blamed: 6, pardon: 6 },
  ...{ marked: 6, ways: 8, forgave: 5, "let go": 5, feast: 7, hungry: 5, suspects: 4, murmur: 7 },
  ...{ winter: 7, word: 8, called: 9, "stays gone": 7, spared: 8 }, // trials
  ...{ plots: 9, torn: 9, fled: 9, warned: 7, calmed: 7, plague: 7, feud: 7 },
  ...{ envy: 3, quarrel: 3, theft: 3, fed: 3 },
  ...{ two: 6, couple: 5, "empty place": 5, shut: 3, opened: 3, misread: 3, "sat beside": 3, no: 3, "no room": 3 },
};
const ALWAYS = 7;
/** Milliseconds without news before something that matters less is told. */
const WAITS = { 5: 14000, 3: 40000 };
/** How long the change of an age is on the screen, and of the way to share. */
const TURNS = 7000;
const capital = (text) => text[0].toUpperCase() + text.slice(1);

function element(name, more = {}, ...children) {
  const made = Object.assign(document.createElement(name), more);
  made.append(...children);
  return made;
}
const set = (node, text) => {
  if (node.textContent !== text) node.textContent = text;
};

/**
 * `name(family, life)`. `go(family, card)`: the camera goes to someone, and their card opens if `card`. `look(x, y)`: it goes
 * to a tile. `on(family)`: where someone is on the screen, or null. `mark(family)`: the player puts a mark on someone.
 * `icon(name)`: a picture. `open()`: the window of the chronicle opens. `shows(e)`: the camera goes to see it, if there is
 * something to see. `tree()`: it goes to the apple tree, where what is of all of them happens. `asked`: the questions (ask.js).
 */
export function create(page) {
  const { $, name, go, look, on, mark, icon, open, shows = () => false, tree = open } = page;
  const { hunted = () => {}, aged = () => {}, asked } = page;
  let told = null; // the last number of the chronicle that was seen
  let line = null; // the news of now: { text, until, entry }
  let quiet = 0; // since when there is no news
  let hunter = null; // who goes to kill: { who, prey, near }
  let shownGoal = "";
  let shownList = "";
  let shownTies = "";
  let bonds = null;
  let unfolded = null;
  const spread = new Set(); // the quarrels of a year that the player opened
  let turned = 0;
  let next = null; // the age whose title waits for a danger to end
  const warned = new Set(); // who was heard when they began to hunt
  let valley = null;
  let last = 0; // when `update` was last called
  let looked = 0; // when the chronicle and the goal were last read: a few times in a second is enough

  const alive = (m, family, life) => {
    const d = m.state.dwellers[family];
    return Boolean(d) && d.life === life && d.state !== "dead" && d.state !== "coming";
  };

  $("alarm").append(icon("rock"), element("i", {}, icon("toward")));
  $("goal").addEventListener("click", () => {
    unfolded = null;
    shownList = "";
    open();
  });
  const meet = () => {
    if (hunter) return go(hunter.who, false);
    const e = line?.entry;
    if (e) visit(e);
  };
  $("told").addEventListener("click", meet);
  $("alarm").addEventListener("click", () => hunter && go(hunter.who, false));

  /** To who is still alive, or to where it was, or to its line in the chronicle. */
  function visit(e) {
    const m = valley;
    if (shows(e)) return;
    if (e.what === "murder" && e.x !== undefined) return look(e.x, e.y);
    if (e.family !== undefined && alive(m, e.family, e.life)) return go(e.family, true);
    if (e.with !== undefined && alive(m, e.with, e.withLife)) return go(e.with, true);
    if (e.x !== undefined) return look(e.x, e.y);
    if (e.family === undefined && !goesOn(e)) return tree();
    unfolded = e.n;
    shownList = "";
    open();
  }
  /** An age is not in a place: the chronicle has what it says. */
  const goesOn = (e) => e.what === "age";

  // --- The goal ---
  function aims(m) {
    // trials: a question takes its place, and so does what keeps the goal out of reach.
    if (asked?.line(m)) {
      shownGoal = "";
      return;
    }
    const g = goal(m);
    const stuck = asked?.stuck(m);
    const key = g ? `${g.age} ${g.road} ${g.have} ${Math.ceil(g.waits / SEASON)} ${stuck}` : "end";
    if (key === shownGoal) return;
    shownGoal = key;
    shownList = "";
    const box = $("goal");
    if (!g) {
      set(box.querySelector("b"), AGE.grown[0]);
      set(box.querySelector("span"), "");
      box.querySelector("small").textContent = "";
      box.querySelector("i").style.width = "100%";
      box.setAttribute("aria-label", `${AGE.grown[0]}. Abrir a crônica.`);
      return;
    }
    const done = g.have >= g.need;
    const left = Math.ceil(g.waits / SEASON);
    // An age turns with the season.
    const soon = left ? `falta${left > 1 ? "m" : ""} ${plural(left, "estação", "estações")}` : "se seguirem assim";
    const text = done ? soon : (stuck ?? ROADS[g.road][0](g.need));
    box.dataset.road = g.road;
    set(box.querySelector("b"), AGE[g.next][0]);
    set(box.querySelector("span"), text);
    set(box.querySelector("small"), done || stuck ? "" : `${g.have}/${g.need}`);
    box.querySelector("i").style.width = `${(g.have / g.need) * 100}%`;
    box.setAttribute(
      "aria-label",
      `Para a ${AGE[g.next][0]}: ${text}${done ? "" : `, ${g.have} de ${g.need}`}. Abrir a crônica.`,
    );
  }
  function turn(e) {
    turned = performance.now() + TURNS;
    const box = $("age");
    box.dataset.road = e.road ?? "";
    const [title, text] = e.what === "ways" ? turns(e) : [AGE[e.age][0], AGE[e.age].slice(1).join(" ")];
    box.replaceChildren(element("h2", { textContent: title }), element("p", { textContent: text }));
    box.hidden = true;
    void box.offsetWidth; // the movement begins again
    box.hidden = false;
    // The title says the rest. The chronicle has all of it.
    if (ROAD[e.road]) line = { text: ROAD[e.road], worth: MATTERS.age, entry: e, until: turned };
  }

  // --- The news ---
  function hears(m, now) {
    const all = chronicle(m);
    const last = all.length ? all[all.length - 1].n + 1 : 0;
    if (told === null || last < told) told = last;
    if (last === told) return;
    let best = null;
    for (let i = all.length - 1; i >= 0 && all[i].n >= told; i--) {
      const e = all[i];
      if (e.what === "age" || e.what === "ways") {
        // The newest comes first, and an age is more than a way to share.
        if (!next || (next.what === "ways" && e.what === "age")) next = e;
        continue; // it has a title, see `turn`
      }
      const worth = MATTERS[e.what] ?? 0;
      if (worth && (!best || worth > (MATTERS[best.what] ?? 0))) best = e;
    }
    told = last;
    if (!best) return;
    const worth = MATTERS[best.what];
    const other = line && now < line.until ? line.worth : 0;
    if (worth < ALWAYS && (other || now - quiet < (worth >= 5 ? WAITS[5] : WAITS[3]))) return;
    if (worth < other) return;
    const text = tells(best, name);
    if (text) line = { text, worth, entry: best, until: now + Math.max(6000, text.length * 75) };
  }
  /** Who is going to kill, the one who is nearer to it first. */
  function hunts(m) {
    let found = null;
    const all = m.state.dwellers;
    for (let i = 0; i < all.length; i++) {
      const d = all[i];
      if (d.aim?.what !== "kill" || d.state === "dead" || !(d.state === "seeking" || d.aim.strikes)) continue;
      if (!found || (d.aim.strikes ?? Infinity) < (found.aim.strikes ?? Infinity)) found = d;
    }
    if (!found) {
      hunter = null;
      return;
    }
    const near = Boolean(found.aim.strikes);
    if (hunter?.who === found.family && hunter.near === near) return;
    const prey = found.aim.who;
    const hunt = `${found.family} ${found.life} ${prey} ${found.aim.life} ${found.aim.n}`;
    if (!warned.has(hunt)) {
      warned.add(hunt);
      hunted(found.family);
    }
    const [a, b] = [name(found.family, found.life), name(prey, found.aim.life)];
    hunter = {
      who: found.family,
      prey,
      near,
      text: `${a} ${near ? "está com uma pedra ao lado de" : "vai matar"} ${b}!`,
    };
  }
  /** At the edge of the screen, toward who goes to kill. It is not there when they are in sight. */
  function points(hides) {
    if (!hunter && $("alarm").hidden) return;
    const at = hunter && !hides ? on(hunter.who) : null;
    const wide = innerWidth;
    const over = at && document.elementFromPoint(at.x, at.y - 8);
    const sees = !at || over === $("view") || (over && $("alarm").contains(over));
    $("alarm").hidden = sees;
    if (sees) return;
    // Sideways the powers are at both sides, and the mark goes between them.
    const aside = innerHeight <= 480 && wide > innerHeight;
    const side = aside ? 214 : 46;
    const low = aside ? innerHeight - 90 : $("dock").getBoundingClientRect().top - 46;
    const x = Math.max(side, Math.min(wide - side, at.x));
    const y = Math.max(aside ? 134 : 128, Math.min(low, at.y));
    $("alarm").style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
    $("alarm").lastChild.style.transform =
      `rotate(${Math.atan2(at.y - y, at.x - x) - Math.PI / 2}rad) translateY(27px)`;
    const label = hunter.text;
    if ($("alarm").getAttribute("aria-label") !== label) $("alarm").setAttribute("aria-label", label);
  }

  // --- The chronicle ---
  function list(m) {
    const all = chronicle(m);
    const key = `${all.length ? all[all.length - 1].n : ""} ${all.length} ${unfolded} ${shownGoal} ${[...spread]}`;
    if (key === shownList) return;
    shownList = key;
    const g = goal(m);
    const rows = [];
    let season = "";
    const dated = (e) => {
      const date = when(e.at);
      if (date !== season) rows.push(element("li", { className: "season", textContent: date }));
      season = date;
    };
    const single = (e, inside = false) => {
      const text = tells(e, name);
      if (!text) return;
      if (!inside) dated(e);
      const opens = unfolded === e.n;
      const button = element("button", {
        type: "button",
        textContent: text,
        className: `${e.what.replace(" ", "-")}${e.by === true || e.by === "hand" ? " by-hand" : ""}`,
      });
      button.setAttribute("aria-expanded", String(opens));
      button.addEventListener("click", () => {
        unfolded = opens ? null : e.n;
        list(m);
        $("chronicle-list").querySelector('[aria-expanded="true"]')?.focus({ preventScroll: true });
      });
      rows.push(element("li", { className: inside ? "one-of" : "" }, button, ...(opens ? [causes(m, e)] : [])));
    };
    for (const e of gathered(all)) {
      if (!e.rows) {
        single(e);
        continue;
      }
      const opens = spread.has(e.key) || e.rows.some((o) => o.n === unfolded);
      dated(e);
      const button = element("button", { type: "button", textContent: e.text, className: "many" });
      button.setAttribute("aria-expanded", String(opens));
      button.addEventListener("click", () => {
        if (opens) {
          spread.delete(e.key);
          if (e.rows.some((o) => o.n === unfolded)) unfolded = null;
        } else spread.add(e.key);
        list(m);
      });
      rows.push(element("li", {}, button));
      if (opens) for (const o of e.rows) single(o, true);
    }
    if (!rows.length)
      rows.push(element("li", { className: "none", textContent: "Ainda não aconteceu nada entre elas." }));
    const top = $("chronicle-list").scrollTop;
    $("chronicle-list").replaceChildren(...rows);
    $("chronicle-list").scrollTop = top;
    const now = AGE[g?.age ?? "grown"];
    const needs = g ? Object.entries(GOALS[AGES.indexOf(g.age)]) : [];
    $("chronicle-goal").replaceChildren(
      element("h3", { textContent: now[0] }),
      element("p", { textContent: now[1] }),
      ...(g
        ? [
            element("h3", { textContent: `Depois: ${AGE[g.next][0]}` }),
            element("p", {
              textContent: `Precisa de ${needs.map(([road, n]) => ROADS[road][1](n).slice(0, -1)).join(", ou de ")}.`,
            }),
            element("p", { textContent: AGE[g.next][1] }),
          ]
        : []),
    );
  }
  function causes(m, e) {
    const before = chain(m, e.n).slice(0, -1);
    const box = element("div", { className: "why" });
    if (before.length)
      box.append(
        element("h3", { textContent: "Por quê?" }),
        element("ol", {}, ...before.map((c) => element("li", { textContent: `${when(c.at)}: ${tells(c, name)}` }))),
      );
    else box.append(element("p", { textContent: "Começou aqui." }));
    const people = [
      [e.family, e.life],
      [e.with, e.withLife],
      [e.of, e.ofLife],
    ].filter(([f, life]) => f !== undefined && alive(m, f, life));
    if (people.length)
      box.append(
        element(
          "div",
          { className: "row" },
          ...people.map(([f, life]) => {
            const b = element("button", { type: "button", textContent: `Ir até ${name(f, life)}` });
            b.addEventListener("click", () => go(f, true));
            return b;
          }),
        ),
      );
    return box;
  }

  // --- The card of someone ---
  function knots(m, d, mine) {
    if (!d && shownTies === "") return;
    const key = d
      ? `${d.family} ${d.life} ${mine} ${m.state.society?.told} ${Math.floor(m.state.now / SEASON)} ${d.state === "dead"} ${d.aim?.what} ${d.mark?.spared}`
      : "";
    if (key === shownTies) return;
    shownTies = key;
    bonds = null;
    const box = $("ties");
    box.replaceChildren();
    box.hidden = true;
    if (!d || d.state === "dead") return;
    const all = ties(d).filter((t) => alive(m, t.who, t.life));
    bonds = all;
    for (const t of all) {
      const other = name(t.who, t.life);
      const to = element("button", { type: "button", textContent: other });
      to.addEventListener("click", () => go(t.who, true));
      const because = why(t.cause, other) ?? BEGAN[t.cause];
      const row = element("p", { className: t.bond }, `${capital(BOND[t.bond])} `, to, because ? `: ${because}.` : ".");
      box.append(row);
    }
    // trials: from the age of the word on, it is the light that does it
    if (mine && m.forbids("mark", { family: d.family }) === null && m.forbids("sign", { family: d.family }) === "age") {
      const b = element("button", { type: "button", textContent: "Marcar: que ninguém encoste", className: "mark" });
      b.addEventListener("click", () => mark(d.family));
      box.append(b);
    }
    box.hidden = !box.childElementCount;
  }

  return {
    /** Once in each picture. `m`: the valley of the player. `d`: whose card is open, in the valley `of`. */
    update(m, { of = m, d = null, hides = false, waits = false, says = false }) {
      const now = performance.now();
      // What is told waits while the camera is somewhere else, and while the page says what came of a gesture.
      if ((waits || says) && line) line.until += now - last;
      last = now;
      hunts(m);
      if (m !== valley || now - looked > 200) {
        valley = m;
        looked = now;
        hears(m, now);
        aims(m);
        // Nobody reads a title while a life can be saved.
        if (next && !hunter && !hides) {
          turn(next);
          if (next.what === "age") aged(next.road === "feared");
          next = null;
        }
      }
      if (!$("chronicle").hidden) list(m);
      knots(of, d, of === m);
      points(hides);
      const urgent = Boolean(hunter);
      const speaks = !hides && (urgent || (!says && Boolean(line) && now < line.until));
      if (line && now < line.until) quiet = now;
      else line = null;
      const box = $("told");
      if (speaks) set(box, urgent ? hunter.text : line.text);
      if (box.hidden === speaks) {
        box.hidden = !speaks;
        $("advice").hidden = speaks;
      }
      if (box.classList.contains("urgent") !== urgent) box.classList.toggle("urgent", urgent);
      if (!$("age").hidden && (now > turned || hides)) $("age").hidden = true;
    },
    /** Does someone go to kill now? Time goes slowly while there is something to do about it. */
    danger: () => Boolean(hunter),
    /** Is the title of a new age on the screen, or about to be? */
    titles: () => next !== null || performance.now() < turned,
    /** The ties of who has the card open, for the lines between them. */
    bonds: () => ($("card").hidden ? null : bonds),
    /** Time went back. */
    forget() {
      [told, line, hunter, next] = [null, null, null, null];
      warned.clear();
      looked = 0;
      [shownGoal, shownList, shownTies] = ["", "", ""];
      $("age").hidden = true;
    },
  };
}
