// The question of the valley: the line of the goal becomes it, and pressing that line opens the count and the answers. The
// rules are in trials.js, and nothing here decides anything. play.js gives what the page can do, and story.js asks for the line.
import { blocked } from "../assets/valley/trials.js";

/** For each question: who it is about and what is said when it opens (`opens`), the line (`line`), the window (`title`,
 * `text`), and each answer: its name, who pays, and the gesture as the diary tells it. `q` is what question() gives. */
const WORDS = {};
/** What to do about what keeps the goal out of reach: it takes the place of the goal. */
const STUCK = {
  mill: "falta comida: conserte o moinho",
  grinds: "falta comida: ligue o moinho",
  house: "falta casa para mais vivas",
};
const costs = (n) => (n ? `${n} de orvalho` : "de graça");

/** Real time that the clock goes slowly for a question that nobody has looked at yet. At the fastest speed a season is 15
 * seconds, so without it nobody could read one. */
const SLOWLY = 30_000;

const set = (node, text) => {
  if (node.textContent !== text) node.textContent = text;
};
function element(name, more = {}, ...children) {
  const made = Object.assign(document.createElement(name), more);
  made.append(...children);
  return made;
}

export function create(page, words = WORDS) {
  const { $, name } = page;
  let seen = null; // the question that was already opened on the stage, as "what turn"
  let since = 0; // and when
  let looked = null; // the one that the player has opened, answered or closed
  let stopped = false; // time stopped for it, and goes on after it
  let q = null;
  let block = null;
  let drawn = "";
  const key = () => (q ? `${q.what} ${q.turn}` : null);

  /** One moment of a question: a place of the valley and a line about it. For now it only brings the place to the middle. */
  function stageIt(place, line) {
    page.look(place.x, place.y);
    page.say(line);
  }

  $("goal").addEventListener("click", (e) => {
    if (!q && block?.thing === undefined) return;
    // The chronicle is not what is asked for now.
    e.stopImmediatePropagation();
    if (!q) return page.thing(block.thing);
    looked = key();
    drawn = "";
    page.open();
    draw();
  });
  $("ask").addEventListener("click", (e) => {
    if (e.target.closest("[data-close]")) goes();
  });
  /** The time that stopped for the question goes on. */
  function goes() {
    if (stopped) page.goes();
    stopped = false;
  }

  function give(a) {
    const w = words[q.what].answers[a.id];
    if (a.no) return refuse(w.no?.[a.no] ?? "");
    if (a.tool) {
      // The hand does the rest, and time waits for it.
      page.close();
      return page.pick(a.tool);
    }
    const why = page.answer(a.id, w.did(q));
    if (why) return refuse(why);
    drawn = "";
    if (w.closes) page.close();
    goes();
  }
  function refuse(text) {
    $("ask-said").hidden = !text;
    set($("ask-said"), text);
  }
  function draw() {
    if (!q) return page.close();
    const w = words[q.what];
    const texts = [w.title(q, name), w.text(q, name), w.said?.(q, name) ?? ""];
    const now = JSON.stringify([texts, q.answers, q.answer]);
    if (now === drawn) return;
    drawn = now;
    set($("ask-name"), texts[0]);
    set($("ask-text"), texts[1]);
    refuse(texts[2]);
    const on = document.activeElement?.dataset?.answer;
    $("ask-answers").replaceChildren(
      ...q.answers.map((a) => {
        const { says, pays } = w.answers[a.id];
        const b = element(
          "button",
          { type: "button" },
          element("b", { textContent: says(q, a) }),
          element("small", { textContent: a.no ? (w.answers[a.id].no?.[a.no] ?? costs(a.cost)) : costs(a.cost) }),
          element("span", { textContent: pays(q, name) }),
        );
        b.dataset.answer = a.id;
        b.setAttribute("aria-pressed", String(q.answer === a.id));
        if (a.no) b.setAttribute("aria-disabled", "true");
        b.addEventListener("click", () => give(a));
        return b;
      }),
    );
    if (on) $("ask-answers").querySelector(`[data-answer="${on}"]`)?.focus({ preventScroll: true });
  }

  return {
    /** A few times in a second, with the valley of the player. */
    update(m) {
      q = m.question();
      if (q && !words[q.what]) q = null;
      block = q ? null : blocked(m);
      if (!$("ask").hidden) draw();
      if (!q || key() === seen || !page.free()) return;
      [seen, since] = [key(), performance.now()];
      const { who, line } = words[q.what].opens(q, name);
      page.sound("asks");
      stopped = page.stops();
      if (stopped) return stageIt(page.place(who), line);
      page.slow();
      page.say(line);
    },
    /** The line of the goal, when a question takes its place. Did it? */
    line(m) {
      const box = $("goal");
      const asks = Boolean(q);
      box.classList.toggle("asks", asks);
      if (!asks) return false;
      const [title, text, part] = words[q.what].line(q, m);
      set(box.querySelector("b"), title);
      set(box.querySelector("span"), text);
      set(box.querySelector("small"), q.answer ? "" : "?");
      box.querySelector("i").style.width = `${part * 100}%`;
      box.setAttribute("aria-label", `${title}: ${text}. Abrir a pergunta.`);
      return true;
    },
    /** What to do about what keeps the goal out of reach, or null. */
    stuck: () => (block ? STUCK[block.what] : null),
    /** Does the clock wait for a look at it? */
    slows: () => Boolean(q) && key() === seen && looked !== key() && !q.answer && performance.now() - since < SLOWLY,
    /** Time went back. */
    forget() {
      [seen, looked, stopped, q, block, drawn] = [null, null, false, null, null, ""];
      $("ask").hidden = true;
    },
  };
}
