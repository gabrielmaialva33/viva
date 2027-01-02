// The question of the valley: the line of the goal becomes it, and pressing that line opens the count and the answers. The
// rules are in trials.js, and nothing here decides anything. play.js gives what the page can do, and story.js asks for the line.
import { NEEDS, QUIT, WARNED } from "../assets/valley/rules.js";
import { blocked } from "../assets/valley/trials.js";

const WINTER = NEEDS[3];
const faltam = (n) => (n === 1 ? "Falta para 1" : `Falta para ${n}`);
/** Why someone who has more than enough does not give. */
const NO = {
  hate: () => "odeia você",
  trust: () => "não confia em você",
  mood: () => "não era um bom dia",
  rival: (other) => `não se dá com ${other}`,
};

/** For each question: who it is about and what is said when it opens (`opens`), the line (`line`), the window (`title`,
 * `text`), and each answer: its name, who pays, and the gesture as the diary tells it. `q` is what question() gives. */
const WORDS = {
  word: {
    opens: (q, name) => ({
      who: q.who,
      line: `${name(q.who, q.life)} roubou ${name(q.with, q.withLife)}, e alguém viu. O vale vai dar a palavra.`,
    }),
    quiet: (q) => Boolean(q.law),
    line: (q) => [
      "Palavra",
      q.law && !q.light ? `quem rouba ${q.law === "go" ? "vai embora" : "fica"}` : `vai ${q.go}, fica ${q.stay}`,
      q.go / Math.max(1, q.go + q.stay),
    ],
    title: () => "A palavra do vale",
    text: (q, name) =>
      [
        `${name(q.who, q.life)} não tinha nada no inverno e roubou ${name(q.with, q.withLife)}. Alguém viu.`,
        q.law && !q.light
          ? `A palavra já dada: quem rouba ${q.law === "go" ? "vai embora" : "fica"}. Só a sua luz faz o vale pensar de novo.`
          : `O vale decide no fim da primavera. Hoje, ${q.go} querem que vá embora, ${q.stay} que fique, e ${q.none} não têm lado.`,
        q.light
          ? `A sua luz está com ${q.light === "stay" ? name(q.who, q.life) : name(q.with, q.withLife)}, e levou ${q.moved} sem lado.`
          : "A luz só leva quem não tem lado e confia em você.",
      ].join(" "),
    answers: {
      stay: {
        says: (q, name) => `Luz em ${name(q.who, q.life)}`,
        pays: () => "Para que fique. Quem já foi roubada se fecha em casa e, se a luz decidir, culpa você.",
        did: (q, name) => `Toque em ${name(q.who, q.life)} para pôr a luz.`,
        no: { poor: "falta orvalho" },
        aims: (q) => q.who,
      },
      go: {
        says: (q, name) => `Luz em ${name(q.with, q.withLife)}`,
        pays: (q, name) =>
          `Para que ${name(q.who, q.life)} vá embora. Quem mandar não rouba por ${WARNED === 4 ? "um ano" : `${WARNED} estações`}. Quem perder culpa você, se a luz decidir.`,
        did: (q, name) => `Toque em ${name(q.with, q.withLife)} para pôr a luz.`,
        no: { poor: "falta orvalho" },
        aims: (q) => q.with,
      },
      none: {
        says: () => "Não fazer nada",
        pays: () => "O vale decide pelo que cada uma viveu. Ninguém culpa você.",
        did: () => "Deixou a palavra com o vale.",
        closes: true,
      },
    },
  },
  winter: {
    opens: (q, name) => ({
      who: q.who,
      line:
        q.way === "band"
          ? `O monte não dá para o inverno. ${faltam(q.many)}.`
          : `${name(q.who, q.life)} não tem as ${WINTER} gotas que o inverno vai cobrar.`,
    }),
    line: (q) => ["Inverno", q.way === "band" ? faltam(q.many) : `${q.many} sem orvalho`, 1 - q.many / q.all],
    title: () => "O inverno vai cobrar",
    text: (q, name) =>
      [
        q.way === "band"
          ? `O inverno tira do monte ${WINTER} gotas por viva. Hoje ele não dá para ${q.many} de ${q.all}.`
          : `O inverno cobra ${WINTER} gotas de cada viva. Hoje, ${q.many} de ${q.all} não têm. Uma delas é ${name(q.who, q.life)}.`,
        q.way === "own" && q.hate
          ? `${q.hate === 1 ? "Outra odeia" : `Outras ${q.hate} odeiam`} você, e hoje não ${q.hate === 1 ? "comeria" : "comeriam"} do que é seu.`
          : "",
        q.stock ? `A despensa já tem ${q.stock}.` : "",
      ]
        .filter(Boolean)
        .join(" "),
    /** What came of asking, so far: how many gave, and the last yes and the last no. */
    said(q, name) {
      if (!q.asked) return "";
      const gave = q.said.filter((s) => s.gave);
      const [yes, no] = [gave.at(-1), q.said.findLast((s) => s.no)];
      return [
        q.said.length
          ? `Até agora, ${gave.length} ${gave.length === 1 ? "deu" : "deram"}.`
          : "Cada uma responde quando acordar.",
        yes ? `${name(yes.who, yes.life)} deu ${yes.gave}.` : "",
        no ? `${name(no.who, no.life)} disse não: ${NO[no.no](name(no.for, no.forLife))}.` : "",
      ]
        .filter(Boolean)
        .join(" ");
    },
    answers: {
      fill: {
        says: (q) => (q.stock === null ? "Construir a despensa" : "Encher a despensa"),
        pays: (q) =>
          q.stock !== null && q.puts < q.wants
            ? `Você paga. Seu orvalho não dá para todas: faltam ${q.wants - q.puts}.`
            : "Você paga. Quem não passa fome demora mais a aprender a guardar.",
        did: (q) => `Pôs ${q.puts} de orvalho na despensa.`,
        no: { poor: "falta orvalho" },
        sound: "fills",
        closes: true,
      },
      ask: {
        says: () => "Pedir a quem tem",
        pays: () =>
          "Quem dá é que paga. Só dá quem tem de sobra, confia em você e está num bom dia. E nunca a uma rival.",
        did: () => "Pediu a quem tem que divida.",
        no: { band: "já está tudo no monte", asked: "você já pediu" },
        sound: "offer",
      },
      none: {
        says: () => "Não fazer nada",
        pays: () =>
          `Quem não tem nada pode roubar. Até ${QUIT} sem amizade aqui podem ir embora, e aí ninguém novo vem por duas estações.`,
        did: () => "Deixou o inverno com elas.",
        closes: true,
      },
    },
  },
};
/** What to do about what keeps the goal out of reach: it takes the place of the goal. */
const STUCK = {
  mill: "falta comida: conserte o moinho",
  grinds: "falta comida: ligue o moinho",
  house: "falta casa para mais vivas",
};
const costs = (n) => (n ? `${n} de orvalho` : "sem orvalho");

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
      if (w.aims) stageIt(page.place(w.aims(q)), w.did(q, name));
      return page.pick(a.tool);
    }
    const why = page.answer(a.id, w.did(q));
    if (why) return refuse(why);
    if (w.sound) page.sound(w.sound);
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
          element("b", { textContent: says(q, name) }),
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

  let heard = null; // the last word of the valley that was told
  return {
    /** A few times in a second, with the valley of the player. */
    update(m) {
      q = m.question();
      const word = m.state.facts.findLast((f) => f.what === "word")?.n ?? -1;
      if (heard !== null && word > heard) page.sound("word");
      heard = word;
      if (q && !words[q.what]) q = null;
      block = q ? null : blocked(m);
      if (!$("ask").hidden) draw();
      if (!q || key() === seen || !page.free()) return;
      [seen, since] = [key(), performance.now()];
      // What the valley already knows how to answer stops nobody.
      if (words[q.what].quiet?.(q)) return;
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
      set(box.querySelector("small"), q.answer ? "" : "Decidir");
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
      [seen, looked, stopped, q, block, drawn, heard] = [null, null, false, null, null, "", null];
      $("ask").hidden = true;
    },
  };
}
