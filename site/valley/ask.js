// The question of the valley: the line of the goal becomes it, and pressing that line opens the count and the answers. The
// rules are in trials.js, and nothing here decides anything. play.js gives what the page can do, and story.js asks for the line.
import { NEEDS, QUIT, WARNED } from "../assets/valley/rules.js";
import { blocked } from "../assets/valley/trials.js";
import { died, STAYS } from "./chronicle.js";

const WINTER = NEEDS[3];
const faltam = (n) => (n === 1 ? "Falta para 1" : `Falta para ${n}`);
/** Why someone who has more than enough does not give. */
const NO = {
  hate: () => "odeia você",
  trust: () => "não confia em você",
  mood: () => "não era um bom dia",
  rival: (other) => `não se dá com ${other}`,
};

const drops = (n) => `${n} ${n === 1 ? "gota" : "gotas"}`;

/** For each question: who it is about (or `at`, a place) and what is said when it opens (`opens`), the line (`line`), the
 * window (`title`, `text`), and each answer: its name, who pays, and the gesture as the diary tells it. An answer with `each`
 * has a button for each one of them, and `of` is that one. `q` is what question() gives. */
const WORDS = {
  altar: {
    opens: (q, name) => ({
      at: q.at,
      line: !q.stone
        ? "Nesta idade o vale pode ter um altar."
        : q.many
          ? `Quem confia em você deixou ${drops(q.many)} no altar.`
          : `Você pode chamar ${name(q.names[0].who, q.names[0].life)} de volta.`,
    }),
    line: (q, name) => [
      "Altar",
      !q.stone
        ? "ainda não há um no vale"
        : q.many
          ? `${drops(q.many)} para você`
          : q.names.length
            ? `chamar ${name(q.names[0].who, q.names[0].life)}?`
            : "ninguém vai voltar",
      1,
    ],
    title: (q) => (q.many ? "O presente de outono" : "O altar"),
    text: (q) =>
      q.stone
        ? [
            q.many === 1
              ? "Uma viva deixou uma gota na pedra, antes do inverno."
              : q.many
                ? `${q.many} vivas deixaram uma gota cada, antes do inverno.`
                : "Quem confia em você não tinha orvalho para deixar.",
            q.names.length ? "Quem você chamar decide. Se vier, é a vida seguinte, com metade dos laços e da fé." : "",
            q.names.length && q.food <= 0 ? "Não há comida para mais uma." : "",
          ]
            .filter(Boolean)
            .join(" ")
        : `Todo outono, quem confia em você deixa uma gota nele. E uma vez por ano você pode chamar uma que morreu antes da hora.${q.answers[0].no && q.bread ? ` Acima de ${q.bread} vivas, o pão do moinho gasta orvalho todo dia.` : ""}`,
    said(q, name) {
      const last = q.refused.at(-1);
      return last ? `${name(last.who, last.life)} não quis voltar: ${STAYS[last.why]}. Seu orvalho voltou.` : "";
    },
    answers: {
      build: {
        says: () => "Construir o altar",
        pays: () => "Você paga. O primeiro presente vem no próximo outono.",
        did: () => "Escolha onde pôr o altar, no meio do vale.",
        no: { poor: "falta orvalho" },
      },
      keep: {
        says: () => "Ficar com o presente",
        price: (q) => `+${q.many} de orvalho`,
        pays: (q, name) =>
          `Quem deu passa o inverno com menos.${q.names[0]?.by.length ? ` Quem sente falta de ${name(q.names[0].who, q.names[0].life)} confia menos em você.` : ""}`,
        did: (q) => `Ficou com o presente do altar: ${drops(q.many)}.`,
        sound: "offer",
      },
      back: {
        says: () => "Devolver",
        pays: (q) => `Quem deu confia um pouco menos em você${q.sings ? ", e não há festa" : ""}.`,
        did: () => "Devolveu o presente do altar.",
        sound: "no",
      },
      call: {
        each: (q) => q.names,
        says: (_, name, n) => `Chamar ${name(n.who, n.life)}`,
        price: (q) => (q.many ? `${q.price - q.many} e o presente` : costs(q.price)),
        pays: (q, name, n) => {
          const [other, by] = [q.names.find((o) => o !== n && o.by.length), n.by.length];
          return [
            `${n.dear ? "Você acompanhava. " : ""}${n.hand ? "Morreu pela sua mão" : `Morreu ${died(n)}`}${by ? `, e faz falta para ${by === 1 ? name(n.by[0].who, n.by[0].life) : `${by} vivas`}` : ""}.`,
            other ? `Quem sente falta de ${name(other.who, other.life)} terá inveja.` : "",
          ]
            .filter(Boolean)
            .join(" ");
        },
        did: (_, name, n) => `Chamou ${name(n.who, n.life)} de volta.`,
        no: { poor: "falta orvalho" },
        sound: "called",
        /** She is here: the camera goes to her. */
        comes: (_, name, n) => `${name(n.who, n.life + 1)} voltou, e não é a mesma.`,
      },
      none: {
        says: (q) => (q.stone ? "Não fazer nada" : "Agora não"),
        pays: (q) =>
          !q.stone
            ? "Ninguém culpa você. O altar fica com as construções."
            : q.many
              ? "O orvalho seca na pedra, e quem deu confia menos em você."
              : "Ninguém culpa você.",
        did: (q) =>
          !q.stone
            ? "Deixou o altar para depois."
            : q.many
              ? "Deixou o presente secar no altar."
              : "Não chamou ninguém.",
      },
    },
  },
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
    line: (q) => ["Inverno", faltam(q.many), 1 - q.many / q.all],
    title: () => "O inverno vai cobrar",
    text: (q, name) =>
      [
        q.way === "band"
          ? `O inverno tira do monte ${WINTER} gotas por viva. Hoje ele não dá para ${q.many} de ${q.all}.`
          : `O inverno cobra ${WINTER} gotas de cada viva. ${q.many === 1 ? `Hoje, só ${name(q.who, q.life)} não tem.` : `Hoje, ${q.many} de ${q.all} não têm. Uma delas é ${name(q.who, q.life)}.`}`,
        q.way === "own" && q.hate
          ? `${q.hate === 1 ? "Outra odeia" : `Outras ${q.hate} odeiam`} você, e hoje não ${q.hate === 1 ? "comeria" : "comeriam"} do que é seu.`
          : "",
        q.stock ? `A despensa já tem ${q.stock}, e não chega para todas.` : "",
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
          q.stock === null
            ? "Você paga, e ela já vem com o que falta hoje. Quem não passa fome demora mais a aprender a guardar."
            : q.puts < q.wants
              ? `Você paga. Seu orvalho não dá para todas: faltam ${q.wants - q.puts}.`
              : "Você paga. Quem não passa fome demora mais a aprender a guardar.",
        did: (q) => `Pôs ${q.puts} de orvalho na despensa.`,
        no: { poor: "falta orvalho" },
        sound: "fills",
        closes: true,
      },
      ask: {
        says: () => "Pedir a quem tem",
        pays: (q) =>
          q.way === "own" && !q.spare
            ? "Hoje ninguém tem de sobra. Quem colher mais até o inverno pode dar."
            : `Quem dá é que paga.${q.way === "own" ? ` Hoje, ${q.spare} ${q.spare === 1 ? "tem" : "têm"} de sobra.` : ""} Só dá quem confia em você e está num bom dia, e nunca a uma rival.`,
        did: () => "Pediu a quem tem que divida.",
        no: { asked: "você já pediu" },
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
/** Why someone does not want half of a tree. */
const HALF = { hate: "odeia você", trust: "ainda não confia em você", mood: "não está num bom dia" };
Object.assign(WORDS, {
  plague: {
    opens: (q) => ({ at: { x: q.x, y: q.y }, line: "Uma macieira ficou doente. Orvalho não cura." }),
    line: (q) => ["Praga", q.many === 1 ? "1 macieira doente" : `${q.many} macieiras doentes`, 1 - q.many / q.all],
    title: () => "Praga na macieira",
    text: (q) =>
      [
        `${q.all === 1 ? "A sua única macieira crescida está doente" : q.many === 1 ? `Uma das suas ${q.all} macieiras está doente` : `${q.many} das suas ${q.all} macieiras estão doentes`}. Doente não dá maçã para a cesta, nem comida aos tetos dos espinhos.`,
        q.next
          ? "No meio do verão e no outono, cada uma passa para a mais próxima. No inverno as doentes secam."
          : "Não há outra por perto para pegar. No inverno as doentes secam.",
      ].join(" "),
    said: (q) => (q.asked ? `Já foram catar ${q.came} de ${q.needs} vivas.` : ""),
    answers: {
      cut: {
        says: (q) => (q.many === 1 ? "Arrancar a doente" : `Arrancar as ${q.many} doentes`),
        pays: (q) => `A praga para agora, e você perde ${q.many === 1 ? "a árvore" : "as árvores"}.`,
        did: () => "Arrancou o que estava doente.",
        closes: true,
      },
      ask: {
        says: () => "Pedir que catem as maçãs",
        pays: (q) =>
          `Precisa de ${q.needs} vivas que confiem em você e estejam num bom dia. Quem vai não colhe nessa hora.`,
        did: () => "Pediu a elas que catassem as maçãs doentes.",
        no: { asked: "você já pediu" },
        sound: "offer",
        closes: true,
      },
      none: {
        says: () => "Não fazer nada",
        pays: () => "A praga segue até o frio.",
        did: () => "Deixou a praga seguir.",
        closes: true,
      },
    },
  },
  feud: {
    opens: (q, name) => ({
      at: { x: q.x, y: q.y },
      line: `As casas de ${name(q.who, q.life)} e ${name(q.with, q.withLife)} querem a mesma macieira.`,
    }),
    line: () => ["Rixa", "duas casas e uma macieira", 0.5],
    title: () => "De quem é a macieira?",
    text: (q, name) =>
      `A casa de ${name(q.who, q.life)} e a de ${name(q.with, q.withLife)} têm esta macieira como a mais próxima. Se ninguém resolver até o fim do inverno, viram rivais.`,
    said: (q, name) =>
      q.refused.length
        ? `${q.refused.map((r) => `${name(r.who, r.life)} ${HALF[r.why]}`).join(", e ")}: assim não divide.`
        : "",
    answers: {
      give: {
        each: (q) => [
          { who: q.who, life: q.life },
          { who: q.with, life: q.withLife },
        ],
        says: (_, name, of) => `É da casa de ${name(of.who, of.life)}`,
        pays: (q, name, of) => {
          const other = of.who === q.who ? name(q.with, q.withLife) : name(q.who, q.life);
          return `${name(of.who, of.life)} confia mais em você, e ${other}, bem menos.`;
        },
        did: (_, name, of) => `Deu a macieira para a casa de ${name(of.who, of.life)}.`,
        closes: true,
      },
      share: {
        says: () => "Uma maçã para cada casa",
        price: () => "2 maçãs da cesta",
        pays: () => "Dividem, e viram amigas. Só se as duas confiarem em você e estiverem num bom dia.",
        did: () => "As duas casas vão dividir a macieira.",
        tried: "Propôs que as duas casas dividissem a macieira.",
        no: { apples: "faltam maçãs na cesta" },
        sound: "offer",
        closes: true,
      },
      none: {
        says: () => "Não fazer nada",
        pays: () => "Elas que se entendam. Ninguém culpa você.",
        did: () => "Deixou a macieira com as duas casas.",
        closes: true,
      },
    },
  },
});
/** What to do about what keeps the goal out of reach: it takes the place of the goal. */
const STUCK = {
  mill: "falta comida: conserte o moinho",
  grinds: "falta comida: ligue o moinho",
  house: "falta casa para mais vivas",
};
/** Why who saw the light did not come: one, and more than one. */
const AWAY = {
  ...{
    doubt: ["se afastou", "se afastaram"],
    hate: ["virou a cara", "viraram a cara"],
    fear: ["tem medo", "têm medo"],
  },
  ...{ unaware: ["ainda não conhece você", "ainda não conhecem você"], will: ["não quis ir", "não quiseram ir"] },
  ...{ busy: ["estava ocupada", "estavam ocupadas"], room: ["não teve lugar", "não tiveram lugar"] },
};
export function lights({ saw, who }) {
  const all = saw.filter((w) => w.who !== who);
  if (!all.length) return "A luz se apagou. Ninguém estava acordada por perto para ver.";
  const came = all.filter((w) => w.to).length;
  const parts = [came ? `${came} ${came === 1 ? "foi" : "foram"} até ela` : "ninguém foi até ela"];
  for (const [why, [one, many]] of Object.entries(AWAY)) {
    const n = all.filter((w) => w.no === why).length;
    if (n) parts.push(`${n} ${n === 1 ? one : many}`);
  }
  return `A luz se apagou. ${all.length === 1 ? "Uma viu" : `${all.length} viram`}: ${parts.join(", ")}.`;
}
const costs = (n) => (n ? `${n} de orvalho` : "de graça");

/** Real time that the clock goes slowly for a question that nobody has looked at yet. At the fastest speed a season is 15
 * seconds, so without it nobody could read one. */
const SLOWLY = 30_000;
/** And how long the next question waits after an answer: they may sing first, and that is a story to see (scenes.js). */
const RESTS = 4000;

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
  let given = Number.NEGATIVE_INFINITY; // when the last answer was given
  let looked = null; // the one that the player has opened, answered or closed
  let stopped = false; // time stopped for it, and goes on after it
  let reach = null; // the tool that an answer put in the hand
  let q = null;
  let valley = null;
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
    // Time waits while the answers are read: a question never turns into another one under the finger.
    stopped = page.holds() || stopped;
    page.open();
    draw();
    $("ask-answers").querySelector("button")?.focus({ preventScroll: true });
  });
  $("ask").addEventListener("click", (e) => {
    if (e.target.closest("[data-close]")) goes();
  });
  /** The time that stopped for the question goes on. */
  function goes() {
    if (stopped) page.goes();
    [stopped, reach] = [false, null];
  }

  function give(a, of) {
    const w = words[q.what].answers[a.id];
    if (a.no) return refuse(lacks(a, w));
    if (a.tool) {
      // The hand does the rest, and time waits for it.
      reach = a.tool;
      page.close();
      const [who, text] = [w.aims?.(q), w.did(q, name)];
      page.pick(a.tool, who);
      if (who !== undefined) stageIt(page.place(who), text);
      return;
    }
    const was = q;
    const why = page.answer(a.id, w.did(q, name, of), of, w.tried);
    if (why) return refuse(why);
    drawn = "";
    given = performance.now();
    q = valley.question();
    // Someone said no, and it can still be answered: time waits.
    if (q?.what === was.what && q.answer === null) return draw();
    if (w.sound) page.sound(w.sound);
    if (w.closes || q?.what !== was.what) page.close();
    if (w.comes) stageIt(page.place(of.who), w.comes(was, name, of));
    else page.say(w.did(was, name, of));
    goes();
  }
  function refuse(text) {
    $("ask-said").hidden = !text;
    set($("ask-said"), text);
  }
  /** Why an answer can't be given, and how much dew is missing. */
  function lacks(a, w) {
    const many = a.cost - valley.state.seeds;
    if (a.no === "poor" && many > 0) return `custa ${a.cost}, ${many === 1 ? "falta 1" : `faltam ${many}`}`;
    return w.no?.[a.no] ?? "";
  }
  /** Each answer, and one for each of those that it can be about. */
  const buttons = (w) =>
    q.answers
      // With one pile for all there is nobody to ask.
      .filter((a) => a.no !== "band")
      .flatMap((a) => w.answers[a.id].each?.(q).map((of) => [a, of]) ?? [[a]]);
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
      ...buttons(w).map(([a, of]) => {
        const { says, pays, price } = w.answers[a.id];
        const cost = price?.(q) ?? costs(a.cost);
        const b = element(
          "button",
          { type: "button" },
          element("b", { textContent: says(q, name, of) }),
          element("small", { textContent: a.no ? lacks(a, w.answers[a.id]) || cost : cost }),
          element("span", { textContent: pays(q, name, of) }),
        );
        b.dataset.answer = a.id;
        b.setAttribute("aria-pressed", String(q.answer === a.id));
        if (a.no) b.setAttribute("aria-disabled", "true");
        b.addEventListener("click", () => give(a, of));
        return b;
      }),
    );
    if (on) $("ask-answers").querySelector(`[data-answer="${on}"]`)?.focus({ preventScroll: true });
  }

  let heard = null; // the last word of the valley that was told
  let lit = null; // the light whose end was not told yet
  /** What came of a light when it goes out: who came, and why the others did not. */
  function dims(m) {
    const { sign } = m.state.trials ?? {};
    if (sign && !sign.out) lit = sign.at;
    if (!sign?.out || sign.at !== lit) return;
    lit = null;
    page.say(lights(sign));
  }
  return {
    /** A few times in a second, with the valley of the player. */
    update(m) {
      valley = m;
      q = page.watches() ? null : m.question();
      dims(m);
      const word = m.state.facts.findLast((f) => f.what === "word")?.n ?? -1;
      if (heard !== null && word > heard) page.sound("word");
      heard = word;
      if (q && !words[q.what]) q = null;
      block = q ? null : blocked(m);
      if (!$("ask").hidden) draw();
      // The window was closed in some other way, or the hand did what it had to do, or has something else now.
      else if (stopped && looked && (!q || looked === key()) && !(reach && !q?.answer && page.tool() === reach)) goes();
      if (!q || key() === seen || !page.free() || performance.now() - given < RESTS) return;
      [seen, since] = [key(), performance.now()];
      // What the valley already knows how to answer stops nobody.
      if (words[q.what].quiet?.(q)) return;
      const { who, at, line } = words[q.what].opens(q, name);
      page.sound("asks");
      // Somebody is judged for the first time: there is time to read what it is.
      stopped = page.stops(q.what === "word");
      if (stopped) return stageIt(at ?? page.place(who), line);
      page.slow();
      page.say(line);
    },
    /** The line of the goal, when a question takes its place. Did it? */
    line() {
      const box = $("goal");
      const asks = Boolean(q);
      box.classList.toggle("asks", asks);
      if (!asks) return false;
      const [title, text, part] = words[q.what].line(q, name);
      set(box.querySelector("b"), title);
      set(box.querySelector("span"), text);
      set(box.querySelector("small"), q.answer && q.answer !== "fill" ? "" : "Decidir");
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
      [seen, looked, stopped, reach, q, block, drawn, heard] = [null, null, false, null, null, null, "", null];
      $("ask").hidden = true;
    },
  };
}
