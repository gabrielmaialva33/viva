// The words of the valley. Nothing here decides anything.
import { BRAMBLES, FLOWERS, THORNS } from "../assets/places.js";
import { learnedOf } from "../assets/valley/routine.js";
import {
  BEDS,
  BREAD,
  COST,
  CROWD,
  GENES,
  GIFT,
  LEAN,
  LOAF,
  SEASON as QUARTER,
  RANK_SEEDS,
  REACH,
  REST,
  ROOMS,
  SAIL,
  SEASONS,
  SEATS,
  SIGN,
  SOW,
  TRUSTS,
  WIDE,
  YEAR,
} from "../assets/valley/rules.js";
import { left } from "../assets/valley/scars.js";
import { belief, calmOf, isLit, isOld, people } from "../assets/valley/valley.js";

const AT = { [THORNS]: "nos espinhos", [BRAMBLES]: "nas amoreiras" };
const TO = { [THORNS]: "para os espinhos", [BRAMBLES]: "para as amoreiras" };
export const OF = { [THORNS]: "dos espinhos", [BRAMBLES]: "das amoreiras", [FLOWERS]: "do meio do vale" };
const at = (side) => AT[side] ?? "no meio do vale";

/** The place of a fear, when the tool has a word for it: under a roof, the fear may turn to the middle of the valley. */
const near = (words, side) => (side in words ? ` ${words[side]}` : "");
/** Why someone goes out by the gate: for the card, and for the news. */
const GOES = {
  knows: [": sabe o que você fez", (who) => `${who} sabe o que você fez, e vai embora.`],
  hunger: [": faltou comida por tempo demais", (who) => `Faltou comida para ${who}, que vai embora.`],
  exile: [": o vale mandou, por causa de uma morte", (who) => `O vale mandou ${who} embora, por causa de uma morte.`],
  pushed: [": o vale mandou", (who) => `O vale mandou ${who} embora.`],
  // trials
  winter: [": o inverno chegou sem nada", (who) => `${who} não tinha nada no inverno, nem amizade aqui, e vai embora.`],
  revolt: [": odeia você, e não vai sozinha", (who) => `${who} odeia você, e vai embora com outras.`],
  word: [": o vale deu a palavra sobre quem rouba", (who) => `O vale deu a palavra, e ${who} vai embora.`],
  offering: [": o vale mandou, para acalmar você", (who) => `O vale mandou ${who} embora, para acalmar você.`],
};

export const SEASON = ["Primavera", "Verão", "Outono", "Inverno"];
const DAYS = 360;
/** What the valley is called as more people live in it. */
export const RANK = ["Vale", "Aldeia", "Vila", "Cidade"];
export const days = (seconds) => Math.ceil((seconds / YEAR) * DAYS);
export const date = (now) => {
  const day = Math.floor(((now % YEAR) / YEAR) * DAYS);
  const long = DAYS / SEASONS;
  return { year: Math.floor(now / YEAR) + 1, season: SEASON[Math.floor(day / long)], day: (day % long) + 1 };
};
const stamp = (now) => {
  const { year, season, day } = date(now);
  return `Ano ${year}, ${season.toLowerCase()}, dia ${day}`;
};
export const some = (n) => (n === 1 ? "1 dia" : `${n} dias`);

/** hearts: where someone goes when they have another one in mind. */
const SEEKS = {
  kill: (who) => `Vai matar ${who}.`,
  quarrel: (who) => `Vai brigar com ${who}.`,
  steal: (who) => `Vai roubar ${who}.`,
  feed: (who) => `Leva orvalho para ${who}.`,
  forgive: (who) => `Vai fazer as pazes com ${who}.`,
};

const DEATH = {
  crushed: "Morreu debaixo de uma pedra.",
  burned: "Morreu no fogo.",
  drowned: "Morreu na água funda.",
  fell: "Caiu da ilha.",
  eaten: "O corvo comeu.",
  murdered: "Outra viva matou.", // society
  left: "Foi embora do jardim.",
};
/** What someone makes of the player, while they live and after. */
const FAITH = {
  worships: ["Venera você", "Venerava você."],
  trusts: ["Confia em você", "Confiava em você."],
  unaware: ["Não sabe o que pensar de você", ""],
  doubts: ["Desconfia de você", "Desconfiava de você."],
  hates: ["Odeia você", "Odiava você."],
};
/** The last deed that they keep: was it a kind one, and how it is told. */
const DEED = {
  care: [true, () => "recebeu seu carinho"],
  saved: [true, () => "escapou da morte graças a você"],
  roof: [true, () => "perdeu o medo no teto que você plantou"],
  hurt: [false, () => "levou um golpe seu"],
  home: [false, () => "você derrubou a casa onde morava"],
  answered: [true, () => "você atendeu um pedido"],
  "saw kill": [false, (who) => `viu você matar ${who}`],
  "saw near": [false, () => "viu você atacar ali perto"],
  "saw care": [true, (who) => `viu você cuidar de ${who}`],
  "saw saved": [true, (who) => `viu você salvar ${who}`],
  // society
  blamed: [false, (who) => `culpa você pela morte de ${who}`],
  paid: [true, (who) => `acha que pagou a você com ${who}`],
  // trials
  pantry: [true, () => "comeu da despensa no inverno"],
  "not called": [false, (who) => `você ficou com o presente e não chamou ${who}`],
  "gift back": [false, () => "você devolveu o presente"],
  "gift dry": [false, () => "você deixou o presente secar"],
  spared: [false, (who) => `você segurou ${who}, e a conta ficou aberta`],
  "tree given": [true, (who) => `ganhou de você a macieira que era também de ${who}`],
  "tree taken": [true, (who) => `perdeu a macieira, porque você deu para ${who}`],
  "word go": [true, (who) => `a sua luz decidiu, e ${who} foi embora`],
  "word stay": [true, (who) => `a sua luz decidiu, e ${who} ficou`],
};
/** scars: what they can't forget, and what it takes to be forgiven. */
function scar(d, called) {
  const { told, family, life, many: dead } = d.scar;
  const saw = dead
    ? `viu você matar ${called(family, life)}${dead > 1 ? ` e mais ${dead - 1}` : ""}`
    : "levou um golpe seu";
  const text = told ? `quem veio antes ${saw}` : saw;
  const first = d.faith > 0 ? `mas ${text}` : text;
  const many = left(d);
  const mends = many > 1 ? `Perdoa com carinho, em até ${many} estações.` : "Falta pouco para perdoar.";
  return `${first[0].toUpperCase()}${first.slice(1)}. ${mends}`;
}
/** What someone makes of the player, and the last deed that they keep: two short texts. */
export function creed(d, called) {
  // hearts: the bar of faith says the first, and its note the second
  const now = belief(d);
  const { what, family, life } = d.deed ?? {};
  if (now === "unaware" && !d.scar && (!what || what === "told"))
    return what ? ["Não conhece você", "Ouviu falar de você."] : ["Não sabe que você existe", ""];
  const says = now === "unaware" ? "Está em dúvida" : FAITH[now][0];
  if (d.scar) return [says, scar(d, called)];
  const kind = d.faith > 0;
  if (what === "told") return [says, `Ouviu falar ${kind ? "bem" : "mal"} de você.`];
  if (!DEED[what]) return [says, ""];
  const [good, tells] = DEED[what];
  const all = what === "care" && d.cared?.less === "all" ? `, e outras ${d.cared.near} ali perto também` : "";
  const why = tells(family === undefined ? "alguém" : called(family, life)) + all;
  const text = now === "unaware" || good === kind ? why : `mas ${why}`;
  return [says, `${text[0].toUpperCase()}${text.slice(1)}.`];
}
/** What someone asks the player for. */
const PRAYER = {
  roof: (side) => (side in AT ? `um teto ${AT[side]}` : "um teto"),
  rain: (side) => (side in AT ? `chuva ${AT[side]}` : "chuva para apagar o fogo"),
  sun: (side) => (side in AT ? `que a chuva pare ${AT[side]}` : "que a chuva pare"),
  apple: () => "uma maçã",
};
const prayer = (d) => PRAYER[d.asks?.what]?.(d.asks.side);
/** hearts: the same in one or two words, for a line of the list. */
const PRAYS = { roof: "teto", rain: "chuva", sun: "sol", apple: "maçã" };
export const prayed = (d) => PRAYS[d.asks.what];
/** hearts: how a fear passes, and how long that takes. */
export function spare({ fears: { place, left }, state, wronged }) {
  const long = some(days(left));
  const how =
    state === "inside"
      ? `Passa com mais ${long} de paz aqui.`
      : `Passa com ${long} de paz ${place === FLOWERS ? "em casa" : "num teto de lá"}.`;
  return wronged ? `${how} Veio do que você fez.` : how;
}
/** What the valley lacks, after the number of people. Some lacks are of one land. */
const LACK = {
  danger: "em perigo",
  roof: "sem teto",
  apple: "sem comida",
  rain: "à espera de chuva",
  sun: "à espera de sol",
  you: "com medo do que você fez",
  hides: "no esconderijo",
};
export function lack({ what, side }) {
  if (what === "rain" && !(side in AT)) return "perto do fogo";
  return side in AT ? `${LACK[what]} ${AT[side]}` : LACK[what];
}

/** What comes of a kind hand, in a few words, and why it was worth less to them. */
export const answer = (d, who) => {
  const now = belief(d);
  const { less, near } = d.cared ?? {};
  if (less === "all") return `Para ${who} valeu menos: outras ${near} ali perto também ganharam.`;
  // scars: it helps, once a season.
  if (d.scar && d.cared)
    return `${who} ainda lembra do que ${d.scar.told ? "ouviu" : "você fez"}${d.cared.mends ? ", um pouco menos" : ""}.`;
  if (less === "waits") return `${who} já contava com a maçã: não é mais um presente.`;
  if (less === "again") return `Para ${who} valeu menos: já ganhou carinho nesta estação.`;
  return now === "unaware"
    ? `${who} sentiu sua mão.`
    : `${who} ${now === "hates" ? "ainda " : ""}${FAITH[now][0].toLowerCase()}.`;
};

const PARTS = {
  ...{ shell: "casca dura", wax: "cera contra a chuva", feet: "pés ligeiros" },
  ...{ cork: "corpo que boia", shoot: "broto alto" },
};
/** What grew in a body, as steps. */
const body = ({ genes }) => {
  const grown = GENES.filter((g) => genes[g]).map((g) => `${PARTS[g]}${genes[g] > 1 ? ` (${genes[g]})` : ""}`);
  return grown.length ? `Corpo: ${grown.join(", ")}.` : "";
};
/** What the valley has chosen: the parts that there are more of, and less, than when it began. */
export const drift = (from, to) =>
  GENES.map((g) => [PARTS[g], to[g] - from[g]])
    .filter(([, by]) => Math.abs(by) >= 0.15)
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
    .map(([part, by]) => `${by > 0 ? "mais" : "menos"} ${part}`);
/** What one of them is called by age. `young`: born here not long ago. */
const ageOf = (d, now, young) => (isOld(d, now) ? "Vivão" : young ? "Vivinha" : "Viva");
/** What someone does who is out because of their own day (routine.js), and while they walk there. */
const OUT = {
  drinks: ["Bebe orvalho.", "Vai beber orvalho."],
  eats: ["Come um pouco.", "Vai comer."],
  naps: ["Descansa fora de casa.", "Vai descansar."],
  roams: ["Passeia pela beira da água.", "Saiu para passear."],
  looks: ["Olha o vale do alto.", "Vai olhar o vale do alto."],
  visits: ["Visita alguém de quem gosta.", "Vai visitar alguém de quem gosta."],
  sings: ["Canta na árvore.", "Vai cantar na árvore."],
  warms: ["Descansa na pedra quente.", "Vai para a pedra quente."],
  mourns: ["Foi ao lugar de quem se foi.", "Vai ao lugar de quem se foi."],
  follows: ["Está na sua luz.", "Vai até a sua luz."], // trials
  picks: ["Cata as maçãs doentes.", "Vai catar as maçãs doentes."],
  shelters: ["Espera a chuva passar debaixo das folhas.", "Espera a chuva passar."],
};
const outing = (d) => OUT[d.day?.does]?.[d.path.length ? 1 : 0] ?? "Está fora de casa.";
/** The lines of the window about someone. hearts: what has a meter (body, mood, fear, faith) is not here, and what changes
 * little is in `roots`. */
export function person(d, now, called, young = false) {
  // altar: nobody who comes back is the same
  const back = d.called?.life === d.life ? "Você chamou, e ela voltou: metade dos laços e metade da fé de antes." : "";
  const where = {
    coming: d.boat ? "Vem de barco." : "Vem pela estrada.",
    arriving: "Chegando ao vale.",
    gathering: `Saiu para colher${near(AT, d.side)}.`,
    bringing: "Volta para casa com orvalho.",
    home: !d.fears
      ? d.home === null
        ? "Debaixo da macieira, onde mora."
        : "Em casa."
      : d.home === null
        ? d.fears.place === FLOWERS
          ? "Debaixo da macieira, com medo do meio do vale."
          : "Debaixo da macieira. Vai sair quando houver lugar num teto e vontade."
        : d.fears.place === FLOWERS
          ? "Em casa, com o medo do lado de fora da porta."
          : "Em casa. Vai sair quando houver lugar num teto e vontade.",
    going: `No caminho${near(TO, d.side)}.`,
    inside: `Debaixo de um teto${near(AT, d.side)}.`,
    back: d.moving ? "De mudança para uma casa." : "Voltando para casa.",
    out: outing(d),
    leaving: `Vai embora do jardim${GOES[d.goes]?.[0] ?? ""}.`,
    hiding: d.path.length
      ? "Corre para se esconder."
      : (d.peeks ?? 0) > now
        ? "Espia antes de sair do esconderijo."
        : d.home === null
          ? "Se escondeu na terra. Sai quando quiser."
          : "Se fechou em casa. Sai quando quiser.",
    seeking: d.aim ? SEEKS[d.aim.what](called(d.aim.who, d.aim.life)) : "Volta para casa.",
    dead: d.starved ? "Morreu de fome." : (DEATH[d.cause] ?? "Morreu."),
  }[d.state];
  if (d.state === "dead") return [where, FAITH[belief(d)][1], body(d)].filter(Boolean);
  if (isLit(d)) return ["Está pegando fogo!", "Água rasa ou chuva apaga."];
  const bread =
    d.state !== "leaving" && (d.unfed ?? 0) >= LEAN
      ? "A comida do vale não chega para esta viva. Se faltar por muito tempo, ela vai embora."
      : "";
  const offer = d.offer ? "Pensa se quer brotar." : d.waits ? "Não colhe. Espera a maçã da sua mão." : "";
  const asks = prayer(d) ? `Pede a você: ${prayer(d)}.` : "";
  return [`${ageOf(d, now, young)}. ${where}`, back, bread, asks, offer].filter(Boolean);
}
/** hearts: what someone is made of and where they come from. Who is gone says it above, and who burns has no time for it. */
export function roots(d, now, called) {
  if (d.state === "dead" || isLit(d) || !d.genes) return [];
  const other = d.otherParent ? ` e ${called(d.otherParent.who, d.otherParent.life)}` : "";
  const mother = d.parent === undefined ? "" : `Brotou de ${called(d.parent, d.parentLife)}${other}.`;
  const knows = d.knows ? "Comeu o fruto, ou nasceu de quem comeu. Sabe quem você é." : "";
  const age = isOld(d, now) ? "O medo que sobrar fica para quem nascer depois." : "";
  return [body(d) || "Corpo simples, sem nada de mais.", mother, knows, craft(d), lived(d, now), age].filter(Boolean);
}
/** What they learned of gathering, and from what (routine.js). The rain comes first: it is what may save them. */
function craft(d) {
  const learned = learnedOf(d);
  if (learned && learned.caught !== null) return "Já viu de perto o que a chuva faz no caminho. Agora espera passar.";
  if (!learned?.gathers) return "";
  return (
    {
      hunger: "Passou fome, e agora sai antes para colher.",
      trips: "Foi colhendo que pegou o costume.",
      friend: "Viu quem gosta voltar com orvalho, e vai também.",
      home: "Já começou a vida com vontade de colher.",
    }[learned.why] ?? ""
  );
}
/** How long this life has been here, in the years of the calendar. */
const lived = (d, now) => {
  const years = Math.floor((now - d.comes) / YEAR);
  return d.life > 1
    ? `É a vida ${d.life} desta família.`
    : years
      ? `Está aqui há ${years} ${years > 1 ? "anos" : "ano"}.`
      : "";
};

/** hearts: when something was, after the verb: "no inverno", "há 2 anos", or nothing when nobody knows. */
const since = (at, now) => {
  if (at === undefined) return "";
  const years = Math.floor((now - at) / YEAR);
  if (years) return ` há ${years} ${years > 1 ? "anos" : "ano"}`;
  const { season } = date(at);
  return ` ${season === SEASON[0] ? "na" : "no"} ${season.toLowerCase()}`;
};
const ENDED = {
  left: (at) => `foi embora${at}`,
  eaten: (at) => `o corvo levou${at}`,
  killed: (at) => `mataram${at}`,
  died: (at) => `morreu${at}`,
};
const gone = ({ what, at }, now) => `, que ${ENDED[what](since(at, now))}.`;
/** hearts: what someone feels, and why. Each one is the name of the feeling and then texts and { who, life }: a name to press,
 * if it is not `plain`. */
const FEELS = {
  longing: (f, now) => ["Saudade", " de ", f.of, gone(f.cause, now)],
  nostalgia: (f) => ["Nostalgia", " dos dias com ", f.of, "."],
  guilt: (f) => ["Culpa", f.cause.what === "theft" ? ": roubou " : ": matou ", f.of, "."],
  shame: (f) => {
    const did = f.cause.what === "theft" ? "o roubo" : "a morte de ";
    const whom = f.cause.what === "theft" ? [] : [{ ...f.victim, plain: true }];
    return ["Vergonha", ": ", ...(f.of ? [f.of, " viu "] : ["viram "]), did, ...whom, "."];
  },
  gratitude: (f) =>
    f.of
      ? [
          "Gratidão",
          " a ",
          f.of,
          `, que ${{ fed: "deu comida", helped: "fez companhia", forgave: "perdoou" }[f.cause.what]}.`,
        ]
      : ["Gratidão", ": seu teto levou o medo embora."],
  pride: (f) =>
    ({
      shared: ["Orgulho", ": dividiu com ", f.of, "."],
      child: ["Orgulho", ": ", f.of, " brotou."],
      chosen: ["Orgulho", ": você ajudou mais de uma vez."],
      only: ["Orgulho", ": você escolheu esta viva."],
    })[f.cause.what],
  jealousy: (f) => ["Ciúme", " de ", f.of, " com ", f.third, "."],
  lonely: () => ["Solidão", ": não tem ninguém por perto."],
  bored: () => ["Tédio", ": nada acontece há uma estação."],
  hope: () => ["Esperança", ": você atendeu o pedido."],
  awe: (f) =>
    ({
      saved: ["Assombro", ": viu você salvar ", f.of, "."],
      flower: ["Assombro", ": viu a flor da paz abrir."],
      rain: ["Assombro", ": você fez chover."],
      sun: ["Assombro", ": você parou a chuva."],
    })[f.cause.what],
  forsaken: ({ cause }) => [
    "Abandono",
    cause.what === "waits" ? ": espera sua mão há tempos." : `: pediu ${PRAYS[cause.asked]}, e nada.`,
  ],
  relief: ({ cause }) => [
    "Alívio",
    { dodged: ": escapou do corvo.", cracked: ": a casca aguentou.", healed: ": o medo passou." }[cause.what],
  ],
  empty: (f) => ["Vazio", ": matar ", f.of, " não trouxe paz."],
};
export const feels = (f, now) => FEELS[f.what](f, now);
/** hearts: the same in two words, for a line of the list. */
export const felt = (f) => `sente ${f.what === "empty" ? "um vazio" : FEELS[f.what](f, 0)[0].toLowerCase()}`;
/** hearts: who shares a life with them, who they lost not long ago, and why they fear a side of the valley. */
export const paired = ({ partner, grief, wary }, now) =>
  [
    partner && ["Par", " de ", partner, "."],
    grief && ["Luto", " por ", grief, gone({ what: grief.cause, at: grief.at }, now)],
    wary && [
      "Receio",
      " daquele lado: ",
      wary.of,
      wary.cause === "theft" ? " roubou " : " brigou com ",
      { ...wary.to, plain: true },
      ".",
    ],
  ].filter(Boolean);

/** The apple tree in the middle. */
export const garden = (m) =>
  m.state.fruit
    ? [
        "O fruto do saber amadureceu.",
        "Quem comer foge da chuva e do corvo, e os filhos mudam mais. Mas, se você ferir, vai embora.",
        "Cada viva decide se come. Você pode colher antes.",
      ]
    : [`Dá comida para ${CROWD} vivas.`, "Um fruto dourado nasce aqui a cada estação.", ...flower(m.state)];
/** The flower that peace opens. */
const flower = ({ bloom, golden, now }) => {
  if (bloom === undefined) return [];
  if (golden > now) return ["A flor abriu: é uma estação dourada. Quem colhe traz o dobro."];
  return [`A flor abre com a paz e murcha com a violência. Abriu ${Math.round(bloom * 100)}%.`];
};

const mill = (t, m) => {
  if (!t.fixed)
    return ["Está quebrado.", `Consertado, mói folhas e orvalho e faz adubo: dá para mais ${BREAD} no vale.`];
  const food = `A comida do vale dá para ${m.food()} vivas.`;
  if (!t.on) return ["Parado.", food, "Enquanto ele não voltar, não há comida para mais vivas do que isso."];
  if (!m.grinds()) return ["Parado. Falta orvalho.", food];
  const more = m.living() - CROWD;
  const eats = Math.max(1, Math.round((more * QUARTER) / LOAF));
  return [
    "Fazendo adubo.",
    food,
    more > 0 ? `Gasta ${eats} de orvalho por estação.` : `Só gasta orvalho quando passa de ${CROWD} vivas.`,
  ];
};
const boat = (t, m) => {
  if (!t.fixed) return ["Está furado.", `Consertado, voa até as outras ilhas e traz até ${SEATS} vivas por viagem.`];
  const gone = t.left === null ? Infinity : m.state.now - t.left;
  if (gone < SAIL) return ["Foi buscar vivas.", `Volta em ${some(days(SAIL - gone))}.`];
  if (gone < SAIL + REST) return ["Descansa no rio.", `Pode sair de novo em ${some(days(SAIL + REST - gone))}.`];
  if (m.shunned()) return ["Espera no rio.", SHUNNED]; // trials
  if (!m.wants()) return ["Espera no rio.", "Ninguém quer vir enquanto tantas vivas aqui tiverem medo."];
  if (m.living() >= m.food()) return ["Espera no rio.", "Não há comida para mais vivas."];
  if (m.beds() > 0) return ["Pronto para sair.", "Há vivas nas outras ilhas querendo vir."];
  return ["Espera no rio.", "Falta casa com lugar para quem vier."];
};
/** trials: why nobody comes for a while. */
const SHUNNED = "Houve quem fosse embora sem nada no inverno. Por um tempo, ninguém quer vir.";
/** trials: what is in the pantry, and who it is for. */
const pantry = (t, m) => [
  t.stock ? `Guarda ${t.stock} de orvalho.` : "Está vazia.",
  m.puts()
    ? "No inverno, quem não tem orvalho usa o daqui. Quem odeia você não quer. Comida é outra conta: vem do moinho e das macieiras."
    : `No inverno, quem não tem nada come daqui. ${t.stock ? "Por agora, dá para todas." : "Por agora, não falta a ninguém."}`,
];
/** What the button of the window about a thing does, or null. */
export function action(t, m) {
  if (t.kind === "pantry") {
    const many = m?.puts() ?? 0;
    return many ? { text: `Pôr ${many} de orvalho`, cost: many, did: `Pôs ${many} de orvalho na despensa.` } : null;
  }
  const the = { mill: "o moinho", boat: "o barco" }[t.kind];
  if (!the) return null;
  if (!t.fixed) return { text: `Consertar: ${COST[t.kind]} de orvalho`, cost: COST[t.kind], did: `Consertou ${the}.` };
  if (t.kind === "boat") return null;
  return t.on
    ? { text: "Parar o moinho", cost: 0, did: "Parou o moinho." }
    : { text: "Ligar o moinho", cost: 0, did: "Ligou o moinho." };
}

/** trials: in a valley with more fear than trust nobody leaves anything on the altar. */
const shunsAltar = (m) => {
  const part = (side) => people(m.state).filter((d) => (d.faith ?? 0) * side >= TRUSTS).length;
  return part(1) <= part(-1);
};
const EMPTY = "Hoje, quem confia em você não é a maioria. Enquanto for assim, ele fica vazio, e ninguém volta.";
export function thing(t, m) {
  const { map } = m;
  if (t.kind === "mill") return [t.fixed ? "Moinho" : "Moinho velho", mill(t, m)];
  if (t.kind === "boat") return [t.fixed ? "Barco de noz" : "Barco de noz velho", boat(t, m)];
  if (t.kind === "pantry") return ["Despensa", pantry(t, m)]; // trials
  if (t.kind === "altar")
    return [
      "Altar",
      [
        "No outono, quem confia em você deixa orvalho aqui. E você pode chamar uma que morreu antes da hora.",
        ...(shunsAltar(m) ? [EMPTY] : []),
      ],
    ];
  const guests = t.kind === "house" ? m.residents(t) : m.guests(t);
  const side = at(map.side(t.x, t.y));
  const moist = map.moist(t.x, t.y);
  if (t.kind === "road" && map.water(t.x, t.y)) return ["Ponte", ["Agora dá para atravessar o rio aqui."]];
  if (t.kind === "road") return ["Caminho", ["Quem anda aqui chega quase quatro vezes mais rápido."]];
  if (t.kind === "house")
    return ["Casa", [`Moram aqui ${guests} de ${BEDS}.`, guests < BEDS ? "Tem lugar para mais." : "Está cheia."]];
  if (t.kind === "tree")
    return [
      "Macieira",
      [
        t.sick
          ? "Está doente: não dá maçã, e passa para a mais próxima. O frio acaba com a praga, e ela seca."
          : t.grown
            ? "Dá comida aos tetos por perto."
            : moist
              ? "Ainda é muda. Bebe do rio e cresce sem chuva."
              : "Ainda é muda. Cresce na primeira chuva inteira.",
      ],
    ];
  if (t.stone) return ["Teto antigo", [`Fica ${side}. Cabe 1, e não cresce.`, guests ? "Ocupado." : "Vazio."]];
  const grows =
    t.rooms < ROOMS
      ? "Cada chuva inteira faz nascer mais um andar."
      : moist
        ? "Já cresceu tudo. Na beira do rio, nunca seca."
        : "Já cresceu tudo. Um ano sem chuva seca um andar vazio.";
  return ["Teto", [`Fica ${side}. ${t.rooms ? `Andares: ${t.rooms}. Ocupados: ${guests}.` : "Ainda é broto."}`, grows]];
}

export function news(fact, name) {
  const who = name(fact.family, fact.life);
  switch (fact.what) {
    case "came":
      return fact.at > 0 ? `${who} chegou ao vale.` : null;
    case "moved":
      return fact.asked ? `${who} aceitou o convite, e agora mora numa casa.` : `${who} se mudou para uma casa.`;
    case "gatherer":
      return `De quem mora na casa, ${who} foi quem mais trouxe orvalho neste ano.`;
    case "gathers more": {
      const [now, before] = [fact.many, fact.before].map((n) => String(n).replace(".", ","));
      return `Depois da fome, a vila colhe mais: ${now} de orvalho por viva, e era ${before}.`;
    }
    case "hurt":
      return fact.again ? `A chuva pegou ${who}, que agora sente medo.` : `A chuva feriu ${who} no caminho.`;
    case "healed":
      return fact.wronged ? `${who} perdeu o medo que veio do que você fez.` : `${who} perdeu o medo.`;
    case "hungry":
      // The hunger of the whole village is told by the chronicle.
      return fact.family === undefined ? null : `${who} saiu do teto com fome.`;
    case "died":
      return fact.left ? `${who} morreu de velhice, ainda com medo.` : `${who} morreu de velhice, em paz.`;
    case "lost":
      return (
        {
          crushed: `Uma pedra esmagou ${who}.`,
          burned: `O fogo levou ${who}.`,
          drowned: `${who} se afogou.`,
          fell: `${who} caiu da ilha.`,
          eaten: `Um corvo comeu ${who}.`,
          murdered: `Outra viva matou ${who}.`, // society
          left: `${who} foi embora do jardim.`,
          despair: `${who} morreu de desespero.`,
          body: fact.starved ? `${who} morreu de fome.` : `O corpo de ${who} não aguentou.`,
        }[fact.cause] ?? `${who} não resistiu.`
      );
    case "answered":
      return `Você atendeu o pedido de ${who}.`;
    case "forgave you": {
      const blow = `pelo golpe que ${fact.told ? "quem veio antes " : ""}levou`;
      const dead = fact.many > 1 ? `por ${fact.many} mortes` : `pela morte de ${name(fact.of, fact.ofLife)}`;
      return `${who} perdoou você ${fact.many ? dead : blow}.`;
    }
    case "golden":
      return fact.on === false
        ? "A estação dourada acabou."
        : "A flor da macieira abriu: começa uma estação dourada. Quem colhe traz o dobro.";
    case "refused":
      return refused(fact, who);
    case "turned":
      return shown(fact, who);
    case "gift":
      return `Amanheceu, e quem venera você trouxe orvalho. +${fact.many * GIFT}`;
    case "wrecked":
      return {
        house: "Uma casa caiu.",
        roof: "Um teto caiu.",
        tree: "Uma macieira caiu.",
        mill: "O moinho quebrou.",
        boat: "O barco furou.",
        pantry: "A despensa caiu, com o que tinha.",
        altar: "O altar caiu.",
      }[fact.kind];
    case "bud":
      return `${name(fact.parent, fact.parentLife)} brotou: nasceu uma vivinha, ${who}.`;
    case "ate":
      return `${who} comeu o fruto do saber.`;
    case "leaves":
      return GOES[fact.why]?.[1](who) ?? `${who} vai embora do jardim.`;
    case "cracked":
      return `A casca de ${who} quebrou e salvou a vida.`;
    case "dodged":
      return `${who} escapou do corvo.`;
    case "crows":
      return fact.many === 1
        ? "Um corvo! Esconda quem está do lado de fora."
        : `${fact.many} corvos! Esconda quem está do lado de fora.`;
    case "born":
      return `Nasceu uma vivinha ${fact.left ? "com o medo que sobrou" : "sem medo"}: ${who}.`;
    case "grew":
      if (fact.kind === "tree") return `A macieira ${at(fact.side)} deu fruto.`;
      return fact.rooms === 1
        ? `Nasceu um teto ${at(fact.side)}.`
        : `Um teto ${at(fact.side)} ganhou o andar ${fact.rooms}.`;
    case "dried":
      return `Um teto ${at(fact.side)} secou e perdeu um andar.`;
    case "season":
      return `Chegou ${fact.season ? "o" : "a"} ${SEASON[fact.season].toLowerCase()}. Veio mais orvalho.`;
    case "sailed":
      return "O barco saiu para buscar vivas nas outras ilhas.";
    case "no bread":
      return "O moinho parou. Falta orvalho.";
    case "storm":
      return "Vem aí um temporal. Puxe para longe das vivas.";
    case "rank":
      return `O vale agora é uma ${RANK[fact.rank].toLowerCase()}. +${RANK_SEEDS} de orvalho`;
    default:
      return null;
  }
}

/** What each power is, while it is chosen: the gesture, and a glimpse of its other side. What comes of it is theirs. */
const POWERS = {
  care: "Cuidar: uma maçã da cesta. Vale menos se muitas ganharem juntas.",
  sow: `Brotar: ofereça ${SOW} de orvalho. Cada viva decide. Quem nasce também come.`,
  rock: "Pedra: esmaga onde cai. Depois fica ali, e há quem se abrigue nela.",
  fire: "Fogo: queima o que toca. Com o tempo, a terra queimada dá mais.",
  sign: `Sinal: uma luz, por ${SIGN} de orvalho. Quem confia em você pode vir. Quem desconfia se afasta.`,
};
/** What each work costs, what it is for and where it goes. */
const WORKS = {
  house: `Casa: custa ${COST.house} de orvalho. Cabem ${BEDS}, e vai morar quem quiser.`,
  roof: `Teto: custa ${COST.roof} de orvalho. Só nas amoreiras e nos espinhos. Pede chuva.`,
  tree: `Macieira: custa ${COST.tree} de orvalho. Dá comida aos tetos por perto.`,
  pantry: `Despensa: custa ${COST.pantry} de orvalho. No inverno, quem não tem orvalho usa o que você puser nela. Comida é outra conta: vem do moinho e das macieiras.`,
  altar: `Altar: custa ${COST.altar} de orvalho. No outono recebe presentes, e chama de volta quem morreu.`,
  road: `Caminho: custa ${COST.road} de orvalho, ou ${COST.bridge} sobre a água. Encurta a viagem.`,
};
/** What someone did with an offer. */
export const offered = (who) => `${who} vai pensar. Se não quiser, o orvalho volta.`;
/** What a tool costs, in plain words, and how much the player has when it is not enough. */
export const costs = (cost, has) => `custa ${cost} de orvalho${has < cost ? `, e você só tem ${has}` : ""}`;
const NO = {
  fear: "tem medo",
  hate: "odeia você",
  hunger: "tem fome",
  mood: "não era um bom dia",
  rival: "não se dá com quem mora lá",
};
/** Someone said no to the player, and why. */
function refused({ power, why }, who) {
  if (why === "room") return `${who} não brotou: falta casa ou comida. O orvalho voltou.`;
  if (why === "full") return `A casa está cheia. ${who} ficou debaixo da macieira.`;
  const cause = NO[why] ? `: ${NO[why]}` : "";
  if (power === "house") return `${who} não quis morar na casa${cause}.`;
  if (power === "sow") return `${who} não quis brotar${cause}. O orvalho voltou.`;
  if (power === "hand") return `${who} não quis ficar no teto${cause}.`;
  return `${who} comeu, mas não quis sair: ${why === "fear" ? "teme o que você fez" : NO[why]}.`;
}
/** An old deed shows its other face. It says what is there, and not what it is worth. */
function shown({ deed, good, side }, who) {
  const text = {
    "care false": `${who} parou de colher. Espera a maçã da sua mão.`,
    "care true": `A maçã não veio. ${who} sentiu fome e voltou a colher.`,
    "sow false": `Quem brotou da sua oferta também come. ${who} está com fome.`,
    "fire true": `Onde você pôs fogo, ${at(side)}, a terra agora dá mais.`,
    "rock true": `${who} se abrigou na pedra que você jogou.`,
  };
  return text[`${deed} ${good}`] ?? null;
}
/** What the ground shows with each layer on. */
export const LAYERS = {
  fear: "Quanto mais escuro o chão de alguém, mais medo ainda falta passar.",
  faith: "Chão dourado: venera você. Chão vermelho: odeia você.",
  blows: "Onde a chuva feriu alguém neste ano.",
};

/** Is there an apple tree for who is under this roof? One that still grows is on the way. */
const fedBy = (things, roof) =>
  things.some((t) => t.kind === "tree" && Math.hypot(t.x - roof.x, t.y - roof.y) <= REACH);

/** What the adviser says: the first thing that is missing. */
export function advice(m, { held, tool, lifted, room, tip = (_, text) => text }, name) {
  // What is still missing rests between two times, and a general tip ends after some of them (tips.js).
  const still = (key, text) => tip(key, text, Number.POSITIVE_INFINITY);
  let says = null;
  const { things, facts, now } = m.state;
  const planted = things.filter((t) => t.kind === "roof" && !t.stone);
  const mine = (side) => planted.filter((t) => m.map.side(t.x, t.y) === side);
  if (held?.family !== undefined) {
    const d = m.state.dwellers[held.family];
    if (isLit(d)) return "Rápido: a água rasa apaga o fogo.";
    if (!d.fears) return "Você decide onde soltar.";
    if (!(d.side in AT)) return "O medo é do meio do vale. Passa em casa.";
    return room
      ? `O medo passa num teto ${AT[d.side]}. A seta mostra qual.`
      : `${name(d.family, d.life)} precisa de um teto ${AT[d.side]}, e não há vaga. Construa um.`;
  }
  if (held) return "Solte a nuvem onde a chuva ajuda. Longe de quem está andando.";
  const lit = m.state.dwellers.find((d) => isLit(d));
  if (lit) return `${name(lit.family, lit.life)} pegou fogo! Com a Mão, leve para a água rasa.`;
  if (people(m.state).length && m.sky.some((c) => c.storm && !c.moved && c.from > now))
    return "Um temporal vem aí. Ele rega muito e fere muito. Escolha onde ele cai.";
  const crow = m.state.crows.find((c) => c.gone === null);
  if (crow) {
    const prey = crow.prey === null ? null : m.state.dwellers[crow.prey];
    if (!prey) return "Um corvo ronda o jardim. Ele come quem está do lado de fora.";
    const who = name(prey.family, prey.life);
    return prey.home === null
      ? `O corvo escolheu ${who}! Acerte o corvo com uma Pedra.`
      : `O corvo escolheu ${who}! Leve para casa, ou acerte o corvo com uma Pedra.`;
  }
  const cost = { sow: SOW, sign: SIGN }[tool] ?? COST[tool];
  if (cost > m.state.seeds) return `${TOOLS[tool].name} ${costs(cost, m.state.seeds)}. Quem colhe traz mais.`;
  if (POWERS[tool] ?? WORKS[tool]) return POWERS[tool] ?? WORKS[tool];
  // Nothing that follows makes sense without anybody.
  if (!people(m.state).length)
    return m.beds() > 0
      ? "O jardim está vazio. Quem procura um lugar já pode vir."
      : "O jardim está vazio. Uma Casa no meio do vale chama quem vem de longe.";
  const without = m.living() - m.food();
  if (without > 0) {
    const mill = things.find((t) => t.kind === "mill");
    const many = without === 1 ? "Falta comida para 1 viva, que" : `Falta comida para ${without} vivas, que`;
    const goes = `${many} ${without === 1 ? "pode" : "podem"} ir embora.`;
    return mill.fixed && !mill.on
      ? `${goes} Toque no moinho para ligar.`
      : mill.fixed && !m.grinds()
        ? `${goes} O moinho parou: junte orvalho.`
        : goes;
  }
  // The thorns have nothing to eat, and who goes back from there with hunger may not arrive.
  const starved = facts.findLast((f) => f.what === "lost" && f.starved && f.side === THORNS);
  const bare = (t) => t.kind === "roof" && m.map.side(t.x, t.y) === THORNS && !fedBy(things, t);
  if (starved && now - starved.at < 300 && things.some(bare))
    return `${name(starved.family, starved.life)} morreu de fome. Nos espinhos só há comida com uma Macieira perto do teto.`;
  // Before it happens: who goes to a roof of the thorns with no apple tree finds nothing to eat there.
  const bound = m.state.dwellers.find(
    (d) => (d.state === "going" || d.state === "inside") && things[d.roof] && bare(things[d.roof]),
  );
  if (bound) {
    const who = name(bound.family, bound.life);
    says = still(
      "thorns",
      `${who} ${bound.state === "going" ? "vai para" : "está em"} um teto dos espinhos, e lá não há comida. Plante uma Macieira perto.`,
    );
    if (says) return says;
  }
  // A general tip right after a death sounds as if nobody had seen it.
  const eaten = facts.findLast((f) => f.what === "lost" && f.cause === "eaten");
  if (eaten && now - eaten.at < 90)
    return `Um corvo comeu ${name(eaten.family, eaten.life)}. Quando o próximo mergulhar, jogue uma Pedra nele ou pegue a viva com a Mão.`;
  const saw = facts.findLast((f) => f.what === "saw");
  if (saw && now - saw.at < 120) {
    says = tip("saw", "Quem viu tem medo desse lugar, e só a paz desfaz isso. Um carinho chama quem se escondeu.");
    if (says) return says;
  }
  // Who did not try it by then has something else to do.
  if (!lifted && tool === "hand" && now < QUARTER / 2 && people(m.state).length)
    return "Arraste uma viva da vila. Você decide onde soltar.";
  if (m.state.fruit && now < YEAR / SEASONS)
    return "O fruto do saber amadureceu na macieira. Quem quiser vai comer. Você pode colher antes.";
  if (m.state.fires.length) return "O vale está queimando. Chuva apaga, e o fogo não atravessa o rio.";
  const hurt = facts.findLast((f) => f.what === "hurt");
  if (hurt && now - hurt.at < 120) {
    says = tip("hurt", `A chuva feriu ${name(hurt.family, hurt.life)} no caminho. Puxe a nuvem para longe.`);
    if (says) return says;
  }
  // trials: the light can bring back who is led to the gate
  const goat = m.state.dwellers.find((d) => d.state === "leaving" && d.goes === "offering");
  if (goat && !m.forbids("sign", { family: goat.family }))
    return `Levam ${name(goat.family, goat.life)} ao portão para acalmar você. Toque no Sinal, que mostra onde ela está, e ponha a luz nela.`;
  const pray = m.state.dwellers.filter((d) => d.state !== "dead" && prayer(d));
  if (pray.length) {
    const wish = prayer(pray[0]);
    const many = pray.filter((d) => prayer(d) === wish).length;
    return many > 1
      ? `${many} vivas olham para o céu e pedem a você ${wish}.`
      : `${name(pray[0].family, pray[0].life)} olha para o céu e pede a você ${wish}.`;
  }
  // It takes turns with what there is to build.
  const here = people(m.state);
  if (now % 240 < 120 && here.filter((d) => belief(d) === "hates").length * 2 > here.length)
    return "A maioria odeia você e não traz orvalho. Cuide, plante tetos e salve do fogo e do corvo.";
  for (const [key, text, ends] of needs(m, mine, planted)) {
    says = ends ? tip(key, text) : still(key, text);
    if (says) return says;
  }
  return "";
}
/** What the valley still lacks, the first thing first, and then what is good to know: [key, text, does it end?]. */
function* needs(m, mine, planted) {
  const { things } = m.state;
  if (!planted.length && [THORNS, BRAMBLES].some((side) => m.waiting(side) > 0))
    yield ["roof", "Há vivas com medo e sem teto. Escolha Teto e plante um."];
  const dry = things.find(
    (t) =>
      (t.rooms === 0 || (t.grown === false && !m.map.moist(t.x, t.y))) &&
      m.sky.every((c) => Math.hypot(c.x - t.x, c.y - t.y) > WIDE),
  );
  if (dry && m.sky.some((c) => !c.moved))
    yield ["dry", "O que você plantou só nasce com chuva. Com a Mão, puxe uma nuvem para cima."];
  if (mine(THORNS).length && !things.some((t) => t.kind === "tree"))
    yield ["tree", "Nos espinhos não há comida. Com uma macieira perto do teto, quem mora lá pode ficar."];
  for (const side of [THORNS, BRAMBLES])
    if (m.waiting(side) > 1) yield [`waiting ${side}`, `Há vivas esperando teto ${AT[side]}.`];
  const [ruin, ship] = ["mill", "boat"].map((kind) => things.find((t) => t.kind === kind));
  if (m.wants() && m.living() >= m.food()) {
    if (ruin.fixed && !ruin.on)
      yield ["mill on", "O moinho está parado, e falta comida para mais vivas. Toque nele para ligar."];
    else if (ruin.fixed && !m.grinds())
      yield ["mill dew", "O moinho parou por falta de orvalho. Junte mais para ele voltar."];
    else if (!ruin.fixed)
      yield [
        "mill",
        m.state.seeds < COST.mill
          ? `A comida só dá para ${CROWD} vivas. Junte ${COST.mill} de orvalho para consertar o moinho.`
          : `A comida só dá para ${CROWD} vivas. Toque no moinho com a Mão e conserte.`,
      ];
  }
  const fits = m.food() - m.living();
  if (fits > 0 && fits <= 3 && !ruin.fixed)
    yield [
      "food",
      `Só há comida para mais ${fits === 1 ? "uma viva" : `${fits} vivas`}. O moinho consertado alimenta mais ${BREAD}.`,
    ];
  if (m.wants() && m.living() < m.food() && !m.beds())
    yield [
      "house",
      m.state.seeds < COST.house
        ? "Há vivas querendo morar aqui. Junte orvalho para uma Casa."
        : "Há vivas querendo morar aqui. Construa uma Casa no meio do vale.",
    ];
  if (dry) yield ["cloud", "Espere uma nuvem aparecer para regar o que você plantou.", true];
  if (!things.some((t) => t.kind === "road" && m.map.water(t.x, t.y)))
    yield ["bridge", "O rio atrasa quem atravessa pelo raso. Use Caminho sobre a água para fazer uma ponte.", true];
  if (!ship.fixed && m.wants())
    yield ["boat", "Há um barco velho no rio. Consertado, ele busca vivas nas outras ilhas.", true];
  if (m.shunned())
    yield ["shunned", SHUNNED]; // trials
  else if (!m.wants()) yield ["calm", "Quando mais vivas perderem o medo, outras vão querer morar aqui.", true];
  yield ["rest", "O vale está cuidando de si. Fique de olho nas nuvens.", true];
}
/** What the numbers over the valley mean, in the window that opens with a touch on them. */
export function meanings(m, twin) {
  const fits = m.food() - m.living();
  const { length } = people(twin.state);
  const room = fits > 0 ? `cabem mais ${fits}` : fits === 0 ? "não cabe mais nenhuma" : `falta para ${-fits}`;
  const way = m.living() - people(m.state).length;
  const food = `Comida para ${m.food()} vivas, e são ${m.living()}${way > 0 ? `, com ${way} a caminho` : ""}: ${room}.`;
  return [food, `Sem você: ${calmOf(twin.state)} de ${length} em paz. É este vale sem nenhum gesto seu.`];
}

export const REFUSAL = {
  outside: "Fora do vale.",
  taken: "Já tem algo aqui.",
  last: "É o último lugar para uma casa.",
  middle: "Só nas amoreiras ou nos espinhos.",
  side: "Só no meio do vale.",
  age: "Ainda não é a idade disso.",
  one: "Já existe no vale.",
  water: "Na água só dá para fazer ponte, com Caminho.",
  lost: "Ninguém chega aqui a pé.",
  poor: "Falta orvalho.",
  burns: "Está queimando.",
  nobody: "Toque em alguém.",
  bore: "Brotou há pouco. Espere.",
  beds: "Falta casa com lugar.",
  food: "Falta comida para mais vivas.",
  busy: "Agora não.",
  soothed: "Recebeu carinho há pouco. Espere.",
  apples: "Sem maçãs até a próxima estação.",
  wet: "A chuva não deixa pegar fogo.",
  apple: "A macieira do vale resiste a tudo.",
  river: "Água não queima.",
};
/** What comes of leaving someone in a place: before it, and after. */
export const LEAVE = {
  fell: { will: "Fora da ilha: vai cair", did: (who) => `Jogou ${who} para fora da ilha.` },
  drowned: { will: "Água funda: vai se afogar", did: (who) => `Afogou ${who}.` },
  floats: { will: "Água funda: a boia segura", did: (who) => `Jogou ${who} no rio, e boiou.` },
  roof: { will: "Deixar debaixo deste teto", did: (who) => `Pôs ${who} debaixo de um teto.` },
  home: { will: "Deixar em casa", did: (who) => `Levou ${who} para casa.` },
  down: { will: "Soltar aqui", did: (who) => `Mudou ${who} de lugar.` },
  none: { will: "Daqui ninguém volta a pé" },
};
/** In the order of their buttons, which is also the one of the keys 1 to 9. `side` is what the god means to do with it, and
 * never what comes of it: the hand is on neither side. */
export const TOOLS = {
  care: { name: "Cuidar", power: true, side: "blessings", did: (who) => `Cuidou de ${who}.` },
  sow: { name: "Brotar", power: true, side: "blessings", did: (who) => `Ofereceu orvalho para ${who} brotar.` },
  hand: { name: "Mão" },
  rock: {
    name: "Pedra",
    power: true,
    side: "plagues",
    did: (who) => (who ? `Jogou uma pedra em ${who}.` : "Jogou uma pedra."),
  },
  fire: {
    name: "Fogo",
    power: true,
    side: "plagues",
    did: (who) => (who ? `Pôs fogo em ${who}.` : "Pôs fogo no vale."),
  },
  house: { name: "Casa", did: () => "Construiu uma casa." },
  roof: { name: "Teto", did: (t) => `Plantou um teto ${at(t.side)}.` },
  tree: { name: "Macieira", did: (t) => `Plantou uma macieira ${at(t.side)}.` },
  road: { name: "Caminho", did: (_, n) => (n === 1 ? "Abriu um caminho." : `Abriu um caminho de ${n} quadrados.`) },
  /** trials: these come with an age, and have a key of their own. */
  pantry: { name: "Despensa", age: "houses", one: true, key: "d", did: () => "Construiu a despensa." },
  altar: { name: "Altar", age: "altar", one: true, key: "a", did: () => "Construiu o altar." },
  sign: {
    name: "Sinal",
    power: true,
    age: "word",
    side: "palm",
    key: 0,
    did: (who) => (who ? `Pôs a luz em ${who}.` : "Pôs a luz no vale."),
  },
};
/** What the hand says before it lets someone go: `what` comes of it, on a tile with `there` and this kind of `water`. */
export function leaving(d, what, there, water, side) {
  if (isLit(d) && water === 2) return "Raso: apaga o fogo";
  if (what === "roof") return `Teto: faltam ${some(days(d.fears.left))} de paz`;
  if (there?.kind === "roof" && d.fears && what !== null) {
    if (belief(d) === "hates") return "Não quer um teto seu";
    if (side !== d.side) return d.side in AT ? `Precisa de um teto ${AT[d.side]}` : "Esse medo passa em casa";
    return there.rooms ? "Teto lotado" : "Ainda é broto: falta chuva";
  }
  if (what === "home" && there?.kind === "house" && d.home === null) return "Convidar para morar aqui";
  if (what === "home" && there?.kind === "house" && d.home !== there.id) return "Já mora em outra casa";
  return LEAVE[what ?? "none"].will;
}
/** Who changed their mind about the player. */
function changed(facts, name) {
  return ["worships", "hates"].flatMap((now) => {
    const all = facts.filter((f) => f.what === "belief" && f.now === now);
    if (!all.length) return [];
    const [one, many] = { worships: ["venera", "veneram"], hates: ["odeia", "odeiam"] }[now];
    if (all.length > 1) return [`Agora ${all.length} vivas ${many} você.`];
    return [`Agora ${name(all[0].family, all[0].life)} ${one} você.`];
  });
}
/** What came to people, from the facts of a gesture or of a moment. `ran`: who fled without a death to see. `hides`: is
 * this one hiding? */
export function outcome(facts, name, { ran = [], hides = () => false } = {}) {
  const lost = facts.filter((f) => f.what === "lost");
  // Who whispers against the god warns the others: those hide, and saw nothing.
  const warned = facts.some((f) => f.what === "warned");
  const saw = new Set([...(warned ? [] : ran), ...facts.filter((f) => f.what === "saw").flatMap((f) => f.families)]);
  const fell = facts.find((f) => f.what === "wrecked");
  const words = [];
  if (lost.length === 1) words.push(news(lost[0], name));
  if (lost.length > 1) words.push(`${lost.length} vivas morreram.`);
  if (fell) words.push(news(fell, name));
  const hid = [...saw].filter(hides).length;
  if (saw.size === 1) words.push(hid ? "Uma viva viu e foi se esconder." : "Uma viva viu.");
  else if (saw.size)
    words.push(
      `${saw.size} vivas viram${hid === saw.size ? " e foram se esconder" : hid ? `, e ${hid} ${hid === 1 ? "foi" : "foram"} se esconder` : ""}.`,
    );
  if (warned && ran.length)
    words.push(
      ran.length === 1 ? "Outra foi avisada, e se escondeu." : `Outras ${ran.length} foram avisadas, e se esconderam.`,
    );
  const gone = facts.filter((f) => f.what === "leaves" && f.why === "knows");
  if (gone.length === 1) words.push(news(gone[0], name));
  if (gone.length > 1) words.push(`${gone.length} sabem o que você fez, e vão embora.`);
  const heard = facts.filter((f) => f.what === "answered");
  if (heard.length === 1) words.push(news(heard[0], name));
  if (heard.length > 1) words.push(`Você atendeu ${heard.length} pedidos.`);
  words.push(
    ...facts.filter((f) => ["refused", "turned", "moved", "forgave you"].includes(f.what)).map((f) => news(f, name)),
  );
  words.push(...changed(facts, name));
  return words.filter(Boolean).join(" ");
}
/** The first time that someone worships. */
export const devout = (who) => `${who} venera você. Enquanto for assim, traz orvalho no começo de cada estação.`;
export const MOST_HATE = "A maioria aqui agora odeia você.";
export const QUALITY = {
  none: "Este aparelho não tem placa de vídeo para mais do que isso.",
  some: "Alta e Máxima têm mais detalhe, que aparece melhor de perto. Pedem uma boa placa de vídeo.",
  loading: "Carregando os desenhos…",
  slow: "Baixei a qualidade para o jogo não travar.",
  failed: "Não deu para carregar essa qualidade.",
};
export const moved = (side) => (side ? `Levou a chuva ${TO[side]}.` : "Levou a chuva para o meio do vale.");
export { stamp };
