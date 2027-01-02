// The chronicle in words. society.js keeps what happened between them, and this says it: one line for each thing, always
// with the cause. Nothing here is a feeling that the kernel did not give, and nothing says who is right.
import { SEASON, YEAR } from "../assets/valley/rules.js";

const SEASONS = ["primavera", "verão", "outono", "inverno"];
export const when = (at) => `Ano ${Math.floor(at / YEAR) + 1}, ${SEASONS[Math.floor(at / SEASON) % 4]}`;

/** The names of the ages, what is new in each one, and what it gives to the god. */
export const AGE = {
  garden: ["Idade do Jardim", "Tudo vem da macieira, e nada é de ninguém."],
  houses: ["Idade das Casas", "O que alguém colhe agora tem dono, ou é de todas.", "Você pode construir a Despensa."],
  word: ["Idade da Palavra", "O vale decide o que fazer com quem rouba ou mata.", "Você ganhou o Sinal."],
  altar: ["Idade do Altar", "Uma vez por ano, o vale faz algo por sua causa.", "Você pode construir o Altar."],
  grown: ["Idade sem Céu", "Ninguém mais compara o que você dá. O vale anda sem olhar para cima."],
};
/** The two ways to share. */
export const WAY = { own: "cada casa guarda o que colhe", band: "tudo vai para um monte só" };
const GIFT = { apple: "a maçã", roof: "o teto", rain: "a chuva", sun: "o sol" };

/** What is between two of them, for the card of someone. */
export const BOND = {
  grudge: "não perdoa",
  rival: "olha torto para",
  debt: "deve um favor a",
  friend: "anda com",
  love: "não larga",
};
/** The first cause of a grudge: it comes after "porque". */
export const why = (cause, other) =>
  ({
    favour: `a sua mão escolheu ${other}`,
    more: `${other} tinha mais orvalho`,
    room: `${other} ficou com o último lugar no teto`,
    heir: "a briga já vinha de outra vida",
    omen: `${other} estava ao lado quando a sua mão matou`,
    idle: `${other} comia do monte e não carregava`,
    creed: `${other} não pensa o mesmo de você`,
    quarrel: "já tinham brigado",
    claim: `a macieira era das duas casas, e ${other} também queria`,
    side: `${other} brigou com alguém do seu lado`,
    theft: `${other} roubou`,
    suspect: `desconfiava de ${other}`,
    saw: `viu ${other} matar`,
    blood: `${other} matou alguém que era do seu lado`,
    hunger: "não tinha nada para a estação",
    called: `você chamou ${other} de volta, e não quem fazia falta`, // trials
  })[cause];

/** How they came to a new age. The title on the screen does not say it, and the news says only this (see story.js). */
export const ROAD = { loved: "Chegaram aqui confiando em você.", feared: "Chegaram aqui com medo de você." };

/** What was wrong with a way to share, for who got tired of it. */
const WEARY = {
  poor: "muitas chegaram ao inverno sem orvalho",
  theft: "roubaram muito",
  hungry: "o monte não deu para o inverno",
  carried: "umas carregam muito mais do que recebem",
  pushed: "mandaram embora quem tinha amizade aqui",
};
/** The title of a new way to share, and why it came. */
export const turns = (e) => [
  e.way === "band" ? "Tudo de todas" : "Cada casa por si",
  `Agora ${WAY[e.way]}${WEARY[e.cause] ? `, porque ${WEARY[e.cause]}` : ""}.`,
];
/** What one did, for who does not trust all those of the same side since then. */
const DID = { theft: "roubar", quarrel: "empurrar" };
const SIDE = { west: "a oeste", east: "a leste" };
/** What one saw in the face of another one, and what it was when they got it wrong. */
const LOOKS = { afraid: "com medo", sad: "triste", worn: "sem forças" };
const WAS = { afraid: "medo", sad: "tristeza", worn: "cansaço" };
/** Why someone said no to another one: it comes after "porque". */
const NOT = {
  busy: "tinha outra coisa na cabeça",
  "not close": "ainda não tem essa amizade",
  tired: "queria descansar",
  "bad day": "o dia não estava bom",
};
const count = (n, one, many) => `${n === 1 ? "Uma" : n} ${n === 1 ? one : many}`;
/** trials: why someone who died does not come when the god calls. */
export const STAYS = {
  hand: "morreu pela sua mão",
  hate: "odiava você",
  doubt: "não confiava em você",
  nobody: "não há mais ninguém aqui por quem voltar",
};
/** trials: what the valley said about a theft. The light is there only when it was the light that turned it. */
function said(e, who, other) {
  const goes = e.says === "go";
  if (e.old)
    return goes
      ? `${who} roubou ${other}. A palavra do vale já estava dada, e ${who} vai embora.`
      : `${who} roubou ${other}. A palavra do vale já estava dada, e ${who} fica.`;
  const [won, lost] = goes ? [e.go, e.stay] : [e.stay, e.go];
  const sum = won === lost ? `Deu ${won} a ${lost}, e no empate ninguém vai embora` : `Foram ${won} contra ${lost}`;
  const text = `O vale deu a palavra: ${goes ? `quem rouba vai embora. ${who} roubou ${other}` : `quem rouba por fome fica. ${who} fica`}.`;
  return `${text} ${sum}.${e.turned ? " Foi a sua luz que virou a conta." : ""}`;
}
/** How someone died, in the middle of a sentence. */
const DIED = {
  ...{ crushed: "debaixo de uma pedra", burned: "no fogo", drowned: "na água", fell: "caindo da ilha" },
  ...{ eaten: "no bico de um corvo", murdered: "pela mão de outra viva", despair: "de desespero" },
};
export const died = (e) => (e.starved ? "de fome" : (DIED[e.cause] ?? "antes da hora"));
/** The god asked, and nobody gave. */
const asksNone = (e) =>
  e.no
    ? `Você pediu, e ${e.no === 1 ? "a única que tinha de sobra disse não" : `as ${e.no} que tinham de sobra disseram não`}.`
    : "Você pediu, e ninguém tinha de sobra.";
/** trials: what a winter came to. Each part is there only if it was so. */
function wintered(e) {
  const learned = !e.learned
    ? e.fed === 1
      ? "Não aprendeu a guardar."
      : "Nenhuma aprendeu a guardar."
    : e.fed === 1
      ? "Agora sai antes para colher."
      : count(e.learned, "delas agora sai antes para colher.", "delas agora saem antes para colher.");
  const said = [
    e.fed && `${count(e.fed, "comeu da despensa.", "comeram da despensa.")} ${learned}`,
    e.pile && "O monte não dava para o inverno, e a despensa completou.",
    e.refused && count(e.refused, "não quis o que era seu.", "não quiseram o que era seu."),
    e.givers && `${count(e.givers, "dividiu o que tinha", "dividiram o que tinham")}, porque você pediu.`,
    e.gave === 0 && !e.givers && asksNone(e),
    e.bare && count(e.bare, "passou o começo do inverno sem orvalho.", "começaram o inverno sem orvalho."),
    e.left && count(e.left, "foi embora por isso.", "foram embora por isso."),
    e.had && e.bare && `Você tinha ${e.had} de orvalho, e dava.`,
  ];
  return said.filter(Boolean).join(" ");
}
const WRECKS = { house: "uma casa", roof: "um teto", tree: "uma macieira", pantry: "a despensa", altar: "o altar" };
/** What many small quarrels of a year were about. */
const ABOUT = {
  room: "pelo último lugar no teto",
  more: "por causa de quem tinha mais orvalho",
  favour: "por causa de quem a sua mão escolheu",
  side: "por causa das brigas das amigas",
  creed: "pelo que cada uma pensa de você",
};
const FEW = 3;
/** The same quarrel again and again is one line of the year. Gives a list, the newest first: an entry alone, or
 * { key, all, text } for the ones that go together. */
export function gathered(all) {
  const about = (e) =>
    ["envy", "quarrel"].includes(e.what) && ABOUT[e.cause] ? `${Math.floor(e.at / YEAR)} ${e.cause}` : null;
  const groups = new Map();
  for (const e of all) if (about(e)) groups.set(about(e), [...(groups.get(about(e)) ?? []), e]);
  const rows = [];
  for (const e of all.toReversed()) {
    const key = about(e);
    const many = groups.get(key);
    if (!many || many.length < FEW) rows.push(e);
    else if (many.at(-1) === e) {
      const times = many.reduce((sum, o) => sum + (o.times ?? 1), 0);
      rows.push({ key, at: e.at, rows: many.toReversed(), text: `${times} brigas no ano ${ABOUT[e.cause]}.` });
    }
  }
  return rows;
}
/** One thing of the chronicle as a sentence. `name(family, life)` is what the page calls them. */
export function tells(e, name) {
  const who = e.family === undefined ? "" : name(e.family, e.life);
  const called = e.with === undefined ? "" : name(e.with, e.withLife);
  // Two can have the same name.
  const other = called && called === who ? `outra ${called}` : called;
  const because = why(e.cause, other);
  const as = because ? `, porque ${because}` : "";
  switch (e.what) {
    case "envy":
      if (e.cause === "favour")
        return `${who} viu ${GIFT[e.gift] ?? "a sua mão"} ir de novo para ${other}, e ficou sem.`;
      // trials: someone else was missed
      if (e.cause === "called") return `${who} viu quem voltou: ${other}, e não ${name(e.of, e.ofLife)}.`;
      return `${who} passou a olhar torto para ${other}${as}.`;
    case "quarrel":
      return `${who} empurrou ${other}${e.times > 1 ? ` ${e.times} vezes` : ""}${as}.`;
    case "theft": {
      if (!e.many) return `${who} foi roubar ${other}, que ${e.empty ? "não tinha nada" : "estava de guarda"}${as}.`;
      const seen = e.seen ? "" : " Ninguém viu. Só você.";
      return `${who} pegou o orvalho de ${other}${as}.${seen}`;
    }
    case "fed":
      return `${other} não tinha nada, e ${who} dividiu o que tinha.`;
    case "forgave":
      return e.deep === false ? `${who} fez as pazes com ${other}.` : `${who} perdoou ${other}.`;
    case "swears":
      return `${who} jurou matar ${other}${as}.`;
    case "let go":
      return `${who} desistiu de matar ${other}.`;
    case "stopped":
      return e.by === "care"
        ? `Você deu uma maçã a ${who}, que ia matar ${other}. Não foi mais.`
        : `${who} já ia matar ${other}, e a sua mão chegou antes.`;
    case "attack":
      return `${who} rolou uma pedra em ${other}${as}. A casca aguentou.`;
    case "murder": {
      const seen = e.seen ? (e.seen === 1 ? " Uma viva viu." : ` ${e.seen} vivas viram.`) : " Ninguém viu. Só você.";
      return `${who} matou ${other}${as}.${seen}`;
    }
    case "died":
      if (!e.by) return `${who} morreu ${died(e)}.`;
      return `Você matou ${who}, que morreu ${died(e)}.${e.seen === undefined ? "" : e.seen ? ` ${count(e.seen, "viva viu.", "vivas viram.")}` : " Ninguém viu. Só você."}`;
    case "rescued":
      return `Você salvou ${who} do corvo.`;
    case "endured":
      return `A sua pedra caiu em ${who}. A casca aguentou.`;
    case "wrecks":
      return `A sua mão destruiu ${WRECKS[e.kind] ?? "uma obra"}.${e.many ? ` ${count(e.many, "viva ficou sem lugar.", "vivas ficaram sem lugar.")}` : ""}`;
    case "torched":
      return "Você pôs fogo no vale.";
    case "blamed":
      if (e.many > 1) return `${who} e mais ${e.many - 1} culpam você pela morte de ${other}.`;
      return `${who} culpa você pela morte de ${other}.`;
    case "suspects":
      return `${who} acha que foi ${other} quem matou ${name(e.of, e.ofLife)}. ${e.right ? "Acertou." : "Não foi."}`;
    case "marked":
      return `Você marcou ${who}. Quem acredita em você não encosta.`;
    case "exile":
      return `O vale mandou ${who} embora: ${e.go} contra ${e.stay}.`;
    case "pardon":
      return `O vale deixou ${who} ficar: ${e.stay} contra ${e.go}.`;
    case "pushed":
      return `${e.many} vivas viraram as costas para ${who}, e ${who} foi embora pelo portão.`;
    case "offering":
      return `Para acalmar você, o vale mandou ${who} embora.`;
    case "feast":
      return `O vale fez festa para você. ${e.many} vivas cantaram.`;
    case "sat beside":
      return `${who} viu ${other} ${LOOKS[e.cause]} e sentou ao lado.`;
    case "startled":
      return `${who} viu o medo de ${other} e levou um susto.`;
    case "misread":
      return `${who} achou que ${other} estava com raiva e recuou. Era ${WAS[e.was]}.`;
    case "couple":
      return `${who} e ${other} se escolheram.`;
    case "no":
      return `${other} chamou, e ${who} disse não: ${NOT[e.cause]}.`;
    case "two":
      return `${who} nasceu de ${other} e ${name(e.other, e.otherLife)}.`;
    case "no room":
      return `${who} e ${other} podiam ter uma vivinha, mas falta casa ou comida.`;
    case "gone":
      return `${who} foi embora do jardim, porque sabe o que você fez.`;
    case "empty place":
      return `${other} ${e.cause === "left" ? "foi embora" : "morreu"}, e ${who} guardou o lugar.`;
    case "shut": {
      const did = name(e.of, e.ofLife);
      return `${who} viu ${did} ${DID[e.cause]} ${name(e.to, e.toLife)} e guardou o orvalho ao ver ${other}, do mesmo lado que ${did}.`;
    }
    case "opened": {
      const like = e.like === undefined ? "" : `, como ${name(e.like, e.likeLife)}`;
      const how = { fed: `Ao ver ${other} dividir o orvalho`, forgave: `Ao ver ${other} fazer as pazes` }[e.cause];
      return `${how ?? `Depois de encontrar ${other} em paz${like}`}, ${who} voltou a abrir a porta para quem mora ${SIDE[e.side]}.`;
    }
    case "hungry":
      // trials: older valleys say who ate from the pantry, and not how many they were
      if (e.fed) return `O monte acabou antes da estação. ${e.fed} comeram da despensa, e faltou para ${e.many}.`;
      return `O monte acabou antes da estação. Faltou para ${e.all && e.many < e.all ? `${e.many} de ${e.all}` : "todas"}.`;
    case "winter":
      return wintered(e);
    case "word":
      return said(e, who, other);
    case "called":
      return `Você chamou ${name(e.family, e.before)}${e.of === undefined ? "" : `, e não ${name(e.of, e.ofLife)}`}. Voltou ${who}, com metade dos laços e da fé.`;
    case "stays gone":
      return `Você chamou ${who}, que não quis voltar: ${STAYS[e.cause]}. O orvalho voltou.`;
    case "spared":
      return `A sua luz segurou ${who} no vale.${e.many ? ` ${e.many} continuam com medo de você.` : ""}`;
    case "plots":
      return `${e.many} vivas odeiam você e cochicham juntas. Se o ódio durar até a próxima estação, ${e.altar ? "derrubam o Altar" : "algumas vão embora juntas"}.`;
    case "calmed":
      return `Os cochichos pararam: ${e.many ? `agora só ${e.many} ${e.many === 1 ? "odeia" : "odeiam"} você` : "ninguém mais odeia você"}.`;
    case "torn":
      return `${e.many} vivas que odeiam você derrubaram o Altar. ${who} foi na frente.`;
    case "fled":
      return e.many === 1
        ? `${who} odeia você, e foi embora do vale.`
        : `${who} e mais ${e.many - 1} odeiam você, e foram embora juntas.`;
    case "warned":
      return `${e.many} vivas avisaram umas às outras, e se esconderam da sua mão.`;
    case "plague": {
      const trees = count(e.many, "macieira", "macieiras");
      if (e.how === "cut")
        return `Você arrancou ${e.many === 1 ? "a macieira doente" : `${e.many} macieiras doentes`}, e a praga parou.`;
      if (e.how === "hands") return `${e.hands} vivas cataram as maçãs doentes, e a praga passou.`;
      return `O frio acabou com a praga. ${trees} ${e.many === 1 ? "secou e voltou" : "secaram e voltaram"} a ser muda.`;
    }
    case "feud":
      if (e.says === "gave")
        return `Duas casas queriam a mesma macieira. Você deu para a casa de ${e.to === e.family ? who : other}.`;
      if (e.says === "shared")
        return `As casas de ${who} e ${other} dividem a macieira, com uma maçã sua para cada uma.`;
      return `As casas de ${who} e ${other} queriam a mesma macieira, e ninguém resolveu. Agora são rivais.`;
    case "murmur":
      return `${e.many} vivas não querem mais viver assim: ${WEARY[e.cause]}.`;
    case "ways":
      return `Agora ${WAY[e.way]}${WEARY[e.cause] ? `: ${WEARY[e.cause]}` : ""}.`;
    case "age":
      return [`Começa a ${AGE[e.age][0]}.`, ...AGE[e.age].slice(1), ROAD[e.road]].filter(Boolean).join(" ");
    default:
      return "";
  }
}
