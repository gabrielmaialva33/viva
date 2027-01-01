// The chronicle in words. society.js keeps what happened between them, and this says it: one line for each thing, always
// with the cause. Nothing here is a feeling that the kernel did not give, and nothing says who is right.
import { SEASON, YEAR } from "../assets/valley/rules.js";

const SEASONS = ["primavera", "verão", "outono", "inverno"];
export const when = (at) => `Ano ${Math.floor(at / YEAR) + 1}, ${SEASONS[Math.floor(at / SEASON) % 4]}`;

/** The names of the ages, and what is new in each one. */
export const AGE = {
  garden: ["Idade do Jardim", "Tudo vem da macieira, e nada é de ninguém."],
  houses: ["Idade das Casas", "O que alguém colhe agora tem dono, ou é de todas."],
  word: ["Idade da Palavra", "Quem mata diante das outras ouve o que o vale decide."],
  altar: ["Idade do Altar", "Uma vez por ano, o vale faz algo por sua causa."],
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
    side: `${other} brigou com alguém do seu lado`,
    theft: `${other} roubou`,
    suspect: `desconfiava de ${other}`,
    saw: `viu ${other} matar`,
    blood: `${other} matou alguém que era do seu lado`,
    hunger: "não tinha nada para a estação",
  })[cause];

/** What was wrong with a way to share, for who got tired of it. */
const WEARY = {
  poor: "muitas chegaram ao inverno sem nada",
  theft: "roubaram muito",
  hungry: "o monte não deu para o inverno",
  carried: "umas carregam muito mais do que recebem",
  pushed: "mandaram embora quem tinha amizade aqui",
};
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
      return `${who} passou a olhar torto para ${other}${as}.`;
    case "quarrel":
      return `${who} empurrou ${other}${e.times > 1 ? ` ${e.times} vezes` : ""}${as}.`;
    case "theft": {
      if (!e.many) return `${who} foi roubar ${other}, que estava de guarda${as}.`;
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
    case "hungry":
      return "O monte acabou antes da estação. Faltou para todas.";
    case "murmur":
      return `${e.many} vivas não querem mais viver assim: ${WEARY[e.cause]}.`;
    case "ways":
      return `Agora ${WAY[e.way]}${WEARY[e.cause] ? `: ${WEARY[e.cause]}` : ""}.`;
    case "age": {
      const road =
        { loved: " Chegaram aqui confiando em você.", feared: " Chegaram aqui com medo de você." }[e.road] ?? "";
      return `Começa a ${AGE[e.age][0]}. ${AGE[e.age][1]}${road}`;
    }
    default:
      return "";
  }
}
