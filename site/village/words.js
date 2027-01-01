// Every sentence of the playable page, in Portuguese. It only reads facts; the rules are in site/assets/village/.
import { BRAMBLES, THORNS } from "../assets/places.js";
import { between, luck } from "../assets/village/luck.js";

const NAMES = ["VIVA", "Tito", "Lia", "Bento", "Nina", "Otto", "Cora", "Davi", "Iara", "Ravi", "Maya", "Gil"];
const HEIRS = ["Luz", "Theo", "Ana", "Caio", "Mel", "Noel", "Rosa", "Ivo", "Jade", "Raul", "Dora", "Leo"];
const AT = { [THORNS]: "nos espinhos", [BRAMBLES]: "nas amoreiras" };
const OF = { [THORNS]: "dos espinhos", [BRAMBLES]: "das amoreiras" };
const TO = { [THORNS]: "para os espinhos", [BRAMBLES]: "para as amoreiras" };
const PLACE = { [THORNS]: "Espinhos", [BRAMBLES]: "Amoreiras" };

/** name(family, life), in another order in each village, so that nobody always has the same part. */
export function naming(seed) {
  const shuffled = (names) => {
    const roll = luck(seed, "names", names[0]);
    const left = [...names];
    return names.map(() => left.splice(between([0, left.length - 1], roll), 1)[0]);
  };
  const lives = [undefined, shuffled(NAMES), shuffled(HEIRS)];
  return (family, life = 1) => lives[life]?.[family] ?? "";
}

/** Their seconds, as minutes and seconds of our clock: "4:05". */
export function clock(seconds) {
  const real = Math.ceil(seconds / 5);
  return `${Math.floor(real / 60)}:${String(real % 60).padStart(2, "0")}`;
}

/** Where someone is and what is missing. */
export function status({ state, fears, goal, walk }) {
  const missing = fears && `faltam ${clock(fears.left)} de calma`;
  if (state === "dead") return "Morreu.";
  if (state === "going") return `Indo ${TO[goal]}. Chega em ${clock(walk)}.`;
  if (state === "back") return fears ? `Voltando para casa. Ainda ${missing}.` : "Sem medo, voltando para casa.";
  if (state === "inside" && fears) return `No abrigo, ${AT[goal]}: ${missing}.`;
  if (state === "inside") return "Sem medo. Espera a chuva passar para voltar.";
  return fears ? `Em casa. Medo ${OF[fears.place]}: ${missing}.` : "Em casa, sem medo.";
}

/** The sky over a place now. */
export function weather(place, rains, now) {
  const next = rains.find(([, to]) => to > now);
  if (!next) return `${PLACE[place]}: não chove mais.`;
  const [from, to] = next;
  return from <= now
    ? `${PLACE[place]}: chovendo por mais ${clock(to - now)}.`
    : `${PLACE[place]}: seco por mais ${clock(from - now)}.`;
}
/** Every rain of the match, which never changes. */
export const rainy = (rains) => `Chuvas: ${rains.map(([from, to]) => `${clock(from)} a ${clock(to)}`).join(", ")}.`;

const REFUSALS = {
  busy: "Agora não dá: espere chegar.",
  taken: "Não há abrigo vazio.",
  calm: "Não tem medo para curar.",
  over: "A partida acabou.",
};
/** Why an order was refused. `place` is where the walk would be. */
export const refusal = (why, place) => REFUSALS[why] ?? `Não dá para andar ${AT[place]} sem pegar chuva.`;

/** One thing that happened, or "" for what the player did and already knows. */
export function happened({ what, family, life, left }, name) {
  const who = name(family, life);
  if (what === "came") return `${who} chegou pela estrada.`;
  if (what === "healed") return `${who} perdeu o medo.`;
  if (what === "needed") return `${who} saiu do abrigo para cuidar do corpo.`;
  if (what === "died") return left ? `${who} morreu de velhice, ainda com medo.` : `${who} morreu de velhice, em paz.`;
  if (what === "born") return left ? `Nasceu ${who}, com ${clock(left)} de medo herdado.` : `Nasceu ${who}, sem medo.`;
  if (what === "lost") return `${who} morreu antes da hora.`;
  return "";
}

/** How one life went, and how it would have gone without the player. */
export function ending({ family, life, left, calm, sent, gift, alone, died, cause, peace }, name) {
  const elder = name(family, life - 1);
  const said = [];
  if (gift) said.push(`Recebeu de ${elder} ${clock(gift)} de calma já vivida.`);
  if (calm) said.push(`Viveu ${clock(calm)} de calma no abrigo.`);
  else if (!sent && !peace) said.push("Esperou, e a ajuda não chegou.");
  if (cause) said.push("Morreu antes da hora.");
  else if (peace) said.push(died === null ? "Terminou sem medo." : "Morreu em paz.");
  else if (died === null) said.push(`Ainda faltavam ${clock(left)}.`);
  else said.push(`Morreu com medo: faltavam ${clock(left)}, que ficaram para ${name(family, life + 1)}.`);
  const without = `Sem você: ${life > 1 ? "teria herdado" : "teria terminado com"} ${clock(alone)} de medo.`;
  return { said: said.join(" "), without };
}
