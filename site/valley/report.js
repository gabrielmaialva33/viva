// The window with what a year came to.
import { found, mean } from "../assets/valley/genes.js";
import { YEAR } from "../assets/valley/rules.js";
import { tally } from "../assets/valley/valley.js";
import { date, drift, RANK } from "./words.js";

const $ = (id) => document.getElementById(id);
const set = (node, text) => {
  node.textContent = text;
};

/** What the year says to who killed: how many, who saw it, and what they make of it. Nothing for who did not. */
export function judges({ slain, saw, feared = 0 }, ended = true) {
  if (!slain) return "";
  const dead = slain === 1 ? "Você matou uma viva neste ano" : `Você matou ${slain} vivas neste ano`;
  if (saw === undefined) return `${dead}.`; // a year of an older save
  if (!saw) return `${dead}, e nenhuma outra viu. Só você sabe.`;
  const eyes = saw === 1 ? "Uma viu, e não vai esquecer tão cedo" : `${saw} viram, e não vão esquecer tão cedo`;
  const now = feared
    ? ended
      ? ` No fim do ano, ${feared} ${feared === 1 ? "temia ou odiava" : "temiam ou odiavam"} você.`
      : ` Hoje, ${feared} ${feared === 1 ? "teme ou odeia" : "temem ou odeiam"} você.`
    : "";
  return `${dead}. ${eyes}.${now}`;
}

/** The year as a budget: the last one when it has just ended, or what there is of this one. */
export function report({ mine, alone, track, ended, seed }) {
  const { state } = mine;
  const year = ended ? state.years.at(-1) : tally(state);
  // The talk of the new season changes what they think, and the panel beside this window already shows it.
  const { worship, hate, feared } = tally(state);
  const other = ended ? alone.state.years.at(-1) : tally(alone.state);
  const count = date(state.now).year - (ended ? 1 : 0);
  set($("report-name"), ended ? `Fim do ano ${count}` : `Ano ${count} até agora`);
  set(
    $("result"),
    `${RANK[state.rank]}: ${year.calm} de ${year.people} ${year.people === 1 ? "viva" : "vivas"} em paz. Sem você, ${other.calm} de ${other.people}.`,
  );
  const deeds = judges({ ...year, feared: Math.max(feared, hate) }, ended);
  set($("deeds"), deeds);
  $("deeds").hidden = !deeds;
  const rows = [
    ["Veneram você", worship],
    ["Temem ou odeiam você", Math.max(feared, hate)],
    ["Chegaram", year.came],
    ["Nasceram", year.born],
    ["Perderam o medo", year.healed],
    ["Golpes de chuva", year.hurt],
    ["Morreram em paz", year.peaceful],
    ["Morreram sem paz", year.afraid],
    ...(year.starved ? [["Delas, de fome", year.starved]] : []),
    ...(year.slain ? [["Mortes pela sua mão", year.slain]] : []),
    ...(year.eaten ? [["O corvo comeu", year.eaten]] : []),
    ...(year.left ? [["Foram embora", year.left]] : []),
    ...(year.answered ? [["Pedidos atendidos", year.answered]] : []),
    ...(year.golden ? [["Estações douradas", Number(year.golden)]] : []),
    ["Orvalho ganho", year.earned],
    ["Orvalho usado", year.spent],
  ];
  $("budget").replaceChildren(
    ...rows.map(([text, n]) => {
      const row = document.createElement("div");
      row.append(
        Object.assign(document.createElement("dt"), { textContent: text }),
        Object.assign(document.createElement("dd"), { textContent: n }),
      );
      return row;
    }),
  );
  // What the valley has made of the bodies that came to it.
  const came = Array.from({ length: 12 }, (_, family) => ({ genes: found(seed, family) }));
  const changes = year.body ? drift(mean(came), year.body) : [];
  set($("drift"), changes.length ? `As que nasceram aqui têm ${changes.join(", ")}.` : "");
  // One point is not a line yet.
  $("lines").hidden = track.length < 2;
  graph(track, state.now);
  set($("go-on"), ended ? `Viver o ano ${count + 1}` : "Voltar ao jardim");
  $("report").hidden = false;
  $("go-on").focus({ preventScroll: true });
  $("report").scrollTop = 0;
}
function graph(track, now) {
  const [wide, high] = [280, 90];
  const pen = $("graph").getContext("2d");
  const end = Math.max(YEAR, now);
  const most = Math.max(12, ...track.map((t) => t[3]));
  pen.clearRect(0, 0, wide, high);
  pen.fillStyle = "#ecdcea";
  for (let at = YEAR; at < end; at += YEAR) pen.fillRect(Math.round((at / end) * (wide - 3)), 0, 1, high);
  for (const [i, colour] of [
    [3, "#b85c1e"],
    [2, "#8a4f86"],
    [1, "#1f8f4d"],
  ]) {
    pen.fillStyle = colour;
    let before = null;
    for (const t of track) {
      const x = Math.round((t[0] / end) * (wide - 3));
      const y = Math.round(high - 5 - (t[i] / most) * (high - 10));
      pen.fillRect(x, y, 3, 3);
      if (before !== null && before !== y) pen.fillRect(x, Math.min(before, y), 3, Math.abs(before - y) + 3);
      before = y;
    }
  }
}
