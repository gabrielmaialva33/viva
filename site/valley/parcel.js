// The valley travels: a file that leaves by the share menu of the phone or as a download, and comes in on another device,
// or in the app on the Home Screen, which has a memory of its own. Only the player sends it, and to where they choose.
//
// The file is text, so that no messenger spoils it on the way: a line for who opens it by chance, and the two valleys,
// compressed, in base64. What comes in may come from anybody. It is measured before and while it opens, it is only data, it
// is checked as every saved valley is (check.js), and it has to live for a moment before it takes any place.
import * as soul from "../assets/soul.js";
import { broken } from "../assets/valley/check.js";
import { VERSION, YEAR } from "../assets/valley/rules.js";
import { begin, renew } from "../assets/valley/valley.js";
import { taken } from "./device.js";
import { admit as followed } from "./follow.js";
import { newest, opened, store } from "./keep.js";

const MARK = "jardim-viva 1";
/** Bytes of a file, and of what is in it. A full village is 2 MB, and 4 MB when it is open. */
const LARGEST = 12e6;
const WIDEST = 48e6;
/** Seconds that a valley lives before it is let in. */
const TRIAL = 5;

/** What the player reads. */
export const SAYS = {
  sent: "O vale foi com você. Abra o arquivo onde quiser jogar, em “Trazer um vale”.",
  saved: "O vale está nos seus arquivos baixados. Abra onde quiser jogar, em “Trazer um vale”.",
  nothing: "Ainda não há um vale guardado para levar.",
  failed: "O vale não pôde sair agora. Tente de novo.",
  stuck: "O vale não pôde entrar agora. Tente de novo.",
  old: "Este navegador é antigo demais para levar ou trazer um vale.",
  strange: "Este arquivo não é um vale.",
  hurt: "Este vale chegou danificado. Peça o arquivo de novo.",
  large: "Este arquivo é grande demais para ser um vale.",
  newer: "Este vale vem de um jogo mais novo. Atualize esta página e tente de novo.",
  full: "Não há espaço neste aparelho para guardar o vale.",
  elsewhere: "Este jardim está aberto em outra aba. Feche a outra e tente de novo.",
};
const refuse = (why) => {
  throw Object.assign(new Error(why), { why });
};

const yearOf = (now) => Math.floor(now / YEAR) + 1;
const able = () => Boolean(globalThis.CompressionStream && globalThis.DecompressionStream);

const base64 = (blob) =>
  new Promise((done, fail) => {
    const reader = new FileReader();
    reader.onload = () => done(reader.result.slice(reader.result.indexOf(",") + 1));
    reader.onerror = () => fail(reader.error);
    reader.readAsDataURL(blob);
  });

/** A copy of keep.js as the text of a file. */
export async function wrap(seed, { mine, alone, track = [], bye = null, follows = [], version }) {
  const plain = JSON.stringify({ seed, version, mine, alone, track, bye, follows });
  const zipped = new Blob([plain]).stream().pipeThrough(new CompressionStream("gzip"));
  const body = await base64(await new Response(zipped).blob());
  return `${MARK} · VIVA: O Jardim, ano ${yearOf(mine.now)}. Abra este arquivo no jogo, em “Trazer um vale”.\n${body}\n`;
}

/** Opens the bytes, and stops as soon as they are too many: a small file can hold an enormous one. */
async function inflate(bytes) {
  const parts = [];
  let size = 0;
  const reader = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip")).getReader();
  for (;;) {
    const { done, value } = await reader.read().catch(() => refuse("hurt"));
    if (done) break;
    size += value.length;
    if (size > WIDEST) {
      reader.cancel().catch(() => {});
      refuse("large");
    }
    parts.push(value);
  }
  return new Blob(parts).text();
}
/** No name that changes what an object is. The souls are texts inside the text, and have names of their own. */
const FORBIDDEN = new Set(["__proto__", "constructor", "prototype"]);
const plain = (text) =>
  JSON.parse(text, (key, value) => {
    if (FORBIDDEN.has(key)) refuse("strange");
    return value;
  });
function rows(text) {
  if (typeof text !== "string") refuse("hurt");
  const [kinds, all] = plain(text);
  if (!Array.isArray(all) || !kinds.every((kind) => kind.every((k) => typeof k === "string" && !FORBIDDEN.has(k))))
    refuse("hurt");
}

/** The text of a file as a valley that can be kept: { seed, mine, alone, track, follows }. It throws, with `why` in the words of SAYS. */
export async function unwrap(text) {
  if (text.length > LARGEST) refuse("large");
  const start = text.indexOf(MARK);
  // Some apps put a mark of their own before the first letter.
  if (start < 0 || start > 3) refuse("strange");
  const body = text.slice(text.indexOf("\n", start) + 1).replace(/\s+/g, "");
  let bytes;
  try {
    bytes = Uint8Array.from(atob(body), (c) => c.charCodeAt(0));
  } catch {
    refuse("hurt");
  }
  const inside = await inflate(bytes);
  try {
    const { seed, version, mine, alone, track, bye, follows } = plain(inside);
    if (!Number.isSafeInteger(seed) || seed === 0) refuse("strange");
    if (Number.isFinite(version) && version > VERSION) refuse("newer");
    for (const state of [mine, alone]) for (const d of state.dwellers) if (d.world) rows(d.world);
    const good = Array.isArray(track) && track.every((t) => t?.length === 4 && t.every(Number.isFinite));
    const valley = opened({ version, mine, alone }, seed, soul.SHAPES, renew);
    rehearse(valley.mine, seed);
    rehearse(valley.alone, seed);
    return {
      seed,
      mine: valley.mine,
      alone: valley.alone,
      track: good ? track : [],
      bye: farewell(bye),
      follows: followed(follows, valley.mine),
    };
  } catch (error) {
    throw Object.assign(error, { why: error.why ?? error.fell?.replace("damaged", "hurt") ?? "hurt" });
  }
}
/** What was decided in the goodbye, if there was one: { at, left }. */
const farewell = (bye) => (Number.isFinite(bye?.at) ? { at: bye.at, left: bye.left === true } : null);
/** What only looks right stops here, and not in the hands of the player. */
function rehearse(state, seed) {
  const m = begin(soul, seed, { start: state });
  for (let i = 0; i < TRIAL; i++) m.second();
  for (const d of m.state.dwellers) if (d.world) soul.look(d.world);
  if (m.state.now !== state.now + TRIAL || broken(m.state)) refuse("hurt");
}

let ready = null; // the file that waits for the tap
/** Makes the file of the last copy that was kept. Before the tap: the phone opens its menu only right after one. True when
 * there is something to carry. */
export async function prepare(seed) {
  ready = null;
  if (!able()) return false;
  try {
    const copy = await newest(seed);
    if (!copy) return false;
    // A text, because Chrome shares only the kinds of files that it knows.
    const name = `jardim-${seed}-ano-${yearOf(copy.mine.now)}.txt`;
    ready = new File([await wrap(seed, copy)], name, { type: "text/plain" });
    return true;
  } catch (error) {
    console.warn("The valley could not be made ready to travel.", error);
    return false;
  }
}
/** Send any file by the menu of the phone, or keep it as a download. To call in the tap itself. Gives "sent", "saved" or
 * null when the player closed the menu. */
export async function send(file) {
  if (navigator.canShare?.({ files: [file] })) {
    try {
      await navigator.share({ files: [file] });
      return "sent";
    } catch (error) {
      if (error.name === "AbortError") return null;
      // Some phones say that they can and then refuse. The download is still there.
      console.warn("The share menu refused the file.", error);
    }
  }
  const link = Object.assign(document.createElement("a"), { href: URL.createObjectURL(file), download: file.name });
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 60_000);
  return "saved";
}
/** The button "Levar o vale": { done, say }. `say` is null when the player closed the menu. */
export async function carry() {
  if (!ready) return { done: false, say: able() ? SAYS.nothing : SAYS.old };
  try {
    const how = await send(ready);
    return { done: how !== null, say: how && SAYS[how] };
  } catch (error) {
    console.warn("The valley could not be sent.", error);
    return { done: false, say: SAYS.failed };
  }
}

/** The file that the player chooses, or null. */
function choose() {
  return new Promise((done) => {
    const input = Object.assign(document.createElement("input"), { type: "file", hidden: true });
    // Without `accept`: phones hide files whose kind they do not know.
    const end = (file) => {
      input.remove();
      done(file);
    };
    input.addEventListener("change", () => end(input.files[0] ?? null));
    input.addEventListener("cancel", () => end(null));
    document.body.append(input);
    input.click();
  });
}
/** The button "Trazer um vale": { seed } when it is kept, { why } in Portuguese when it is not, {} when nothing was chosen.
 * `ask({ seed, year, there })` is called when that valley already has one here, of the year `there`, and says if the new one
 * takes its place. The one that was here is set aside (`aside` and `swap` in keep.js). */
export async function bring(ask = async () => true) {
  try {
    if (!able()) return { why: SAYS.old };
    const file = await choose();
    return file ? await admit(file, ask) : {};
  } catch (error) {
    return { why: said(error) };
  }
}
function said(error) {
  console.warn("The valley could not come in.", error);
  return SAYS[error?.name === "QuotaExceededError" ? "full" : (error?.why ?? "stuck")];
}
/** The same, with the file in the hand: for a file that is dropped on the page, and for the tests. */
export async function admit(file, ask) {
  try {
    if (file.size > LARGEST) refuse("large");
    const { seed, ...valley } = await unwrap(await file.text());
    const there = await newest(seed);
    if (there) {
      const go = await ask({ seed, year: yearOf(valley.mine.now), there: yearOf(there.mine?.now ?? 0) });
      if (!go) return {};
    }
    if (await taken(seed)) refuse("elsewhere");
    await store(seed, valley, soul.SHAPES, { aside: true });
    return { seed };
  } catch (error) {
    return { why: said(error) };
  }
}
