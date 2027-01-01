// What changes by itself gets the room of its longest version, so a storm or an alarm moves no button.
import { compact, lying, playing } from "../screen.js";
import { $ } from "./dom.js";
import { fill, join, point, text, words } from "./sentences.js";

// The widest values a sentence can have.
const WIDE = {
  n: 88,
  m: 88,
  s: 88,
  life: 88,
  age: "88 min",
  ago: "88 min",
  stress: "88",
  time: fill(words.exact, { m: 88, s: 88 }),
  pleasure: `−0${point}888`,
  wellbeing: "28",
  speed: 30,
  guess: words.guesses.reduce((a, b) => (b.length > a.length ? b : a)),
  lack: Object.values(words.needs)
    .map((need) => fill(words.short, { need, level: 28 }))
    .join(words.and),
};
const says = (sentence) => fill(sentence, WIDE);

// Everything each part can say. A state is {id: text, or whether it is shown}.
const life = says(text.life);
const FEELINGS = [
  ...["hatching", "awake", "low", "high", "sleeping", "eating", "starving"].map((key) => text[key]),
  says(words.ended),
].map((feeling) => ({ feeling }));
const HISTORIES = [
  text.unhurt,
  text.inherited,
  ...[text.fears, text.softens, text.trusts].map((trust) =>
    join(says(text.blows), says(text.blows_before), says(text.calm_time), trust),
  ),
].map((history) => ({ history }));
const DEATHS = [
  ...["body", "body_late"].map((key) => ({ cause: join(says(text.died[key]), text.died.blow), lapsed: true })),
  ...["despair", "age"].map((key) => ({ cause: says(text.died[key]), lapsed: true })),
];

const PARTS = ["guesses", "progress", "trust-part", "shelter", "rescue", "hasten", "again", "later", "why"];
const page = (sentence, ...shown) => ({
  ...Object.fromEntries(PARTS.map((id) => [id, shown.includes(id)])),
  "page-text": says(sentence),
  "calm-time": WIDE.time,
});
const { storm, elsewhere, loose, "": settled } = words.task;
const asking = (question) => page(question, "guesses", "shelter", "later");
// Everything the shelter button can be under. It stays put when a storm brings the question back.
const SHELTERING = [
  asking(join(words.retry, words.question_short)),
  page(storm, "shelter", "later"),
  page(elsewhere, "shelter", "later"),
  page(storm, "progress", "trust-part", "shelter"),
  page(loose, "progress", "trust-part", "shelter"),
];
const PAGES = [
  ...["waiting", "waiting_calm", "waiting_quiet", "waiting_long", "waiting_marked", "rescued"].map((key) =>
    page(words[key]),
  ),
  page(words.rescue, "rescue", "later"),
  page(settled, "progress", "trust-part", "hasten"),
  ...[words.right, words.wrong, words.unguessed].flatMap((told) =>
    [words.truce, words.freed].map((free) => page(join(told, free), "progress", "again", "why")),
  ),
];

/** A copy of `node` in one of its states, as wide as the real one and with no room reserved. */
function copyOf(node, state) {
  const copy = node.cloneNode(true);
  copy.hidden = false;
  copy.style.cssText =
    "position: absolute; visibility: hidden; --feeling: 0px; --status: 0px; --history: 0px; --page: 0px; --row: 0px; --lead: 0px; min-height: 0; max-height: none;";
  copy.classList.add("copy");
  if (!node.matches(".card")) copy.style.width = `${node.offsetWidth || $("feeling").offsetWidth}px`;
  else if (lying.matches && !playing()) copy.style.width = `${$("feeling").offsetWidth - 8}px`; // its column
  if (node.matches(".status")) copy.style.display = "block";
  for (const [id, value] of Object.entries(state)) {
    const part = copy.id === id ? copy : copy.querySelector(`#${id}`);
    part.hidden = value === false;
    if (typeof value === "string") part.textContent = value;
  }
  return copy;
}

/**
 * Measure every part on copies, laid out where the real one is and gone before the browser paints, and leave the heights
 * to the CSS. Returns the height of the question, which has to fit on the first screen, or in game mode that of the
 * tallest page, which can't cover her.
 */
export function reserve() {
  const panel = $("panel");
  const brief = compact();
  const play = playing();
  const copies = [];
  /** The function it returns gives the height of the tallest state, after all the copies are in place. */
  const measure = (node, states) => {
    const mine = states.map((state) => copyOf(node, state));
    copies.push(...mine);
    return (height = (copy) => copy.offsetHeight) => Math.max(...mine.map(height));
  };

  const feelings = measure($("feeling"), FEELINGS);
  const status = brief
    ? measure($("life"), [{ life }])
    : measure(
        document.querySelector(".status"),
        (play ? [{ history: "" }] : HISTORIES).map((state) => ({ ...state, life })),
      );
  const alarms = Object.values(brief ? words.alarm_short : words.alarm).map((alarm) => ({ alarm: says(alarm) }));
  const warnings = measure($("alarm"), alarms);
  const memories = brief && !play ? measure($("history"), HISTORIES) : () => 0;
  const pages = measure($("notebook"), PAGES);
  const questions = measure($("notebook"), [asking(brief ? words.question_short : words.question)]);
  const decisions = measure($("notebook"), SHELTERING);
  // On a phone the card of a death also takes the row of the buttons she no longer needs.
  const { marginTop, marginBottom } = getComputedStyle($("feed"));
  const row = brief && !play ? $("feed").offsetHeight + parseFloat(marginTop) + parseFloat(marginBottom) : 0;
  const death = measure($("death"), DEATHS);

  // All of them in one layout, which matters on a slow phone.
  copies.forEach((copy) => copy.querySelector("#why")?.removeAttribute("open"));
  panel.append(...copies);
  const above = (copy) => copy.querySelector(".lead").offsetHeight;
  const under = (copy) => copy.offsetHeight - above(copy);
  const lead = Math.max(questions(above), decisions(above));
  const question = lead + questions(under);
  // On a phone a warning covers her age too, unless it lies down.
  const feeling = brief && !(lying.matches && !play) ? feelings() : Math.max(feelings(), warnings());
  const heights = {
    "--feeling": feeling,
    "--status": Math.max(status(), warnings() - feeling),
    "--history": memories(),
    "--row": row,
    "--lead": lead,
    // On a small screen the death takes the place of the controls.
    "--page": Math.max(pages(), question, lead + decisions(under), brief && play ? 0 : death() - row),
  };
  copies.forEach((copy) => copy.remove());
  for (const [name, height] of Object.entries(heights)) panel.parentElement.style.setProperty(name, `${height}px`);
  return play ? heights["--page"] : question;
}
