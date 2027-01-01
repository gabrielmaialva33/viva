// What is written under the picture: how she is, the controls, the diary, the notebook and the card of a death.
import { lacking } from "../game/body.js";
import * as notebook from "../game/notebook.js";
import { atRisk, FAST, PACES } from "../game/pace.js";
import { BRAMBLES } from "../places.js";
import { compact } from "../screen.js";
import { SMALL } from "../sprites.js";
import { stamp } from "../world.js";
import { $, put, setPressed, size } from "./dom.js";
import {
  cause,
  exact,
  feeling,
  fill,
  history,
  pageText,
  percent,
  point,
  sentence,
  signed,
  span,
  text,
  warning,
  words,
} from "./sentences.js";

const EVERY = 250; // milliseconds between two writings, unless there is something new to decide
// The three ways to look after her have a drawing on the phone, where there is room for one.
const FENCE = ["t..t..t", "ntnntnn", "t..t..t", "ntnntnn", "t..t..t", "t..t..t"]; // it shows on the light button and on the dark one
const ICONS = { feed: SMALL.bigApple, calm: SMALL.bolt, stay: FENCE };

// What never changes: the icons, and the bar, divided where the guesses are.
function prepare() {
  for (const [id, rows] of Object.entries(ICONS)) {
    $(id).style.setProperty("--icon", `url(${stamp(rows).toDataURL()})`);
  }
  const [first, last] = notebook.MARKS;
  $("progress").style.setProperty("--bands", `${first}fr ${last - first}fr ${notebook.BAR - last}fr`);
  $("progress")
    .querySelectorAll(".scale span")
    .forEach((mark, i) => (mark.textContent = fill(text.minutes, { n: notebook.MARKS[i] })));
}

export function createPanel(game, scene, voice) {
  let written = -Infinity;
  let shownPage = game.page;
  prepare();

  /** Write what changed. Most calls do nothing: it writes a few times a second, or now if the notebook turned a page. */
  function write(now, at_once = false) {
    if (now - written < EVERY && game.page === shownPage && !at_once) return;
    written = now;
    writeHer();
    writeControls();
    writeDiary();
    writePage();
    writeDeath();
  }

  function writeHer() {
    const { view } = game;
    put("feeling", scene.hatching ? text.hatching : feeling(view));
    put("history", scene.hatching ? "" : history(view));
    put("life", view.dead ? "" : fill(text.life, { life: view.life, age: span(view.age) }));
    for (const key of ["pleasure", "arousal", "dominance"]) {
      put(key, signed(view[key]));
      size(`${key}-bar`, "--from", 50 + Math.min(0, view[key]) * 50);
      size(`${key}-bar`, "--size", Math.abs(view[key]) * 50);
    }
    for (const key of ["stress", "satiety", "energy", "rest"]) {
      put(key, `${key === "stress" ? percent(view.stress) : Math.floor(view[key] * 100)}%`); // the same numbers as in `lack`
      size(`${key}-bar`, "--size", view[key] * 100);
      const low = !view.dead && (key === "stress" ? atRisk(view) : lacking(view).includes(key));
      $(key).parentElement.classList.toggle("low", low);
    }
  }

  function writeControls() {
    const { view } = game;
    document
      .querySelectorAll("[data-place]")
      .forEach((button) => setPressed(button, Number(button.dataset.place) === view.place));
    setPressed($("stay"), game.stay);
    setPressed($("calm"), game.calm);
    const asked = game.boost ? FAST : game.chosen;
    document
      .querySelectorAll("[data-pace]")
      .forEach((button) => setPressed(button, PACES[button.dataset.pace] === asked));
    const own = view.dead || game.pace === asked; // her time goes by as the visitor asked
    put("now", own ? "" : fill(words.now, { speed: String(game.pace).replace(".", point) }));

    const danger = voice.danger();
    $("panel").classList.toggle("alarmed", danger !== "");
    $("alarm").hidden = !danger;
    if (danger) put("alarm", warning(danger, view, compact()));
    // Sleep turns food into energy, so with little left to digest an apple is what helps her tiredness too.
    $("feed").classList.toggle("urge", danger !== "" && lacking(view).length > 0 && view.satiety < 0.5);
    $("calm").classList.toggle("urge", danger === "mood" || danger === "wary");
  }

  // Newest first, with her age when it happened. Untouched when nothing is new.
  function writeDiary() {
    $("diary-empty").hidden = game.diary.length > 0;
    const entries = game.diary.slice(-5).reverse();
    const key = entries.map((entry) => `${entry.age}${entry.kind}`).join();
    if ($("diary").dataset.key === key) return;
    $("diary").dataset.key = key;
    $("diary").replaceChildren(
      ...entries.map((entry) => {
        const line = document.createElement("li");
        const age = document.createElement("b");
        age.textContent = exact(entry.age);
        line.append(age, " ", sentence(entry));
        return line;
      }),
    );
  }

  function writePage() {
    const { page, view } = game;
    const { phase } = page;
    const watching = phase === "watching";
    const answered = phase === "answered";
    $("panel").classList.toggle("waiting", phase === "waiting" && !view.dead); // before the focus: it hides the card
    const held = $("notebook").contains(document.activeElement) ? document.activeElement : null;
    // A decision opened: who plays with the keyboard is somewhere past it, so Tab would miss it.
    const opened = phase !== shownPage.phase && ["rescue", "asking"].includes(phase);
    if (opened && $("panel").contains(document.activeElement)) $("page-title").focus({ preventScroll: true });
    shownPage = page;

    put("page-text", pageText(game, compact()));
    document.querySelectorAll("[data-phase]").forEach((part) => (part.hidden = part.dataset.phase !== phase));
    const missing = notebook.missing(view, game);
    $("shelter").hidden = !(phase === "asking" || watching) || missing === "";
    $("notebook").classList.toggle("deciding", !$("shelter").hidden);
    $("rescue").hidden = phase !== "rescue";
    $("later").hidden = !["rescue", "asking"].includes(phase) && !(watching && page.urgent);
    $("again").hidden = !answered;
    $("hasten").hidden = !watching || missing !== "" || game.most < FAST || game.boost || game.chosen === FAST;

    // Away from the brambles nothing counts, so there is nothing to show.
    const counting = watching && !page.urgent && view.place === BRAMBLES;
    $("progress").hidden = !counting && !answered;
    $("trust-part").hidden = answered;
    if (answered || counting) {
      const calm = answered ? page.answer.calm : view.calm_here;
      put("calm-time", exact(calm));
      put("trust", `${percent(view.trust)}%`);
      size("trust-bar", "--size", view.trust * 100);
      size("track", "--at", Math.min(1, calm / (notebook.BAR * 60)) * 100);
    }
    $("track")
      .querySelectorAll("i")
      .forEach((band, i) => band.classList.toggle("guess", i === page.guess));
    if (answered) put("rule", fill(words.rule, { lived: exact(page.answer.lived), blows: page.answer.blows }));

    // What had the focus is gone: go on from the next step, or from the title. In game mode a page that ends is put away
    // whole, so there it is the first of the controls.
    if (held && !opened && !held.checkVisibility()) {
      const next = ["shelter", "hasten", "page-title", "feed"].map($).find((node) => node.checkVisibility());
      next?.focus({ preventScroll: true });
    }
  }

  function writeDeath() {
    const { dead } = game.view;
    if (dead !== $("death").hidden) return;
    // Show the new button before hiding the old ones, so focus has a place to go.
    const held = $("panel").contains(document.activeElement);
    if (dead) {
      put("cause", cause(game));
      $("lapsed").hidden = game.page.note !== "died" || game.page.marked;
      $("death").hidden = false;
      if (held) $("rebirth").focus({ preventScroll: true });
    }
    $("panel").classList.toggle("over", dead);
    $("notebook").hidden = dead;
    if (!dead) $("death").hidden = true;
  }

  return { write };
}
