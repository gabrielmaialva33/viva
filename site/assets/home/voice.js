// What the page warns about, and what is read aloud to who can't see it.
import { lacking } from "../game/body.js";
import { atRisk } from "../game/pace.js";
import { hostile } from "../places.js";
import { $ } from "./dom.js";
import { cause, ending, history, join, pageText, sentence, text, warning, words } from "./sentences.js";

export function createVoice(game) {
  let struck = false; // the last second raised her stress
  let ringing = ""; // the danger already announced
  let rang = ""; // the warning that the last step of her life started
  let truced = false;

  function say(sentence) {
    $("said").textContent = sentence;
  }

  /**
   * "mood": one more blow can end her life. "wary": the same, from a safe place. "body": a need raises her stress.
   * "blow": a storm just did. "easing": it goes down. "": nothing to warn about.
   */
  function danger() {
    const { view } = game;
    if (game.sinking) return hostile(view.place) ? "mood" : "wary";
    if (!atRisk(view)) return "";
    if (lacking(view).length) return "body";
    return struck ? "blow" : "easing";
  }

  // Read aloud what the visitor caused, a death, a crisis, a page that opens or ends and a change of trust. One of them,
  // the most important, and never every second.
  function hear({ before, after, by, lines, was, page }) {
    if (by === "world") struck = after.stress > before.stress;
    const now = danger();
    const alarmed = now && now !== ringing && (!ringing || now === "mood");
    ringing = now;
    rang = alarmed ? warning(now, after) : "";
    const over = truced && !game.truce && by === "world";
    truced = game.truce;

    if (after.dead && !before.dead) say(join(ending(after), cause(game)));
    else if (page.phase !== was.phase && page.phase !== "waiting") say(join(rang, pageText(game)));
    else if (rang) say(rang);
    else if (lines.length && by !== "world") say(lines.map(sentence).join(text.space));
    else if (lines.some((line) => line.kind === "trust"))
      say(join(history(after), game.truce ? words.truce : words.freed));
    else if (over) say(words.freed);
    else if (after.harms_here === 1 && lines.some((line) => line.kind === "storm")) say(history(after));
  }

  /** Do what the visitor asked and say where it led, after the warning it may have started. */
  function answer(step, outcome) {
    rang = "";
    step();
    say(join(rang, outcome()));
  }

  return { say, danger, hear, answer };
}
