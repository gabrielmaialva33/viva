// Game mode puts the rest of the page away. It is one more step in the browser's history, at the same address, so "back"
// leaves it. Nothing about her changes: it is the same picture, the same buttons and the same life.
import { playing } from "../screen.js";
import { $ } from "./dom.js";
import { words } from "./sentences.js";

/** `changed` is called with the page already in or out of game mode, before it scrolls. */
export function createMode(changed, say) {
  const button = $("mode");
  const enter = button.textContent;
  let left = null; // where the visitor was
  let leaving = false;

  function mode(play) {
    if (play === playing()) return;
    // After a reload only the history knows where the page was.
    if (play) {
      left = {
        top: history.state?.top ?? scrollY,
        focus: document.activeElement === document.body ? button : document.activeElement,
      };
    }
    document.documentElement.classList.toggle("play", play);
    button.textContent = play ? words.leave_short : enter;
    if (play) {
      const more = document.createElement("span");
      more.textContent = words.leave.slice(words.leave_short.length);
      button.append(more);
      button.setAttribute("aria-label", words.leave); // small screens show only the first word
    } else button.removeAttribute("aria-label");
    changed();
    scrollTo({ top: play ? 0 : left.top, behavior: "instant" });
    if (play) say(words.played);
    else if (left.focus?.isConnected) left.focus.focus({ preventScroll: true });
    leaving = false;
  }
  function leave() {
    if (leaving) return;
    leaving = true;
    history.back();
  }

  button.addEventListener("click", (event) => {
    if (event.detail > 1) return; // the second half of a double click would undo the first
    if (playing()) return leave();
    history.pushState({ play: true, top: scrollY }, "");
    mode(true);
  });
  addEventListener("popstate", () => mode(Boolean(history.state?.play)));
  addEventListener("keydown", (event) => event.key === "Escape" && playing() && !event.defaultPrevented && leave());
  return mode;
}
