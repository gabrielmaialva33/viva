// How each life of a match went, as facts. It adds nothing that did not happen, and it judges nobody: the page finds the
// words.
import { LIVES } from "./rules.js";

/**
 * `facts` and `view` come from a match that is over. One entry for each life, family by family. Times are seconds.
 *   began, left   calm that was missing when this life began here, and when it ended or the match did
 *   calm          calm lived in a shelter, which is the only thing that heals
 *   sent          how many times they were sent to a shelter
 *   gift          calm the life before had already lived for this one, or 0
 *   alone         what would be missing without the player: nobody goes back to a place they fear, so nothing heals
 *   died, cause   when this life ended, or null; the cause is "" for old age
 */
export function story(facts, view) {
  const lives = new Map();
  const of = ({ family, life }) => lives.get(`${family} ${life}`);
  for (const fact of facts) {
    const { what, family, life, at, left } = fact;
    if (what === "came" || what === "born") {
      const before = of({ family, life: life - 1 });
      const alone = before ? before.alone : left;
      const gift = before ? before.calm : 0;
      lives.set(`${family} ${life}`, {
        family,
        life,
        began: left,
        left,
        calm: 0,
        sent: 0,
        gift,
        alone,
        died: null,
        cause: "",
      });
    }
    if (what === "sent") of(fact).sent += 1;
    if (what === "died" || what === "lost") close(of(fact), left, at, fact.cause);
  }
  for (const dweller of view.dwellers) if (dweller.state !== "dead") close(of(dweller), dweller.fears?.left ?? 0);
  const all = [...lives.values()].sort((a, b) => a.family - b.family || a.life - b.life);
  for (const life of all) life.peace = life.left === 0 && life.cause === "";
  return { peace: all.filter((life) => life.peace).length, of: LIVES, lives: all };
}

function close(life, left, died = null, cause = "") {
  Object.assign(life, { left, died, cause, calm: life.began - left });
}
