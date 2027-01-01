/** The cover of the game. It is in the page itself, so it is there before any program, and it leaves when the valley is ready. */
const cover = document.getElementById("cover");
/** How long it stays at least, in milliseconds since the page began: enough to be seen, and a touch ends it. */
const SEEN = 1800;
let ready = false;
let hurry = false;

function leave() {
  if (!ready || cover.classList.contains("gone")) return;
  cover.classList.add("gone"); // the style makes it fade, and it takes no touch from now on
  setTimeout(() => cover.remove(), 600);
}
cover.addEventListener("pointerdown", () => {
  hurry = true;
  leave();
});
/** The valley is ready. With `now`, somebody already plays, and the cover may not be over the game. */
export function raise(now = false) {
  ready = true;
  if (now) cover.remove();
  else if (hurry) leave();
  else setTimeout(leave, Math.max(0, SEEN - performance.now()));
}
