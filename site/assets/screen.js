// What kind of screen this is. CSS and HTML can't read these numbers, so home.css, site.css, live.css and home.html repeat
// them: change them together.
const root = document.documentElement;

/** Where the layout of a phone begins. */
export const PHONE = "(max-width: 719px)";
export const phone = matchMedia(PHONE);
/** A phone lying down. */
export const lying = matchMedia("(max-height: 500px) and (orientation: landscape)");
/** Where game mode is laid out for thumbs. */
export const small = matchMedia("(max-width: 1199px), (max-height: 800px)");
/** The visitor asked for less motion. */
export const still = matchMedia("(prefers-reduced-motion: reduce)");

/** The home page is in game mode. */
export const playing = () => root.classList.contains("play");
/** The home page has the layout of a phone, by itself or in game mode. */
export const compact = () => root.classList.contains("compact");
