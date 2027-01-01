// Where the layout of a phone begins. CSS and HTML can't read this, so home.css, site.css, live.css and home.html repeat
// the number: change them together.
export const PHONE = "(max-width: 719px)";
export const phone = matchMedia(PHONE);
