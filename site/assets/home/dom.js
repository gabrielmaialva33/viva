// The few ways this page touches the document. Only what changed is written, so a quiet second costs no layout.
export const $ = (id) => document.getElementById(id);

export const put = (id, sentence) => {
  if ($(id).textContent !== sentence) $(id).textContent = sentence;
};
export const size = (id, name, percentage) => {
  const value = `${percentage.toFixed(1)}%`;
  if ($(id).style.getPropertyValue(name) !== value) $(id).style.setProperty(name, value);
};
export const setPressed = (button, on) => {
  if (button.getAttribute("aria-pressed") !== String(on)) button.setAttribute("aria-pressed", String(on));
};
