// How a dweller feels now, in one word for the page to put in a sentence. It only reads the soul, and no rule depends on
// it. A mood moves a little every second, so each one is easier to keep than to begin: without that, words would flicker.

/** Each mood with what begins it and what keeps it, and the first one that fits is the answer. "even" is the rest. */
const MOODS = [
  ["remembers", ({ dread }) => dread > 0.06, ({ dread }) => dread > 0.01],
  ["low", ({ pleasure }) => pleasure < -0.15, ({ pleasure }) => pleasure < 0],
  ["fine", ({ pleasure }) => pleasure > 0.35, ({ pleasure }) => pleasure > 0.15],
];
const BODY = { sleeping: "asleep", foraging: "hungry" };

/** "asleep", "hungry" (looking for food), "remembers" (the blows), "low", "fine" or "even". `was`: the last answer. */
export function mood(body, was) {
  if (body.dead) return "dead";
  const felt = MOODS.find(([name, begins, keeps]) => (name === was ? keeps : begins)(body));
  return BODY[body.activity] ?? felt?.[0] ?? "even";
}
