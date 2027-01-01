// Luck that a seed decides. Each subject has its own stream, so nothing the player does can change anyone's luck.

/** A stream of numbers from 0 to 1, for a subject: luck(seed, "rain", 2). The same words give the same numbers. */
export function luck(...subject) {
  let state = 2166136261;
  for (const letter of subject.join(" ")) state = Math.imul(state ^ letter.charCodeAt(0), 16777619);
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let mixed = Math.imul(state ^ (state >>> 15), 1 | state);
    mixed = (mixed + Math.imul(mixed ^ (mixed >>> 7), 61 | mixed)) ^ mixed;
    return ((mixed ^ (mixed >>> 14)) >>> 0) / 4294967296;
  };
}

/** A whole number from `least` to `most`, both included. */
export const between = ([least, most], roll) => least + Math.floor(roll() * (most - least + 1));

/** The same things in another order. */
export function shuffled(things, roll) {
  const left = [...things];
  return things.map(() => left.splice(between([0, left.length - 1], roll), 1)[0]);
}
