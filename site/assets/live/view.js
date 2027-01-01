import { hostile } from "../places.js";

// What the kernel says about each soul, by position. The words are in site/kernel/kernel.mjs.
export const VALUE = { place: 0, pleasure: 1, dead: 9, event: 10 };
export const EVENT = { hurt: 1, died: 4, reborn: 5 };
/** A swapped world hurts in the places that used to be safe. */
export const risky = (place, swapped) => hostile(place) !== swapped;
