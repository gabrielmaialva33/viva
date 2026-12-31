// What the kernel says about each soul, by position. The words are in site/kernel/kernel.mjs.
export const VALUE = { place: 0, pleasure: 1, dead: 9, event: 10 };
export const EVENT = { hurt: 1, died: 4, reborn: 5 };
/** The places from left to right: apple tree, flowers, brambles, thorns. */
export const ORDER = [1, 0, 3, 2];
/** The last two hurt often, unless the world was swapped. */
export const risky = (place, swapped) => place >= 2 !== swapped;
