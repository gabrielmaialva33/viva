// What a death by the hand of the god leaves in who saw it, and what mends it. It is a memory of a deed with a name in it, as
// faith is, and never a feeling: fear belongs to the kernel, and only calm heals it. valley.js calls these at a few places,
// marked "scars". `d.scar` is { deep, many, family, life, told, mended }: how many they saw die and who was the last one (none
// of it for who was only hurt), if it was told by who lived before, and the last season when a kind hand mended it.
import { FAITH, FORGETS, FORGIVES, HEARD, MENDS, SCARS, THIN, TOLD } from "./rules.js";

/** How deep it is: 0 for nothing, up to FAITH. */
export const depth = (d) => d.scar?.deep ?? 0;
/** They saw it, or it happened to them. `victim`: who died, or nothing when they were the one who was hurt. */
export function scarred(d, what, victim) {
  const { mended, ...was } = d.scar ?? {};
  const own = was.told ? {} : was; // now they know it with their own eyes
  const dead = victim && { many: (own.many ?? 0) + 1, family: victim.family, life: victim.life };
  d.scar = { ...own, ...dead, deep: Math.min(FAITH, depth(d) + SCARS[what]), mended };
}
/** The most that they can think of the god while they keep it. */
export const most = (d) => (d.scar ? Math.min(FAITH, FORGIVES - d.scar.deep) : FAITH);
/** What a season takes from what they think. Nothing bad is forgotten while the scar under it is as deep. */
export function fading(d, fades) {
  const faith = d.faith ?? 0;
  if (!d.scar || faith >= 0) return faith * (fades - 1);
  return Math.max(0, Math.min(faith * (fades - 1), -d.scar.deep - faith));
}
/** What the others say moves who saw it only down: they know better. */
export const hears = (d, by) => (d.scar && !d.scar.told ? Math.min(0, by) : by);
/** A season passed. */
export function fades(d) {
  if (d.scar) shallower(d, d.scar.deep * FORGETS);
}
/** A kind hand, once a season. Is it forgiven now? Then it gives what was forgiven. */
export function mends(d, turn) {
  const { scar } = d;
  if (!scar || scar.mended === turn) return null;
  d.scar = { ...scar, mended: turn };
  shallower(d, MENDS);
  return d.scar ? null : scar;
}
function shallower(d, by) {
  const deep = d.scar.deep - by;
  d.scar = deep < THIN ? undefined : { ...d.scar, deep };
}
/** What a child, or the next life, is told of it: less, and it is not their own. */
export function told({ scar }) {
  const deep = (scar?.deep ?? 0) * TOLD;
  return deep < HEARD ? undefined : { ...scar, deep, told: true, mended: undefined };
}
/** In how many seasons of a kind hand it is forgiven, at most: the time that passes helps too. */
export function left(d) {
  let many = 0;
  for (let deep = depth(d); deep >= THIN; deep -= MENDS) many += 1;
  return many;
}
