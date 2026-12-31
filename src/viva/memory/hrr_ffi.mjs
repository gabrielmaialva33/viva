export const sqrt = Math.sqrt;

// Box-Muller; 1 - random() keeps the logarithm finite.
export function random_gaussian() {
  return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
}
