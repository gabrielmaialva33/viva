// Who is called what, without the words: a name is a place in the list of names.js, `line`, and a number. Who arrives
// brings a new line. Who is born in it takes the next number, as kings do, and no number ever comes back.

/** How many names there are of each kind: those of the village, those of its heirs, and the others. */
export const KINDS = [12, 12, 67];

/** The line that a life had before the lines were kept. */
export function oldLine(family, life) {
  const [first, heirs, others] = KINDS;
  if (life <= 2 && family < first) return (life - 1) * first + family;
  return first + heirs + ((family + (life - 1) * 29) % others);
}

const linesOf = (dwellers) => dwellers.flatMap((d) => d.names ?? []);
/** The next name of a line. The first one has the number 1, and it is not said. */
export const nextName = (dwellers, line) => ({
  line,
  n: linesOf(dwellers).reduce((most, name) => (name.line === line ? Math.max(most, name.n) : most), 0) + 1,
});
/** The name of who comes from far: the first line that nobody had. */
export function newName(dwellers) {
  const had = new Set(linesOf(dwellers).map((name) => name.line));
  let line = 0;
  while (had.has(line)) line += 1;
  return { line, n: 1 };
}
/** Those of a new valley, and of one that was saved before the lines, keep the names that they had. */
export function withNames(dwellers) {
  if (dwellers.every((d) => d.names)) return dwellers;
  const old = (d) => Array.from({ length: d.life }, (_, i) => ({ line: oldLine(d.family, i + 1), n: 1 }));
  return dwellers.map((d) => (d.names ? d : { ...d, names: old(d) }));
}
