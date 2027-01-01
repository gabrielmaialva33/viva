import { oldLine } from "../assets/valley/lines.js";
import { luck, shuffled } from "../assets/village/luck.js";

const NAMES = ["VIVA", "Tito", "Lia", "Bento", "Nina", "Otto", "Cora", "Davi", "Iara", "Ravi", "Maya", "Gil"];
const HEIRS = ["Luz", "Theo", "Ana", "Caio", "Mel", "Noel", "Rosa", "Ivo", "Jade", "Raul", "Dora", "Leo"];
/** For who comes later. It is a prime number of names, so that close families and lives of an old valley get different ones. */
const MORE =
  `Alba Alice Ari Aruna Aurora Beto Bia Brisa Cacau Cauã Célia Chico Clara Cléo Dalva Dani Davina Dinho Duda Edu Elis
Elza Enzo Eva Fabi Flora Gael Guto Hugo Igor Inês Isa Jaci Joca Juca Julia Kauê Lara Lélia Lino Lis Lola Luan Luca Lua
Malu Manu Mara Nara Nico Nilo Olga Oli Pilar Quim Rita Rui Sol Teca Téo Tom Uirá Vera Vito Yara Zeca Zoé`.split(/\s+/);

/** name(family, life), as in "Maya" or "Maya 2". `valley()` is the state where they live: it knows their lines. */
export function naming(seed, valley) {
  const words = [NAMES, HEIRS].map((names) => shuffled(names, luck(seed, "names", names[0])));
  const all = [...words.flat(), ...shuffled(MORE, luck(seed, "names", "more"))];
  const short = all.filter((name) => name.length <= 3);
  /** When each name has been used, who arrives has two: "Maya Lis". */
  const first = (line) => {
    const one = all[line % all.length];
    const others = short.filter((name) => name !== one);
    const round = Math.floor(line / all.length);
    return round ? `${one} ${others[(round - 1) % others.length]}` : one;
  };
  return (family, life = 1) => {
    const { line, n } = valley?.()?.dwellers[family]?.names?.[life - 1] ?? { line: oldLine(family, life), n: 1 };
    return n > 1 ? `${first(line)} ${n}` : first(line);
  };
}
/** The list has as many names as the rules think. */
export const COUNTS = [NAMES, HEIRS, MORE].map((names) => names.length);
