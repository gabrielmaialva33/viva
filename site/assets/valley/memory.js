// A soul as text, and back. A soul is a tree of Gleam records, lists and numbers, so the text keeps the name of each
// record, and `shapes` ({ name: class }) gives it back its class. The same soul comes back, and lives the same life.

const special = (v) => {
  if (Object.is(v, -0)) return "n-0"; // as text, -0 is "0"
  return typeof v === "string" ? `s${v}` : typeof v === "number" && !Number.isFinite(v) ? `n${v}` : v;
};

export function write(root, shapes) {
  const names = new Map(Object.entries(shapes).map(([name, shape]) => [shape.prototype, name]));
  const kinds = []; // [name, ...keys]
  const known = new Map();
  const ids = new Map([[root, 0]]);
  const rows = [];
  const plain = (v) => {
    if (v === undefined) return "u";
    if (v === null || typeof v !== "object") return special(v);
    if (!ids.has(v)) ids.set(v, ids.size);
    return `r${ids.get(v)}`;
  };
  // A map gives back what is added to it while it is read, so this goes through the whole tree without recursion.
  for (const thing of ids.keys()) {
    if (Array.isArray(thing)) {
      rows.push([-1, ...Array.from(thing, plain)]);
      continue;
    }
    const name = names.get(Object.getPrototypeOf(thing));
    if (!name) throw new Error(`no shape for ${thing.constructor?.name}`);
    const keys = Object.keys(thing);
    const kind = [name, ...keys].join(" ");
    if (!known.has(kind)) {
      known.set(kind, kinds.length);
      kinds.push([name, ...keys]);
    }
    rows.push([known.get(kind), ...keys.map((key) => plain(thing[key]))]);
  }
  return JSON.stringify([kinds, rows]);
}

export function read(text, shapes) {
  const [kinds, rows] = JSON.parse(text);
  const made = rows.map(([kind]) => {
    if (kind < 0) return [];
    const shape = shapes[kinds[kind][0]];
    if (!shape) throw new Error(`no shape called ${kinds[kind][0]}`);
    return Object.create(shape.prototype);
  });
  const value = (v) => {
    if (typeof v !== "string") return v;
    if (v[0] === "r") {
      const thing = made[v.slice(1)];
      if (!thing) throw new Error(`no row ${v}`);
      return thing;
    }
    if (v[0] === "n") return Number(v.slice(1));
    return v[0] === "u" ? undefined : v.slice(1);
  };
  rows.forEach(([kind, ...values], i) => {
    if (kind < 0) made[i].push(...values.map(value));
    else
      values.forEach((v, k) => {
        const key = kinds[kind][k + 1];
        // Gleam's dictionaries change a node in place when its generation is the current one, and the count of
        // generations starts again with the page. No generation is -1, so what was saved is never changed.
        made[i][key] = key === "generation" ? -1 : value(v);
      });
  });
  return made[0];
}
