// A valley that a player has now must open with the rules of tomorrow, whole. The files in saves/ were written by the
// published code of each version of the rules, from seed 52 played with care, after the years in their names (the souls as memory.js writes
// them). Never write them again: node --test site/test/saves.mjs (after `gleam build` in site/live).
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { brotliDecompressSync } from "node:zlib";
import { write } from "../assets/valley/memory.js";
import { VERSION, YEAR } from "../assets/valley/rules.js";
import { chronicle, societyOf } from "../assets/valley/society.js";
import { begin, people, renew } from "../assets/valley/valley.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";
import { opened } from "../valley/keep.js";
import { naming } from "../valley/names.js";

const SEED = 52;
const kept = (version, year) =>
  JSON.parse(
    brotliDecompressSync(readFileSync(new URL(`saves/valley-${version}-year-${year}.json.br`, import.meta.url))),
  );

/** The classes of a soul by name, as the page has them: those of a few that lived through everything. */
function shapes() {
  const found = {};
  const seen = new Set();
  for (let seed = 1; seed < 4; seed++) {
    let world = soul.new$(seed);
    for (let i = 1; i < 2400; i++) {
      world = soul.second(world, true, i % 900 > 300);
      if (i % 200 === 0) world = [soul.comfort, soul.scare, soul.hurt, soul.feed][(i / 200) % 4](world);
      if (i === 1600 || soul.look(world).dead) world = soul.next_life(world);
      if (i % 50 === 0) seen.add(world);
    }
  }
  for (const thing of seen) {
    if (!Array.isArray(thing)) found[thing.constructor.name] = thing.constructor;
    for (const v of Object.values(thing)) if (v && typeof v === "object") seen.add(v);
  }
  return found;
}
const SHAPES = shapes();

/** What a player would miss. */
function belongings(state) {
  const name = naming(SEED, () => state);
  return {
    now: state.now,
    dew: state.seeds,
    people: people(state).map((d) => ({
      name: name(d.family, d.life),
      life: d.life,
      home: d.home,
      state: d.state,
      fears: d.fears,
      faith: d.faith,
      ties: d.ties,
      names: d.names,
      genes: d.genes,
      has: d.has,
      ends: d.ends,
      soul: write(d.world, SHAPES).length,
    })),
    things: state.things,
    fires: state.fires,
    marks: state.marks,
    deeds: state.deeds,
    years: state.years,
    flower: [state.bloom, state.golden, state.goldens, state.fruit, state.bread],
    society: societyOf(state),
    culture: state.culture,
  };
}

for (const [version, year] of [
  [9, 1],
  [9, 3],
  [10, 3],
])
  test(`a valley of the rules ${version}, after year ${year}, opens whole and lives another year`, () => {
    assert.ok(VERSION > version);
    const copy = kept(version, year);
    assert.equal(copy.version, version);
    // What the file says, before anything of today has touched it.
    const before = structuredClone({ ...copy.mine, dwellers: copy.mine.dwellers.map(({ world: _, ...d }) => d) });
    const { mine } = opened({ ...copy, alone: copy.mine }, SEED, SHAPES, renew);
    const { dwellers, ...rest } = mine;
    const { dwellers: old, ...same } = before;
    assert.deepEqual(rest, { ...rest, ...same }, "nothing of the valley changed");
    for (const [i, d] of old.entries()) {
      const { world: _, ...now } = dwellers[i];
      assert.deepEqual(now, { ...now, ...d }, "nothing of anyone changed");
    }
    const m = begin(soul, SEED, { start: mine });
    assert.deepEqual(belongings(m.state), belongings(mine));
    assert.equal(mine.now, year * YEAR);
    const many = people(mine).length;
    assert.ok(many >= 16);
    for (let i = 0; i < YEAR; i++) m.second();
    assert.equal(m.state.now, (year + 1) * YEAR);
    assert.ok(people(m.state).length > many / 2, "the valley goes on");
    // What was lived goes on, and the new things begin from nothing.
    const first = chronicle({ state: mine }).filter((e) => e.what === "age");
    for (const e of first) assert.ok(chronicle(m).some((o) => o.n === e.n));
  });
