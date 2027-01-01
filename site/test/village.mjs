// The rules of the village (specs/2027-01-01-village-logic.md), with the real soul. Run after `gleam build` in site/live:
//   node site/test/village.mjs
import assert from "node:assert/strict";
import { TRUSTS } from "../assets/game/journal.js";
import { APPLE_TREE, BRAMBLES, THORNS } from "../assets/places.js";
import { fearOf } from "../assets/village/fear.js";
import { luck } from "../assets/village/luck.js";
import { past } from "../assets/village/past.js";
import * as rules from "../assets/village/rules.js";
import { dryFor, forecast } from "../assets/village/sky.js";
import * as soul from "../live/build/dev/javascript/viva_live/viva_live.mjs";

const ok = (what) => console.log(`ok  ${what}`);

// The same words give the same luck, and another subject gives another.
const draw = (...subject) => Array.from({ length: 5 }, luck(...subject));
assert.deepEqual(draw(1, "rain", 2), draw(1, "rain", 2));
assert.notDeepEqual(draw(1, "rain", 2), draw(1, "rain", 3));
assert.notDeepEqual(draw(1, "rain", 2), draw(2, "rain", 2));
ok("luck comes from the seed and the subject");

for (let seed = 1; seed <= 500; seed++) {
  const sky = forecast(seed);
  for (const place of [THORNS, BRAMBLES]) {
    let dry = 0;
    for (const [i, [from, to]] of sky[place].entries()) {
      const [least, most] = i ? rules.DRY : rules.FIRST_RAIN;
      assert(from - dry >= least && from - dry <= most, `village ${seed}: ${from - dry} s without rain`);
      assert(to - from >= rules.RAIN[0] && to - from <= rules.RAIN[1], `village ${seed}: it rains for ${to - from} s`);
      assert(to <= rules.LAST_RAIN);
      assert.equal(dryFor(sky[place], from - 1), 1);
      assert.equal(dryFor(sky[place], from), 0);
      assert.equal(dryFor(sky[place], to - 1), 0);
      assert(dryFor(sky[place], to) > 0);
      dry = to;
    }
    assert.equal(dryFor(sky[place], dry), Number.POSITIVE_INFINITY);
  }
}
ok("the rain keeps its times in 500 villages");

// The calm that is missing is the soul's own count: one second before the end she does not trust yet.
for (let family = 0; family < rules.FAMILIES; family++) {
  let world = past(soul, 1, family);
  const { place, left } = fearOf(soul, world);
  assert.equal(place, rules.fearsThorns(family) ? THORNS : BRAMBLES);
  assert(left >= rules.FEAR[0] && left <= rules.FEAR[1], `a fear of ${left} s`);
  assert.equal(soul.look(world).life, rules.isHeir(family) ? 2 : 1);
  assert.equal(soul.look(world).place, APPLE_TREE);
  if (family > 2) continue; // an heir, an old one and another: the count is the same for the rest
  const trust = () => soul.look(world).trust;
  world = soul.carry(world, place);
  for (let s = 0; s < left - 1; s++) world = soul.second(soul.feed(world), true, true);
  assert.equal(fearOf(soul, world).left, 1);
  assert(trust() < TRUSTS);
  world = soul.second(world, true, true);
  assert.equal(fearOf(soul, world), null);
  assert(trust() >= TRUSTS);
}
ok("the missing calm is what the soul needs to trust again, to the second");
