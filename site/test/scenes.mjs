// The great stories on the stage, and the vivas that the player goes along with.
// node --test site/test/scenes.mjs (no kernel and no browser are needed).
import assert from "node:assert/strict";
import { test } from "node:test";
import { turns } from "../valley/chronicle.js";
import { cast, centre, places, sides } from "../valley/crowd.js";
import { admit, children, happened, MOST, perils } from "../valley/follow.js";
import { create, GREAT, greatest, kind, RESTS, rested, says, TAKES, WAITS, worth } from "../valley/scenes.js";

const name = (family, life) => `V${family}.${life}`;
const feast = { n: 5, what: "feast", many: 41 };
const murder = { n: 6, what: "murder", family: 1, life: 1, with: 2, withLife: 3, cause: "theft", x: 4, y: 4 };

test("only a crowd is a feast, and who the player follows makes a story greater", () => {
  assert.ok(worth(feast) > 0);
  assert.equal(worth({ ...feast, many: 5 }), 0);
  assert.equal(worth({ what: "quarrel", family: 1, life: 1 }), 0);
  assert.equal(kind({ ...murder, revenge: true }), "revenge");
  assert.ok(worth({ ...murder, revenge: true }) > worth(murder));
  assert.ok(worth(murder, (family, life) => family === 2 && life === 3) > worth(feast));
  assert.equal(
    worth(murder, (family, life) => family === 2 && life === 2),
    worth(murder),
    "another life is someone else",
  );
});

test("they are rare, and the greatest comes first", () => {
  const past = [{ at: 0, kind: "feast" }];
  assert.ok(!rested(murder, 7, past, RESTS.great + 1), "a small one waits longer");
  assert.ok(rested(murder, 7, past, RESTS.small + 1));
  assert.ok(rested({ what: "exile" }, GREAT.exile, past, RESTS.great + 1));
  assert.ok(!rested(feast, 9, past, RESTS.small + 1), "the same kind waits most of all");
  const waiting = [7, 9, 6].map((w) => ({ e: {}, worth: w, since: 0 }));
  assert.equal(greatest(waiting).worth, 9);
  assert.equal(greatest([]), null);
});

test("the line says only what the rules have proven", () => {
  assert.equal(says(feast, name), "Festa para você: 41 vivas cantam.");
  // That it is a revenge is not said: who the dead one had killed is.
  const line = says({ ...murder, revenge: true }, name, { family: 7, life: 1 });
  assert.equal(line, "V1.1 mata V2.3, que já matou V7.1.");
  assert.doesNotMatch(says({ ...murder, revenge: true }, name), /vingança/);
  for (const what of ["offering", "exile", "pushed", "pardon", "murmur"])
    assert.match(says({ what, family: 1, life: 1, many: 12, go: 7, stay: 2, cause: "poor" }, name), /\.$/, what);
});

/** A page that is only what the director touches. */
function page() {
  const classes = () => ({ add() {}, remove() {}, toggle() {} });
  const element = () => ({ classList: classes(), append() {}, addEventListener() {}, querySelector: () => ({}) });
  Object.assign(globalThis, {
    window: globalThis,
    innerWidth: 1000,
    innerHeight: 800,
    addEventListener() {},
    removeEventListener() {},
    document: { createElement: element, head: element(), body: element() },
  });
}
function director(more = {}) {
  page();
  const cam = Object.freeze({ x: 10, y: 20, zoom: 2 });
  const calls = [];
  const stage = {
    project: (x, y) => ({ x, y }),
    whereIs: () => ({ x: 50, y: 50 }),
    plays: (e) => calls.push(e.what) && { x: 30, y: 30 },
    rests: () => calls.push("rests"),
  };
  const all = {
    canvas: { width: 1000, height: 800 },
    still: false,
    name,
    stage: () => stage,
    cam,
    reading: () => ({}),
  };
  const scenes = create({ ...all, map: { home: { x: 1, y: 1 } }, on: () => true, follows: () => false, ...more });
  const valley = { state: { told: 5, facts: [], dwellers: [] } };
  const tell = (...facts) => {
    const told = facts.at(-1).n + 1;
    valley.state = { ...valley.state, told, facts };
  };
  return { scenes, valley, tell, calls };
}

test("it waits for a free hand, and not for ever", () => {
  const { scenes, valley, tell } = director();
  scenes.see(valley, 0, () => true);
  tell(feast);
  scenes.see(valley, 1000, () => false);
  assert.equal(scenes.on, false, "the hand is busy");
  scenes.see(valley, 1000 + WAITS.crowd - 1, () => true);
  assert.equal(scenes.on, true, "and now it is free");

  const late = director();
  late.scenes.see(late.valley, 0, () => true);
  late.tell(feast);
  late.scenes.see(late.valley, 1000, () => false);
  late.scenes.see(late.valley, 1000 + WAITS.crowd + 1, () => true);
  assert.equal(late.scenes.on, false, "what is over is not played");
});

test("the camera goes and comes back by itself, and the next one waits", () => {
  const { scenes, valley, tell, calls } = director();
  const shot = { view: { x: 0, y: 0 }, zoom: 2, chosen: 4 };
  scenes.see(valley, 0, () => true);
  tell(feast);
  scenes.see(valley, 1000, () => true);
  // The camera of the player is frozen here: to write on it would throw.
  assert.notDeepEqual(scenes.frame(shot, 1000 + TAKES.goes + 10), shot);
  const over = 1000 + TAKES.goes + TAKES.stays + TAKES.back + 1;
  assert.equal(scenes.frame(shot, over), shot);
  assert.equal(scenes.on, false);
  assert.deepEqual(calls, ["feast", "rests"]);
  tell(feast, { ...murder, n: 6 });
  scenes.see(valley, over + 1000, () => true);
  assert.equal(scenes.on, false, "not two in a row");
});

test("who does not want them has none, and a valley that is opened does not play its past", () => {
  const off = director({ on: () => false });
  off.scenes.see(off.valley, 0, () => true);
  off.tell(feast);
  off.scenes.see(off.valley, 1000, () => true);
  assert.equal(off.scenes.on, false);
  const old = director();
  old.tell(feast);
  old.scenes.see(old.valley, 0, () => true);
  assert.equal(old.scenes.on, false);
  // The page has a new valley behind the first window, and then the player goes on with the one that was kept.
  const kept = director();
  kept.scenes.see(kept.valley, 0, () => true);
  kept.tell(feast);
  kept.scenes.forget();
  kept.scenes.see(kept.valley, 1000, () => true);
  assert.equal(kept.scenes.on, false);
});

const one = (family, more = {}) => ({ family, life: 1, state: "home", comes: 0, ...more });

test("in the crowd of a feast is who loves the god, and around who goes away the friends and the others", () => {
  const dwellers = [one(0, { faith: 0.9 }), one(1, { faith: -0.9 }), one(2, { faith: 0.6 }), one(3, { faith: 0.7 })];
  const came = cast(feast, { dwellers, now: 0 }, (d) => d.family !== 3);
  assert.deepEqual(
    came.map((d) => d.family),
    [0, 2],
    "and nobody who cannot come",
  );
  const e = { what: "exile", family: 9, life: 1 };
  const tie = (worth, life = 1) => ({ ties: [{ who: 9, life, worth }] });
  const minds = sides({ dwellers: [one(0, tie(99)), one(1, tie(-99)), one(2, tie(99, 2)), one(3)] }, e);
  assert.deepEqual(
    [...minds],
    [
      [0, 1],
      [1, -1],
    ],
  );
});

test("nobody stands behind a house, and the way out stays open", () => {
  const bare = (x) => x > 0;
  for (const what of ["feast", "murmur", "exile"]) {
    const free = places(what, bare);
    assert.ok(free.length > 4, what);
    assert.ok(
      free.every(([x]) => x > 0),
      what,
    );
  }
  const right = places("exile", () => true, 0).filter(([x, y]) => x > 30 && Math.abs(y) < 5);
  assert.equal(right.length, 0);
  // Who is sent away stands behind a house: the ring goes to where they are seen.
  const [x] = centre("exile", (x) => x > 40);
  assert.ok(x > 50, String(x));
});

test("three, each one once, and only who lives", () => {
  const state = { dwellers: [one(0), one(1, { life: 2 }), one(2, { state: "dead" }), one(3), one(4)] };
  assert.deepEqual(
    admit(
      [
        [0, 1],
        [0, 1],
        [1, 1],
        [2, 1],
        [3, 1],
        [4, 1],
      ],
      state,
    ),
    [
      [0, 1],
      [3, 1],
      [4, 1],
    ],
  );
  assert.equal(
    admit(
      [
        [0, 1],
        [1, 2],
        [3, 1],
        [4, 1],
      ],
      state,
    ).length,
    MOST,
  );
  for (const bad of [undefined, null, "x", [1], [["0", 1]], [[0]], [{}]]) assert.deepEqual(admit(bad, state), []);
});

test("after a life comes the next one of the same soul, then the children", () => {
  const dwellers = [
    one(0, { life: 3 }),
    one(1, { parent: 0, parentLife: 2, comes: 5 }),
    one(2, { parent: 7, parentLife: 1, otherParent: { who: 0, life: 2 }, comes: 9 }),
    one(3, { parent: 0, parentLife: 1 }),
    one(4, { parent: 0, parentLife: 2, comes: 20, life: 2 }),
    one(5, { parent: 0, parentLife: 2, state: "dead" }),
  ];
  assert.deepEqual(children({ dwellers }, [0, 2]), [
    [0, 3],
    [2, 1],
    [1, 1],
    [4, 2],
  ]);
  assert.deepEqual(children({ dwellers }, [3, 1]), []);
});

test("news of them: danger, hunger, a child and a death among many", () => {
  const d = one(0);
  const hunter = one(1, { state: "seeking", aim: { what: "kill", who: 0, life: 1 } });
  const state = { dwellers: [d, hunter], crows: [{ prey: 0, gone: null }] };
  const keys = (view, s = state) => perils(s, d, view, name).map(([key]) => key);
  assert.deepEqual(keys({ satiety: 0.1 }), ["crow", "hunt", "hunger"]);
  assert.deepEqual(keys({ satiety: 0.9 }, { dwellers: [d], crows: [] }), []);
  const has = (family, life) => family === 0 && life === 1;
  const bud = { n: 1, what: "bud", family: 8, life: 1, parent: 0, parentLife: 1 };
  assert.deepEqual(happened([bud], has, name), { text: "V8.1 brotou de V0.1.", family: 8 });
  assert.equal(happened([{ ...bud, parentLife: 2 }], has, name), null);
  const lost = (family) => ({ n: 2, what: "lost", family, life: 1, cause: "eaten", left: 0 });
  assert.match(happened([lost(3), lost(0)], has, name).text, /V0\.1/);
});

test("a theft that was seen, the word of the valley and who comes back are on the stage", () => {
  const theft = { what: "theft", family: 1, life: 1, with: 2, withLife: 3, cause: "hunger", many: 2, seen: true };
  assert.ok(worth(theft) > 0);
  for (const less of [{ seen: false }, { many: 0 }, { cause: "more" }]) assert.equal(worth({ ...theft, ...less }), 0);
  assert.equal(says(theft, name), "V1.1 rouba o orvalho de V2.3, e alguém vê.");
  const word = { what: "word", family: 1, life: 1, with: 2, withLife: 3, go: 7, stay: 2, says: "go" };
  assert.ok(worth(word) > worth(feast), "it is greater than a feast");
  assert.equal(worth({ what: "word", family: 1, life: 1, says: "go", old: true }), 0, "what was said before is known");
  assert.equal(says(word, name), "O vale dá a palavra: quem rouba vai embora. 7 contra 2.");
  assert.equal(says({ ...word, says: "stay", go: 2, stay: 5 }, name), "O vale dá a palavra: V1.1 fica. 5 contra 2.");
  assert.equal(says({ ...word, says: "stay", go: 2, stay: 2 }, name), "O vale dá a palavra: V1.1 fica. Deu empate.");
  const back = { what: "called", family: 4, life: 2, before: 1 };
  assert.ok(worth(back) > worth(feast));
  assert.match(says(back, name), /^V4\.2 volta/);
});

test("a new way to share has a title, and says why it came", () => {
  assert.deepEqual(turns({ way: "band", cause: "theft" }), [
    "Tudo de todas",
    "Agora tudo vai para um monte só, porque roubaram muito.",
  ]);
  assert.deepEqual(turns({ way: "own", cause: "friends" }), [
    "Cada casa por si",
    "Agora cada casa guarda o que colhe.",
  ]);
});
