// The only door between the page and her. Everything here changes the world around her (an apple, the storms, where she
// is) and nothing reaches her mood, memory, healing or inheritance. What the page reads is frozen.
// Her life is the seed plus what was done and when, so `replay` lives it again without the page.

/** What a visitor can do. `hurt` belongs to "Experiment"; the game never does it. */
const DEEDS = {
  feed: (soul, life) => {
    life.world = soul.feed(life.world);
  },
  carry: (soul, life, place) => {
    life.world = soul.carry(life.world, place);
  },
  stay: (_soul, life, on) => {
    life.stay = on;
  },
  calm: (_soul, life, on) => {
    life.calm = on;
  },
  hurt: (soul, life) => {
    life.world = soul.hurt(life.world);
  },
  next: (soul, life) => {
    life.world = soul.next_life(life.world);
  },
};

export function begin(soul, seed) {
  const life = { world: soul.new$(seed), stay: false, calm: false };
  const deeds = [];
  let lived = 0;
  let view = Object.freeze(soul.look(life.world));
  const read = () => (view = Object.freeze(soul.look(life.world)));
  return {
    get view() {
      return view;
    },
    get stay() {
      return life.stay;
    },
    get calm() {
      return life.calm;
    },
    /** The world itself, for tests to compare. The page has no use for it. */
    get world() {
      return life.world;
    },
    /** One simulated second. */
    second() {
      life.world = soul.second(life.world, life.stay, life.calm);
      lived += 1;
      return read();
    },
    act(deed, value) {
      DEEDS[deed](soul, life, value);
      deeds.push([lived, deed, value]);
      return read();
    },
    /** Enough to live all of this again. */
    record: () => ({ seed, seconds: lived, deeds: deeds.map((deed) => [...deed]) }),
  };
}

export function replay(soul, { seed, seconds, deeds }) {
  const life = begin(soul, seed);
  let next = 0;
  for (let second = 0; second <= seconds; second++) {
    while (next < deeds.length && deeds[next][0] === second) life.act(deeds[next][1], deeds[next++][2]);
    if (second < seconds) life.second();
  }
  return life;
}
