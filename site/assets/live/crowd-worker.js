// Lives one or more crowds away from the page. `plant` starts them again; `seconds` lets them live.
// Every answer has the state of everyone and what was counted since they were planted.
import { load } from "../kernel.mjs";
import { EVENT, risky, VALUE } from "./view.js";

const ready = load(new URL("../kernel.wasm", import.meta.url));
let crowds = [];

function plant(kernel, { arms, before = 0, swapped = false }) {
  for (const { field } of crowds) field.free();
  crowds = arms.map((arm) => {
    const field = kernel.field({ harmChance: 0.05, ...arm });
    if (before) {
      field.advance(before);
      field.nextLife({ swapped, legacy: arm.legacy });
    }
    return { field, swapped, lived: 0, risky: 0, deaths: 0 };
  });
}

function live(crowd, seconds) {
  const seen = new Map(); // events of the seconds before the last one
  for (let second = 1; second <= seconds; second++) {
    crowd.field.advance(1);
    const { view, stride } = crowd.field;
    for (let at = 0; at < view.length; at += stride) {
      const event = view[at + VALUE.event];
      if (event === EVENT.died || event === EVENT.reborn) crowd.deaths++;
      if (event === EVENT.hurt || event === EVENT.reborn) seen.set(at, event);
      if (view[at + VALUE.dead]) continue;
      crowd.lived++;
      crowd.risky += risky(view[at], crowd.swapped);
    }
  }
  const view = crowd.field.view.slice();
  for (const [at, event] of seen) view[at + VALUE.event] = event;
  return view;
}

self.onmessage = async ({ data }) => {
  try {
    const kernel = await ready;
    if (data.plant) plant(kernel, data.plant);
    const seconds = data.seconds ?? 0;
    const began = performance.now();
    const answer = crowds.map((crowd) => {
      const view = live(crowd, seconds);
      return { view, stride: crowd.field.stride, lived: crowd.lived, risky: crowd.risky, deaths: crowd.deaths };
    });
    postMessage(
      { round: data.round, seconds, took: performance.now() - began, crowds: answer },
      answer.map(({ view }) => view.buffer),
    );
  } catch (error) {
    postMessage({ round: data.round, error: String(error?.message ?? error) });
  }
};
