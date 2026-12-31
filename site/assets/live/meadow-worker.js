// Lives a large field away from the page. Each "advance" answers with the state of everyone and the time it took.
import { load } from "../kernel.mjs";

const ready = load(new URL("../kernel.wasm", import.meta.url));
let field;

onmessage = async ({ data }) => {
  try {
    const kernel = await ready;
    if (data.plant) {
      field?.free();
      field = kernel.field({ ...data.plant, memory: true, body: true, resonance: true, cusp: true, healing: true, placeBlind: false, harmChance: 0.05, swapped: false, legacy: 32, rebirth: true });
    }
    const began = performance.now();
    if (data.seconds) field.advance(data.seconds);
    const view = field.view.slice();
    postMessage({ round: data.round, view, stride: field.stride, seconds: data.seconds, took: performance.now() - began }, [view.buffer]);
  } catch (error) {
    postMessage({ error: String(error?.message ?? error) });
  }
};
