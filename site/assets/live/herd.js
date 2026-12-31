// The page's side of crowd-worker.js: one question at a time, and answers about an older crowd are ignored.
export function herd(answer, fail) {
  const worker = new Worker(new URL("./crowd-worker.js", import.meta.url), { type: "module" });
  let round = 0;
  let waiting = false;
  const ask = (message) => {
    waiting = true;
    worker.postMessage({ round, ...message });
  };
  worker.onmessage = ({ data }) => {
    if (data.round !== round) return;
    waiting = false;
    if (data.error) fail(new Error(data.error));
    else answer(data);
  };
  worker.onerror = (event) => fail(new Error(event.message || "The worker did not start"));
  return {
    plant(plan) {
      round++;
      ask({ plant: plan });
    },
    /** Returns whether the question was asked: not while another one waits. */
    live(seconds) {
      if (waiting) return false;
      ask({ seconds });
      return true;
    },
  };
}
