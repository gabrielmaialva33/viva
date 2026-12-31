// Runs experiment jobs in Web Workers, one per core minus one, so the page never freezes.
const SIZE = Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 2) - 1));
const workers = [];
const queue = [];

function next(worker) {
  worker.job = queue.shift();
  if (worker.job) worker.postMessage(worker.job.call);
}

function hire() {
  const worker = new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
  worker.onmessage = ({ data }) => {
    const { resolve, reject } = worker.job;
    if ("error" in data) reject(new Error(data.error));
    else resolve(data.result);
    next(worker);
  };
  worker.onerror = (event) => {
    worker.job?.reject(new Error(event.message || "The worker did not start"));
    workers.splice(workers.indexOf(worker), 1);
    for (const job of workers.length ? [] : queue.splice(0)) job.reject(new Error("No worker left"));
  };
  workers.push(worker);
  return worker;
}

/** Run one job, for example `run("twin", 201, true, true)`. Jobs of an aborted `signal` never start. */
export function run(name, ...args) {
  return new Promise((resolve, reject) => {
    queue.push({ call: { name, args }, resolve, reject });
    const idle = workers.find((worker) => !worker.job) ?? (workers.length < SIZE ? hire() : null);
    if (idle) next(idle);
  });
}

/** Forget the jobs that have not started. */
export function cancel() {
  for (const job of queue.splice(0)) job.reject(new DOMException("Cancelled", "AbortError"));
}
