// engine.mjs in other JavaScript engines, headless: node test/runtimes.mjs [name=program ...]
//   chrome=/opt/google/chrome/chrome firefox=/usr/bin/firefox jsc=/usr/lib/webkit2gtk-4.1/jsc
// jsc is the shell of JavaScriptCore, the engine of Safari, but not Safari itself. Without arguments, those three, where they exist.
import { spawn } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("..", import.meta.url));
const wasm = "target/wasm32-unknown-unknown/release/viva_kernel.wasm";
const known = { chrome: "/opt/google/chrome/chrome", firefox: "/usr/bin/firefox", jsc: "/usr/lib/webkit2gtk-4.1/jsc" };
const patience = 90_000;

// The page also loads the kernel as the site does, by streaming.
const page = `<!doctype html><script type="module">
  const text = (path) => fetch(path).then((r) => r.text());
  let result;
  try {
    const { check } = await import("/test/engine.mjs");
    const { load } = await import("/kernel.mjs");
    const module = await WebAssembly.compileStreaming(fetch("/${wasm}"));
    const { engine } = await load("/${wasm}");
    result = { engine, ...check(module, await text("/test/math.txt"), await text("/test/lives.txt")) };
  } catch (error) {
    result = { wrong: [String(error)] };
  }
  await fetch("/result", { method: "POST", body: JSON.stringify({ ...result, agent: navigator.userAgent }) });
</script>`;

const shell = `
  import { check } from "${root}test/engine.mjs";
  const module = new WebAssembly.Module(readFile("${root}${wasm}", "binary"));
  print(JSON.stringify(check(module, readFile("${root}test/math.txt"), readFile("${root}test/lives.txt"))));
`;

function start(program, args) {
  const child = spawn(program, args, { stdio: ["ignore", "pipe", "pipe"], detached: true });
  let out = "",
    errors = "";
  child.stdout.on("data", (data) => (out += data));
  child.stderr.on("data", (data) => (errors += data));
  const end = new Promise((resolve, reject) => {
    child.on("error", reject);
    child.on("close", (code) => resolve({ code, out, errors }));
  });
  const stop = () => {
    try {
      process.kill(-child.pid);
    } catch {} // it already ended
  };
  return { end, stop };
}

const late = () =>
  new Promise((_, reject) => setTimeout(reject, patience, Error(`no answer in ${patience / 1000} s`)).unref());

async function browser(name, program) {
  const profile = await mkdtemp(join(tmpdir(), `viva-${name}-`));
  let answer;
  const result = new Promise((resolve) => (answer = resolve));
  const types = { mjs: "text/javascript", wasm: "application/wasm", txt: "text/plain" };
  const server = createServer(async (request, response) => {
    if (request.method === "POST") {
      let body = "";
      for await (const part of request) body += part;
      response.end();
      return answer(JSON.parse(body));
    }
    if (request.url === "/") return response.writeHead(200, { "Content-Type": "text/html" }).end(page);
    const type = types[request.url.split(".").pop()];
    const file = await readFile(join(root, request.url)).catch(() => null);
    response.writeHead(file && type ? 200 : 404, { "Content-Type": type ?? "text/plain" }).end(file);
  });
  await new Promise((ready) => server.listen(0, "127.0.0.1", ready));
  const url = `http://127.0.0.1:${server.address().port}/`;
  const child = start(
    program,
    name === "firefox"
      ? ["--headless", "--no-remote", "--profile", profile, url]
      : ["--headless=new", "--no-first-run", `--user-data-dir=${profile}`, url],
  );
  const early = child.end.then(({ code, errors }) =>
    Promise.reject(Error(`it ended with ${code}: ${errors.slice(-500)}`)),
  );
  try {
    return await Promise.race([result, early, late()]);
  } finally {
    child.stop();
    server.close();
    server.closeAllConnections();
    await child.end.catch(() => {});
    await rm(profile, { recursive: true, force: true, maxRetries: 5 });
  }
}

async function javascriptcore(program) {
  const child = start(program, ["-m", "-e", shell]);
  try {
    const { code, out, errors } = await Promise.race([child.end, late()]);
    if (code !== 0) throw Error(`it ended with ${code}: ${errors}${out}`);
    return JSON.parse(out);
  } finally {
    child.stop();
  }
}

const asked = process.argv.slice(2).map((arg) => arg.split(/=(.*)/s).slice(0, 2));
const chosen = asked.length ? asked : Object.entries(known).filter(([, program]) => existsSync(program));
for (const name of Object.keys(known)) {
  if (!chosen.some(([other]) => other === name)) console.warn(`${name}: SKIPPED, not tested`);
}
if (!chosen.length) throw Error("no engine found, name one: chrome=/path/to/it");
await Promise.all(
  chosen.map(async ([name, program = known[name]]) => {
    try {
      const {
        wrong,
        vectors,
        runs,
        agent = "",
      } = await (name === "jsc" ? javascriptcore(program) : browser(name, program));
      if (wrong.length) throw Error(wrong.join("\n  "));
      console.log(`${name}: ${vectors} lines of exp and log and ${runs} lives exact. ${agent}`);
    } catch (error) {
      console.error(`${name}: ${error.message}`);
      process.exitCode = 1;
    }
  }),
);
