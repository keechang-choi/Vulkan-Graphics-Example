// Runs an example of the web build in a headless Chrome or Edge and saves what
// the page shows. Exit code 1 if there was any error (also of WebGPU).
//
//   node scripts/web_shot.mjs <example> <out.png> [--config Release] [--wait ms]
//        [--size 1280x720] [--url address] [-- arguments of the example]
//        [--controls 1]  with the buttons of the page
//        [--features 0]  without optional features of WebGPU, like many phones
//        [--click x,y] [--drag x0,y0,x1,y1] [--hold key]
//        [--touch x,y]   after half of the time
//
// Needs Node 22 or newer. The browser gets an empty profile of its own.

import { spawn } from "node:child_process";
import { createServer } from "node:http";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, extname, join, normalize, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const argv = process.argv.slice(2);
const split = argv.indexOf("--");
const exampleArgs = split < 0 ? [] : argv.splice(split).slice(1);
const options = { config: "Debug", wait: "2000", size: "1280x720", url: "", controls: "0", features: "1" };
const positional = [];
while (argv.length) {
  const arg = argv.shift();
  if (arg.startsWith("--")) options[arg.slice(2)] = argv.shift();
  else positional.push(arg);
}
const [example, output] = positional;
if (!output) {
  console.error("usage: node scripts/web_shot.mjs <example> <out.png> ...");
  process.exit(2);
}
const [width, height] = options.size.split("x").map(Number);

const browser = [
  process.env.VGE_BROWSER,
  "C:/Program Files/Google/Chrome/Application/chrome.exe",
  "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
  "/usr/bin/google-chrome",
  "/usr/bin/chromium",
].find((path) => path && existsSync(path));
if (!browser) throw new Error("No browser found, set VGE_BROWSER");

const root = resolve(
  dirname(fileURLToPath(import.meta.url)),
  `../build/web/bin/${options.config}`
);
const types = { ".html": "text/html", ".js": "text/javascript", ".wasm": "application/wasm" };
const server = createServer(async (request, response) => {
  const path = normalize(new URL(request.url, "http://localhost").pathname);
  try {
    const body = await readFile(join(root, path));
    response.setHeader("Content-Type", types[extname(path)] ?? "application/octet-stream");
    response.end(body);
  } catch {
    response.statusCode = path.includes("favicon") ? 204 : 404;
    response.end();
  }
});
await new Promise((done) => server.listen(0, "127.0.0.1", done));

const args = ["--width", width, "--height", height, ...exampleArgs].join(" ");
const page =
  options.url ||
  `http://localhost:${server.address().port}/index.html?` +
    new URLSearchParams({ example, args, controls: options.controls, features: options.features });

const profile = mkdtempSync(join(tmpdir(), "vge-web-"));
const chrome = spawn(browser, [
  "--headless=new",
  "--remote-debugging-port=0",
  `--user-data-dir=${profile}`,
  "--no-first-run",
  "--disable-extensions",
  "--hide-scrollbars",
  `--window-size=${width},${height}`,
  "about:blank",
]);
const problems = [];
let finished;  // called after the last frame with --frames
const lastFrame = new Promise((done) => (finished = done));
try {
  const port = await new Promise((done, failed) => {
    let text = "";
    chrome.stderr.on("data", (data) => {
      text += data;
      const found = text.match(/ws:\/\/127\.0\.0\.1:(\d+)/);
      if (found) done(found[1]);
    });
    chrome.on("exit", () => failed(new Error(`The browser ended: ${text}`)));
    setTimeout(() => failed(new Error("The browser did not start")), 20000);
  });
  const targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
  const socket = new WebSocket(
    targets.find((t) => t.type === "page").webSocketDebuggerUrl
  );
  await new Promise((done) => (socket.onopen = done));
  let id = 0;
  const pending = new Map();
  const send = (method, params = {}) =>
    new Promise((done) => {
      pending.set(++id, done);
      socket.send(JSON.stringify({ id, method, params }));
    });
  socket.onmessage = ({ data }) => {
    const message = JSON.parse(data);
    if (message.id) {
      pending.get(message.id)(message.result ?? message.error);
    } else if (message.method === "Runtime.consoleAPICalled") {
      const { type, args } = message.params;
      const text = args.map((a) => a.value ?? a.description).join(" ");
      console.log(`[${type}] ${text}`);
      if (text.startsWith("Average frame time")) finished();
      if (type === "error" || type === "warning") problems.push(text);
    } else if (message.method === "Runtime.exceptionThrown") {
      const details = message.params.exceptionDetails;
      problems.push(details.exception?.description ?? details.text);
      console.log(`[exception] ${problems.at(-1)}`);
    } else if (message.method === "Log.entryAdded") {
      const { level, text } = message.params.entry;
      console.log(`[${level}] ${text}`);
      if (level === "error") problems.push(text);
    }
  };
  await send("Runtime.enable");
  await send("Log.enable");
  await send("Emulation.setDeviceMetricsOverride", {
    width,
    height,
    deviceScaleFactor: 1,
    mobile: false,
  });
  if (options.touch) await send("Emulation.setTouchEmulationEnabled", { enabled: true });
  await send("Page.navigate", { url: page });
  // web/index.html sets window.vge when the example runs.
  const started = Date.now();
  while (!options.url && problems.length === 0) {
    const { result } = await send("Runtime.evaluate", {
      expression: "Boolean(window.vge)",
    });
    if (result?.value) break;
    if (Date.now() - started > 60000) {
      problems.push("The example did not start within a minute");
      break;
    }
    await new Promise((done) => setTimeout(done, 100));
  }
  console.log(`Started after ${Date.now() - started} ms`);
  const half = () =>
    problems.length
      ? null
      : exampleArgs.includes("--frames")
      ? Promise.race([lastFrame, new Promise((done) => setTimeout(done, 60000))])
      : new Promise((done) => setTimeout(done, Number(options.wait) / 2));
  await half();
  if (options.click) {
    const [x, y] = options.click.split(",").map(Number);
    const mouse = { x, y, button: "left", clickCount: 1 };
    await send("Input.dispatchMouseEvent", { type: "mouseMoved", x, y });
    // ImGui needs a frame for each step.
    for (const type of ["mousePressed", "mouseReleased"]) {
      await new Promise((done) => setTimeout(done, 100));
      await send("Input.dispatchMouseEvent", { type, ...mouse });
    }
  }
  if (options.drag) {
    const [x0, y0, x1, y1] = options.drag.split(",").map(Number);
    const move = (type, x, y) =>
      send("Input.dispatchMouseEvent", {
        type,
        x,
        y,
        button: "left",
        buttons: 1,
        clickCount: type === "mouseMoved" ? 0 : 1,
      });
    await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: x0, y: y0 });
    await new Promise((done) => setTimeout(done, 100));
    await move("mousePressed", x0, y0);
    for (let i = 1; i <= 20; i++) {
      await new Promise((done) => setTimeout(done, 30));
      await move("mouseMoved", x0 + ((x1 - x0) * i) / 20, y0 + ((y1 - y0) * i) / 20);
    }
    // The button stays down for the picture.
  }
  if (options.touch) {
    // A finger that stays down
    const [x, y] = options.touch.split(",").map(Number);
    await send("Input.dispatchTouchEvent", { type: "touchStart", touchPoints: [{ x, y }] });
  }
  if (options.hold) {
    const key = options.hold;
    await send("Input.dispatchKeyEvent", {
      type: "keyDown",
      key,
      code: `Key${key.toUpperCase()}`,
      windowsVirtualKeyCode: key.toUpperCase().charCodeAt(0),
    });
  }
  await half();
  const shot = await send("Page.captureScreenshot", { format: "png" });
  await mkdir(dirname(resolve(output)), { recursive: true });
  await writeFile(output, Buffer.from(shot.data, "base64"));
  console.log(`Saved ${output}`);
  // The profile can only be deleted when all processes of the browser are gone.
  const ended = new Promise((done) => chrome.once("exit", done));
  send("Browser.close");  // often ends before it answers
  await Promise.race([ended, new Promise((done) => setTimeout(done, 5000))]);
} finally {
  chrome.kill();
  server.close();
  try {
    rmSync(profile, { recursive: true, force: true, maxRetries: 20, retryDelay: 200 });
  } catch {
    // Windows may still hold a file. It is an empty profile in the temp folder.
  }
}
if (problems.length) {
  console.error(`${problems.length} problem(s)`);
  process.exit(1);
}
process.exit(0);
