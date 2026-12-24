// Starts an example in a canvas.
//
//   import { start } from "./vge.js";
//   await start("triangle", { canvas, args: ["--width", "800"], log: console.log });
//
// `args` are the command line arguments of the desktop version. Without
// `optionalFeatures` the GPU can do as little as WebGPU guarantees, which is close
// to many phones: no optional features, and buffers of at most 128 MB in a shader.

// Used by some examples, optional in WebGPU.
const FEATURES = [
  "float32-filterable",
  "float32-blendable",
  "bgra8unorm-storage",
  "clip-distances",
];

async function requestDevice(optional) {
  if (!window.isSecureContext) {
    throw new Error("WebGPU needs https:// (or localhost)");
  }
  if (!navigator.gpu) throw new Error("This browser has no WebGPU");
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error("No WebGPU adapter found");
  // The defaults are small, take what the GPU has.
  const requiredLimits = {};
  for (const name in optional ? adapter.limits : {}) {
    const value = adapter.limits[name];
    if (typeof value === "number") requiredLimits[name] = value;
  }
  return adapter.requestDevice({
    requiredFeatures: optional ? FEATURES.filter((f) => adapter.features.has(f)) : [],
    requiredLimits,
  });
}

/** Resolves when the example runs. The result has the number of errors so far. */
export async function start(
  example,
  { canvas, args = [], log = console.log, error = console.error, base = ".", optionalFeatures = true }
) {
  const device = await requestDevice(optionalFeatures);
  const state = { errors: 0, device };
  const report = (message) => {
    state.errors++;
    error(message);
  };
  device.addEventListener("uncapturederror", (e) => report(e.error.message));
  device.lost.then((info) => report(`WebGPU device lost: ${info.message}`));

  const url = new URL(`${base}/${example}.js`, import.meta.url);
  const { default: create } = await import(url);
  const program = await create({
    canvas,
    preinitializedWebGPUDevice: device,
    print: log,
    printErr: report,
    onAbort: (reason) => report(`Aborted: ${reason}`),
  });
  program.callMain(args);
  return state;
}
