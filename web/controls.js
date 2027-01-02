// Buttons for the keys of the examples, and scenes to choose from.
//
//   import { addControls, SCENES } from "./controls.js";
//   addControls("cloth", canvas);  // the canvas must have a positioned parent
//
// The buttons send key events, so the examples do not know about them.

const preset = (names) => names.map((name) => [name, `--preset ${name}`]);

/** [name, arguments] for each example that has more than one scene. */
export const SCENES = {
  triangle: [["GLSL shaders", ""], ["Slang shaders", "--shaders slang"]],
  cloth: [
    ["GLSL shaders", ""], ["Slang shaders", "--shaders slang"],
    ["stiffer", "--substep-rate 480"],
    ["slow motion", "--time-scale 0.25"],
  ],
  particle: preset([
    "default", "orbit", "rosette", "euler-drift", "burst",
    "yin-yang", "apple", "fox", "fox-trail", "ship",
  ]),
  paint_splatter: [
    ...preset([
      "default", "ribbon", "rosette", "lissajous",
      "filled-box", "overflow", "crown",
    ]),
    ["move it yourself", "--control keyboard"],
  ],
  pbd: [
    ["all", ""],
    ["1 ball", "--only 1"],
    ["2 many balls", "--only 2"],
    ["3 pendulum", "--only 3"],
    ["4 rigid links", "--only 4"],
    ["5 compound pendulum", "--only 5"],
    ["6 soft bodies", "--only 6"],
    ["7 rigid circles", "--only 7"],
  ],
  pbr: [
    ["helmets", ""],
    ["spheres", "--spheres 1"],
    ["textured spheres", "--spheres 1 --material 1"],
    ["helmets, image based light", "--ibl 1"],
    ["textured spheres, image based light", "--spheres 1 --material 1 --ibl 1"],
  ],
  soap_bubble: [
    ["helmet", ""],
    ["sphere", "--model sphere"],
  ],
  portals: [
    ["walk through", "--step 6"],
    ["1 stencil", "--step 1"],
    ["2 mirror", "--step 2"],
    ["3 window", "--step 3"],
    ["4 portal", "--step 4"],
    ["5 mirrors in mirrors", "--step 5"],
    ["mirrors facing each other", "--step 6 --facing mirrors"],
    ["portals facing each other", "--step 6 --facing portals"],
  ],
  oit: [
    ["4 linked lists (exact)", "--step 4"],
    ["1 not sorted | exact", "--step 1 --show 2"],
    ["2 objects sorted | exact", "--step 2 --show 2"],
    ["3 depth peeling, 2 layers | exact", "--step 3 --layers 2 --show 2"],
    ["5 weighted | exact", "--step 5 --show 2"],
    ["6 moments | exact", "--step 6 --show 2"],
    ["7 stochastic | exact", "--step 7 --show 2"],
    ["7 stochastic, waits", "--step 7 --paused --time 2"],
    ["layers per pixel", "--step 4 --count"],
    ["smoke: weighted | exact", "--scene smoke --step 5 --show 2"],
    ["smoke: 8 layers are too few", "--scene smoke --step 3 --compare 5 --show 2"],
    ["hair: sorted | exact", "--scene hair --step 2 --show 2"],
    ["hair: moments | exact", "--scene hair --step 6 --show 2"],
  ],
  gaussian_splatting: [
    ["5 sorted by the GPU", "--step 5"],
    ["1 centers", "--step 1"],
    ["2 solid ellipses", "--step 2"],
    ["3 not sorted | sorted", "--step 3 --compare 5 --show 2"],
    ["6 stochastic | sorted", "--step 6 --compare 5 --show 2"],
    ["12 bits of the depth | 28", "--step 5 --sort-bits 12 --compare 4 --show 2"],
    ["small ones", "--step 5 --scale 0.4"],
    ["gold ball, turning", "--scene ball --orbit 30"],
    ["gold ball without harmonics", "--scene ball --orbit 30 --degree 0"],
  ],
  antialiasing: [
    ["1 none | 64 samples", "--step 1 --show 2 --lens 0.35 0.45"],
    ["2 SSAA | 64 samples", "--step 2 --show 2 --lens 0.35 0.45"],
    ["3 MSAA | 64 samples", "--step 3 --show 2 --lens 0.35 0.45"],
    ["3 MSAA: what it sees", "--step 3 --show-edges"],
    ["4 alpha to coverage: hair", "--step 4 --lens 0.7 0.65"],
    ["4 the same, random samples", "--step 4 --random-mask --lens 0.7 0.65"],
    ["5 FXAA | MSAA", "--step 5 --compare 3 --show 2 --lens 0.35 0.45"],
    ["5 FXAA: edges", "--step 5 --show-edges"],
    ["6 SMAA | FXAA", "--step 6 --compare 5 --show 2 --lens 0.35 0.45"],
    ["7 TAA, moving camera", "--step 7 --sway"],
    ["7 TAA without motion vectors", "--step 7 --sway --motion 0"],
    ["7 TAA without clamping", "--step 7 --sway --clamp 0"],
    ["8 filtered in the shader | MSAA", "--step 8 --compare 3 --show 2 --lens 0.2 0.52"],
  ],
  sky: [
    ["the weather goes on", ""],
    ["sunset", "--preset mixed --time 17.6 --sun-speed 0.6"],
    ["sunrise", "--preset fair --time 5.4 --yaw 180 --sun-speed 0.6"],
    ["halo and sundogs", "--preset halo --time 16.6 --wander 0 --sun-speed 0.2"],
    ["rainbow", "--preset storm --time 17.6 --yaw 180 --fov 90 --cloud-time 44000 --wander 0 --sun-speed 0.2 --cloud-speed 5"],
    ["lens clouds", "--preset lens --time 17 --wander 0 --sun-speed 0.4"],
    ["airplane and its trail", "--preset wisps --show plane"],
    ["hole in the clouds", "--preset mackerel --show hole --time 14 --yaw 0 --pitch 42 --cloud-time 9000 --wander 0 --sun-speed 0.2"],
    ["fog in the valleys", "--preset clear --time 5.9 --wander 0 --sun-speed 0.4"],
    ["whole sky in a circle", "--dome"],
    ...["clear", "wisps", "mackerel", "overcast", "rain", "breaking", "storm"]
      .map((name) => [name, `--preset ${name} --wander 0`]),
  ],
  fur: [
    ["fox", "--step 7"],
    ["1 shells", "--step 1"],
    ["2 shaded shells", "--step 2"],
    ["3 strands", "--step 3"],
    ["8 grows and falls out", "--step 8"],
    ...preset([
      "running-fox", "neon-runner", "fluffy-fox", "poodle-fox", "ringlet-fox",
      "wavy-fox", "shaggy-fox", "matted-fox", "swirl-fox", "sheep", "afro",
      "candy-wool", "gold-fox", "gold-ringlets", "copper-curls", "steel-wool",
      "iron-hedgehog", "glass-urchin", "amber-shell", "neon-anemone",
      "oil-helmet", "own-helmet", "own-ship", "mohawk-helmet", "hairy-ship",
      "plastic-brush", "flower-hills", "grass-hills", "wheat-field",
      "reed-valley", "alpine", "hairy-planet",
    ]),
  ],
};

// [sign, KeyboardEvent.code, meaning], null leaves a gap
const MOVE = [
  ["⤓", "KeyQ", "down"], ["▲", "KeyW", "forward"], ["⤒", "KeyE", "up"],
  ["◀", "KeyA", "left"], ["▼", "KeyS", "back"], ["▶", "KeyD", "right"],
];
const LOOK = [
  null, ["▲", "ArrowUp", "up"], null,
  ["◀", "ArrowLeft", "left"], ["▼", "ArrowDown", "down"], ["▶", "ArrowRight", "right"],
];
const SPOID = [
  ["⤒", "KeyU", "higher"], ["▲", "KeyI", "forward"], ["⤓", "KeyO", "lower"],
  ["◀", "KeyJ", "left"], ["▼", "KeyK", "back"], ["▶", "KeyL", "right"],
  ["drop", "Space", "drop paint", "wide"],
];

// What a touch does, in the examples that read the mouse: [text, title] for the
// left, right and middle button.
const MOUSE = {
  fur: [
    ["L comb", "left button: comb the fur, or what the user interface says"],
    ["R blow", "right button: blow like a hair dryer"],
    ["M trim", "middle button: cut the fur"],
  ],
  particle: [
    ["L attract", "left button: attract the particles (model scenes)"],
    ["R repel", "right button: push the particles away (model scenes)"],
    ["M return", "middle button: back to the start (model scenes)"],
  ],
  sky: [
    ["L look", "left button: look around"],
    ["R name", "right button: names the cloud or the light at that place"],
    ["M faster", "middle button: time runs faster while held"],
  ],
  cloth: [["L grab", "left button"], ["R", "right button"], ["M", "middle button"]],
  pbd: [["L grab", "left button"], ["R", "right button"], ["M", "middle button"]],
};
const MOUSE_BUTTONS = [0, 2, 1];  // MouseEvent.button of these

const STYLE = `
.vge-controls, .vge-controls * { box-sizing: border-box; user-select: none;
  -webkit-user-select: none; -webkit-touch-callout: none; touch-action: none; }
.vge-controls { position: absolute; inset: 0; pointer-events: none;
  font: 13px system-ui; color: #fff; --size: clamp(34px, 11vmin, 48px); }
.vge-controls button { pointer-events: auto; border: 1px solid #fff5;
  border-radius: 8px; background: #0006; color: inherit; font: inherit;
  min-width: var(--size); height: var(--size); padding: 0; cursor: pointer; }
.vge-controls button.down { background: #2a7fffcc; }
.vge-side { position: absolute; bottom: 8px; display: grid; gap: 8px; }
.vge-side.left { left: 8px; } .vge-side.right { right: 8px; }
.vge-pad { display: grid; grid-template-columns: repeat(3, var(--size)); gap: 4px; }
.vge-pad > span { grid-column: 1 / -1; text-align: center; opacity: .8;
  text-shadow: 0 0 3px #000; }
.vge-pad > .wide { grid-column: 1 / -1; }
.vge-top { position: absolute; top: 8px; right: 8px; display: flex; gap: 4px; }
.vge-mouse { position: absolute; top: calc(var(--size) + 14px); right: 8px;
  display: flex; }
.vge-controls .vge-mouse button { padding: 0 8px; border-radius: 0; }
.vge-controls .vge-mouse button:first-child { border-radius: 8px 0 0 8px; }
.vge-controls .vge-mouse button:last-child { border-radius: 0 8px 8px 0; }
.vge-controls button[aria-checked="true"] { background: #2a7fffcc; }
.vge-controls.closed .vge-side, .vge-controls.closed .pause,
.vge-controls.closed .vge-mouse { display: none; }
`;

/**
 * Makes touches, and the left button of a mouse, act as the button that
 * `chosen` returns. GLFW itself takes every touch as the left button.
 */
function remapMouse(canvas, chosen) {
  let held = null;  // { button, touch, last } while pressed
  const send = (type, { clientX, clientY }) => {
    const buttons = type === "mouseup" ? 0 : held.button === 2 ? 2 : 4;
    canvas.dispatchEvent(new MouseEvent(type, {
      bubbles: true, cancelable: true, view: window, clientX, clientY,
      button: type === "mousemove" ? 0 : held.button, buttons,
    }));
    held.last = { clientX, clientY };
  };
  const take = (event) => {
    event.preventDefault();
    event.stopImmediatePropagation();
  };
  const press = (at, touch) => {
    held = { button: chosen(), touch };
    canvas.focus({ preventScroll: true });
    send("mousemove", at);  // the position is that of the last touch
    send("mousedown", at);
  };
  const release = (at) => {
    send("mouseup", at);
    held = null;
  };

  const options = { capture: true, passive: false };
  canvas.addEventListener("touchstart", (event) => {
    if (held) return take(event);  // one finger at a time, like GLFW
    // A finger that GLFW already follows stays with it.
    if (chosen() === 0 || event.touches.length > 1) return;
    take(event);
    press(event.changedTouches[0], event.changedTouches[0].identifier);
  }, options);
  for (const type of ["touchmove", "touchend", "touchcancel"]) {
    canvas.addEventListener(type, (event) => {
      if (!held) return;
      take(event);
      const touch = [...event.changedTouches].find((t) => t.identifier === held.touch);
      if (!touch) return;
      type === "touchmove" ? send("mousemove", touch) : release(touch);
    }, options);
  }
  canvas.addEventListener("mousedown", (event) => {
    if (!event.isTrusted || event.button !== 0 || chosen() === 0 || held) return;
    take(event);
    press(event);
  }, options);
  window.addEventListener("mouseup", (event) => {
    if (!event.isTrusted || event.button !== 0 || !held || held.touch !== undefined) return;
    take(event);
    release(event);
  }, options);
  window.addEventListener("blur", () => held && release(held.last));
  canvas.addEventListener("contextmenu", (event) => event.preventDefault());
}

export function addControls(example, canvas) {
  const make = (tag, className, parent) => {
    const element = document.createElement(tag);
    element.className = className;
    parent.append(element);
    return element;
  };
  const root = make("div", "vge-controls", canvas.parentElement);
  make("style", "", root).textContent = STYLE;
  canvas.style.touchAction = "none";

  // GLFW listens on the document and would take these touches as the mouse.
  for (const type of ["touchstart", "touchmove", "touchend", "touchcancel"]) {
    root.addEventListener(type, (event) => event.stopPropagation());
  }
  root.addEventListener("contextmenu", (event) => event.preventDefault());

  const button = (parent, [sign, code, title, className = ""]) => {
    const element = make("button", className, parent);
    element.textContent = sign;
    element.title = `${title} (${code.replace("Key", "")})`;
    element.setAttribute("aria-label", title);
    element.tabIndex = -1;
    const send = (type) => {
      element.classList.toggle("down", type === "keydown");
      const key = code.startsWith("Key") ? code[3].toLowerCase()
        : code === "Space" ? " " : code;
      document.dispatchEvent(new KeyboardEvent(type, { code, key, bubbles: true }));
    };
    let pressed = false;
    const release = () => {
      if (pressed) send("keyup");
      pressed = false;
    };
    element.addEventListener("pointerdown", (event) => {
      event.preventDefault();
      if (pressed || event.button !== 0) return;
      // Stays pressed when the finger slides off the button.
      element.setPointerCapture(event.pointerId);
      canvas.focus({ preventScroll: true });
      pressed = true;
      send("keydown");
    });
    // The button would take the focus, and with it the keyboard.
    element.addEventListener("mousedown", (event) => event.preventDefault());
    for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
      element.addEventListener(type, release);
    }
    window.addEventListener("blur", release);
    return element;
  };
  const pad = (parent, title, keys) => {
    const element = make("div", "vge-pad", parent);
    make("span", "", element).textContent = title;
    for (const key of keys) key ? button(element, key) : make("i", "", element);
  };

  const left = make("div", "vge-side left", root);
  const right = make("div", "vge-side right", root);
  if (example === "paint_splatter") pad(right, "spoid (keyboard mode)", SPOID);
  if (example !== "sky") pad(left, "move", MOVE);
  pad(right, "look", LOOK);

  const top = make("div", "vge-top", root);
  button(top, ["⏯", "KeyP", "pause", "pause"]);
  const toggle = make("button", "", top);
  toggle.textContent = "⌨";
  toggle.title = "Show or hide the buttons";
  toggle.tabIndex = -1;
  toggle.addEventListener("mousedown", (event) => event.preventDefault());
  toggle.onclick = () => root.classList.toggle("closed");

  if (MOUSE[example]) {
    let chosen = 0;
    const group = make("div", "vge-mouse", root);
    group.setAttribute("role", "radiogroup");
    group.setAttribute("aria-label", "mouse button of a touch");
    const radios = MOUSE[example].map(([text, title], i) => {
      const radio = make("button", "", group);
      radio.textContent = text;
      radio.title = title;
      radio.setAttribute("role", "radio");
      radio.tabIndex = -1;
      radio.addEventListener("mousedown", (event) => event.preventDefault());
      radio.onclick = () => choose(i);
      return radio;
    });
    const choose = (i) => {
      chosen = MOUSE_BUTTONS[i];
      radios.forEach((radio, j) => radio.setAttribute("aria-checked", i === j));
    };
    choose(0);
    remapMouse(canvas, () => chosen);
  }
  return root;
}
