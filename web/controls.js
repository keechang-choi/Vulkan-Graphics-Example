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
.vge-controls.closed .vge-side, .vge-controls.closed .pause { display: none; }
`;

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
  pad(left, "move", MOVE);
  pad(right, "look", LOOK);

  const top = make("div", "vge-top", root);
  button(top, ["⏯", "KeyP", "pause", "pause"]);
  const toggle = make("button", "", top);
  toggle.textContent = "⌨";
  toggle.title = "Show or hide the buttons";
  toggle.tabIndex = -1;
  toggle.addEventListener("mousedown", (event) => event.preventDefault());
  toggle.onclick = () => root.classList.toggle("closed");
  return root;
}
