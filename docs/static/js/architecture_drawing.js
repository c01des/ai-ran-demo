// The drawing of the page Architecture: HTML blocks in a grid, and the arrows between them
// in one SVG behind the blocks. The arrows are calculated from the positions of the blocks,
// so the drawing fits a wide window and a phone.

import { ANSWER_TEXTS, BLOCK_TEXTS, LAYERS } from "./architecture_texts.js";
import { element, svg } from "./format.js";

const TIP = 7;            // length of an arrow head
const SECONDS_PER_ARROW = 0.45;

/** Points of each arrow. b = positions of the blocks, lane = free lines between them. */
const ROUTES = {
  "simulator>state": (b) => [[b.state.cx, b.simulator.top], [b.state.cx, b.state.bottom]],
  "state>energy_rapp": (b) => [[b.state.right, b.energy_rapp.cy], [b.energy_rapp.left, b.energy_rapp.cy]],
  "state>healing_rapp": (b, lane) => [[b.state.right, lane.rapps], [b.healing_rapp.cx, lane.rapps], [b.healing_rapp.cx, b.healing_rapp.top]],
  "energy_rapp>a1": (b) => [[b.energy_rapp.cx, b.energy_rapp.bottom], [b.energy_rapp.cx, b.a1.top]],
  "healing_rapp>a1": (b) => [[b.healing_rapp.cx, b.healing_rapp.bottom], [b.healing_rapp.cx, b.a1.top]],
  "a1>energy_xapp": (b) => [[b.energy_xapp.cx, b.a1.bottom], [b.energy_xapp.cx, b.energy_xapp.top]],
  "a1>healing_xapp": (b) => [[b.healing_xapp.cx, b.a1.bottom], [b.healing_xapp.cx, b.healing_xapp.top]],
  "state>energy_xapp": (b) => [[b.state.right, b.energy_xapp.cy], [b.energy_xapp.left, b.energy_xapp.cy]],
  "state>healing_xapp": (b, lane) => {
    const x = b.healing_xapp.left + 0.2 * b.healing_xapp.width;
    return [[b.state.right, lane.xapps], [x, lane.xapps], [x, b.healing_xapp.top]];
  },
  "energy_xapp>guard": (b) => [[b.energy_xapp.right, b.guard.cy], [b.guard.left, b.guard.cy]],
  "healing_xapp>guard": (b) => [[b.healing_xapp.left, b.guard.cy], [b.guard.right, b.guard.cy]],
  "simulator>guard": (b, lane) => {
    const x = b.guard.left + 0.35 * b.guard.width;
    return [[lane.right, b.simulator.top], [lane.right, lane.copy], [x, lane.copy], [x, b.guard.bottom]];
  },
  "energy_xapp>e2": (b) => [[b.energy_xapp.cx, b.energy_xapp.bottom], [b.energy_xapp.cx, b.e2.top]],
  "healing_xapp>e2": (b) => [[b.healing_xapp.cx, b.healing_xapp.bottom], [b.healing_xapp.cx, b.e2.top]],
  "e2>simulator": (b) => [[b.e2.cx, b.e2.bottom], [b.e2.cx, b.simulator.top]],
  "dashboard>parser": (b) => [[b.dashboard.right, b.parser.cy], [b.parser.left, b.parser.cy]],
  "parser>validator": (b) => [[b.parser.right, b.parser.cy], [b.validator.left, b.parser.cy]],
  "validator>guard": (b, lane) => {
    const x = b.guard.left + 0.65 * b.guard.width;
    return [[b.validator.right, b.validator.cy], [lane.right, b.validator.cy], [lane.right, lane.limits], [x, lane.limits], [x, b.guard.bottom]];
  },
  "dashboard>a1": (b, lane) => {
    const from = b.dashboard.right - 0.15 * b.dashboard.width;
    return [[from, b.dashboard.bottom], [from, lane.request], [lane.middle, lane.request], [lane.middle, b.a1.top]];
  },
};

/** Short names beside some arrows: text, arrow, position. A phone has no room for them. */
const NAMES = [
  ["A1 policy", "energy_rapp>a1", (b) => [b.energy_rapp.cx + 7, (b.energy_rapp.bottom + b.a1.top) / 2 + 4]],
  ["A1 policy", "healing_rapp>a1", (b) => [b.healing_rapp.cx + 7, (b.healing_rapp.bottom + b.a1.top) / 2 + 4]],
  ["request", "dashboard>a1", (b, lane) => [lane.middle + 7, b.energy_rapp.cy + 4]],
  ["limits", "validator>guard", (b, lane) => [b.guard.right + 4, lane.limits - 6]],
  ["copy", "simulator>guard", (b, lane) => [b.guard.right + 4, lane.copy - 6]],
  ["E2 action", "energy_xapp>e2", (b) => [b.energy_xapp.cx + 7, (b.energy_xapp.bottom + b.e2.top) / 2 + 4]],
];

export class ArchitectureDrawing {
  constructor({ config, onBlock }) {
    const { blocks, flows } = config.architecture;
    this.sites = config.gnbs.map((gnb) => element("span", { class: "site" }, String(gnb.id)));
    this.blocks = Object.fromEntries(Object.entries(blocks).map(([id, { name }]) => [id, element("button", {
      type: "button", class: `part ${id}`, "aria-pressed": "false", onclick: () => onBlock(id),
    }, element("b", {}, name), id === "simulator"
      ? element("span", { class: "sites" }, ...this.sites)
      : element("span", {}, BLOCK_TEXTS[id].note))]));

    const ids = new Set(Object.values(flows).flat().flatMap((step) => step.arrows));
    this.arrows = Object.fromEntries([...ids].map((id) => {
      const arrow = { line: svg("path", { class: "line", pathLength: 1 }), tips: [svg("path", { class: "tip" })] };
      if (ANSWER_TEXTS[id]) arrow.tips.push(svg("path", { class: "tip" }));
      arrow.root = svg("g", {}, arrow.line, ...arrow.tips);
      return [id, arrow];
    }));
    this.names = NAMES.map(([text]) => svg("text", {}, text));
    this.plot = svg("svg", { class: "arrows", "aria-hidden": "true" },
      ...Object.values(this.arrows).map((arrow) => arrow.root), ...this.names);

    const band = ([id, name]) => element("p", { class: `band ${id}` }, name);
    this.root = element("div", { class: "drawing", role: "group", "aria-label": "Blocks of the program" },
      ...LAYERS.filter(([id]) => id !== "ran").map(band), this.plot, ...Object.values(this.blocks));
  }

  /** Calculate the arrows again if the size changed. */
  place() {
    const { clientWidth: width, clientHeight: height } = this.root;
    if (!width || (width === this.width && height === this.height)) return;
    Object.assign(this, { width, height });
    this.plot.setAttribute("width", width);
    this.plot.setAttribute("height", height);
    const b = Object.fromEntries(Object.entries(this.blocks).map(([id, node]) => {
      const { offsetLeft: left, offsetTop: top, offsetWidth: w, offsetHeight: h } = node;
      return [id, { left, top, width: w, right: left + w, bottom: top + h, cx: left + w / 2, cy: top + h / 2 }];
    }));
    const between = (top, bottom, part) => top + part * (bottom - top);
    const lane = {
      right: (b.validator.right + width) / 2,
      middle: (b.dashboard.right + b.parser.left) / 2,
      request: b.dashboard.bottom + 10,
      rapps: b.energy_rapp.top - 13,
      xapps: b.energy_xapp.top - 13,
      limits: between(b.guard.bottom, b.e2.top, 0.4),
      copy: between(b.guard.bottom, b.e2.top, 0.75),
    };
    for (const [id, { line, tips }] of Object.entries(this.arrows)) {
      const points = ROUTES[id](b, lane);
      const ends = [...points];
      ends[ends.length - 1] = shorter(points.at(-2), points.at(-1)); // the head covers the end
      if (tips[1]) ends[0] = shorter(points[1], points[0]);
      line.setAttribute("d", `M${ends.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join("L")}`);
      tip(tips[0], points.at(-2), points.at(-1));
      if (tips[1]) tip(tips[1], points[1], points[0]);
    }
    NAMES.forEach(([, , position], i) => {
      const [x, y] = position(b, lane);
      this.names[i].setAttribute("x", x);
      this.names[i].setAttribute("y", y);
    });
  }

  /**
   * part = arrows and blocks that belong to the subject, now = those of the present step.
   * moving = these arrows are drawn one after the other, in the direction of the data.
   */
  show({ part = null, now = { arrows: [], blocks: [] }, moving = [] }) {
    const state = (kind, id) => (now[kind].includes(id) ? "now" : !part ? "" : part[kind].includes(id) ? "used" : "unused");
    for (const [id, node] of Object.entries(this.blocks)) {
      node.className = `part ${id} ${state("blocks", id)}`;
      node.setAttribute("aria-pressed", String(now.blocks.includes(id)));
    }
    for (const [id, { root, line, tips }] of Object.entries(this.arrows)) {
      const order = moving.indexOf(id);
      root.setAttribute("class", `${state("arrows", id)}${order < 0 ? "" : " moving"}`);
      line.style.animationDelay = `${Math.max(order, 0) * SECONDS_PER_ARROW}s`;
      for (const node of tips) node.style.animationDelay = `${(Math.max(order, 0) + 1) * SECONDS_PER_ARROW}s`;
    }
    NAMES.forEach(([, arrow], i) => this.names[i].setAttribute("class", state("arrows", arrow)));
    // The arrows of the subject lie over the others. Adding them again also restarts the movement
    const shown = [...new Set([...(part?.arrows ?? []), ...now.arrows])];
    this.plot.append(...shown.map((id) => this.arrows[id].root), ...this.names);
  }

  /** The six gNBs have the colour of their present mode. */
  draw(day) {
    this.place();
    day?.now?.cells.forEach((cell, i) => {
      this.sites[i].className = `site mode ${cell.mode}`;
      this.sites[i].title = `gNB ${cell.id}: ${day.modeName(cell.mode)}`;
    });
  }
}

/** The second point, a little nearer to the first one. */
function shorter([x1, y1], [x2, y2]) {
  const part = (TIP - 1) / Math.hypot(x2 - x1, y2 - y1);
  return [x2 + part * (x1 - x2), y2 + part * (y1 - y2)];
}

/** The head of an arrow that comes from one point and ends at the other. */
function tip(node, [x1, y1], [x2, y2]) {
  const angle = (Math.atan2(y2 - y1, x2 - x1) * 180) / Math.PI;
  node.setAttribute("d", `M0 0L${-TIP} ${-TIP / 2}V${TIP / 2}Z`);
  node.setAttribute("transform", `translate(${x2} ${y2}) rotate(${angle})`);
}
