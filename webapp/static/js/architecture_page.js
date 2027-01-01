// The page "Architecture": the blocks of the program and the way of the data,
// with the values of the running simulation.

import { ArchitectureDrawing } from "./architecture_drawing.js";
import { ANSWER_TEXTS, ARROW_TEXTS, BLOCK_TEXTS, FLOW_TEXTS, LAYERS, STEP_TEXTS } from "./architecture_texts.js";
import { stepValues } from "./architecture_values.js";
import { element, update } from "./format.js";

const unique = (list) => [...new Set(list)];
const ends = (arrows) => arrows.flatMap((arrow) => arrow.split(">"));

export class ArchitecturePage {
  constructor({ config }) {
    this.config = config;
    this.flows = config.architecture.flows;
    this.blocks = config.architecture.blocks;
    this.subject = { kind: "all" }; // or { kind: "flow", flow, step } or { kind: "block", block }
    this.drawing = new ArchitectureDrawing({ config, onBlock: (block) => this.choose({ kind: "block", block }) });

    this.choices = [["all", "Whole architecture"], ...Object.entries(FLOW_TEXTS).map(([id, flow]) => [id, flow.name])]
      .map(([id, name]) => element("button", {
        type: "button", "data-id": id,
        onclick: () => this.choose(id === "all" ? { kind: "all" } : { kind: "flow", flow: id, step: 0 }, true),
      }, name));
    this.side = element("div", { class: "explanation" });
    this.values = element("div", { class: "values" });
    this.content = [
      element("h1", {}, "Architecture"),
      element("p", { class: "intro" },
        "One Python program with the layers of O-RAN. An AI model only proposes. The Safety Guard tests each proposal on a copy of the network, and only an approved action changes a gNB."),
      element("section", { class: "block architecture" },
        element("header", {}, element("div", { class: "choices", role: "group", "aria-label": "What the drawing shows" }, ...this.choices)),
        element("div", { class: "drawing-and-explanation" }, this.drawing.root, this.side),
        element("p", { class: "remark" },
          "A1 and E2 are Python calls inside one program. They keep the roles of O-RAN, but they are not the real protocols. In the O-RAN standard the Non-RT RIC is a part of the SMO; here the two are drawn apart.")),
    ];
    this.choose(this.subject);
  }

  open(root) {
    root.replaceChildren(...this.content);
    this.drawing.place();
  }

  draw(day, selected) {
    Object.assign(this, { day, selected });
    this.drawing.draw(day);
    this.drawValues();
  }

  // -------------------------------------------------------------- what is shown

  /** wholeFlow = first show the complete way of the data, arrow after arrow. */
  choose(subject, wholeFlow = false) {
    this.subject = subject;
    const shown = subject.kind === "flow" ? subject.flow : subject.kind;
    for (const button of this.choices) button.setAttribute("aria-pressed", String(button.dataset.id === shown));

    if (subject.kind === "flow") this.showStep(subject, wholeFlow);
    else if (subject.kind === "block") this.showBlock(subject.block);
    else this.showAll();
    this.drawValues();
  }

  showAll() {
    this.drawing.show({});
    this.side.replaceChildren(
      element("h2", {}, "Four layers"),
      element("dl", { class: "facts-list" }, ...LAYERS.flatMap(([, name, text]) => [element("dt", {}, name), element("dd", {}, text)]),
        element("dt", {}, "State Manager"), element("dd", {}, "Gives the same network state to the four apps.")),
      element("p", {}, "Choose a flow over the drawing to follow the data step by step, or click a block to read what it does."));
  }

  showStep({ flow, step: index }, wholeFlow) {
    const steps = this.flows[flow];
    const step = steps[index];
    const arrows = unique(steps.flatMap((s) => s.arrows));
    this.drawing.show({
      part: { arrows, blocks: unique([...ends(arrows), ...steps.map((s) => s.block)]) },
      now: { arrows: step.arrows, blocks: unique([...ends(step.arrows), step.block]) },
      moving: wholeFlow ? arrows : step.arrows,
    });

    const go = (to) => () => this.choose({ kind: "flow", flow, step: to });
    const button = (text, to) => element("button", { type: "button", disabled: !steps[to], onclick: go(to) }, text);
    const { title, text } = STEP_TEXTS[`${flow}.${step.id}`];
    const again = document.activeElement?.closest?.("[data-move]")?.dataset.move;
    const previous = button("Previous", index - 1);
    const next = button("Next", index + 1);
    previous.dataset.move = "previous";
    next.dataset.move = "next";
    this.side.replaceChildren(
      element("header", {}, element("h2", {}, `${FLOW_TEXTS[flow].name}, step ${index + 1} of ${steps.length}`),
        element("div", { class: "buttons" }, previous, next)),
      element("ol", { class: "steps" }, ...steps.map((s, i) => element("li", {}, element("button", {
        type: "button", "aria-current": i === index ? "step" : null, onclick: go(i),
      }, STEP_TEXTS[`${flow}.${s.id}`].title)))),
      element("div", { class: "step" },
        element("h3", {}, title), element("p", {}, text(this.config)), this.values,
        element("p", {}, `${FLOW_TEXTS[flow].more}: `, element("a", { href: `#${FLOW_TEXTS[flow].page}` }, `page ${this.pageName(flow)}`))));
    // The buttons are new, so a keyboard user gets the same button back
    if (again) (again === "next" ? [next, previous] : [previous, next]).find((b) => !b.disabled)?.focus();
  }

  pageName(flow) {
    return { energy: "Energy saving", healing: "Self-healing", intents: "Intents", policies: "Policies" }[FLOW_TEXTS[flow].page];
  }

  showBlock(block) {
    const all = unique(Object.values(this.flows).flat().flatMap((step) => step.arrows));
    const arrows = all.filter((arrow) => arrow.split(">").includes(block));
    this.drawing.show({ part: { arrows, blocks: ends(arrows) }, now: { arrows, blocks: [block] }, moving: [] });

    const { name, layer, file } = this.blocks[block];
    const { does, real } = BLOCK_TEXTS[block];
    // end = 0: the block is at the beginning of the arrow, 1: at its point
    const at = (end, texts) => arrows.filter((arrow) => texts[arrow] && arrow.split(">")[end] === block).map((arrow) =>
      element("li", {}, `${this.blocks[arrow.split(">")[1 - end]].name}: ${texts[arrow]}`));
    const row = (title, ...content) => [element("dt", {}, title), element("dd", {}, ...content)];
    const list = (items) => (items.length ? element("ul", {}, ...items) : "nothing");
    this.side.replaceChildren(
      element("h2", {}, name),
      element("p", {}, does(this.config)),
      element("dl", { class: "facts-list" },
        ...row("Layer", LAYERS.find(([id]) => id === layer)?.[1] ?? "Between the layers"),
        ...row("Receives from", list([...at(1, ARROW_TEXTS), ...at(0, ANSWER_TEXTS)])),
        ...row("Sends to", list([...at(0, ARROW_TEXTS), ...at(1, ANSWER_TEXTS)])),
        ...row("Real network", real),
        ...row("File", element("code", {}, file))));
  }

  /** The values of the step. They follow the simulation. */
  drawValues() {
    if (this.subject.kind !== "flow") return;
    if (!this.day?.now) {
      update(this.values, element("p", { class: "when" }, "The values come when the simulation is ready."));
      return;
    }
    const { flow, step } = this.subject;
    const { when, rows, empty } = stepValues(flow, this.flows[flow][step].id, this.day, this.selected);
    if (empty) update(this.values, element("p", { class: "when" }, empty));
    else if (!rows.length) update(this.values);
    else {
      update(this.values, element("p", { class: "when" }, when),
        element("dl", { class: "pairs" }, ...rows.flatMap(([name, value]) => [element("dt", {}, name), element("dd", {}, value)])));
    }
  }
}
