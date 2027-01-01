// What an operator can do: switch a loop, take a gNB out of service, ask for a mode.

import * as api from "./api.js";
import { duration, element } from "./format.js";

const LOOPS = {
  energy: {
    name: "Energy loop",
    on: "PPO decides every 5 minutes.",
    off: "No new decision. The guard still wakes up a gNB with too much load.",
  },
  healing: {
    name: "Healing loop",
    on: "Isolation Forest checks each gNB every 10 seconds.",
    off: "No check, so no failure is detected and no neighbour helps.",
  },
};

/** One line per loop with its state and its switch. */
export class LoopSwitches {
  constructor({ session, run }, names = Object.keys(LOOPS)) {
    this.parts = names.map((name) => {
      const part = { name, state: element("b"), text: element("span") };
      part.button = element("button", {
        type: "button",
        onclick: () => {
          const loops = session.day.now.loops;
          run(() => api.setLoops(session.id, { ...loops, [name]: !loops[name] }));
        },
      });
      part.root = element("p", { class: "loop" }, element("span", { class: "loop-name" }, LOOPS[name].name), part.state, part.button, part.text);
      return part;
    });
    this.root = element("div", { class: "loops" }, ...this.parts.map((part) => part.root));
  }

  draw(day) {
    for (const { name, state, button, text } of this.parts) {
      const on = day.now.loops[name];
      state.textContent = on ? "On" : "Off";
      button.textContent = on ? "Switch off" : "Switch on";
      button.setAttribute("aria-label", `${LOOPS[name].name}: ${button.textContent}`);
      button.disabled = day.now.finished;
      text.textContent = on ? LOOPS[name].on : LOOPS[name].off;
    }
  }
}

const option = (value, text, selected = false) => element("option", { value, selected }, text);

/** Form: take one gNB out of service. */
export class FailureForm {
  constructor({ config, session, run }) {
    this.gnb = element("select", {}, ...config.gnbs.map((gnb) => option(gnb.id, `gNB ${gnb.id}`, gnb.id === 2)));
    this.type = element("select", {}, ...config.failure_types.map((type) => option(type, type)));
    this.time = element("select", {}, ...config.failure_durations.map((d) =>
      option(d.ticks, duration(d.seconds), d.ticks === 72)));
    this.button = element("button", { type: "submit" }, "Start the failure");
    this.root = element("form", {
      class: "operator",
      onsubmit: (event) => {
        event.preventDefault();
        run(() => api.injectFailure(session.id, Number(this.gnb.value), this.type.value, Number(this.time.value)));
      },
    },
    element("h2", {}, "Take a gNB out of service"),
    element("label", {}, "gNB ", this.gnb), element("label", {}, "Type ", this.type),
    element("label", {}, "For ", this.time), this.button,
    element("p", { class: "remark" }, "The failure starts at the next tick. The type is only a label: the simulator stops the gNB in the same way for the three types. The duration is chosen here, not by the AI."));
  }

  draw(day) {
    this.button.disabled = day.now.finished;
  }
}

/** Form: ask for a mode for one or more gNBs. onAnswer(policy) receives the verdict. */
export class ModeForm {
  constructor({ config, session, run }, onAnswer) {
    this.boxes = config.gnbs.map((gnb) => element("input", { type: "checkbox", value: gnb.id }));
    this.mode = element("select", {}, ...config.modes.map((mode) => option(mode.id, mode.name, mode.id === "extreme_deep_sleep")));
    this.button = element("button", { type: "submit" }, "Ask the Safety Guard");
    this.root = element("form", {
      class: "operator",
      onsubmit: (event) => {
        event.preventDefault();
        run(async () => onAnswer(await api.requestMode(session.id, this.chosen(), this.mode.value)));
      },
      onchange: () => this.draw(session.day),
    },
    element("h2", {}, "Ask for a mode"),
    element("span", { class: "boxes", role: "group", "aria-label": "gNBs" },
      ...this.boxes.map((box) => element("label", {}, box, `gNB ${box.value}`))),
    element("label", {}, "Mode ", this.mode), this.button,
    element("p", { class: "remark" }, "The request becomes an A1 policy. The guard tests the gNBs one after the other. PPO can change an approved mode at its next decision, except if the energy loop is off."));
  }

  chosen() {
    return this.boxes.filter((box) => box.checked).map((box) => Number(box.value));
  }

  draw(day) {
    this.button.disabled = day.now.finished || !this.chosen().length;
  }
}
