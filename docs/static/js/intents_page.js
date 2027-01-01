// The page "Intents": a sentence of the operator, what the parser read, and the result.

import { removeIntents, sendIntent } from "./api.js";
import { duration, element, hours, number, timeOfTick, update } from "./format.js";
import { fixedTable } from "./table.js";

const TYPE_NAMES = { energy_saving: "Energy saving", self_healing: "Self-healing", unknown: "Unknown" };

export class IntentsPage {
  constructor(context) {
    Object.assign(this, context); // config, session, run, select
    this.field = element("input", {
      type: "text", id: "intent-text", maxlength: 200, autocomplete: "off", spellcheck: "false",
      oninput: () => this.drawButtons(),
    });
    this.send = element("button", { type: "submit" }, "Send the intent");
    this.remove = element("button", { type: "button", onclick: () => this.run(async () => {
      await removeIntents(this.session.id);
      this.answer.replaceChildren();
    }) }, "Remove the intents");
    const example = ({ text, valid }) => element("li", {}, element("button", {
      type: "button", onclick: () => { this.field.value = text; this.drawButtons(); this.field.focus(); },
    }, text), valid ? null : " (will be rejected)");
    this.answer = element("div", { role: "status" });
    this.limits = element("dl", { class: "pairs" });
    this.results = element("div");
    this.content = [
      element("h1", {}, "Intents"),
      element("p", { class: "intro" },
        "An intent is a goal in simple English. The parser looks for fixed words and numbers, it is not a language model. The coverage floor and the hours become limits of the Safety Guard. The other goals are only compared with the result."),
      element("section", { class: "block" },
        element("form", { class: "intent-form", onsubmit: (event) => this.submit(event) },
          element("label", { for: "intent-text" }, "Intent, in English"), this.field, this.send, this.remove),
        element("div", { class: "examples" }, element("p", {}, "Examples. Press one to copy it."),
          element("ul", {}, ...context.config.intent_examples.map(example))),
        this.answer,
        element("p", { class: "remark" }, "The text is read once and is not kept.")),
      element("div", { class: "columns limits-and-results" },
        element("section", { class: "block" }, element("header", {}, element("h2", {}, "Limits of the guard now")), this.limits,
          element("p", { class: "remark" }, "The guard tests new actions. A higher floor does not wake up a gNB that is already asleep.")),
        element("section", { class: "block" }, element("header", {}, element("h2", {}, "Goal and result")), this.results)),
    ];
  }

  open(root) {
    root.replaceChildren(...this.content);
  }

  restart() {
    this.answer.replaceChildren();
  }

  submit(event) {
    event.preventDefault();
    this.run(async () => {
      this.drawAnswer(await sendIntent(this.session.id, this.field.value));
      this.field.value = "";
      this.drawButtons();
    });
  }

  /** What the parser read. Fields without a value in the text have a default value. */
  drawAnswer(answer) {
    const { fields } = answer;
    const rows = {
      energy_saving: [
        ["Energy target", `save at least ${number(fields.energy_target_pct)}%`, "energy_target_pct", "not in the text"],
        ["Coverage floor", `${number(fields.coverage_floor_pct)}%`, "coverage_floor_pct", "configuration"],
        ["Sleep is allowed", hours(fields.active_hours), "active_hours", "default value"],
      ],
      self_healing: [
        ["Recovery within", duration(fields.mttr_sla_seconds), "mttr_sla_seconds", "default value"],
        ["Automatic healing", fields.auto_healing ? "yes" : "no", "auto_healing", "not in the text"],
      ],
      unknown: [],
    }[answer.type].map(([name, value, id, otherwise]) => [name, value, answer.fields_in_text.includes(id) ? "text" : otherwise]);
    this.answer.replaceChildren(element("section", { class: "answer" },
      element("p", {}, element("b", { class: answer.accepted ? null : "blocked-text" }, answer.accepted ? "Accepted" : "Rejected"),
        `, type: ${TYPE_NAMES[answer.type]}`),
      ...answer.errors.map((error) => element("p", {}, error)),
      ...(rows.length ? [fixedTable(["Field", "Value", "Comes from"], rows, { caption: "What the parser read" })] : []),
      ...answer.notes.map((note) => element("p", { class: "remark" }, note))));
  }

  drawButtons() {
    const { now } = this.session.day;
    this.send.disabled = now.finished || !this.field.value.trim();
    this.remove.disabled = now.finished || !(now.intents.energy_saving || now.intents.self_healing);
  }

  draw(day) {
    const { guard_limits: limits, intents } = day.now;
    const time = (tick) => timeOfTick(tick, this.config.seconds_per_tick, true);
    this.drawButtons();
    const source = intents.energy_saving ? "from the intent" : "from the configuration";
    update(this.limits,
      element("dt", {}, "Coverage floor"), element("dd", {}, `${number(limits.coverage_floor_pct)}%`),
      element("dt", {}, "Sleep is allowed"), element("dd", {}, hours(limits.sleep_hours)),
      element("dt", {}, "Load for sleep"), element("dd", {}, `under ${number(this.config.limits.sleep_load_pct)}% PRB`),
      element("dt", {}, "Floor and hours"), element("dd", {}, source));

    const rows = [];
    const verdict = (met) => (met === null ? "Nothing measured yet" : met ? "Met" : element("span", { class: "blocked-text" }, "Not met"));
    const { energy_saving: energy, self_healing: healing } = intents;
    if (energy) {
      rows.push(
        [`Energy saved, ${hours(energy.active_hours)}`, `at least ${number(energy.energy_target_pct)}%`,
          energy.saved_pct === null ? "" : `${number(energy.saved_pct, 1)}%`, time(energy.accepted_tick), verdict(energy.energy_met)],
        ["Lowest coverage", `at least ${number(energy.coverage_floor_pct)}%`,
          energy.lowest_coverage_pct === null ? "" : `${number(energy.lowest_coverage_pct, 1)}%`, time(energy.accepted_tick), verdict(energy.coverage_met)]);
    }
    if (healing) {
      rows.push(["Longest failure", `at most ${duration(healing.recovery_limit_s)}`,
        healing.outages ? `${duration(healing.longest_outage_s)}, ${healing.outages_within_limit} of ${healing.outages} in the limit` : "",
        time(healing.accepted_tick), verdict(healing.met)]);
    }
    update(this.results, rows.length
      ? element("div", {}, fixedTable(["Goal", "Asked", "Measured", "Since", "Result"], rows, { caption: "Goal and result" }),
        healing ? element("p", { class: "remark" }, "The simulator decides how long a failure lasts. The AI only reduces its effect, so it cannot reach this goal by itself.") : null)
      : element("p", { class: "empty-table" }, "No intent is active."));
  }
}
