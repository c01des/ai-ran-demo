// The page "Policies": every A1 policy. A row opens the complete chain.

import { getPolicy } from "./api.js";
import { element, gnbList, number, timeOfTick } from "./format.js";
import { ModeForm } from "./operator.js";
import { policyDetail, SOURCES, TYPES } from "./policy_detail.js";
import { DataTable } from "./table.js";

const PAGE_LENGTH = 15;

export class PoliciesPage {
  constructor(context) {
    Object.assign(this, context); // config, session, run, select
    this.form = new ModeForm(context, (policy) => this.showAnswer(policy));
    const choice = (values) => element("select", { onchange: () => { this.restart(); this.redraw(); } },
      ...values.map(([value, text]) => element("option", { value }, text)));
    this.source = choice([["", "All sources"], ...Object.entries(SOURCES)]);
    this.verdict = choice([["", "All verdicts"], ["blocked", "With a blocked gNB"], ["approved", "Completely approved"]]);
    this.table = new DataTable({
      label: "A1 policies",
      empty: "No policy of this kind yet.",
      key: (policy) => policy.index,
      columns: [
        { name: "Created", cell: (p) => element("button", { type: "button", onclick: () => this.toggle(p.index) },
          timeOfTick(p.tick, context.config.seconds_per_tick, true)) },
        { name: "Policy", cell: (p) => p.policy_id },
        { name: "Type", cell: (p) => TYPES[p.type] },
        { name: "Target", cell: (p) => gnbList(p.gnbs) },
        { name: "Verdict of the guard", cell: (p) => this.summary(p) },
        { name: "Risk", unit: "highest", kind: "number", cell: (p) => number(p.risk, 3) },
        { name: "Coverage", unit: "lowest predicted, %", kind: "number", cell: (p) => number(p.predicted_coverage_pct, 1) },
        { name: "E2 actions", cell: (p) => (p.e2_sent ? `${p.e2_sent - p.e2_failed} applied${p.e2_failed ? `, ${p.e2_failed} failed` : ""}` : "none") },
      ],
    });
    const button = (label, action) => element("button", { type: "button", onclick: action }, label);
    this.newest = button("Show the newest", () => { this.restart(); this.redraw(); });
    this.newer = button("Newer", () => this.turn(-1));
    this.older = button("Older", () => this.turn(1));
    this.position = element("p", { class: "remark" });
    this.content = [
      element("h1", {}, "Policies"),
      element("p", { class: "intro" },
        "Each policy goes from its source over A1 to an xApp. The Safety Guard tests it on a copy of the network, and only then the gNB receives an E2 action. Press a time to see the chain."),
      element("section", { class: "block" }, this.form.root),
      element("section", { class: "block" },
        element("header", {}, element("h2", {}, "A1 policies of this day"),
          element("label", {}, "Show ", this.source), element("span", {}, this.verdict)),
        this.table.root,
        element("footer", {}, this.position, element("div", { class: "buttons" }, this.newest, this.newer, this.older))),
    ];
    this.restart();
  }

  summary(policy) {
    if (!policy.blocked) return policy.type === "SELF_HEALING" ? "Approved" : `${policy.approved} approved`;
    return element("span", {}, policy.approved ? `${policy.approved} approved, ` : "",
      element("span", { class: "blocked-text" }, `${policy.blocked} blocked`));
  }

  open(root) {
    root.replaceChildren(...this.content);
  }

  /** Show the newest policies and follow them. */
  restart() {
    this.end = null;       // number of policies at the moment when the list was stopped. null = follow
    this.offset = 0;
    this.chosen = this.detail = null;
  }

  turn(direction) {
    this.end ??= this.day.policies.length;
    this.offset = Math.max(0, this.offset + direction * PAGE_LENGTH);
    this.redraw();
  }

  toggle(index) {
    if (this.chosen === index) {
      this.chosen = this.detail = null;
      this.redraw();
      return;
    }
    this.chosen = index;
    this.detail = null;
    this.end ??= this.day.policies.length; // new policies do not move the row away
    this.run(async () => {
      const policy = await getPolicy(this.session.id, index);
      if (this.chosen !== index) return;
      this.detail = policyDetail(this.day, policy);
      this.redraw();
    });
  }

  /** Show the answer to a request of the operator. */
  showAnswer(policy) {
    this.source.value = this.verdict.value = "";
    this.restart();
    this.chosen = policy.index;
    this.detail = policyDetail(this.day, policy);
    this.end = policy.index + 1;
    this.redraw();
  }

  redraw() {
    this.draw(this.day, this.selected);
  }

  draw(day, selected) {
    this.day = day;
    this.selected = selected;
    this.form.draw(day);
    const stopped = this.end !== null;
    const listed = day.policies.slice(0, this.end ?? undefined).filter((p) =>
      (!this.source.value || p.source === this.source.value)
      && (!this.verdict.value || (this.verdict.value === "blocked") === p.blocked > 0)).reverse();
    const rows = listed.slice(this.offset, this.offset + PAGE_LENGTH);
    this.table.draw(rows, { chosen: this.chosen, detail: this.detail });
    this.newer.disabled = this.offset === 0;
    this.older.disabled = this.offset + PAGE_LENGTH >= listed.length;
    this.newest.disabled = !stopped;
    const more = stopped ? day.policies.length - this.end : 0;
    this.position.textContent = listed.length
      ? `${this.offset + 1} to ${this.offset + rows.length} of ${listed.length}.${more > 0 ? ` ${more} newer since the list stopped.` : ""}` : "";
  }
}
