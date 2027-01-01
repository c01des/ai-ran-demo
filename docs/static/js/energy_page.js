// The page "Energy saving": totals of the day, charts, one decision of PPO.

import { getDecision } from "./api.js";
import { DayChart } from "./day_chart.js";
import { decisionFacts, decisionTable } from "./decision_table.js";
import { element, number, timeOfTick } from "./format.js";
import { LoopSwitches } from "./operator.js";

export class EnergyPage {
  constructor(context) {
    Object.assign(this, context); // config, session, select, run
    this.pinned = null;       // interval chosen by the reader. null = follow the last one
    this.fetched = null;      // decision of an older interval, read from the server
    this.drawnTable = "";     // the table is built again only if something changed
    this.loop = new LoopSwitches(context, ["energy"]);
    this.build();
  }

  build() {
    const minutes = this.config.seconds_per_decision / 60;
    this.totals = element("dl", { class: "block totals" });
    this.chart = new DayChart(this.config, {
      onPin: (index) => this.pin(index), onSelectGnb: this.select,
    });
    const button = (label, action) => element("button", { type: "button", onclick: action }, label);
    this.previous = button("Previous", () => this.pin(this.shownIndex() - 1));
    this.next = button("Next", () => this.pin(this.shownIndex() + 1));
    this.latest = button("Follow the latest", () => { this.restart(); this.redraw(); });
    this.title = element("h2");
    this.facts = element("p", { class: "facts" });
    this.table = element("div", { class: "table-scroll", tabindex: 0, role: "region", "aria-label": "Decision per gNB" });
    this.content = [
      element("h1", {}, "Energy saving"),
      element("p", { class: "intro" },
        `Every ${minutes} simulated minutes, PPO proposes a mode for each gNB. The Safety Guard tests each proposal on a copy of the network before the gNB changes.`),
      this.totals,
      element("section", { class: "block" }, this.loop.root),
      this.chart.root,
      element("section", { class: "block decision" },
        element("header", {}, this.title, element("div", { class: "buttons" }, this.previous, this.next, this.latest)),
        this.facts, this.table,
        element("p", { class: "remark" }, "PPO also reads the time of day and if a gNB has failed. A sleeping gNB sends no signal, so its CQI, MCS and MIMO layers are 0. The simulator still calculates its SS-RSRP from its Tx power. Load not served is the PRB load of sleeping gNBs: the simulator does not move it to the neighbours.")),
    ];
  }

  open(root) {
    root.replaceChildren(...this.content);
  }

  // -------------------------------------------------------------- which decision

  /** Number of the interval under the charts. Each interval ends with a decision. */
  shownIndex() {
    return this.pinned ?? (this.day?.intervals.length ?? 0) - 1;
  }

  restart() {
    this.pinned = null;
  }

  pin(index) {
    this.pinned = index;
    this.redraw();
  }

  /** The decision of the interval, or null if there is none or if it is on its way. */
  shownDecision() {
    const wanted = this.day.intervals[this.shownIndex()]?.decision ?? null;
    if (wanted === null) return null;
    if (wanted === this.day.lastDecision?.index) return this.day.lastDecision;
    const key = `${this.day.now.run} ${wanted}`;
    if (this.fetched?.key !== key) {
      this.fetched = { key, decision: null };
      this.run(async () => {
        const decision = await getDecision(this.session.id, wanted);
        if (this.fetched.key !== key) return; // the reader has already chosen another one
        this.fetched.decision = decision;
        this.redraw();
      });
    }
    return this.fetched.decision;
  }

  // -------------------------------------------------------------- drawing

  redraw() {
    this.draw(this.day, this.selected);
  }

  draw(day, selected) {
    this.day = day;
    this.selected = selected;
    this.drawTotals();
    this.loop.draw(day);
    this.chart.draw(day, selected, this.shownIndex());
    this.drawDecision();
  }

  drawTotals() {
    const { totals, coverage_pct, gnbs_asleep } = this.day.now;
    const floor = number(this.day.now.guard_limits.coverage_floor_pct);
    const item = (name, value, detail) => element("div", {},
      element("dt", {}, name), element("dd", {}, value, " ", element("small", {}, detail)));
    this.totals.replaceChildren(
      item("Energy used", number(totals.energy_used_kwh, 1), "kWh"),
      item("Twin, no gNB asleep", number(totals.energy_all_active_kwh, 1), "kWh"),
      item("Saved", number(totals.energy_saved_pct, 1), "%"),
      item("Asleep now", String(gnbs_asleep), `of ${this.config.gnbs.length} gNBs`),
      item("Coverage now", number(coverage_pct, 1), `%, lowest ${number(totals.coverage_min_pct, 1)} %, floor ${floor} %`),
      item("Load not served", number(totals.unserved_traffic_pct, 1), "%"));
  }

  drawDecision() {
    const { intervals, now } = this.day;
    const index = this.shownIndex();
    const interval = intervals[index];
    const decision = this.shownDecision();
    this.previous.disabled = index <= 0;
    this.next.disabled = index >= intervals.length - 1;
    this.latest.disabled = this.pinned === null;

    const key = `${now.run} ${index} ${decision?.index} ${this.selected} ${this.pinned}`;
    if (key === this.drawnTable) return;
    this.drawnTable = key;
    const time = interval && timeOfTick(interval.tick, this.config.seconds_per_tick);
    this.title.textContent = interval ? `Energy decision of ${time}${this.pinned === null ? ", the latest" : ""}` : "Energy decision";
    if (!decision) {
      this.facts.textContent = !interval ? "No decision yet. The first one comes at 00:05."
        : interval.decision === null ? "No decision at this time: the energy loop was off." : "Reading the decision.";
      this.table.replaceChildren();
      return;
    }
    this.facts.replaceChildren(...decisionFacts(decision, this.config.limits));
    this.table.replaceChildren(decisionTable(decision, this.day, this.selected, this.select));
  }
}
