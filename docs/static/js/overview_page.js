// The page "Overview": the network now, the two loops, the latest events.

import { element, gnbList, kilowatt, number, timeOfTick, update } from "./format.js";
import { LoopSwitches } from "./operator.js";
import { DataTable } from "./table.js";
import { Topology } from "./topology.js";

const SHOWN_EVENTS = 200;
const KINDS = [
  ["all", "All"],
  ["failure healing false_alarm", "Failures and false alarms"],
  ["mode", "Sleep and wake-up"],
  ["blocked", "Blocked by the guard"],
  ["operator", "Operator"],
];
const STATE_CLASS = { failure: "failed-text", blocked: "blocked-text" };

export class OverviewPage {
  constructor(context) {
    const { config, select } = context;
    this.config = config;
    this.kpis = element("dl", { class: "block totals" });
    this.topology = new Topology(config, select);
    this.loops = new LoopSwitches(context);
    this.filter = element("select", { onchange: () => this.drawEvents() },
      ...KINDS.map(([value, text]) => element("option", { value }, text)));
    this.events = new DataTable({
      label: "Latest events",
      empty: "No event of this kind yet.",
      key: (event) => event.number,
      columns: [
        { name: "Time", cell: (event) => timeOfTick(event.tick, config.seconds_per_tick, true) },
        { name: "Event", cell: (event) => element("span", { class: STATE_CLASS[event.kind] }, event.text) },
      ],
    });
    this.content = [
      element("h1", {}, "Overview"),
      this.kpis,
      element("div", { class: "columns map-and-events" },
        element("section", { class: "block" },
          element("header", {}, element("h2", {}, "Network")), this.topology.root),
        element("section", { class: "block events" },
          element("header", {}, element("h2", {}, "Latest events"), element("label", {}, "Show ", this.filter)),
          this.events.root)),
      element("section", { class: "block" },
        element("header", {}, element("h2", {}, "Control loops")), this.loops.root),
    ];
  }

  open(root) {
    root.replaceChildren(...this.content);
  }

  draw(day, selected) {
    this.day = day;
    this.drawKpis();
    this.topology.draw(day, selected);
    this.loops.draw(day);
    this.drawEvents();
  }

  drawKpis() {
    const { now } = this.day;
    const failed = now.cells.filter((cell) => cell.mode === "failed").map((cell) => cell.id);
    const active = now.cells.filter((cell) => cell.mode === "active").length;
    const item = (name, value, detail, state = null) => element("div", {},
      element("dt", {}, name), element("dd", { class: state }, value, " ", element("small", {}, detail)));
    update(this.kpis,
      item("Power now", kilowatt(now.power_w), "kW"),
      item("Energy saved since 00:00", number(now.totals.energy_saved_pct, 1), "%, against the twin with no gNB asleep"),
      item("Coverage now", number(now.coverage_pct, 1), `%, floor ${number(now.guard_limits.coverage_floor_pct)} %`),
      item("Active", String(active), `of ${now.cells.length} gNBs`),
      item("Open failures", String(failed.length), failed.length ? gnbList(failed) : "", failed.length ? "failed-text" : null));
  }

  drawEvents() {
    const kinds = this.filter.value.split(" ");
    const events = this.day.events
      .map((event, number) => ({ ...event, number }))
      .filter((event) => kinds[0] === "all" || kinds.includes(event.kind));
    this.events.draw(events.slice(-SHOWN_EVENTS).reverse());
  }
}
