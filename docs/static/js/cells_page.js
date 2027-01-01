// The page "Cells": every KPI of every gNB, and the day of one gNB.

import { element, modeLabel, number, svg, timeOfTick } from "./format.js";
import { LineChart } from "./line_chart.js";
import { DataTable } from "./table.js";

export class CellsPage {
  constructor({ config, select }) {
    this.config = config;
    this.hovered = null; // tick under the pointer
    const signal = (name, unit, field, decimals) => ({
      name, unit, kind: "number",
      cell: (row) => (row.mode === "active" ? number(row[field], decimals) : "no signal"),
      sort: (row) => (row.mode === "active" ? row[field] : null),
    });
    this.table = new DataTable({
      label: "KPIs of each gNB",
      empty: "No gNB is in this state now.",
      key: (row) => row.id,
      columns: [
        { name: "gNB", sort: (row) => row.id,
          cell: (row) => element("button", { type: "button", onclick: () => select(row.id) }, `gNB ${row.id}`) },
        { name: "State", sort: (row) => row.mode, cell: (row) => modeLabel(this.day, row.mode) },
        { name: "PRB load", unit: "%", kind: "number", cell: (row) => number(row.prb_pct, 1), sort: (row) => row.prb_pct },
        { name: "Mean load", unit: "5 min, %", kind: "number", cell: (row) => number(row.load_pct, 1), sort: (row) => row.load_pct },
        { name: "Power", unit: "W", kind: "number", cell: (row) => number(row.power_w), sort: (row) => row.power_w },
        signal("Tx power", "dBm", "tx_power_dbm", 1),
        signal("SS-RSRP", "edge, dBm", "ss_rsrp_dbm", 1),
        signal("SS-RSRQ", "dB", "ss_rsrq_db", 1),
        signal("CQI", null, "cqi", 0),
        signal("MCS", null, "mcs", 0),
        signal("MIMO", "layers", "mimo_layers", 0),
        { name: "Score", unit: "anomaly", kind: "number", cell: (row) => number(row.score, 3), sort: (row) => row.score },
      ],
    });
    this.filter = element("select", { onchange: () => this.drawTable() },
      element("option", { value: "" }, "All gNBs"),
      ...config.modes.map((mode) => element("option", { value: mode.id }, mode.name)),
      element("option", { value: "failed" }, "Failed"));

    this.title = element("h2");
    const chart = (name, unit, field, decimals, more = {}) => ({
      name, unit, field, decimals, ...more, value: element("b"),
      chart: new LineChart({ label: `${name} over the day`, height: 86, timeAxis: false, onHover: (tick) => this.hover(tick) }),
    });
    this.charts = [
      chart("PRB load", "%", "prb_pct", 1, { limit: { value: config.limits.sleep_load_pct, text: "" }, low: 0 }),
      chart("Power", "W", "gnb_power_w", 0, { low: 0 }),
      chart("SS-RSRP at the cell edge", "dBm", "ss_rsrp_dbm", 1, { low: -100, high: -80 }),
      chart("Anomaly score, lowest of 5 min", "", "score_min", 3, { limit: { value: config.limits.anomaly_score, text: "" } }),
    ];
    this.bar = svg("svg", { class: "plot bar", height: 42, role: "img", "aria-label": "State over the day" });
    this.content = [
      element("h1", {}, "Cells"),
      element("section", { class: "block" },
        element("header", {}, element("h2", {}, "The 6 gNBs now"), element("label", {}, "State ", this.filter)),
        this.table.root,
        element("p", { class: "remark" }, "A gNB that is asleep or failed sends no signal. In this simulator CQI, MCS and SS-RSRQ are simple functions of the PRB load, not radio measurements.")),
      element("section", { class: "block history" },
        element("header", {}, this.title),
        ...this.charts.flatMap(({ name, unit, value, chart: { root } }) => [
          element("p", { class: "chart-name" }, name, element("br"), value, unit ? ` ${unit}` : null), root]),
        element("p", { class: "chart-name" }, "State"), this.bar),
    ];
  }

  open(root) {
    root.replaceChildren(...this.content);
  }

  draw(day, selected) {
    this.day = day;
    this.selected = selected;
    this.drawTable();
    this.drawHistory();
  }

  drawTable() {
    const scores = this.day.checks.at(-1)?.scores;
    const rows = this.day.now.cells
      .map((cell, i) => ({ ...cell, score: scores ? scores[i] : null }))
      .filter((cell) => !this.filter.value || cell.mode === this.filter.value);
    this.table.draw(rows, { chosen: this.selected });
  }

  hover(tick) {
    this.hovered = tick;
    this.drawHistory();
  }

  drawHistory() {
    const { day, selected, config } = this;
    const column = day.column(selected);
    const seconds = config.seconds_per_tick;
    const index = this.hovered === null ? day.intervals.length - 1
      : Math.min(Math.max(Math.ceil(this.hovered / day.ticksPerInterval) - 1, 0), day.intervals.length - 1);
    const shown = day.intervals[index];
    this.title.textContent = `gNB ${selected} since 00:00${shown ? `, values of ${timeOfTick(shown.tick, seconds)}` : ""}`;
    for (const { chart, field, decimals, value, limit, low, high } of this.charts) {
      const reading = shown?.[field][column] ?? null;
      value.textContent = reading === null && field === "ss_rsrp_dbm" ? "no signal" : number(reading, decimals);
      chart.draw({
        series: [{ points: day.intervals.map((i) => [i.tick, i[field][column]]), style: "used" }],
        from: 0, to: config.ticks_per_day, secondsPerTick: seconds, lines: 3,
        limit, low, high, cursor: shown?.tick ?? null,
      });
    }
    this.drawBar(shown?.tick ?? null);
  }

  drawBar(cursor) {
    const width = this.bar.clientWidth;
    if (!width) return;
    const seconds = this.config.seconds_per_tick;
    const x = (tick) => 46 + ((width - 54) * tick) / this.config.ticks_per_day;
    const parts = this.day.periods(this.selected).map(({ mode, from, to }) =>
      svg("rect", { class: `segment ${mode}`, x: x(from), y: 3, width: Math.max(x(to) - x(from), mode === "failed" ? 3 : 0), height: 16 },
        svg("title", {}, `${this.day.modeName(mode)}, ${timeOfTick(from, seconds)} to ${timeOfTick(to, seconds)}`)));
    const ticksPerHour = 3600 / seconds;
    const step = width < 560 ? 6 : 2;
    for (let hour = 0; hour <= 24; hour += step) {
      parts.push(svg("text", { x: x(hour * ticksPerHour), y: 36, "text-anchor": hour === 24 ? "end" : "middle" }, `${String(hour).padStart(2, "0")}:00`));
    }
    if (cursor !== null) parts.push(svg("line", { class: "cursor-line", x1: x(cursor), x2: x(cursor), y1: 0, y2: 22 }));
    this.bar.replaceChildren(...parts);
  }
}
