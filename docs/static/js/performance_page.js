// The page "Performance": any KPI over time, for the network or for each gNB, and CSV export.

import { element, number, timeOfTick, update } from "./format.js";
import { LineChart } from "./line_chart.js";

const RANGES = [["day", "Complete day"], ["6", "Last 6 hours"], ["2", "Last 2 hours"]];

export class PerformancePage {
  constructor(context) {
    Object.assign(this, context); // config, session, run, select
    this.hovered = null;
    const redraw = () => this.draw(this.day, this.selected);
    const option = (value, text) => element("option", { value }, text);
    const group = (scope, label) => element("optgroup", { label },
      ...this.config.kpis.filter((kpi) => kpi.scope === scope).map((kpi) => option(kpi.id, unitName(kpi))));
    this.kpi = element("select", { onchange: redraw }, group("network", "Network"), group("gnb", "For each gNB"));
    this.kpi.value = "prb_pct";
    this.range = element("select", { onchange: redraw }, ...RANGES.map(([value, text]) => option(value, text)));
    this.boxes = this.config.gnbs.map((gnb) => element("input", { type: "checkbox", value: gnb.id, checked: true, onchange: redraw }));
    this.choice = element("span", { class: "boxes", role: "group", "aria-label": "gNBs to compare" },
      ...this.boxes.map((box) => element("label", {}, box, `gNB ${box.value}`)));
    this.export = element("button", { type: "button", onclick: () => this.save() }, "Export as CSV");
    this.title = element("h2");
    this.time = element("p", { class: "remark" });

    const chart = (label, height) => new LineChart({ label, height, onHover: (tick) => { this.hovered = tick; redraw(); } });
    this.network = { root: element("div", { class: "single" }), chart: chart("KPI of the network", 300) };
    this.network.root.append(this.network.chart.root);
    this.small = this.config.gnbs.map((gnb) => {
      const part = { id: gnb.id, value: element("b"), chart: chart(`KPI of gNB ${gnb.id}`, 120) };
      part.root = element("figure", {}, element("figcaption", {}, `gNB ${gnb.id} `, part.value), part.chart.root);
      return part;
    });
    this.multiples = element("div", { class: "multiples" }, ...this.small.map((part) => part.root));
    this.summary = element("tbody");
    this.content = [
      element("h1", {}, "Performance"),
      element("section", { class: "block" },
        element("div", { class: "operator" }, element("label", {}, "KPI ", this.kpi), element("label", {}, "Time ", this.range), this.choice, this.export)),
      element("section", { class: "block" },
        element("header", {}, this.title, this.time), this.network.root, this.multiples),
      element("section", { class: "block" },
        element("header", {}, element("h2", {}, "In this time range")),
        element("div", { class: "table-scroll" }, element("table", { class: "summary" },
          element("thead", {}, element("tr", {}, ...["", "Lowest", "Mean", "Highest", "At the cursor", "Values"].map((name, i) =>
            element("th", { scope: "col", class: i ? "number" : null }, name)))), this.summary)),
        element("p", { class: "remark" }, "One value for each 5 minutes: its mean, its lowest value or the value at its end, as the name of the KPI says. The page calculates the lowest, mean and highest of the values in this time range. A gNB that is asleep or failed has no signal values, so they are not counted.")),
    ];
  }

  open(root) {
    root.replaceChildren(...this.content);
  }

  /** The chosen KPI, the intervals in the time range and the lines to show. */
  selection() {
    const kpi = this.config.kpis.find((k) => k.id === this.kpi.value);
    const end = this.day.now.tick;
    const hours = Number(this.range.value) || null;
    const ticksPerHour = 3600 / this.config.seconds_per_tick;
    const from = hours ? Math.max(0, end - hours * ticksPerHour) : 0;
    const to = hours ? Math.max(end, hours * ticksPerHour) : this.config.ticks_per_day;
    const intervals = this.day.intervals.filter((interval) => interval.tick > from);
    const lines = kpi.scope === "network"
      ? [{ name: "Network", values: intervals.map((interval) => interval[kpi.id]) }]
      : this.config.gnbs.map((gnb, i) => ({ id: gnb.id, name: `gNB ${gnb.id}`, values: intervals.map((interval) => interval[kpi.id][i]) }))
        .filter((_, i) => this.boxes[i].checked);
    return { kpi, from, to, intervals, lines };
  }

  draw(day, selected) {
    this.day = day;
    this.selected = selected;
    const { kpi, from, to, intervals, lines } = this.selection();
    const perGnb = kpi.scope === "gnb";
    const seconds = this.config.seconds_per_tick;
    this.choice.hidden = this.multiples.hidden = !perGnb;
    this.network.root.hidden = perGnb;
    this.export.disabled = !intervals.length || !lines.length;
    this.title.textContent = unitName(kpi);

    let index = intervals.length - 1;
    if (this.hovered !== null) {
      const at = intervals.findIndex((interval) => interval.tick >= this.hovered);
      if (at >= 0) index = at;
    }
    const cursor = intervals[index]?.tick ?? null;
    this.time.textContent = cursor === null ? "No value yet. The first interval ends at 00:05." : `Values of ${timeOfTick(cursor, seconds)}`;

    // All charts have the same scale, so they can be compared
    const values = lines.flatMap((line) => line.values).filter((value) => value !== null);
    const scale = { low: Math.min(...values), high: Math.max(...values) };
    if (scale.low >= 0 && kpi.unit !== "%" || scale.low >= 0 && scale.low < 50) scale.low = 0;
    const drawing = (line, style) => ({
      series: [{ points: intervals.map((interval, i) => [interval.tick, line.values[i]]), style }],
      from, to, secondsPerTick: seconds, cursor, ...(values.length ? scale : { low: 0, high: 1 }),
    });
    if (perGnb) {
      for (const part of this.small) {
        const line = lines.find((l) => l.id === part.id);
        part.root.hidden = !line;
        if (!line) continue;
        part.value.textContent = reading(line.values[index], kpi);
        part.chart.draw({ ...drawing(line, part.id === selected ? "chosen" : "used"), lines: 3 });
      }
    } else {
      this.network.chart.draw({ ...drawing(lines[0], "used"), lines: 6 });
    }

    update(this.summary, ...lines.map((line) => {
      const known = line.values.filter((value) => value !== null);
      const mean = known.length ? known.reduce((sum, value) => sum + value, 0) / known.length : null;
      const cells = [known.length ? Math.min(...known) : null, mean, known.length ? Math.max(...known) : null, line.values[index] ?? null];
      return element("tr", {}, element("th", { scope: "row" }, line.name),
        ...cells.map((value) => element("td", { class: "number" }, reading(value, kpi))),
        element("td", { class: "number" }, String(known.length)));
    }));
  }

  /** The shown values as a CSV file. It is made in the browser from the values of the server. */
  save() {
    const { kpi, intervals, lines } = this.selection();
    const head = ["time", "tick", ...lines.map((line) => `${line.name} ${kpi.id}`)];
    const rows = intervals.map((interval, i) => [
      timeOfTick(interval.tick, this.config.seconds_per_tick), interval.tick, ...lines.map((line) => line.values[i] ?? "")]);
    const text = [head, ...rows].map((row) => row.join(",")).join("\r\n");
    const url = URL.createObjectURL(new Blob([text], { type: "text/csv" }));
    element("a", { href: url, download: `ai-ran_${this.day.now.scenario}_${kpi.id}.csv` }).click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
}

const unitName = (kpi) => (kpi.unit ? `${kpi.name}, ${kpi.unit}` : kpi.name);
const reading = (value, kpi) => (value === null || value === undefined ? "no signal" : number(value, kpi.decimals));
