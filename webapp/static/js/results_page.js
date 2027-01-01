// The page "Results": the measured benchmark (results/measured.json), not the running simulation.

import { getResults } from "./api.js";
import { element, number, svg } from "./format.js";
import { LineChart } from "./line_chart.js";
import { fixedTable } from "./table.js";

// The five ways to control the same days. "rule" = the static rule of the baseline.
const VARIANTS = [
  ["ai", "AI", "PPO and guard"],
  ["static_rule_report_hours", "Rule A", "20:00 to 05:59, guard"],
  ["static_rule_with_guard", "Rule B", "00:00 to 07:59, guard"],
  ["static_rule_alone", "Rule B alone", "no guard, no healing"],
  ["no_control", "No control", "all gNBs active"],
];
const DAYS = { normal_day: "Normal day, no failure", stress_day: "Stress day, many failures" };

// name, unit, field of measured.json, decimals
const METRICS = [
  ["Energy saved in 24 h", "%", "energy_saved_24h_pct", 1],
  ["Energy saved at night", "%", "energy_saved_night_pct", 1],
  ["Energy used in one day", "kWh", "energy_used_kwh", 1],
  ["Time below 95% coverage", "%", "time_below_floor_pct", 2],
  ["Mean coverage", "%", "coverage_mean_pct", 1],
  ["Days with a moment without coverage", "of 20", "days_with_zero_coverage", 0],
  ["Load not served", "%", "unserved_traffic_pct", 1],
  ["gNBs asleep at night, mean", "of 6", "gnbs_asleep_night", 1],
  ["Requests blocked by the guard", "per day", "guard_blocked", 0],
];

export class ResultsPage {
  constructor({ config, run }) {
    this.config = config;
    this.run = run;
    this.scenario = element("select", { onchange: () => this.fill() },
      ...Object.entries(DAYS).map(([value, text]) => element("option", { value }, text)));
    this.hours = new LineChart({ label: "Mean power of the network in each hour", height: 210 });
    this.status = element("p", { class: "empty" }, "Reading the results.");
  }

  open(root) {
    root.replaceChildren(element("h1", {}, "Results"), this.status);
    this.root = root;
    if (this.results) this.build();
    else this.run(async () => {
      try {
        this.results = await getResults();
      } catch (error) {
        this.status.textContent = `The results cannot be read: ${error.message}`;
        return;
      }
      if (this.status.isConnected) this.build();
    });
  }

  /** The simulation does not change this page, but the charts follow the width of the window. */
  draw() {
    if (!this.table?.isConnected || this.width === this.days.clientWidth) return;
    this.width = this.days.clientWidth;
    this.drawHours();
    this.drawDays();
  }

  build() {
    const r = this.results;
    this.table = element("div");
    this.simplest = element("p", { class: "remark" });
    this.days = element("div", { class: "strip" });
    const legend = (style, text) => element("span", { class: `key ${style}` }, text);
    this.root.replaceChildren(
      element("h1", {}, "Results"),
      element("p", { class: "intro" },
        `The same ${r.seeds.length} days for each way of control: same load, same failures. One day is ${r.episode}. Seeds ${r.seeds[0]} to ${r.seeds.at(-1)}, calculated on ${r.date.slice(0, 10)}. These values do not come from the simulation above.`),
      element("section", { class: "block results" },
        element("header", {}, element("h2", {}, "AI against a static rule"), element("label", {}, "Days ", this.scenario)),
        this.table,
        element("p", { class: "remark" }, `Mean of ${r.seeds.length} days, ± standard deviation. The static rule sends a gNB to deep sleep when its load is under ${number(100 * this.config.settings.baseline.energy.prb_sleep_threshold)}% PRB, in the hours shown.`),
        this.simplest),
      element("div", { class: "columns two" },
        element("section", { class: "block" },
          element("header", {}, element("h2", {}, "Mean power in each hour, kW"),
            element("p", { class: "keys" }, legend("used", "AI"), legend("chosen", "Rule A"), legend("twin", "No control"))),
          this.hours.root),
        element("section", { class: "block" },
          element("header", {}, element("h2", {}, "Energy saved in 24 h, %"), element("p", { class: "remark" }, `One mark = one of ${r.seeds.length} days`)),
          this.days)),
      this.healing(r),
      element("section", { class: "block definitions" },
        element("header", {}, element("h2", {}, "Definitions")),
        element("dl", {}, ...definitions(r))));
    this.fill();
  }

  fill() {
    const data = this.results.results[this.scenario.value];
    const cell = (variant, field, decimals) => {
      const value = data[variant][field];
      if (typeof value === "number") return number(value, decimals);
      if (variant === "static_rule_alone" && field === "guard_blocked") return "no guard";
      if (variant === "no_control" && field === "guard_blocked") return "no guard";
      return value.std ? element("span", {}, number(value.mean, decimals), element("small", {}, ` ± ${number(value.std, decimals)}`)) : number(value.mean, decimals);
    };
    this.table.replaceChildren(fixedTable(
      ["", ...VARIANTS.map(([, name, more]) => [name, more])],
      METRICS.map(([name, unit, field, decimals]) => [`${name}, ${unit}`, ...VARIANTS.map(([id]) => cell(id, field, decimals))]),
      { numbers: [1, 2, 3, 4, 5], caption: "AI against a static rule" }));
    const saved = (values) => number(values.energy_saved_24h_pct.mean, 1);
    this.simplest.textContent = `The same rule without hours, with the guard, saves ${saved(this.results.rule_any_hour[this.scenario.value])}% in 24 h. This is a little more than the AI (${saved(data.ai)}%): with this regular load, a simple rule is enough.`;
    this.drawDays();
    this.drawHours();
  }

  drawHours() {
    const data = this.results.results[this.scenario.value];
    // One value per hour: the line stays at this value until the next hour
    const line = (variant, style) => {
      const values = data[variant].power_per_hour_w.map((watt) => watt / 1000);
      return { points: [...values, values.at(-1)].map((value, hour) => [hour, value]), style, step: true };
    };
    this.hours.draw({
      series: [line("no_control", "twin"), line("static_rule_report_hours", "chosen"), line("ai", "used")],
      from: 0, to: 24, secondsPerTick: 3600, low: 0, lines: 5, decimals: 0,
    });
  }

  /** One row per way of control, one mark per day. */
  drawDays() {
    const shown = VARIANTS.slice(0, 4);
    const perDay = this.results.energy_saved_per_day[this.scenario.value];
    const [low, high, left, row] = [14, 22, 92, 52];
    const width = this.days.clientWidth - 28; // without the padding
    const x = (value) => left + ((width - left - 14) * (value - low)) / (high - low);
    const bottom = shown.length * row + 4;
    const nodes = [];
    for (let value = low; value <= high; value += 2) {
      nodes.push(svg("line", { class: "grid", x1: x(value), x2: x(value), y1: 0, y2: bottom }),
        svg("text", { x: x(value), y: bottom + 17, "text-anchor": "middle" }, String(value)));
    }
    shown.forEach(([id, name], i) => {
      const y = i * row + row / 2;
      const mean = this.results.results[this.scenario.value][id].energy_saved_24h_pct.mean;
      nodes.push(
        svg("text", { class: "row-name", x: 0, y: y + 4 }, name),
        ...perDay[id].map((value) => svg("line", { class: "day-mark", x1: x(value), x2: x(value), y1: y - 9, y2: y + 9 },
          svg("title", {}, `${number(value, 1)}%`))),
        svg("text", { class: "over-line", x: x(mean), y: y - 13, "text-anchor": "middle" }, number(mean, 1)));
    });
    this.days.replaceChildren(svg("svg", { class: "plot", height: bottom + 24, role: "img",
      "aria-label": "Energy saved on each of the days, for four ways of control" }, ...nodes));
  }

  healing(r) {
    const ai = r.results.stress_day.ai;
    const time = r.decision_time;
    const row = (name, value, note) => [name, value, note];
    const [ppo, forest] = [time.ppo_decision_ms, time.isolation_forest_check_ms];
    return element("div", { class: "columns two" },
      element("section", { class: "block" },
        element("header", {}, element("h2", {}, "Self-healing on the stress day")),
        fixedTable(["", "Value", "Remark"], [
          row("Failures", String(ai.outages), `${number(r.failures_per_day_stress, 1)} per day on average, chosen for the test`),
          row("Detected, 30 s or longer", `${number(ai.detection_rate_3_ticks_pct)}%`, "3 checks in a row are needed"),
          row("Detected, all", `${number(ai.detection_rate_pct, 1)}%`, `${ai.outages_shorter_than_3_ticks} failures were shorter than 30 s`),
          row("Time to boost", `${number(ai.time_to_compensation_s.mean, 1)} s`, "mean, from the failure to the E2 action"),
          row("False alarms", `${number(ai.false_alarm_rate_pct, 3)}%`, "of the checks of healthy gNBs"),
          row("Failure duration", `${number(ai.outage_duration_s.mean)} s`, "mean, decided by the simulator, not by the AI"),
          row("Manual work", "not measured", r.manual_reference.replace(/\. Not measured$/, "")),
        ], { numbers: [1], caption: "Self-healing" }),
        element("p", { class: "remark" }, "The detection is easy here: each failure is a complete stop, and Isolation Forest finds the gNB because its load is 0. Partial failures are not simulated.")),
      element("section", { class: "block" },
        element("header", {}, element("h2", {}, "Signal at the site of a failed gNB")),
        fixedTable(["Failed", ["Without boost", "dBm"], ["With boost", "dBm"], ["Gain", "dB"]],
          r.signal_at_failed_site.map((s) => [`gNB ${s.failed_gnb}`, number(s.during_failure_dbm, 1), number(s.after_boost_dbm, 1),
            number(s.after_boost_dbm - s.during_failure_dbm, 1)]),
          { numbers: [1, 2, 3], caption: "Signal at the site of a failed gNB" }),
        element("p", { class: "remark" }, "gNB 0 has no gain: its nearest gNB is gNB 4, which is not in its neighbour list, so it gets no boost."),
        element("header", {}, element("h2", {}, "Calculation time on one computer")),
        fixedTable(["", ["Median", "ms"], ["95% are under", "ms"], "Measured"],
          [["PPO decision", number(ppo.median, 1), number(ppo.p95, 1), `${ppo.calls} times`],
            ["Isolation Forest check", number(forest.median, 1), number(forest.p95, 1), `${forest.calls} times`]],
          { numbers: [1, 2, 3], caption: "Calculation time" }),
        element("p", { class: "remark" }, r.decision_time_note)));
  }
}

const NAMES = {
  detection_rate_pct: "Detected, all", detection_rate_3_ticks_pct: "Detected, 30 s or longer",
  false_alarm_rate_pct: "False alarms", time_to_compensation_s: "Time to boost", outage_duration_s: "Failure duration",
};

/** The definitions of the benchmark for the values that this page shows. */
function definitions({ definitions: texts }) {
  const names = { ...Object.fromEntries(METRICS.map(([name, , field]) => [field, name])), ...NAMES };
  return Object.entries(names).filter(([field]) => texts[field]).flatMap(([field, name]) => [
    element("dt", {}, name), element("dd", {}, `${texts[field][0].toUpperCase()}${texts[field].slice(1)}.`)]);
}
