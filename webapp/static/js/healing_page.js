// The page "Self-healing": checks of Isolation Forest, failures, signal around a failure.

import { getOutage } from "./api.js";
import { duration, element, gnbList, modeLabel, number, timeOfTick, update } from "./format.js";
import { LineChart } from "./line_chart.js";
import { FailureForm, LoopSwitches } from "./operator.js";
import { SignalMaps } from "./signal_map.js";
import { DataTable } from "./table.js";

const STATES = {
  failed: "Not compensated",
  compensated: "Neighbours help",
  ended: "Ended",
  missed: "Ended, not declared",
  false_alarm: "False alarm",
};
const OPEN = ["failed", "compensated"];

export class HealingPage {
  constructor(context) {
    Object.assign(this, context); // config, session, run, select
    this.chosen = null;   // number of the outage chosen by the reader. null = the last failure
    this.detail = null;   // { key, outage } read from the server
    this.loop = new LoopSwitches(context, ["healing"]);
    this.form = new FailureForm(context);
    this.buildChecks();
    this.buildList();
    this.buildDetail();
    const { checks_in_a_row: checks, anomaly_score: limit } = this.config.limits;
    this.content = [
      element("h1", {}, "Self-healing"),
      element("p", { class: "intro" },
        `Isolation Forest gives each gNB a score every 10 seconds. ${checks} checks in a row under ${number(limit)} declare a failure. Then the neighbours send with 3 dB more until the gNB is back.`),
      element("section", { class: "block" }, this.loop.root),
      element("section", { class: "block" },
        element("header", {}, element("h2", {}, "Anomaly checks, last 30 minutes")), this.checkTable),
      element("section", { class: "block" }, this.form.root),
      element("section", { class: "block outages" },
        element("header", {}, element("h2", {}, "Failures"), element("label", {}, this.falseAlarms, " Show false alarms")),
        this.list.root),
      this.detailRoot,
    ];
  }

  open(root) {
    root.replaceChildren(...this.content);
  }

  restart() {
    this.chosen = this.detail = null;
  }

  // -------------------------------------------------------------- checks of the last 30 minutes

  buildChecks() {
    const { limits } = this.config;
    this.rows = this.config.gnbs.map((gnb) => ({
      id: gnb.id,
      state: element("td"), score: element("td", { class: "number" }), streak: element("td", { class: "start" }),
      chart: new LineChart({ label: `Anomaly score of gNB ${gnb.id}, last 30 minutes`, height: 34, timeAxis: false }),
    }));
    this.checkTable = element("div", { class: "table-scroll checks" }, element("table", {},
      element("thead", {}, element("tr", {}, ...["gNB", "State"].map((name) => element("th", { scope: "col" }, name)),
        element("th", { scope: "col", class: "number" }, "Score now"),
        element("th", { scope: "col" }, `Score, limit ${number(limits.anomaly_score)}`),
        element("th", { scope: "col", class: "start" }, "Checks in a row under the limit"))),
      element("tbody", {}, ...this.rows.map((row) => element("tr", {},
        element("th", { scope: "row" }, `gNB ${row.id}`), row.state, row.score, element("td", {}, row.chart.root), row.streak)))));
  }

  drawChecks() {
    const { day, config } = this;
    const { checks_in_a_row: needed, anomaly_score: limit } = config.limits;
    const last = day.checks.at(-1);
    this.rows.forEach((row, i) => {
      const streak = last?.streaks?.[i] ?? null;
      update(row.state, modeLabel(day, day.now.cells[i].mode));
      update(row.score, number(last?.scores?.[i], 3));
      row.score.className = last?.scores?.[i] < limit ? "number under" : "number";
      update(row.streak, element("span", { class: "streak" },
        ...Array.from({ length: needed }, (_, box) => element("i", { class: streak > box ? "full" : null })),
        streak === null ? "no check" : streak >= needed ? `${streak}, declared failed` : `${streak} of ${needed}`));
      row.chart.draw({
        series: [{ points: day.checks.map((check) => [check.tick, check.scores?.[i] ?? null]), style: "used" }],
        from: day.now.tick - 179, to: day.now.tick, secondsPerTick: config.seconds_per_tick,
        low: -0.12, high: 0.2, lines: 0, limit: { value: limit, text: "" },
      });
    });
  }

  // -------------------------------------------------------------- list

  buildList() {
    const time = (tick) => (tick === null ? "" : timeOfTick(tick, this.config.seconds_per_tick, true));
    this.falseAlarms = element("input", { type: "checkbox", onchange: () => this.draw(this.day, this.selected) });
    this.list = new DataTable({
      label: "Failures and false alarms",
      empty: "No failure since 00:00. Choose the scenario Single failure or Stress day, or start one with the form above.",
      key: (outage) => outage.index,
      columns: [
        { name: "Start", cell: (o) => element("button", { type: "button", onclick: () => this.choose(o.index) }, time(o.start_tick)) },
        { name: "gNB", cell: (o) => `gNB ${o.gnb}` },
        { name: "Type", cell: (o) => (o.type ? `${o.type}${o.by_operator ? ", by the operator" : ""}` : "healthy gNB") },
        { name: "State", cell: (o) => element("span", { class: OPEN.includes(o.state) ? "failed-text" : null }, STATES[o.state]) },
        { name: "Declared", cell: (o) => time(o.declared_tick) || "no" },
        { name: "Time to boost", unit: "s", kind: "number", cell: (o) => (o.kind === "failure" && o.compensation_s !== null ? String(o.compensation_s) : "") },
        { name: "Neighbours with +3 dB", cell: (o) => (o.boosted.length ? gnbList(o.boosted) : "none") },
        { name: "Duration", unit: "s", kind: "number", cell: (o) => (o.duration_s === null ? (OPEN.includes(o.state) ? "open" : "") : String(o.duration_s)) },
      ],
    });
  }

  choose(index) {
    this.chosen = index;
    this.draw(this.day, this.selected);
  }

  // -------------------------------------------------------------- one failure

  buildDetail() {
    this.detailTitle = element("h2");
    this.detailText = element("p", { class: "remark" });
    this.scoreChart = new LineChart({ label: "Anomaly score around the failure", height: 96, timeAxis: false });
    this.powerChart = new LineChart({ label: "Tx power of the neighbours around the failure", height: 70 });
    this.scoreName = element("p", { class: "chart-name" });
    this.powerName = element("p", { class: "chart-name" });
    this.maps = new SignalMaps(this.config);
    this.mapNote = element("p", { class: "remark" }, "The boost makes the signal stronger, but the coverage value does not change: one active gNB already reaches all points, and the simulator takes off a fixed amount for each failed or sleeping gNB. At the site itself the signal is too strong, because the model has a distance of almost 0 m there.");
    this.detailRoot = element("section", { class: "block" },
      element("header", {}, this.detailTitle), this.detailText,
      element("div", { class: "history" }, this.scoreName, this.scoreChart.root, this.powerName, this.powerChart.root),
      this.maps.root, this.mapNote);
  }

  /** Read the detail again when the outage changed. An open outage changes at each tick. */
  askDetail(outage) {
    const settled = outage.end_tick ?? (OPEN.includes(outage.state) ? Infinity : outage.declared_tick);
    const moment = Math.min(this.day.now.tick, settled + 12);
    const key = `${this.day.now.run} ${outage.index} ${moment}`;
    if (this.detail?.key === key || this.asking) return;
    this.asking = true;
    this.run(async () => {
      try {
        const answer = await getOutage(this.session.id, outage.index);
        this.detail = { key, run: this.day.now.run, outage: answer };
      } finally {
        this.asking = false;
      }
      this.draw(this.day, this.selected);
    });
  }

  drawDetail(outage) {
    this.detailRoot.hidden = !outage;
    if (!outage) return;
    this.askDetail(outage);
    const detail = this.detail?.outage;
    if (!detail || detail.index !== outage.index || this.detail.run !== this.day.now.run) return;

    const { seconds_per_tick: seconds, limits } = this.config;
    const time = (tick) => timeOfTick(tick, seconds, true);
    const falseAlarm = detail.kind === "false_alarm";
    update(this.detailTitle, falseAlarm ? `False alarm on gNB ${detail.gnb}, ${time(detail.declared_tick)}` : `Failure of gNB ${detail.gnb}, ${time(detail.start_tick)}`);
    update(this.detailText, story(detail, time, limits.checks_in_a_row));
    const from = detail.ticks[0];
    const to = Math.max(detail.ticks.at(-1), from + 24);
    const marks = [
      { tick: detail.start_tick, text: falseAlarm ? "" : "failure", before: true },
      { tick: detail.boost_tick ?? -1, text: falseAlarm ? "declared" : "+3 dB" },
      { tick: detail.end_tick ?? -1, text: "back" }];
    update(this.scoreName, `Score of gNB ${detail.gnb}`, element("br"), `limit ${number(limits.anomaly_score)}`);
    this.scoreChart.draw({
      series: [{ points: detail.ticks.map((tick, i) => [tick, detail.scores[i]]), style: "used" }],
      from, to, secondsPerTick: seconds, low: -0.1, high: 0.2, lines: 3, decimals: 1,
      limit: { value: limits.anomaly_score, text: "" }, marks,
    });
    const neighbours = this.config.gnbs.find((gnb) => gnb.id === detail.gnb).neighbours;
    const same = neighbours.every((id) => detail.tx_power_dbm[id].join() === detail.tx_power_dbm[neighbours[0]].join());
    update(this.powerName, "Tx power of the neighbours, dBm", element("br"), `${gnbList(neighbours)}${same ? ", same line" : ""}`);
    this.powerChart.draw({
      series: neighbours.map((id) => ({ points: detail.ticks.map((tick, i) => [tick, detail.tx_power_dbm[id][i]]), style: "used", step: true })),
      from, to, secondsPerTick: seconds, low: 42, high: 47, lines: 3, decimals: 0, marks: marks.map((mark) => ({ ...mark, text: "" })),
    });
    this.maps.root.hidden = this.mapNote.hidden = falseAlarm;
    if (!falseAlarm) this.maps.draw(detail.maps, detail.gnb);
  }

  // -------------------------------------------------------------- page

  draw(day, selected) {
    this.day = day;
    this.selected = selected;
    this.loop.draw(day);
    this.form.draw(day);
    this.drawChecks();
    const listed = day.outages.filter((o) => this.falseAlarms.checked || o.kind === "failure").reverse();
    const shown = listed.find((o) => o.index === this.chosen) ?? listed[0];
    this.list.draw(listed, { chosen: shown?.index ?? null });
    this.drawDetail(shown);
  }
}

/** The failure in sentences, with the values of the server. */
function story(o, time, checks) {
  const woken = o.woken.length ? ` ${gnbList(o.woken)} had to wake up.` : "";
  if (o.kind === "false_alarm") {
    return `gNB ${o.gnb} worked, but ${checks} checks in a row were under the limit.${o.boosted.length ? ` ${gnbList(o.boosted)} got +3 dB, and the same check removed it because gNB ${o.gnb} was not failed.` : ""}${woken}`;
  }
  const parts = [`The gNB failed at ${time(o.start_tick)}.`];
  if (o.declared_tick !== null) parts.push(`It was declared failed after ${checks} checks, at ${time(o.declared_tick)}.`);
  else if (o.end_tick !== null) parts.push("It was never declared failed.");
  if (o.boost_tick !== null) parts.push(`${gnbList(o.boosted)} got +3 dB after ${duration(o.compensation_s)}.${woken}`);
  if (o.end_tick !== null) parts.push(`The gNB came back at ${time(o.end_tick)}, after ${duration(o.duration_s)}.`);
  if (o.boost_removed_tick !== null) parts.push(`The boost was removed at ${time(o.boost_removed_tick)}.`);
  return `${parts.join(" ")} The simulator decides the duration, not the AI.`;
}
