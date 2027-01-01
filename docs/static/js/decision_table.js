// One energy decision: what PPO read, what it proposed, the verdict and the result.

import { element, kilowatt, number } from "./format.js";

/** The timer of a browser is too slow for a shorter time. */
const answerTime = (ms) => (ms < 1 ? "less than 1 ms" : `${number(ms, 1)} ms`);

/** The sentence over the table. */
export function decisionFacts(decision, limits) {
  const b = (text) => element("b", {}, text);
  return [
    "Confidence ", b(`${number(decision.confidence_pct, 1)}%`), `, limit ${number(limits.confidence_pct)}%. `,
    "PPO answered in ", b(answerTime(decision.decision_time_ms)), ". ",
    "Power ", b(`${kilowatt(decision.power_before_w)} kW`), " before, ", b(`${kilowatt(decision.power_after_w)} kW`), " after. ",
    "Coverage ", b(`${number(decision.coverage_before_pct, 1)}%`), " before, ", b(`${number(decision.coverage_after_pct, 1)}%`),
    " after.",
  ];
}

export function decisionTable(decision, day, selected, select) {
  const group = (text, columns, start = true) =>
    element("th", { colspan: columns, scope: "colgroup", class: start ? "start" : null }, text);
  const head = (name, unit, classes = null) =>
    element("th", { scope: "col", class: classes }, name, unit ? element("small", {}, unit) : null);
  return element("table", {},
    element("thead", {},
      element("tr", {}, element("td"), group("What PPO read", 7), group("Proposal", 1), group("Safety Guard", 1), group("Result", 1)),
      element("tr", {},
        head("gNB"),
        head("PRB load", "5 min, %", "number start"), head("Mode"), head("SS-RSRP", "dBm", "number"),
        head("SS-RSRQ", "dB", "number"), head("CQI", null, "number"), head("MCS", null, "number"),
        head("MIMO", "layers", "number"),
        head("PPO proposes", null, "start"), head("Verdict", null, "start"), head("Mode after", null, "start"))),
    element("tbody", {}, ...decision.gnbs.map((gnb) => row(gnb, day, selected, select))));
}

function row(gnb, day, selected, select) {
  const mode = (id) => element("span", { class: `mode ${id}` }, day.modeName(id));
  const cell = (content, name = null) => element("td", { class: name }, content);
  return element("tr", { class: gnb.id === selected ? "chosen" : null },
    cell(element("button", { type: "button", onclick: () => select(gnb.id) }, `gNB ${gnb.id}`)),
    cell(number(gnb.load_pct, 1), "number start"),
    cell(mode(gnb.mode_before)),
    cell(number(gnb.ss_rsrp_dbm, 1), "number"),
    cell(number(gnb.ss_rsrq_db, 1), "number"),
    cell(number(gnb.cqi), "number"),
    cell(number(gnb.mcs), "number"),
    cell(number(gnb.mimo_layers), "number"),
    cell(mode(gnb.proposed), "start"),
    cell(verdict(gnb, day.config.limits), `start ${gnb.verdict}`),
    element("td", { class: "start" }, mode(gnb.mode_after),
      gnb.woken_by_guard ? ", woken up by the guard" : null));
}

function verdict(gnb, limits) {
  if (gnb.verdict === "blocked") return `Blocked: ${gnb.reason}`;
  if (gnb.verdict === "approved") return "Approved";
  return `Not sent, confidence under ${number(limits.confidence_pct)}%`;
}
