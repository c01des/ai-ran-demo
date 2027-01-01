// The values of the running simulation for each step of the page Architecture.
// Every value comes from the same messages as the other pages.

import { duration, element, gnbList, hours, kilowatt, modeLabel, number, timeOfTick } from "./format.js";

const percent = (value, decimals = 1) => `${number(value, decimals)}%`;
const time = (day, tick, seconds = true) => timeOfTick(tick, day.config.seconds_per_tick, seconds);
const blocked = (text) => element("span", { class: "blocked-text" }, text);

/** What is known about the last run of a flow. null = it has not run yet. */
const LAST = {
  energy(day) {
    const decision = day.lastDecision;
    return decision && {
      when: `Last decision, ${time(day, decision.tick, false)}`,
      decision,
      policy: day.policies.findLast((p) => p.source === "energy_rapp" && p.tick === decision.tick),
    };
  },
  healing(day) {
    const outage = day.outages.findLast((o) => o.declared_tick !== null);
    return outage && {
      when: `Last case, ${time(day, outage.declared_tick)}`,
      outage,
      policy: outage.policy === null ? null : day.policies[outage.policy],
    };
  },
  intent: (day) => ({ when: `Now, ${time(day, day.now.tick)}`, intents: day.now.intents, limits: day.now.guard_limits }),
  request(day) {
    const policy = day.policies.findLast((p) => p.source === "operator");
    return policy && { when: `Last request, ${time(day, policy.tick)}`, policy };
  },
};

const NOT_YET = {
  energy: "No decision yet in this simulation.",
  healing: "No gNB was declared failed yet in this simulation. You can start a failure on the page Self-healing.",
  request: "No request yet. You can ask for a mode on the page Policies.",
};

const verdictOfPolicy = (policy) => [
  ["Approved", String(policy.approved)],
  ["Blocked", policy.blocked ? blocked(String(policy.blocked)) : "0"],
  ["Coverage, lowest prediction", percent(policy.predicted_coverage_pct)],
  ["Risk, 0 to 1", number(policy.risk, 3)],
];

const NO_POLICY = [["A1 policy", "Not sent, no neighbour could help"]];

const VALUES = {
  "energy.measure": (day, { decision }) => {
    const loads = decision.gnbs.map((gnb) => gnb.load_pct);
    return [
      ["PRB load, mean of 5 min", `${number(Math.min(...loads), 1)} to ${percent(Math.max(...loads))}`],
      ["Power of the network", `${kilowatt(decision.power_before_w)} kW`],
      ["Coverage", percent(decision.coverage_before_pct)],
    ];
  },
  "energy.read": (day, { decision }, selected) => {
    const gnb = decision.gnbs.find((g) => g.id === selected);
    return [
      ["Example", `gNB ${gnb.id}`],
      ["PRB load, mean of 5 min", percent(gnb.load_pct)],
      ["Mode", modeLabel(day, gnb.mode_before)],
      ["SS-RSRP", `${number(gnb.ss_rsrp_dbm, 1)} dBm`],
      ["CQI, MCS", `${gnb.cqi}, ${gnb.mcs}`],
    ];
  },
  "energy.decide": (day, { decision }) => [
    ["Confidence", percent(decision.confidence_pct)],
    ...decision.gnbs.map((gnb) => [`gNB ${gnb.id}`, modeLabel(day, gnb.proposed)]),
  ],
  "energy.policy": (day, { decision, policy }) => (policy
    ? [["A1 policy", policy.policy_id], ["Target", gnbList(policy.gnbs)], ["Confidence", percent(decision.confidence_pct)]]
    : [["A1 policy", `Not sent, confidence ${percent(decision.confidence_pct)}`]]),
  "energy.prepare": (day, { decision, policy }) => (policy
    ? [["Requests", String(policy.gnbs.length)],
      ["Other mode than now", gnbList(decision.gnbs.filter((g) => g.proposed !== g.mode_before).map((g) => g.id))]]
    : [["Requests", "None, the policy was not sent"]]),
  "energy.test": (day, { decision, policy }) => (policy
    ? decision.gnbs.map((gnb) => [`gNB ${gnb.id}`, gnb.verdict === "blocked" ? blocked(`Blocked: ${gnb.reason}`) : "Approved"])
    : [["Tests", "None, the policy was not sent"]]),
  "energy.send": (day, { decision, policy }) => [
    ["E2 actions of the policy", String(policy?.e2_sent ?? 0)],
    ...decision.gnbs.filter((gnb) => gnb.mode_after !== gnb.mode_before || gnb.woken_by_guard).map((gnb) => [
      `gNB ${gnb.id}`,
      element("span", {}, modeLabel(day, gnb.mode_after), gnb.woken_by_guard ? ", woken up by the guard" : null)]),
  ],
  "energy.apply": (day, { decision }) => [
    ["Power before", `${kilowatt(decision.power_before_w)} kW`],
    ["Power after", `${kilowatt(decision.power_after_w)} kW`],
    ["Coverage before", percent(decision.coverage_before_pct)],
    ["Coverage after", percent(decision.coverage_after_pct)],
  ],

  "healing.detect": (day, { outage }) => [
    ["gNB", String(outage.gnb)],
    ["What it was", outage.kind === "false_alarm" ? "False alarm, the gNB worked" : `Failure, type ${outage.type}`],
    [outage.kind === "false_alarm" ? "First check under the limit" : "gNB stopped", time(day, outage.start_tick)],
    ["Declared failed", time(day, outage.declared_tick)],
  ],
  "healing.policy": (day, { policy }) => (policy
    ? [["A1 policy", policy.policy_id], ["Neighbours asked", gnbList(policy.gnbs)]] : NO_POLICY),
  "healing.prepare": (day, { policy }) => (policy
    ? [["A1 policy", policy.policy_id], ["Type", "Self-healing"]] : NO_POLICY),
  "healing.test": (day, { policy }) => (policy ? verdictOfPolicy(policy) : NO_POLICY),
  "healing.send": (day, { outage }) => {
    if (!outage.boosted.length) return [["E2 actions", "None"]];
    const { nominal_tx_power_dbm: nominal } = day.config.gnbs.find((gnb) => gnb.id === outage.boosted[0]);
    return [
      ["Neighbours that help", gnbList(outage.boosted)],
      ["Tx power", `${number(nominal)} to ${number(nominal + day.config.settings.healing_agent.power_boost_db)} dBm`],
      ["Woken up to help", gnbList(outage.woken)],
      ...(outage.kind === "failure" ? [["Time after the failure", duration(outage.compensation_s)]] : []),
    ];
  },
  "healing.end": (day, { outage }) => [
    ["gNB active again", outage.kind === "false_alarm" ? "It never stopped" : outage.end_tick ? time(day, outage.end_tick) : "Not yet"],
    ["Nominal power again", outage.boost_removed_tick ? time(day, outage.boost_removed_tick) : outage.boost_tick ? "Not yet" : "No boost"],
  ],

  "intent.limits": (day, { limits }) => [
    ["Coverage floor", percent(limits.coverage_floor_pct)],
    ["Hours for sleep", hours(limits.sleep_hours)],
  ],
  "intent.compare": (day, { intents: { energy_saving: energy, self_healing: healing } }) => {
    if (!energy && !healing) return [["Active intent", "None"]];
    return [
      ...(energy ? [["Energy target", percent(energy.energy_target_pct, 0)],
        ["Energy saved since then", energy.saved_pct === null ? "not measured" : percent(energy.saved_pct)]] : []),
      ...(healing ? [["Recovery time asked for", duration(healing.recovery_limit_s)],
        ["Longest outage since then", duration(healing.longest_outage_s) || "none"]] : []),
    ];
  },

  "request.ask": (day, { policy }) => [["A1 policy", policy.policy_id], ["Target", gnbList(policy.gnbs)]],
  "request.prepare": (day, { policy }) => [["Requests", String(policy.gnbs.length)]],
  "request.test": (day, { policy }) => verdictOfPolicy(policy),
  "request.send": (day, { policy }) => [["E2 actions", policy.e2_sent ? String(policy.e2_sent) : "None"]],
};

/** These two steps run at every tick, so they show the present moment. */
const PRESENT = {
  "healing.measure": (day) => {
    const failed = day.now.cells.filter((cell) => cell.mode === "failed").map((cell) => cell.id);
    return [["Failed now", gnbList(failed)], ["Coverage", percent(day.now.coverage_pct)]];
  },
  "healing.read": (day) => {
    const scores = day.checks.at(-1)?.scores;
    if (!scores) return [["Scores", "The healing loop is switched off"]];
    const limit = day.config.limits.anomaly_score;
    return day.config.gnbs.map((gnb, i) =>
      [`Score of gNB ${gnb.id}`, `${number(scores[i], 3)}${scores[i] < limit ? ", under the limit" : ""}`]);
  },
};

/** Returns { when, rows } or { empty: text } for one step. */
export function stepValues(flow, step, day, selected) {
  const key = `${flow}.${step}`;
  if (PRESENT[key]) return { when: `Now, ${time(day, day.now.tick)}`, rows: PRESENT[key](day) };
  if (key === "intent.write") {
    const example = day.config.intent_examples.find((intent) => intent.valid);
    return { when: "Example", rows: [["Sentence", example.text]] };
  }
  if (!VALUES[key]) return { rows: [] };
  const last = LAST[flow](day);
  return last ? { when: last.when, rows: VALUES[key](day, last, selected) } : { empty: NOT_YET[flow] };
}
