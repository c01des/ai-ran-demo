// One policy with its complete chain: source, A1 policy, verdict of the guard, E2 action.

import { element, gnbList, kilowatt, modeLabel, number, timeOfTick } from "./format.js";
import { fixedTable } from "./table.js";

export const SOURCES = { energy_rapp: "PPO, energy rApp", healing_rapp: "Isolation Forest, healing rApp", operator: "Operator" };
export const TYPES = { ENERGY_SAVING: "Energy saving", SELF_HEALING: "Self-healing" };

function origin(policy) {
  if (policy.source === "energy_rapp") return `PPO proposed a mode for each gNB with confidence ${number(policy.confidence_pct, 1)}%.`;
  if (policy.source === "operator") return "The operator asked for a mode.";
  const scores = Object.entries(policy.anomaly_scores).map(([gnb, score]) => `gNB ${gnb} ${number(score, 3)}`);
  return `Isolation Forest declared ${gnbList(policy.failed_gnbs)} failed. Score: ${scores.join(", ")}.`;
}

function request(day, { request: wanted }) {
  const boost = wanted[0].tx_power_delta_db;
  if (boost) return element("span", {}, `Tx power +${number(boost)} dB, `, modeLabel(day, wanted[0].sleep_mode));
  return modeLabel(day, wanted[0].sleep_mode);
}

/** What the E2 interface did for the gNBs of one check. */
function e2Result(check, actions) {
  if (!check.approved) return "Not sent";
  const own = actions.filter((action) => check.gnbs.includes(action.gnb));
  if (!own.length) return "No change needed";
  const failed = own.find((action) => !action.success);
  return failed ? `Error: ${failed.error}` : "Applied";
}

export function policyDetail(day, policy) {
  const { seconds_per_tick: seconds } = day.config;
  const step = (name, ...content) => [element("dt", {}, name), element("dd", {}, ...content)];
  return element("div", { class: "chain" },
    element("dl", {},
      ...step("Source", origin(policy)),
      ...step("A1 policy", `${policy.policy_id}, type ${policy.type}, sent at ${timeOfTick(policy.tick, seconds, true)}.`),
      ...step("Guard and E2", "The guard tested each line on a copy of the network, in this order. Only an approved line is sent on E2.")),
    fixedTable(
      ["gNB", "Request", "Verdict", ["Risk", "0 to 1"], ["Coverage", "predicted, %"], ["Power", "predicted, kW"], "E2 action"],
      policy.checks.map((check) => [
        gnbList(check.gnbs), request(day, check),
        check.approved ? "Approved" : element("span", { class: "blocked-text" }, `Blocked: ${check.reason}`),
        number(check.risk, 3), number(check.predicted_coverage_pct, 1), kilowatt(check.predicted_power_w),
        e2Result(check, policy.actions)]),
      { caption: `Verdicts of policy ${policy.policy_id}`, numbers: [3, 4, 5] }));
}
