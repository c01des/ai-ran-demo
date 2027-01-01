// The page "About": how the demo works, its equations and its limits.
// Values of the YAML files and of the saved models come from the server.
// tests/test_webapp_pages.py compares the equations with the engine.

import { element, hours, number } from "./format.js";
import { fixedTable } from "./table.js";

const block = (title, ...content) => element("section", { class: "block" }, element("header", {}, element("h2", {}, title)), ...content);
const list = (...items) => element("ul", { class: "plain-list" }, ...items.map((item) => element("li", {}, item)));

export class AboutPage {
  constructor({ config }) {
    const { settings, limits, models, traffic, modes } = config;
    const { energy_agent: ppo, healing_agent: forest, energy_model: energy, simulation } = settings;
    const weights = ppo.reward_weights;
    const power = (id) => number(modes.find((mode) => mode.id === id).power_w);
    const trainingDays = Math.round(models.ppo.training_decisions / (config.ticks_per_day * config.seconds_per_tick / config.seconds_per_decision));
    const nominal = config.gnbs[0].nominal_tx_power_dbm;

    this.content = [
      element("h1", {}, "About"),
      element("p", { class: "intro" },
        `A student project about two automatic loops for a 5G radio network: one saves energy, one reacts to failures. Everything runs in a simulator of ${config.gnbs.length} gNBs. There is no real network and no data of an operator.`),

      block("The way of a decision",
        fixedTable(["Step", "Part", "What it does here", "In a real network"], [
          ["1", "Simulator", `Calculates load, power and signal of each gNB every ${config.seconds_per_tick} s of simulated time.`, "gNBs send measurements over E2 and O1"],
          ["2", "rApp", `Energy: PPO proposes a mode for each gNB every ${config.seconds_per_decision / 60} min. Healing: Isolation Forest checks each gNB every ${config.seconds_per_tick} s.`, "Application of the Non-RT RIC"],
          ["3", "A1 policy", "The proposal becomes a policy with a type, target gNBs and parameters.", "REST interface between the two RICs"],
          ["4", "xApp", "Reads the policy and prepares one action for each gNB.", "Application of the Near-RT RIC"],
          ["5", "Safety Guard", "Tests the action on a copy of the simulator. It blocks the action if a limit is broken.", "Part of this project, not of the O-RAN standard"],
          ["6", "E2 action", "Changes the mode or the Tx power of the gNB in the simulator.", "E2AP messages to the gNB"],
        ], { caption: "The way of a decision" }),
        element("p", { class: "remark" }, "A1 and E2 are Python calls inside one program. They keep the roles of O-RAN, but they are not the real protocols.")),

      element("div", { class: "columns two" },
        block("Energy saving: PPO",
          fixedTable(["", "Value"], [
            ["Inputs", `${models.ppo.inputs} values, 10 for each gNB: PRB load (mean of 5 min), active or not, SS-RSRP, failed or not, time of day (sine and cosine), CQI, MCS, SS-RSRQ, MIMO layers`],
            ["Output", `One of ${modes.length} modes for each gNB`],
            ["Network", `${models.ppo.hidden_layers.length} hidden layers with ${models.ppo.hidden_layers.join(" and ")} neurons`],
            ["Training", `${models.ppo.training_decisions.toLocaleString("en-GB")} decisions, about ${trainingDays} simulated days with failures, learning rate ${ppo.learning_rate}, gamma ${ppo.gamma}`],
            ["Reward", `${number(weights.energy_saved_pct, 2)} x energy saved - ${number(weights.coverage_penalty, 2)} x coverage under the floor - ${number(weights.qos_violation_penalty, 2)} x number of QoS violations - ${number(weights.sleep_mode_cost_penalty, 2)} x cost of the sleep mode + ${number(weights.mimo_efficiency_bonus, 2)} x MIMO match`],
            ["Confidence", `Probability that PPO gives to its choice awake or asleep, mean of the gNBs. Under ${number(limits.confidence_pct)}% no policy is sent`],
          ], { caption: "Energy saving" }),
          element("p", { class: "remark" }, "PPO is not trained during the demo. QoS violation: too much load, a low CQI, or a gNB asleep with too much load.")),
        block("Self-healing: Isolation Forest",
          fixedTable(["", "Value"], [
            ["Inputs", `${models.isolation_forest.inputs} values for each gNB: PRB load, SS-RSRP, alarm of the simulator, and two estimates: handover (from the load) and throughput (from the load and the SS-RSRP)`],
            ["Output", `A score. Under ${number(limits.anomaly_score)} = unusual`],
            ["Model", `${models.isolation_forest.trees} trees, ${models.isolation_forest.samples_per_tree} samples in each tree`],
            ["Training", `Simulated normal day, without a failure. ${number(100 * forest.contamination)}% of these samples lie under the limit`],
            ["Decision", `${limits.checks_in_a_row} checks in a row under the limit = failed`],
            ["Action", `+${number(forest.power_boost_db)} dB for each neighbour, from ${number(nominal)} to ${number(config.gnbs[0].max_tx_power_dbm)} dBm. A sleeping neighbour wakes up`],
          ], { caption: "Self-healing" }),
          element("p", { class: "remark" }, "A failed gNB is found because its load is 0. No tree tests the alarm or the SS-RSRP, because these two values never changed in the training. A healthy gNB with a rare load (under 3%, near 26%, over 61%) also gets a score under 0, so there are false alarms. Each failure is a complete stop, so the detection is easier than in a real network."))),

      block("Equations of the simulator",
        fixedTable(["Quantity", "Equation", "Remark"], [
          ["Load", `About ${number(traffic.night_pct)}% PRB from 22:00 to 06:00, ${number(traffic.day_pct)} to ${number(traffic.midday_pct)}% from 08:00 to 20:00, highest at 14:00`, `The same curve for all gNBs, plus random noise with a standard deviation of ${number(traffic.noise_points)} points`],
          ["Power, active", `${number(energy.idle_watts_per_gnb)} W + ${number(energy.linear_slope_watts_per_pct)} W x PRB load in % + ${number(energy.watts_per_mimo_layer)} W x MIMO layers`, `At most ${number(energy.active_watts_per_gnb)} W`],
          ["Power, asleep", `${power("shallow_sleep")} W shallow, ${power("deep_sleep")} W deep, ${power("extreme_deep_sleep")} W extreme deep`, `${Object.values(energy.sleep_mode_power_fractions).map((part) => `${number(100 * part)}%`).join(", ")} of ${number(energy.idle_watts_per_gnb)} W`],
          ["Path loss in dB", "38.4 + 35 x log10(distance in m)", "No antenna gain, no shadowing, no buildings"],
          ["SS-RSRP in dBm", "Tx power - path loss", `In the tables: at the cell edge, ${number(simulation.distance_between_cells_m)} m`],
          ["Coverage in %", `Share of ${config.coverage_points.length} points with at least ${number(limits.ss_rsrp_dbm)} dBm, minus 0.5 point for each gNB in deep sleep and 1.5 points for each gNB in extreme deep sleep or failed`, "One active gNB already reaches all points"],
          ["SS-RSRQ in dB", "-3 - 12 x PRB load (0 to 1)", "Function of the load only"],
          ["CQI", "15 - 10 x PRB load (0 to 1), rounded", "Function of the load only"],
          ["MCS", "2 x CQI, at most 31", "Function of the load only"],
          ["Energy saved", "1 - energy used / energy of the twin", "The twin is the same network at the same moment with no gNB asleep"],
        ], { caption: "Equations of the simulator" })),

      element("div", { class: "columns two" },
        block("Limits of the Safety Guard",
          fixedTable(["Rule", "Limit"], [
            ["Lowest coverage", `${number(limits.coverage_floor_pct)}%, or the value of an intent. Not applied to self-healing`],
            ["Coverage drop of one action", `${number(limits.coverage_drop_points)} points, ${number(100 * settings.safety_guard.max_coverage_drop_healing_pct)} points for self-healing`],
            ["Power increase of one action", `${number(limits.power_increase_pct)}%. Not applied to a wake-up`],
            ["Load for sleep", `under ${number(limits.sleep_load_pct)}% PRB, mean of 5 min`],
            ["Next to a failed gNB", "no sleep, the gNB must help"],
            ["Hours for sleep", `${hours(null)}, or the hours of an intent`],
            ["Signal after the action", `${number(settings.safety_guard.min_rsrp_margin_db)} dB over ${number(limits.ss_rsrp_dbm)} dBm, CQI at least ${settings.safety_guard.min_cqi_after_action}`],
          ], { caption: "Limits of the Safety Guard" }),
          element("p", { class: "remark" }, "The guard also wakes up a sleeping gNB when its load comes back or when a neighbour has failed.")),
        block("Known limits",
          list(
            "The load of a sleeping or failed gNB is lost. The simulator does not move it to the neighbours. The page shows it as load not served.",
            `Coverage is a simple model. One active gNB reaches all points, so the value is 100% minus a fixed amount for each sleeping gNB. Near an antenna the signal is too strong: ${number(nominal - 38.4, 1)} dBm at the site.`,
            "The boost makes the signal stronger, but it does not change the coverage value.",
            "All gNBs have almost the same load. A network with different sites is a harder problem.",
            "The type of a failure is only a label. Each failure stops the gNB completely, and the simulator decides when it restarts. The AI does not repair a gNB.",
            "A false alarm wakes up sleeping neighbours, so it costs some energy.",
            "The energy target of an intent is compared with the result. It does not change the decisions of PPO.",
          ))),
      element("p", { class: "font-note" }, "Font: Source Sans Pro, Adobe, SIL Open Font License."),
    ];
  }

  open(root) {
    root.replaceChildren(...this.content);
  }

  draw() {} // nothing here changes with the simulation
}
