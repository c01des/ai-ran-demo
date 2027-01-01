// The texts of the page Architecture. The blocks, the arrows and the order of the steps
// are in webapp/architecture.py. Each text with a limit or a time reads the configuration (c).

import { number } from "./format.js";

const minutes = (c) => c.seconds_per_decision / 60;
const boost = (c) => number(c.settings.healing_agent.power_boost_db);

/** note = second line in the drawing, does = what it does here, real = in a real network. */
export const BLOCK_TEXTS = {
  dashboard: {
    note: "this page",
    does: () => "Shows the network. Here you also act as the operator: you write an intent, or you ask for a mode. The page reads the logs of all blocks after each tick. These reading lines are not drawn.",
    real: "The screen of the operator",
  },
  parser: {
    note: "fixed rules, no AI",
    does: () => "Finds the values in an English sentence: energy target, coverage floor, hours, recovery time. It uses regular expressions, not a language model. The text is not kept.",
    real: "Part of this project, not of the O-RAN standard",
  },
  validator: {
    note: "possible or not",
    does: () => "Checks that the values are possible. An intent that is refused changes nothing.",
    real: "Part of this project, not of the O-RAN standard",
  },
  state: {
    note: "last network state",
    does: (c) => `Keeps the state of the last tick (${c.seconds_per_tick} s of simulated time), so the four apps read the same values.`,
    real: "Part of this project. In O-RAN, measurements come over O1 and E2",
  },
  energy_rapp: {
    note: "PPO",
    does: (c) => `PPO reads ${c.models.ppo.inputs} values and proposes a mode for each gNB, every ${minutes(c)} min. With a confidence under ${number(c.limits.confidence_pct)}% nothing is sent.`,
    real: "Application of the Non-RT RIC",
  },
  healing_rapp: {
    note: "Isolation Forest",
    does: (c) => `Isolation Forest gives each gNB a score every ${c.seconds_per_tick} s. After ${c.limits.checks_in_a_row} checks in a row under ${number(c.limits.anomaly_score)}, the gNB is declared failed and its neighbours are asked for more power.`,
    real: "Application of the Non-RT RIC",
  },
  a1: {
    note: "queue of policies",
    does: () => "Carries the policies from the Non-RT RIC to the Near-RT RIC. A policy has a type, target gNBs and parameters. Each xApp takes only its own type.",
    real: "REST interface between the two RICs. Here it is a Python call",
  },
  energy_xapp: {
    note: "one gNB at a time",
    does: () => "Asks the guard for each gNB, wake-ups first. It sends an action only if the guard approves it and if the mode changes. It also wakes up the gNBs that the guard names.",
    real: "Application of the Near-RT RIC",
  },
  guard: {
    note: "test on a copy",
    does: () => "Tests each request on a copy of the network and compares coverage, power, load and signal with the limits. It answers yes or no with a reason. It also names a sleeping gNB that must wake up, because its load is back or a neighbour has failed.",
    real: "Part of this project, not of the O-RAN standard",
  },
  healing_xapp: {
    note: "power of the neighbours",
    does: (c) => `Asks the guard once for the complete policy, then gives the neighbours +${boost(c)} dB. When the gNB is active again, it sets the nominal power again.`,
    real: "Application of the Near-RT RIC",
  },
  e2: {
    note: "one action for one gNB",
    does: () => "Changes the mode or the Tx power of a gNB. Every action of the two xApps goes through it.",
    real: "E2AP messages to the gNB. Here it is a Python call",
  },
  simulator: {
    note: "",
    does: (c) => `${c.gnbs.length} gNBs. Every ${c.seconds_per_tick} s it calculates load, power and signal. It makes the copy for the guard. A failure comes from the scenario or from the button on the page Self-healing, not from the AI.`,
    real: "Real gNBs of an operator",
  },
};

/** What goes along each arrow. */
export const ARROW_TEXTS = {
  "simulator>state": "load, power, signal and mode of each gNB",
  "state>energy_rapp": "network state",
  "state>healing_rapp": "network state",
  "energy_rapp>a1": "A1 policy, type Energy saving",
  "healing_rapp>a1": "A1 policy, type Self-healing",
  "a1>energy_xapp": "policies of the type Energy saving",
  "a1>healing_xapp": "policies of the type Self-healing",
  "state>energy_xapp": "present mode of each gNB",
  "state>healing_xapp": "is the failed gNB active again?",
  "energy_xapp>guard": "request for one gNB",
  "healing_xapp>guard": "complete policy",
  "simulator>guard": "copy of the present network",
  "energy_xapp>e2": "E2 action: new mode",
  "healing_xapp>e2": "E2 action: new Tx power",
  "e2>simulator": "change of one gNB",
  "dashboard>parser": "text of the intent",
  "parser>validator": "values found in the text",
  "validator>guard": "coverage floor and hours",
  "dashboard>a1": "A1 policy of the operator",
};

/** These two arrows have two directions: this comes back. */
export const ANSWER_TEXTS = {
  "energy_xapp>guard": "verdict with the reason, and gNBs to wake up",
  "healing_xapp>guard": "verdict with the reason",
};

export const LAYERS = [
  ["smo", "SMO", "The side of the operator: this page and the intents."],
  ["non_rt", "Non-RT RIC", "Two AI models propose. They cannot change the network."],
  ["near_rt", "Near-RT RIC", "Tests each proposal on a copy, then acts."],
  ["ran", "RAN", "Six simulated gNBs. No live network is connected."],
];

export const FLOW_TEXTS = {
  energy: { name: "Energy saving", page: "energy", more: "All decisions of the day" },
  healing: { name: "Self-healing", page: "healing", more: "All failures and false alarms" },
  intent: { name: "Intent", page: "intents", more: "Write an intent" },
  request: { name: "Operator request", page: "policies", more: "Ask for a mode" },
};

export const STEP_TEXTS = {
  "energy.measure": {
    title: "The simulator sends the network state",
    text: (c) => `Every ${c.seconds_per_tick} s of simulated time, it calculates load, power and signal of each gNB. The State Manager keeps the result.`,
  },
  "energy.read": {
    title: "The energy rApp reads the state",
    text: (c) => `Every ${minutes(c)} min. PPO receives ${c.models.ppo.inputs} values, 10 for each gNB.`,
  },
  "energy.decide": {
    title: "PPO proposes a mode for each gNB",
    text: (c) => `The confidence is the probability that PPO gives to its choice awake or asleep, mean of the gNBs. Under ${number(c.limits.confidence_pct)}% the proposal stops here.`,
  },
  "energy.policy": {
    title: "The proposal becomes an A1 policy",
    text: () => "One policy for all gNBs. It waits in the queue of the A1 Client.",
  },
  "energy.prepare": {
    title: "The energy xApp takes the policy",
    text: () => "It makes one request for each gNB, wake-ups first, and reads the present mode from the State Manager.",
  },
  "energy.test": {
    title: "The Safety Guard tests each request",
    text: () => "The guard applies the request to a copy of the network and compares the result with its limits. The network itself does not change.",
  },
  "energy.send": {
    title: "The xApp sends the approved changes",
    text: () => "An E2 action leaves only if the guard approved it and if the mode is different. The guard can also wake up a gNB without a policy.",
  },
  "energy.apply": {
    title: "The network changes",
    text: (c) => `The E2 Client changes the gNBs in the simulator. The State Manager receives the result ${c.seconds_per_tick} s later, and the loop starts again.`,
  },
  "healing.measure": {
    title: "The simulator sends the network state",
    text: (c) => `Every ${c.seconds_per_tick} s of simulated time. A failed gNB has no load and sends no signal.`,
  },
  "healing.read": {
    title: "The healing rApp reads the state",
    text: (c) => `At every tick. Isolation Forest receives ${c.models.isolation_forest.inputs} values for each gNB and gives a score. Under ${number(c.limits.anomaly_score)} = unusual.`,
  },
  "healing.detect": {
    title: "Is the gNB declared failed?",
    text: (c) => `Only after ${c.limits.checks_in_a_row} checks in a row under ${number(c.limits.anomaly_score)}. It can be a false alarm: a healthy gNB with a rare load.`,
  },
  "healing.policy": {
    title: "The rApp sends an A1 policy at once",
    text: (c) => `It asks the neighbours of the gNB for +${boost(c)} dB. There is no confidence limit in this loop.`,
  },
  "healing.prepare": {
    title: "The healing xApp takes the policy",
    text: () => "It takes only policies of the type Self-healing, and reads the present state of the gNBs.",
  },
  "healing.test": {
    title: "The Safety Guard tests the policy",
    text: (c) => `One test for the complete policy. The coverage floor is not applied here. The coverage must not drop by more than ${number(100 * c.settings.safety_guard.max_coverage_drop_healing_pct)} points.`,
  },
  "healing.send": {
    title: "The neighbours help",
    text: () => "The E2 Client raises their Tx power. A neighbour that is asleep wakes up. The AI does not repair the failed gNB.",
  },
  "healing.end": {
    title: "The gNB is active again",
    text: () => "The simulator decides when. The xApp sees it in the network state and sets the neighbours back to the nominal Tx power.",
  },
  "intent.write": {
    title: "The operator writes a sentence",
    text: () => "In English, on the page Intents. The text goes to the Intent Parser.",
  },
  "intent.check": {
    title: "The values are found and checked",
    text: () => "The parser finds the values with fixed rules. The validator refuses values that are not possible.",
  },
  "intent.limits": {
    title: "The guard receives new limits",
    text: () => "The coverage floor and the hours become limits of the Safety Guard. From now on they apply to each energy policy.",
  },
  "intent.compare": {
    title: "The targets are compared with the result",
    text: () => "The energy target and the recovery time are not commands. They do not change the decisions of PPO. The page only compares them with the measured values.",
  },
  "request.ask": {
    title: "The operator asks for a mode",
    text: () => "On the page Policies. The request is an A1 policy, like a policy of PPO.",
  },
  "request.prepare": {
    title: "The energy xApp takes the policy",
    text: () => "The same xApp and the same way as for PPO.",
  },
  "request.test": {
    title: "The Safety Guard tests each request",
    text: () => "The operator has no special rights: the guard can also block this request.",
  },
  "request.send": {
    title: "Only approved changes are sent",
    text: () => "The E2 Client changes the gNBs in the simulator.",
  },
};
