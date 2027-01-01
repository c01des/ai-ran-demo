// The fixed frame: top bar, navigation and the panel of the selected gNB.

import * as api from "./api.js";
import { element, number, timeOfTick } from "./format.js";

const PAGES = [
  ["overview", "Overview"], ["architecture", "Architecture"], ["cells", "Cells"], ["energy", "Energy saving"],
  ["healing", "Self-healing"], ["policies", "Policies"], ["intents", "Intents"],
  ["performance", "Performance"], ["results", "Results"], ["about", "About"],
];
const WITHOUT_PANEL = ["architecture", "results", "about"]; // these pages open before the simulation is ready

const byId = (id) => document.getElementById(id);

// ---------------------------------------------------------------- top bar

/** Connect the buttons. run(call) executes a server call and shows its errors. */
export function startTopBar(config, session, run) {
  byId("speeds").append(...config.speeds.map((speed) =>
    element("button", {
      type: "button",
      "data-speed": speed,
      title: `${speed} simulated ${speed === 1 ? "second" : "seconds"} per second`,
      onclick: () => run(() => api.setClock(session.id, session.day.now.running, speed)),
    }, `x${speed}`)));
  byId("scenario").append(...config.scenarios.map((s) =>
    element("option", { value: s.id, title: s.description }, s.name)));

  byId("play").onclick = () =>
    run(() => api.setClock(session.id, !session.day.now.running, session.day.now.speed));
  byId("skip-hour").onclick = () => run(() => api.skip(session.id, "next_hour"));
  byId("skip-day").onclick = () => run(() => api.skip(session.id, "end_of_day"));
  byId("reset").onclick = () => run(() => api.reset(session.id, session.day.now.scenario));
  byId("scenario").onchange = (event) => run(() => api.reset(session.id, event.target.value));
}

export function drawTopBar(day) {
  const { now, config } = day;
  byId("controls").inert = false; // there is a simulation, so the buttons can work
  const time = (tick, seconds) => timeOfTick(tick, config.seconds_per_tick, seconds);
  const ticksPerHour = 3600 / config.seconds_per_tick;
  const nextHour = Math.min((Math.floor(now.tick / ticksPerHour) + 1) * ticksPerHour, config.ticks_per_day);

  byId("clock-time").textContent = time(now.tick, true);
  byId("clock-state").textContent =
    now.finished ? "End of the day"
    : now.skipping_to !== null ? `Calculating to ${time(now.skipping_to)}`
    : now.running ? "Simulated time" : "Paused";
  byId("play").textContent = now.running ? "Pause" : "Play";
  byId("play").disabled = now.finished;
  byId("skip-hour").textContent = `Skip to ${time(nextHour)}`;
  byId("skip-hour").hidden = nextHour === config.ticks_per_day; // the other button does the same
  byId("skip-hour").disabled = byId("skip-day").disabled = now.finished || now.skipping_to !== null;
  for (const button of byId("speeds").children) {
    button.setAttribute("aria-pressed", String(Number(button.dataset.speed) === now.speed));
  }
  const scenario = byId("scenario");
  if (document.activeElement !== scenario) scenario.value = now.scenario;
}

/** Message over the page. button = { label, action } or nothing. */
export function showBanner(text, button = null) {
  byId("banner").dataset.text = text;
  byId("banner").replaceChildren(
    element("span", {}, text),
    ...(button ? [element("button", { type: "button", onclick: button.action }, button.label)] : []),
  );
  byId("banner").hidden = false;
}

/** Hide the banner. With a text: only if it shows this text. */
export function hideBanner(text = null) {
  if (text === null || byId("banner").dataset.text === text) byId("banner").hidden = true;
}

// ---------------------------------------------------------------- navigation

export function currentPage() {
  const id = location.hash.slice(1);
  return PAGES.some(([page]) => page === id) ? id : PAGES[0][0];
}

/** False for the pages that can be read without the simulation. */
export const showsSimulation = () => !WITHOUT_PANEL.includes(currentPage());

export function drawNavigation() {
  const current = currentPage();
  const [, name] = PAGES.find(([id]) => id === current);
  document.title = `${name} - AI-RAN Autonomous Operations`;
  document.body.classList.toggle("without-panel", !showsSimulation());
  byId("nav-list").replaceChildren(...PAGES.map(([id, label]) =>
    element("li", {}, element("a", {
      href: `#${id}`,
      "aria-current": id === current ? "page" : null,
    }, label))));
}

// ---------------------------------------------------------------- gNB panel

const row = (name, value) => [element("dt", {}, name), element("dd", {}, value)];
let panel;

/** Build the panel once. Only its values change later, so a click is never lost. */
export function startGnbPanel(config, select) {
  panel = {
    title: element("h2", { class: "panel-title" }),
    mode: element("p"),
    buttons: config.gnbs.map((gnb) => element("button", {
      type: "button", "aria-label": `gNB ${gnb.id}`, onclick: () => select(gnb.id),
    }, String(gnb.id))),
    now: element("dl"),
    asleep: element("p", { class: "remark" },
      "This gNB is asleep. Its PRB load is offered but not served: the simulator does not move it to a neighbour."),
    configuration: element("dl"),
  };
  byId("gnb-panel").replaceChildren(
    panel.title, panel.mode,
    element("div", { class: "joined", role: "group", "aria-label": "Select a gNB" }, ...panel.buttons),
    element("h2", {}, "Now"), panel.now, panel.asleep,
    element("h2", {}, "Configuration"), panel.configuration);
}

export function drawGnbPanel(day, selected) {
  byId("gnb-panel").inert = false;
  const cell = day.gnb(selected);
  const config = day.config.gnbs.find((gnb) => gnb.id === selected);
  // A gNB that is asleep or failed sends no signal. The simulator then has no useful value.
  const signal = (value, decimals, unit) =>
    (cell.mode === "active" ? `${number(value, decimals)}${unit}` : "no signal");

  panel.title.textContent = `gNB ${selected}`;
  panel.mode.replaceChildren(element("span", { class: `mode ${cell.mode}` }, day.modeName(cell.mode)));
  panel.buttons.forEach((button, i) =>
    button.setAttribute("aria-pressed", String(day.config.gnbs[i].id === selected)));
  panel.now.replaceChildren(
    ...row("PRB load", `${number(cell.prb_pct, 1)} %`),
    ...row("PRB load, mean of 5 min", `${number(cell.load_pct, 1)} %`),
    ...row("Power", `${number(cell.power_w)} W`),
    ...row("Tx power", signal(cell.tx_power_dbm, 1, " dBm")),
    ...row("SS-RSRP at the cell edge", signal(cell.ss_rsrp_dbm, 1, " dBm")),
    ...row("SS-RSRQ", signal(cell.ss_rsrq_db, 1, " dB")),
    ...row("CQI", signal(cell.cqi, 0, "")),
    ...row("MCS", signal(cell.mcs, 0, "")),
    ...row("MIMO layers", signal(cell.mimo_layers, 0, "")));
  panel.asleep.hidden = ["active", "failed"].includes(cell.mode);
  panel.configuration.replaceChildren(
    ...row("Position x, y", `${config.x_m}, ${config.y_m} m`),
    ...row("Neighbours", config.neighbours.join(", ")),
    ...row("Tx power, nominal", `${number(config.nominal_tx_power_dbm)} dBm`),
    ...row("Tx power, maximum", `${number(config.max_tx_power_dbm)} dBm`),
    ...row("Bandwidth", `${config.bandwidth_mhz} MHz`));
}
