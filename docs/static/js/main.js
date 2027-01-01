// Start: read the configuration, start a simulation, draw each message.

import * as api from "./api.js";
import { Day } from "./day.js";
import { element } from "./format.js";
import { EnergyPage } from "./energy_page.js";
import { OverviewPage } from "./overview_page.js";
import { ArchitecturePage } from "./architecture_page.js";
import { CellsPage } from "./cells_page.js";
import { HealingPage } from "./healing_page.js";
import { PoliciesPage } from "./policies_page.js";
import { IntentsPage } from "./intents_page.js";
import { PerformancePage } from "./performance_page.js";
import { ResultsPage } from "./results_page.js";
import { AboutPage } from "./about_page.js";
import {
  currentPage, drawGnbPanel, drawNavigation, drawTopBar,
  hideBanner, showBanner, showsSimulation, startGnbPanel, startTopBar,
} from "./frame.js";

const root = document.getElementById("page");
const session = { id: null, day: null };
const CONNECTION_LOST = "Connection lost. Trying again.";
let config;
let pages = {};        // name in the address -> page object
let selectedGnb = 0;
let stream = null;
let drawingPlanned = false;
let simulationState = api.START_TEXT;

/** Draw at most once per screen refresh, also when many messages arrive. */
function planDrawing() {
  if (drawingPlanned || waiting()) return;
  drawingPlanned = true;
  requestAnimationFrame(() => {
    drawingPlanned = false;
    if (!waiting()) draw(); // the visitor can open another page before this moment
  });
}

/** A page of the simulation has nothing to show before the first message. */
const waiting = () => showsSimulation() && !session.day?.now;

function draw() {
  if (session.day?.now) {
    drawTopBar(session.day);
    drawGnbPanel(session.day, selectedGnb);
  }
  pages[currentPage()].draw(session.day, selectedGnb);
}

function selectGnb(id) {
  selectedGnb = id;
  draw();
}

/** Execute a button. An error is shown and does not stop the page. */
async function run(serverCall) {
  try {
    await serverCall();
  } catch (error) {
    if (error.status === 404) simulationEnded();
    else showBanner(error.message, { label: "Close", action: () => hideBanner() });
  }
}

function openPage() {
  drawNavigation();
  if (waiting()) root.replaceChildren(element("p", { class: "empty" }, simulationState));
  else pages[currentPage()].open(root);
  window.scrollTo(0, 0);
  planDrawing();
}

function simulationEnded() {
  // The browser also calls this when it leaves the page. So the number of the
  // simulation is kept, and a reload can continue it.
  stream?.close();
  showBanner(api.END_TEXT, { label: "Start a new simulation", action: connectAgain });
}

function connectAgain() {
  api.saveSession(null);
  return connect();
}

/** Start a simulation, or continue the one of this browser tab after a reload. */
async function connect() {
  try {
    const known = api.savedSession();
    session.id = known ?? (await api.startSession(config.scenarios[0].id)).id;
    api.saveSession(session.id);
    session.day = new Day(config);
    hideBanner();
    stream = api.openStream(session.id, {
      onMessage(message) {
        hideBanner(CONNECTION_LOST);
        const first = !session.day.now;
        const restarted = session.day.add(message);
        if (first || restarted) Object.values(pages).forEach((page) => page.restart?.());
        if (first && showsSimulation()) openPage();
        planDrawing();
      },
      onLost: () => showBanner(CONNECTION_LOST),
      onEnded() {
        // After a reload the old simulation can be gone: start a new one without a question
        if (known && !session.day.now) connectAgain();
        else simulationEnded();
      },
    });
  } catch (error) {
    simulationState = "No simulation is running.";
    openPage();
    showBanner(error.message, { label: "Try again", action: connectAgain });
  }
}

async function start() {
  try {
    config = await api.getConfig();
  } catch (error) {
    showBanner(error.message, { label: "Try again", action: () => location.reload() });
    return;
  }
  const context = { config, session, run, select: selectGnb };
  pages = {
    overview: new OverviewPage(context),
    architecture: new ArchitecturePage(context),
    cells: new CellsPage(context),
    energy: new EnergyPage(context),
    healing: new HealingPage(context),
    policies: new PoliciesPage(context),
    intents: new IntentsPage(context),
    performance: new PerformancePage(context),
    results: new ResultsPage(context),
    about: new AboutPage(context),
  };
  startTopBar(config, session, run);
  startGnbPanel(config, selectGnb);
  openPage();
  window.addEventListener("hashchange", openPage);
  window.addEventListener("resize", planDrawing);
  await connect();
}

start();
