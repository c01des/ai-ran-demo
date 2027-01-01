// The version without a server. build_site.py puts this file in the place of
// webapp/static/js/api.js. Same functions, but the answers come from engine_worker.js.

/** An answer of the simulation that is not a success. */
export class ServerError extends Error {
  constructor(status, detail) {
    super(detail);
    this.status = status;
  }
}

export const START_TEXT = "Loading the simulation into your browser. The first time, this can take half a minute.";
export const END_TEXT = "This simulation has stopped after an error.";

let worker = null;
let listener = null;       // the functions given to openStream()
let lastNumber = 0;
const waiting = new Map(); // number of the call -> function that receives the answer

function startWorker() {
  worker = new Worker(new URL("./engine_worker.js", import.meta.url), { type: "module" });
  worker.onmessage = ({ data }) => {
    if (data.news) listener?.onMessage(data.news);
    else if (data.ended) listener?.onEnded();
    else {
      waiting.get(data.number)(data);
      waiting.delete(data.number);
    }
  };
}

async function call(name, ...values) {
  if (!worker) startWorker();
  const number = ++lastNumber;
  const { status, content } = await new Promise((receive) => {
    waiting.set(number, receive);
    worker.postMessage({ number, name, values });
  });
  if (status === 0) {
    worker?.terminate();
    worker = null; // "Try again" loads everything again
    throw new ServerError(0, "The simulation could not be loaded. It needs a recent browser and access to cdn.jsdelivr.net.");
  }
  if (status >= 400) throw new ServerError(status, content.detail);
  return content;
}

async function file(name) {
  const answer = await fetch(new URL(`../../data/${name}`, import.meta.url)).catch(() => null);
  if (!answer?.ok) throw new ServerError(0, "The page could not be loaded completely. Check the connection.");
  return answer.json();
}

export const getConfig = () => file("config.json");
export const getResults = () => file("results.json");
export const startSession = (scenario) => call("startSession", scenario);
export const getDecision = (id, index) => call("getDecision", id, index);
export const getPolicy = (id, index) => call("getPolicy", id, index);
export const getOutage = (id, index) => call("getOutage", id, index);
export const setClock = (id, running, speed) => call("setClock", id, running, speed);
export const skip = (id, to) => call("skip", id, to);
export const reset = (id, scenario) => call("reset", id, scenario);

// Operator
export const setLoops = (id, loops) => call("setLoops", id, loops);
export const injectFailure = (id, gnb, type, ticks) => call("injectFailure", id, gnb, type, ticks);
export const requestMode = (id, gnbs, mode) => call("requestMode", id, gnbs, mode);
export const sendIntent = (id, text) => call("sendIntent", id, text);
export const removeIntents = (id) => call("removeIntents", id);

// The simulation lives in the page, so a reload always starts a new one
export const savedSession = () => null;
export const saveSession = () => {};

/** Receive the simulation. onMessage(message), onEnded() = it stopped after an error. */
export function openStream(id, { onMessage, onEnded }) {
  listener = { onMessage, onEnded };
  worker.postMessage({ name: "stream" });
  return { close: () => { listener = null; } };
}
