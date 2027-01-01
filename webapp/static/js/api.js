// All calls to the server (webapp/server.py).

/** An answer of the server that is not a success. */
export class ServerError extends Error {
  constructor(status, detail) {
    super(detail);
    this.status = status;
  }
}

export const START_TEXT = "Starting the simulation.";
export const END_TEXT =
  "This simulation has ended. The server stops a simulation after 10 minutes without activity.";

async function call(path, method = "GET", body = undefined) {
  let answer;
  try {
    answer = await fetch(path, {
      method,
      headers: { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new ServerError(0, "The server does not answer. Check that run_demo.py is running.");
  }
  if (answer.status === 204) return null;
  const content = await answer.json().catch(() => ({}));
  if (!answer.ok) {
    const { detail } = content; // a text, or the list of the wrong fields
    throw new ServerError(answer.status, typeof detail === "string" ? detail : "The server refused this value.");
  }
  return content;
}

export const getConfig = () => call("/api/config");
export const startSession = (scenario) => call("/api/sessions", "POST", { scenario });
export const getDecision = (id, index) => call(`/api/sessions/${id}/decisions/${index}`);
export const getPolicy = (id, index) => call(`/api/sessions/${id}/policies/${index}`);
export const getOutage = (id, index) => call(`/api/sessions/${id}/outages/${index}`);
export const getResults = () => call("/api/results");
export const setClock = (id, running, speed) =>
  call(`/api/sessions/${id}/clock`, "PUT", { running, speed });
export const skip = (id, to) => call(`/api/sessions/${id}/skip`, "POST", { to });
export const reset = (id, scenario) => call(`/api/sessions/${id}/reset`, "POST", { scenario });

/** The number of the simulation stays in the browser tab, so a reload can continue it. */
export const savedSession = () => sessionStorage.getItem("session");
export const saveSession = (id) =>
  (id === null ? sessionStorage.removeItem("session") : sessionStorage.setItem("session", id));

// Operator
export const setLoops = (id, loops) => call(`/api/sessions/${id}/loops`, "PUT", loops);
export const injectFailure = (id, gnb, type, ticks) =>
  call(`/api/sessions/${id}/failures`, "POST", { gnb, type, duration_ticks: ticks });
export const requestMode = (id, gnbs, mode) => call(`/api/sessions/${id}/mode-requests`, "POST", { gnbs, mode });
export const sendIntent = (id, text) => call(`/api/sessions/${id}/intent`, "POST", { text });
export const removeIntents = (id) => call(`/api/sessions/${id}/intent`, "DELETE");

/**
 * Receive the simulation. Returns the EventSource.
 * onMessage(message), onLost() = the browser tries again, onEnded() = the simulation is gone.
 */
export function openStream(id, { onMessage, onLost, onEnded }) {
  const source = new EventSource(`/api/sessions/${id}/stream`);
  source.onmessage = (event) => onMessage(JSON.parse(event.data));
  source.addEventListener("ended", () => {
    source.close();
    onEnded();
  });
  source.onerror = () => (source.readyState === EventSource.CLOSED ? onEnded() : onLost());
  return source;
}
