// The Python program of the demo, in a background thread of the browser.
// Pyodide = Python compiled for browsers. It runs the files of data/engine.json (build_site.py).

const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.5/full/"; // Python 3.14.2, as in the training
const NEWS_INTERVAL_MS = 250;
let app;            // webapp/browser_app.py
let timer = null;

const loaded = load();

async function load() {
  const [{ loadPyodide }, program] = await Promise.all([
    import(`${PYODIDE}pyodide.mjs`),
    fetch(new URL("../../data/engine.json", import.meta.url)).then((answer) => {
      if (answer.status !== 200) throw new Error(`engine.json: ${answer.status}`);
      return answer.text();
    }),
  ]);
  const python = await loadPyodide({ indexURL: PYODIDE, packages: ["numpy", "pyyaml"] });
  python.globals.set("program", program);
  app = python.runPython(`
import base64, json, logging, sys
from pathlib import Path

files = json.loads(program)
files = {name: text.encode() for name, text in files["text"].items()} | {
    name: base64.b64decode(text) for name, text in files["base64"].items()}
for name, content in files.items():
    path = Path("/demo", name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)

logging.disable(logging.WARNING)  # the engine writes several lines per decision
sys.path.insert(0, "/demo")
from webapp.browser_app import BrowserApp
BrowserApp()
`);
}

/** Send the news of the simulation again and again, like the stream of the server. */
function sendNews() {
  try {
    const news = app.news();
    if (news) postMessage({ news: JSON.parse(news) });
    timer = setTimeout(sendNews, app.skipping ? 0 : NEWS_INTERVAL_MS);
  } catch (error) {
    console.error(error);
    postMessage({ ended: true });
  }
}

self.onmessage = async ({ data }) => {
  try {
    await loaded;
  } catch (error) {
    console.error(error);
    postMessage({ number: data.number, status: 0 });
    return;
  }
  if (data.name === "stream") {
    clearTimeout(timer);
    app.forget();
    sendNews();
    return;
  }
  postMessage({ number: data.number, ...JSON.parse(app.answer(data.name, JSON.stringify(data.values))) });
};
