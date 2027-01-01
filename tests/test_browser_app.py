"""
The demo without a server: the same engine, with the two models read by numpy only.

The decisive test is test_browser_day_equals_the_benchmark: a complete day, in a
program where PyTorch and scikit-learn do not exist, gives the values of results/measured.json.
"""

import base64
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_site
from webapp.browser_app import BrowserApp
from webapp.light_models import LightModels
from webapp.models import Models
from webapp.page_data import describe_config, read_results


@pytest.fixture(scope="module")
def models():
    return Models()


@pytest.fixture(scope="module")
def light():
    return LightModels()


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """The static site, built in a temporary folder."""
    folder = tmp_path_factory.mktemp("site") / "docs"
    build_site.build(folder)
    return folder


def ask(app, name, *arguments):
    answer = json.loads(app.answer(name, json.dumps(arguments)))
    return answer["status"], answer["content"]


def started(scenario="normal_day"):
    app = BrowserApp()
    assert ask(app, "startSession", scenario)[0] == 201
    while app.skipping:
        app.news()
    return app


# ---------------------------------------------------------------------------
# The two models
# ---------------------------------------------------------------------------
def test_ppo_gives_the_same_answers(models, light):
    """Random observations, and the rounding of 32-bit numbers."""
    real, copy = models.new_agents()[0], light.new_agents()[0]
    observations = np.random.default_rng(0).random((400, 60), dtype=np.float32)
    for observation in observations:
        action, _ = real._model.predict(observation, deterministic=True)
        same_action, _ = copy._model.predict(observation, deterministic=True)
        assert list(action) == list(same_action)
        assert copy._confidence(observation, action) == pytest.approx(
            real._confidence(observation, action), abs=1e-5)


def test_forest_gives_the_same_scores(models, light):
    real, copy = models.new_agents()[1], light.new_agents()[1]
    kpis = np.random.default_rng(0).random((600, 5), dtype=np.float32)
    kpis[:200, 2] = 0
    for start in range(0, 600, 6):  # six gNBs, as in the demo
        block = kpis[start:start + 6]
        assert np.array_equal(real._model.decision_function(block), copy._model.decision_function(block))


# ---------------------------------------------------------------------------
# A complete day without PyTorch and scikit-learn
# ---------------------------------------------------------------------------
def test_browser_day_equals_the_benchmark(site, tmp_path):
    program = json.loads((site / "data" / "engine.json").read_text(encoding="utf-8"))
    files = {name: text.encode("utf-8") for name, text in program["text"].items()}
    files |= {name: base64.b64decode(text) for name, text in program["base64"].items()}
    for name, content in files.items():  # only the files that the visitor receives
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(content)
    program = """
import json, sys
sys.path.insert(0, '.')
# These packages do not exist in the browser: an import of them must fail here too
MISSING = ("torch", "stable_baselines3", "sklearn", "joblib", "scipy", "gymnasium", "fastapi", "pydantic", "multiprocessing")
for name in MISSING:
    sys.modules[name] = None
from webapp.browser_app import BrowserApp
app = BrowserApp()
app.answer("startSession", '["normal_day"]')
app.answer("skip", '["browser", "end_of_day"]')
news = None
while True:
    news = app.news() or news
    if not app.skipping: break
loaded = [name for name in MISSING if sys.modules[name] is not None]
message = json.loads(news)
print(json.dumps({"tick": message["tick"], "totals": message["totals"], "loaded": loaded}))
"""
    done = subprocess.run([sys.executable, "-X", "utf8", "-B", "-c", program],
                          cwd=tmp_path, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    day = json.loads(done.stdout.strip().splitlines()[-1])
    assert day["loaded"] == [] and day["tick"] == 8640

    days = json.loads((ROOT / "results" / "measured.json").read_text(encoding="utf-8"))["days"]
    expected = next(d for d in days if (d["variant"], d["scenario"], d["seed"]) == ("ai", "normal_day", 1000))
    for name in ("energy_used_kwh", "energy_all_active_kwh", "coverage_min_pct", "unserved_traffic_pct"):
        assert day["totals"][name] == pytest.approx(expected[name], abs=0.001), name
    assert day["totals"]["energy_saved_pct"] == pytest.approx(expected["energy_saved_24h_pct"], abs=0.001)


def test_site_contains_the_configuration_and_the_results(site, models):
    def read(name):
        return json.loads((site / "data" / name).read_text(encoding="utf-8"))
    assert read("config.json") == json.loads(json.dumps(describe_config(models.config, models.facts)))
    assert read("results.json") == json.loads(json.dumps(read_results()))


def test_site_works_in_any_folder(site):
    """GitHub Pages shows it under /name-of-the-repository/, so no path can begin with "/"."""
    page = (site / "index.html").read_text(encoding="utf-8")
    links = re.findall(r'(?:src|href)="([^"#]+)"', page)
    assert links and all((site / link).is_file() for link in links) and "Content-Security-Policy" in page
    for path in (site / "static").rglob("*.[jc]s*"):
        assert not re.search(r"""["'(]/(static|api)/""", path.read_text(encoding="utf-8")), path.name


def test_no_file_that_a_download_manager_takes(site):
    """Internet Download Manager takes over .zip, .bin and unknown files: the page then receives nothing."""
    endings = {path.suffix for path in site.rglob("*") if path.is_file() and path.name != ".nojekyll"}
    assert endings == {".html", ".css", ".js", ".json", ".svg", ".otf", ".txt"}


def test_both_versions_offer_the_same_functions():
    """The pages use api.js. Each version has its own file, with the same names."""
    def names(path):
        return set(re.findall(r"export (?:const|function|class) (\w+)", (ROOT / path).read_text(encoding="utf-8")))
    assert names("webapp/static/js/api.js") == names("webapp/browser/api.js")


# ---------------------------------------------------------------------------
# The answers to the page
# ---------------------------------------------------------------------------
def test_first_news_is_complete_and_then_only_changes():
    app = started()
    ask(app, "setClock", "browser", False, 60)
    app.news()
    assert app.news() is None          # paused: nothing new
    app.forget()                       # the page was connected again
    message = json.loads(app.news())
    assert message["tick"] == 2160 and len(message["intervals"]) == message["interval_count"] == 72


def test_operator_actions():
    app = started()
    assert ask(app, "injectFailure", "browser", 2, "HARDWARE", 6)[0] == 200
    status, text = ask(app, "injectFailure", "browser", 2, "HARDWARE", 6)
    assert status == 409 and "already requested" in text["detail"]
    assert ask(app, "requestMode", "browser", [0, 1, 2], "deep_sleep")[0] == 200
    assert ask(app, "setLoops", "browser", {"energy": False, "healing": True}) == (204, None)
    assert ask(app, "sendIntent", "browser", "save 20% energy")[0] == 200
    assert ask(app, "removeIntents", "browser") == (204, None)
    assert ask(app, "getDecision", "browser", 0)[0] == 200
    assert ask(app, "getPolicy", "browser", 0)[0] == 200
    assert ask(app, "reset", "browser", "single_failure") == (204, None)


@pytest.mark.parametrize("name, arguments", [
    ("getDecision", ["browser", 9999]), ("getPolicy", ["browser", 9999]), ("getOutage", ["browser", 9999]),
])
def test_unknown_entry_is_404(name, arguments):
    assert ask(started(), name, *arguments)[0] == 404


@pytest.mark.parametrize("name, arguments", [
    ("startSession", ["other_day"]), ("setClock", ["browser", True, 7]), ("skip", ["browser", "tomorrow"]),
    ("injectFailure", ["browser", 77, "HARDWARE", 6]), ("injectFailure", ["browser", 1, "FIRE", 6]),
    ("injectFailure", ["browser", 1, "HARDWARE", 5]), ("requestMode", ["browser", [0], "off"]),
    ("requestMode", ["browser", [], "active"]), ("sendIntent", ["browser", "x" * 201]),
    ("sendIntent", ["browser", ""]), ("__init__", []), ("news", []), ("setClock", ["browser"]),
])
def test_wrong_value_is_refused(name, arguments):
    status, content = ask(started(), name, *arguments)
    assert status in (409, 422) and content["detail"]


def test_without_a_simulation():
    app = BrowserApp()
    assert app.news() is None and not app.skipping
    assert ask(app, "getDecision", "browser", 0)[0] == 404
