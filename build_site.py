"""
Build the demo as a static site, without a server:  python build_site.py

It writes the folder docs/ (the name that GitHub Pages expects). The pages are the same
as with run_demo.py. The Python program is in docs/data/engine.json and runs in the browser
of the visitor (webapp/browser/). To look at it:  python -m http.server -d docs 8621
"""

import argparse
import base64
import json
import shutil
from pathlib import Path

from webapp.models import Models
from webapp.page_data import ROOT, describe_config, read_results

# The part of the program that runs in the browser: no server, no training, no PyTorch
PROGRAM = [
    "agents/*.py", "benchmark/__init__.py", "benchmark/run_benchmark.py",
    "config/network_config.yaml", "config/agent_config.yaml",
    "intent/intent_parser.py", "intent/intent_validator.py",
    "models/light_models.npz",
    "orchestration/simulation_session.py", "orchestration/state_manager.py",
    "ric/**/*.py",
    "simulator/__init__.py", "simulator/failure_generator.py", "simulator/network_simulator.py",
    "simulator/traffic_model.py",
    "webapp/__init__.py", "webapp/browser_app.py", "webapp/demo_session.py", "webapp/intents.py",
    "webapp/light_models.py", "webapp/outage_log.py", "webapp/policy_log.py", "webapp/recorder.py",
    "webapp/simulated_day.py",
]
# The same protection as the header of webapp/server.py
POLICY = '<meta http-equiv="Content-Security-Policy" content="default-src \'self\'">'


def read_program() -> dict:
    """Return the files of PROGRAM. They are JSON, because download managers take over .zip files."""
    program = {"text": {}, "base64": {}}
    for pattern in PROGRAM:
        found = sorted(p for p in ROOT.glob(pattern) if p.is_file())
        if not found:
            raise FileNotFoundError(pattern)
        for path in found:
            name = path.relative_to(ROOT).as_posix()
            if path.suffix == ".npz":
                program["base64"][name] = base64.b64encode(path.read_bytes()).decode("ascii")
            else:
                program["text"][name] = path.read_text(encoding="utf-8")
    return program


def build(site: Path) -> None:
    """Write the site into an empty or new folder."""
    static, browser = ROOT / "webapp" / "static", ROOT / "webapp" / "browser"
    shutil.copytree(static, site / "static", ignore=shutil.ignore_patterns("index.html", "api.js"))
    for name in ("api.js", "engine_worker.js"):
        shutil.copyfile(browser / name, site / "static" / "js" / name)

    page = (static / "index.html").read_text(encoding="utf-8")
    page = page.replace('<meta charset="utf-8">', f'<meta charset="utf-8">\n  {POLICY}')
    (site / "index.html").write_text(page, encoding="utf-8", newline="\n")
    (site / ".nojekyll").touch()  # GitHub Pages: send the files as they are

    (site / "data").mkdir()
    models = Models()
    data = {
        "config": describe_config(models.config, models.facts),
        "results": read_results(),
        "engine": read_program(),
    }
    for name, content in data.items():
        (site / "data" / f"{name}.json").write_text(json.dumps(content), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the static site")
    parser.add_argument("--replace", action="store_true", help="remove the old folder docs/ first")
    options = parser.parse_args()
    target = ROOT / "docs"
    if target.exists() and not options.replace:
        raise SystemExit("The folder docs/ exists. Use --replace to write it again.")
    if target.exists():
        shutil.rmtree(target)
    build(target)
    files = [p for p in target.rglob("*") if p.is_file()]
    print(f"{len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.1f} MB -> docs/")
