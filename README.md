# AI-RAN Autonomous Operations

**Open the demo: https://c01des.github.io/ai-ran-demo/**

A web demo of two automatic control loops for a 5G radio network:

- **Energy saving.** Every 5 simulated minutes, a PPO agent proposes a sleep mode for each gNB.
- **Self-healing.** Every 10 simulated seconds, an Isolation Forest checks each gNB. If a gNB fails, its neighbours send with 3 dB more.

Before the network changes, a **Safety Guard** tests each action on a copy of the network, and can block it.

**Everything is simulated.** The network has six gNBs in a Python program. There is no real network, no real user and no data of an operator. This is a student project, not a product.

![Energy saving page](webapp/screenshots/energy_saving_laptop.png)

## Two ways to run it

**In the browser, without a server.** The folder `docs/` is a static site. The same Python program runs in the browser of the visitor, with [Pyodide](https://pyodide.org). The two trained models are read as plain tables with NumPy, so PyTorch is not needed. A complete day gives the same result as the original models (`tests/test_browser_app.py`).

```
python -m http.server -d docs 8621
```

Then open http://127.0.0.1:8621. The first visit downloads about 10 MB from cdn.jsdelivr.net. To build the folder again: `python build_site.py --replace`.

**With a server.** With Docker:

```
docker build -t ai-ran-demo .
docker run --rm -p 8620:8620 ai-ran-demo
```

Or with Python 3.14:

```
pip install -r requirements.txt
python run_demo.py
```

Then open http://127.0.0.1:8620.

The two models were saved with Python 3.14.2 and the package versions of `requirements.txt`. Other versions were not tested.

## Three things to try

1. **A night.** *Skip to* 21:00, page *Energy saving*. The load falls under 15% PRB, PPO proposes sleep, the guard approves or blocks each gNB.
2. **A failure.** Scenario *Single failure*, *Skip to* 10:00, speed x10, page *Self-healing*. gNB 2 fails and its neighbours get the boost 20 s later.
3. **A refusal.** *Reset*, page *Policies*: choose the six gNBs, *Extreme deep sleep*, *Ask the Safety Guard*. The guard approves three gNBs and blocks three, with the reason.

## Results

Mean of 20 simulated days, with the same days for each way of control.

| Normal day | Energy saved in 24 h | Time under 95% coverage | Load not served |
|---|---|---|---|
| PPO, with the guard | 20.7% | 0.00% | 8.9% |
| Rule: sleep under 15% PRB at any hour, with the guard | 21.6% | 0.00% | 9.4% |
| Rule: same, only 20:00 to 05:59, with the guard | 20.1% | 0.00% | 8.6% |
| Rule: same, only 00:00 to 07:59, with the guard | 15.8% | 0.00% | 6.8% |
| Rule: same, only 00:00 to 07:59, without the guard | 19.0% | 26.79% | 8.2% |

- PPO learned something close to a good rule. In this simulator **the simple rule is a little better**.
- The guard makes the large difference: without it, the network is under its coverage limit for more than a quarter of the day.
- On a stress day with 28.8 failures, all failures of 30 s or longer are detected, and 86.5% of all failures. The neighbours get the boost after 19.4 s (mean).

All values: `results/measured.json` and `results/explain_checks.json`. To measure again: `python benchmark/run_benchmark.py` and `python benchmark/explain_checks.py`.

## Known limits

- The load of a sleeping gNB is not moved to its neighbours. It is lost, and the page shows it as "Load not served". In a real network the neighbours would carry it and use more power, so the saving would be lower.
- All gNBs have the same regular load curve. PPO also follows the time of day: on a day with 10% load during 24 hours, it keeps almost all gNBs awake from 08:00 to 20:00.
- The coverage model is optimistic. One active gNB reaches all test points, and the model compares the total Tx power, not the power of one resource element, with the SS-RSRP limit.
- Each failure is a complete stop. Isolation Forest finds it because the load falls to 0. It also gives about 15 false alarms on a normal day.
- Nothing is repaired. The boost only reduces the effect of a failure.
- PPO was trained one time.
- A1 and E2 are Python calls with the roles of the O-RAN interfaces. They are not the real protocols.
- The intent field is a parser for fixed English words, not a language model.

## How it works

simulator → rApp (PPO or Isolation Forest) → A1 policy → xApp → Safety Guard → E2 action → simulator

The page *Architecture* of the demo follows this way step by step, with the values of the running simulation. A test compares its arrows with the real calls of the program.

![Architecture page](webapp/screenshots/architecture.png)

| Folder | Content |
|---|---|
| `simulator/` | load, power, signal, failures |
| `agents/` | PPO agent, Isolation Forest agent, static rule |
| `ric/` | rApps, xApps, Safety Guard, A1 and E2 calls |
| `orchestration/` | the order of one tick |
| `intent/` | parser and validator of the intents |
| `webapp/` | web server and pages. `webapp/README.md` gives the source of each number on the screen |
| `training/`, `models/` | training programs and the two trained models |
| `docs/` | the static site, written by `build_site.py` |
| `benchmark/`, `results/` | measurements |
| `config/` | all parameters |

## Tests

```
pip install pytest==9.0.3
python -m pytest
```

## Limits

Without a server, the simulation exists only in the browser tab: a reload starts a new one.

With the server, each visitor has a separate simulation. At most 8 run at the same time (`--max-sessions`). A simulation ends after 10 minutes without activity. The server checks every input, and does not keep the text of an intent.

Font: Source Sans Pro, Adobe, SIL Open Font License (`webapp/static/fonts/LICENSE.txt`).
