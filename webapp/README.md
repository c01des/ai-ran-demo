# Web demo

Ten pages. Pictures: `screenshots/`.

## Start

```
python run_demo.py
```

Open http://127.0.0.1:8620. The page works only on this computer, unless you use `--host 0.0.0.0`.

There is also a version without a server, see *The version in the browser* below.

## What happens when a page opens

1. `static/js/main.js` asks the server for a simulation. Each visitor has one (`session_store.py`).
2. `demo_session.py` creates a `SimulationSession`. It is the same class as in the benchmark, with the same seed (1000).
3. The hours 00:00 to 06:00 are calculated at once, so that the charts are not empty. Then the clock runs.
   No page of the simulation is drawn before the first data.
4. The server sends the state 4 times per second (SSE). `static/js/day.js` keeps the history of the day.
5. The day stops at 24:00. *Reset* starts it again and gives exactly the same day.

**Speed.** x60 means 60 simulated seconds per second: 24 hours take 24 minutes. The *Skip to* buttons
calculate the ticks without waiting. No tick is left out.

**Limits.** 8 simulations at the same time. A simulation ends after 10 minutes without activity, or after
1 minute if the server is full. Every input is a value from a fixed list, except the intent: this text has a
maximum length, the parser reads it once, and the server does not keep it.

## The version in the browser

`python build_site.py` writes the folder `docs/`, a static site for GitHub Pages. The pages, the simulation, the seed
and the texts are the same. Three things are different:

1. There is no server. `browser/engine_worker.js` starts Python in the browser (Pyodide 314.0.5, with Python 3.14.2)
   and runs `browser_app.py`. `browser/api.js` replaces `static/js/api.js`.
2. There is no PyTorch and no scikit-learn in the browser. `light_models.py` reads the same PPO weights and the same
   100 trees from `models/light_models.npz` (written by `training/export_light_models.py`) and calculates with NumPy.
   `tests/test_browser_app.py` compares both, and a full day with `results/measured.json`.
3. Each visitor calculates on their own computer. So there is no limit of visitors, and a reload starts a new simulation.

## Files

| File | Work |
|---|---|
| `models.py` | loads the configuration and the two trained models once. Each visitor gets a copy of the PPO network |
| `simulated_day.py` | one day: the engine, its history and the actions of the operator |
| `demo_session.py` | one visitor: clock, buttons, scenarios |
| `recorder.py` | 5-minute intervals, mode changes, decisions. `KPIS` = list of the KPIs |
| `policy_log.py` | every A1 policy with its verdicts and E2 actions |
| `outage_log.py` | anomaly checks, failures, false alarms, signal maps |
| `intents.py` | the two intents and their comparison with the result |
| `session_store.py` | all visitors: limit and expiry |
| `page_data.py` | what the page reads once: configuration and measured results |
| `architecture.py` | blocks, arrows and steps of the page Architecture |
| `server.py` | web addresses, input checks, stream |
| `browser_app.py`, `light_models.py`, `browser/*.js` | the version in the browser, without `server.py`, `session_store.py` and `models.py` |
| `static/js/main.js` | start, connection, change of page |
| `static/js/api.js` | calls to the server |
| `static/js/day.js` | history received by the browser |
| `static/js/frame.js` | top bar, navigation, gNB panel, messages |
| `static/js/*_page.js` | one file for each page |
| `static/js/operator.js` | loop switches, failure form, mode request |
| `static/js/table.js`, `line_chart.js`, `format.js` | shared tables, charts, number formats |
| `static/js/architecture_texts.js`, `architecture_values.js`, `architecture_drawing.js` | texts, live values and drawing of the page Architecture |
| `static/js/topology.js`, `signal_map.js`, `day_chart.js`, `decision_table.js`, `policy_detail.js` | one drawing each |

## Web addresses

| Address | Work |
|---|---|
| `GET /api/health` | the server is alive |
| `GET /api/config` | configuration, limits, KPI names, facts of the two models |
| `GET /api/results` | `results/measured.json`, and the rule without hours from `results/explain_checks.json` |
| `POST /api/sessions` | start a simulation |
| `GET .../stream` | the state, 4 times per second |
| `GET .../decisions/{n}`, `policies/{n}`, `outages/{n}` | one decision, policy or failure with its details |
| `PUT .../clock`, `POST .../skip`, `POST .../reset` | buttons of the top bar |
| `PUT .../loops` | switch a loop on or off |
| `POST .../failures` | take a gNB out of service |
| `POST .../mode-requests` | ask the Safety Guard for a mode |
| `POST .../intent`, `DELETE .../intent` | send or remove an intent |

`...` = `/api/sessions/{number of the simulation}`. An action of the operator is executed between two ticks.

## The three stories

1. **Night.** *Skip to* 21:00, page Energy saving. The load falls under 15% PRB, PPO proposes sleep, the guard
   approves or blocks each gNB, the power falls. Coverage stays over the floor.
2. **Failure.** Scenario *Single failure*, *Skip to* 10:00, speed x1 or x10, page Self-healing. gNB 2 fails, the score goes
   under 0, 3 checks, the neighbours get +3 dB after 20 s. At 10:12 the gNB is back and the boost is removed.
3. **Refusal.** Page Policies: choose the six gNBs, *Extreme deep sleep*, *Ask the Safety Guard*. At 06:00 the guard
   approves three gNBs and blocks three, with the reason.

## Where each number comes from

The browser changes only the unit and the number of decimals, with one exception: the page Performance calculates
the lowest, mean and highest value of the time range. API field = field of the stream message.

| Place | Value | API field | Function |
|---|---|---|---|
| Top bar | time | `tick` x `seconds_per_tick` | `NetworkSimulator.step` |
| Totals | Energy used | `totals.energy_used_kwh` | `DayRecorder.totals`, sum of `total_energy_watts` |
| Totals | Twin, no gNB asleep | `totals.energy_all_active_kwh` | sum of `NetworkSimulator._compute_all_active_watts` |
| Totals | Saved | `totals.energy_saved_pct` | `DayRecorder.totals`: 1 - used / twin |
| Totals | Asleep now | `gnbs_asleep` | `recorder.count_asleep` |
| Totals | Coverage now | `coverage_pct` | `NetworkSimulator.compute_coverage` |
| Totals | lowest coverage | `totals.coverage_min_pct` | `DayRecorder.add_tick` |
| Totals | floor | `guard_limits.coverage_floor_pct` | `SafetyGuard`: `network_config.yaml`, or the intent |
| Totals | Load not served | `totals.unserved_traffic_pct` | `DayRecorder.add_tick`: PRB of sleeping gNBs / all PRB |
| Chart 1 | This network, Twin, Saved | `intervals[].power_w`, `.all_active_w`, `.saved_pct` | `DayRecorder.add_tick`, mean of 30 ticks |
| Chart 2 | PRB load | `intervals[].prb_pct` | `CellState.load`, mean of 30 ticks |
| Chart 2 | sleep limit | `limits.sleep_load_pct` (config) | `network_config.yaml`, `prb_utilization_low` |
| Chart 3 | sleep mode | `mode_changes[]` | `CellState.sleep_mode`, `is_failed` |
| Chart 3 | 240, 120, 40 W | `modes[].power_w` (config) | `network_config.yaml`, 800 W x fraction |
| Decision | confidence | `decision.confidence_pct` | `EnergySavingAgent._confidence` |
| Decision | answer time | `decision.decision_time_ms` | `EnergySavingAgent.decide`, measured on this computer |
| Decision | power, coverage before and after | `decision.power_before_w` ... | `describe_decision`, state before and after the cycle |
| Decision | what PPO read | `decision.gnbs[]` | `EnergySavingAgent._state_to_obs` reads the same state |
| Decision | PPO proposes | `decision.gnbs[].proposed` | `EnergySavingAgent.decide` |
| Decision | verdict and reason | `decision.gnbs[].verdict`, `.reason` | `SafetyGuard.validate` |
| Decision | woken up by the guard | `decision.gnbs[].woken_by_guard` | `SafetyGuard.gnbs_to_wake` |
| Decision | mode after | `decision.gnbs[].mode_after` | simulator state after the E2 actions |
| Overview | events | `events[]` | written by `SimulatedDay`, `PolicyLog`, `OutageLog` |
| Overview | open failures, active gNBs | `cells[].mode` | `CellState.is_failed`, `sleep_mode` |
| Cells | table | `cells[]`, `checks[].scores` | `CellState`, `SelfHealingAgent` |
| Cells | charts | `intervals[]` | `DayRecorder.add_tick` |
| Self-healing | score, checks in a row | `checks[].scores`, `.streaks` | `SelfHealingAgent` (Isolation Forest) |
| Self-healing | failure, declared, time to boost, duration | `outages[]` | `OutageLog`, from the ticks of the engine |
| Self-healing | signal maps | `outages/{n}`, `maps` | `NetworkSimulator.signal_map` |
| Policies | table | `policies[]` | `PolicyLog`, from the logs of the A1 client, the guard and the E2 client |
| Policies | chain of one policy | `policies/{n}` | the same logs |
| Intents | fields and their source | answer of `POST .../intent` | `IntentParser`, `IntentValidator` |
| Intents | limits now | `guard_limits` | `SafetyGuard` |
| Intents | goal and result | `intents` | `IntentDesk` |
| Performance | values, CSV file | `intervals[]` | `DayRecorder.add_tick` |
| Results | all values | `/api/results` | `benchmark/run_benchmark.py`, 20 days per case |
| Results | rule without hours | `/api/results`, `rule_any_hour` | `benchmark/explain_checks.py`, same 20 days |
| Architecture | blocks, arrows, steps | `architecture` (config) | `webapp/architecture.py`, compared with the real calls by a test |
| Architecture | values of a step | `decision`, `policies[]`, `outages[]`, `checks[]`, `guard_limits`, `intents`, `cells[]` | the same functions as on the other pages |
| About | limits, models, equations | `/api/config` | `network_config.yaml`, `agent_config.yaml`, the two model files |
| gNB panel | Now | `cells[]` | `CellState` |
| gNB panel | Configuration | `gnbs[]` (config) | `network_config.yaml` |

Proof:

- `tests/test_webapp.py::test_day_equals_the_benchmark` compares the complete day with `results/measured.json`.
- `tests/test_webapp_pages.py` compares policies, failures, intents and the equations of About with the engine.
- `tests/test_architecture.py` records every call between two blocks during a day and compares it with the arrows of the page Architecture.
- On 2027-01-01 a real browser (Edge) compared 960 values on six pages with the server, in the three scenarios. No difference.

## Known limits

- The simulator does not move the load of a sleeping gNB to its neighbours. The page shows it as "Load not served".
- All gNBs have the same load curve, with a different noise. So a simple rule is enough: sleep under 15% PRB, at any hour, with the same guard, saves a little more than PPO (21.6% against 20.7%).
- Isolation Forest finds a failed gNB because its load is 0. No tree tests the alarm or the SS-RSRP: these two inputs never changed in the training (the SS-RSRP counts only inside the throughput estimate) (`test_isolation_forest_uses_only_the_load`). Each failure is a complete stop, so the detection is easier than in a real network.
- Isolation Forest also gives false alarms, about 15 on a normal day. A false alarm gives +3 dB to the neighbours and wakes them up.
- The boost makes the signal stronger, but not the coverage value: one active gNB already covers all points. gNB 0 gets no gain, because its nearest gNB (4) is not in its neighbour list.
- A failure started by the operator is a test, not a policy. The guard does not test it. Its type is only a label.
- A new coverage floor is a limit for new actions. It does not wake up a gNB that is already asleep.
- SS-RSRP is one value per gNB, calculated from the Tx power. The simulator keeps it also for a sleeping gNB.
- The simulator has no calendar date, so the page shows only the time.
- In "Single failure", the start (10:00) and the duration (12 minutes) were chosen for the demo.

Font: Source Sans Pro, Adobe, SIL Open Font License (`static/fonts/LICENSE.txt`).
