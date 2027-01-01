"""
Extra measures about the two models. Writes results/explain_checks.json.

    python benchmark/explain_checks.py            20 seeds, about 10 minutes

They answer four questions that results/measured.json does not answer:
    1. What does a rule without timetable save? (sleep under 15% PRB, at any hour)
    2. Does PPO follow the load or the hour?
    3. Which inputs does Isolation Forest really use?
    4. At which load do its false alarms happen?

Same engine, same seeds and same measures as run_benchmark.py. results/measured.json
does not change.
"""

import argparse
import json
import logging
import math
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.run_benchmark import (
    FIRST_SEED, FastForest, load_config, make_session, measure_day,
)
from simulator import traffic_model

QUIET_LOAD = 0.10  # the night load, but during 24 hours
KPI_NAMES = ["prb_load", "ss_rsrp", "alarm", "handover_estimate", "throughput_estimate"]
CASES = [("prb_rule_any_hour", "normal_day"), ("prb_rule_any_hour", "stress_day"),
         ("prb_rule_any_hour", "quiet_day"), ("ai", "quiet_day"), ("ai", "normal_day")]


def run_one(job: tuple) -> dict:
    """One day in its own process."""
    import torch
    torch.set_num_threads(1)
    logging.disable(logging.WARNING)
    control, day, seed = job
    config = load_config()
    normal_load = traffic_model.mean_load
    if day == "quiet_day":
        traffic_model.mean_load = lambda hour: QUIET_LOAD
    try:
        if control == "prb_rule_any_hour":
            config["baseline"]["energy"]["sleep_hours"] = list(range(24))
        variant = "ai" if control == "ai" else "static_rule_with_guard"
        scenario = "stress_day" if day == "stress_day" else "normal_day"
        session = make_session(config, variant, scenario, seed)
        session.healing_agent._model = FastForest(session.healing_agent._model)
        loads = watch_false_alarms(session)
        result = measure_day(session, config)
    finally:
        traffic_model.mean_load = normal_load
    return {"control": control, "day": day, "false_alarm_loads": loads, **result}


def watch_false_alarms(session) -> list[float]:
    """Return a list that gets the PRB load of each healthy gNB declared failed."""
    loads, tick = [], session.tick

    def tick_and_watch():
        state = tick()
        loads.extend(state.cells[gnb].prb_utilization for gnb in session.healing_agent.new_failures
                     if gnb not in state.active_failures)
        return state

    session.tick = tick_and_watch
    return loads


def summarise(days: list[dict]) -> dict:
    return {
        name: {"mean": round(float(np.mean([d[name] for d in days])), 2),
               "std": round(float(np.std([d[name] for d in days], ddof=1)), 2)}
        for name in ("energy_saved_24h_pct", "energy_saved_night_pct", "coverage_mean_pct",
                     "time_below_floor_pct", "unserved_traffic_pct", "gnbs_asleep_day")
    }


def count_false_alarms(days: list[dict]) -> dict:
    loads = np.array([load for d in days for load in d["false_alarm_loads"]])
    return {
        "total": len(loads),
        "load_under_5pct": int((loads < 0.05).sum()),
        "load_over_55pct": int((loads > 0.55).sum()),
        "load_between": int(((loads >= 0.05) & (loads <= 0.55)).sum()),
    }


def ppo_answers(config: dict) -> dict:
    """Number of gNBs that PPO wants asleep, if all gNBs are active with the same load."""
    session = make_session(config, "ai", "normal_day", FIRST_SEED)
    state = session.simulator.get_state()
    hours, loads = list(range(0, 24, 3)), [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
    rows = {}
    for load in loads:
        cells = {
            cid: {"load": load, "cqi": session.simulator._compute_cqi(load),
                  "ss_rsrq_db": session.simulator._compute_ss_rsrq(load)}
            for cid in state.cells
        }
        row = []
        for hour in hours:
            for cid, kpi in cells.items():
                cell = state.cells[cid]
                cell.prb_utilization = cell.prb_mean_5min = kpi["load"]
                cell.cqi, cell.ss_rsrq_db = kpi["cqi"], kpi["ss_rsrq_db"]
                cell.mcs = session.simulator._compute_mcs(cell.cqi)
            state.hour = float(hour)
            answer = session.energy_agent.decide(state)
            row.append(sum(a["sleep_mode"] != "active" for a in answer.actions.values()))
        rows[f"{100 * load:.0f}% PRB"] = row
    return {"hours": hours, "gnbs_asleep": rows}


def forest_inputs(config: dict) -> dict:
    """How many times the 100 trees split on each input, and the score of some gNBs."""
    agent = make_session(config, "ai", "normal_day", FIRST_SEED).healing_agent
    splits = Counter({name: 0 for name in KPI_NAMES})
    for tree in agent._model.estimators_:
        used = tree.tree_.feature
        splits.update(KPI_NAMES[i] for i in used[used >= 0])

    def score(load: float, rsrp_dbm: float, alarm: bool) -> float:
        rsrp = (rsrp_dbm + 140) / 100
        kpis = [load, rsrp, float(alarm), max(0.0, 1 - 2 * abs(load - 0.5)), load * rsrp]
        return round(float(agent._model.decision_function(np.array([kpis], dtype=np.float32))[0]), 4)

    edge = 43 - 38.4 - 35 * math.log10(500)
    return {
        "splits_per_input": dict(splits),
        "score_failed_gnb_alarm_on": score(0.0, -140.0, True),
        "score_failed_gnb_alarm_off": score(0.0, -140.0, False),
        "score_healthy_gnb_without_traffic": score(0.0, edge, False),
        "score_healthy_gnb_50pct_load": score(0.5, edge, False),
        "score_healthy_gnb_50pct_load_alarm_on": score(0.5, edge, True),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Extra measures about the two models.")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", default=str(ROOT / "results" / "explain_checks.json"))
    args = parser.parse_args()

    logging.disable(logging.WARNING)
    config = load_config()
    seeds = list(range(FIRST_SEED, FIRST_SEED + args.seeds))
    start = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        days = list(pool.map(run_one, [(*case, seed) for case in CASES for seed in seeds]))
    result = {
        "seeds": seeds,
        "prb_rule_any_hour": "deep sleep when the 5-minute mean load is under 15% PRB, at any hour, with the Safety Guard",
        "quiet_day": f"mean load {100 * QUIET_LOAD:.0f}% PRB during 24 hours, no failure",
        "results": {
            f"{control}, {day}": summarise(
                [d for d in days if d["control"] == control and d["day"] == day])
            for control, day in CASES
        },
        "false_alarms_normal_day": count_false_alarms(
            [d for d in days if (d["control"], d["day"]) == ("ai", "normal_day")]),
        "ppo_answers": ppo_answers(config),
        "isolation_forest": forest_inputs(config),
    }
    Path(args.output).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"{len(days)} days in {time.time() - start:.0f} s -> {args.output}")
    print(json.dumps({k: result[k] for k in ("results", "false_alarms_normal_day", "ppo_answers", "isolation_forest")}, indent=1))


if __name__ == "__main__":
    main()
