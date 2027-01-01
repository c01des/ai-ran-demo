"""
Measure the complete closed loop and write results/measured.json.

    python benchmark/run_benchmark.py            20 seeds, about 8 minutes
    python benchmark/run_benchmark.py --seeds 3  quick check, not for the results

Each seed is one simulated day (8640 ticks of 10 s). Every variant sees the same
traffic and the same failures. The definition of each number is in DEFINITIONS
and is copied into the result file. No threshold and no seed is chosen from the
results: the seeds are 1000, 1001, 1002, ... and were not used for training.
"""

import argparse
import copy
import json
import logging
import statistics
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.baseline_static import BaselineEnergyAgent
from agents.energy_saving_agent import EnergySavingAgent
from agents.self_healing_agent import SelfHealingAgent
from orchestration.simulation_session import SimulationSession
from ric.near_rt_ric.safety_guard import SafetyGuard, ValidationResult
from simulator.network_simulator import SLEEP_MODES, NetworkSimulator

FIRST_SEED = 1000

DEFINITIONS = {
    "energy_saved_24h_pct": "1 - energy used / energy of the same network with the same load and no gNB asleep, over 24 h",
    "energy_used_kwh": "energy of the six gNBs in one day",
    "energy_all_active_kwh": "energy of the same day with no gNB asleep",
    "power_per_hour_w": "mean power of the six gNBs in each hour, mean of all days",
    "energy_saved_night_pct": "same, only from 22:00 to 06:00",
    "coverage_mean_pct": "mean over all ticks of the simulator coverage (150 points, SS-RSRP >= -110 dBm, minus 0.5 point per gNB in deep sleep and 1.5 per gNB in extreme deep sleep or failed)",
    "coverage_min_pct": "lowest coverage of one tick in the day",
    "days_with_zero_coverage": "days with at least one tick without any active gNB",
    "time_below_floor_pct": "share of ticks with coverage below 95%",
    "unserved_traffic_pct": "share of the offered PRB load that belongs to sleeping gNBs. The simulator does not move it to the neighbours",
    "gnbs_asleep_night": "mean number of sleeping gNBs from 22:00 to 06:00",
    "gnb_time_per_mode_night_pct": "share of the gNB time from 22:00 to 06:00 in each mode, all gNBs together. A failed gNB keeps its last mode",
    "gnbs_asleep_day": "mean number of sleeping gNBs from 08:00 to 20:00",
    "detection_rate_pct": "outages declared by the agent while they last / all outages",
    "detection_rate_3_ticks_pct": "same, only for outages of at least 3 ticks (30 s). Shorter ones cannot be declared, because 3 checks in a row are required",
    "false_alarm_rate_pct": "healthy gNB-ticks declared failed / healthy gNB-ticks",
    "time_to_compensation_s": "first failed tick to power boost sent, for detected outages",
    "outage_duration_s": "first failed tick to restart. Decided by the simulator, the AI does not repair a gNB",
}


# ---------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------
def find_outages(failed_per_tick: list) -> list[dict]:
    """Turn the set of failed gNBs at each tick (1, 2, ...) into outages.

    "end" is the first tick when the gNB works again.
    """
    outages, open_since = [], {}
    for tick, failed in enumerate([*failed_per_tick, set()], start=1):
        for gnb in failed - open_since.keys():
            open_since[gnb] = tick
        for gnb in open_since.keys() - failed:
            outages.append({"gnb": gnb, "start": open_since.pop(gnb), "end": tick})
    return sorted(outages, key=lambda o: (o["gnb"], o["start"]))


def match_detections(outages: list[dict], declared: list[tuple[int, int]]) -> list:
    """For each outage, return the tick when it was declared, or None."""
    return [
        next((t for t, gnb in declared if gnb == o["gnb"] and o["start"] <= t < o["end"]), None)
        for o in outages
    ]


def measure_day(session: SimulationSession, config: dict) -> dict:
    """Run one day and return its measures."""
    seconds = config["simulation"]["tick_interval_healing_seconds"]
    floor = config["kpi_thresholds"]["coverage_floor_pct"]
    used, reference, night, day, coverage, asleep, failed, hours = [], [], [], [], [], [], [], []
    offered = unserved = 0.0
    modes_night = Counter({mode: 0 for mode in SLEEP_MODES})
    healthy_ticks = false_alarms = 0
    declared = []

    for _ in range(config["simulation"]["total_ticks"]):
        state = session.tick()
        used.append(state.total_energy_watts)
        reference.append(state.all_active_watts)
        hours.append(int(state.hour))
        night.append(state.hour >= 22 or state.hour < 6)
        day.append(8 <= state.hour < 20)
        coverage.append(100 * state.coverage_pct)
        failed.append(set(state.active_failures))
        sleeping = [c for c in state.cells.values() if not c.is_on and not c.is_failed]
        asleep.append(len(sleeping))
        if night[-1]:
            modes_night.update(c.sleep_mode for c in state.cells.values())
        offered += sum(c.prb_utilization for c in state.cells.values())
        unserved += sum(c.prb_utilization for c in sleeping)
        if session.healing_on:
            agent = session.healing_agent
            declared += [(state.tick, gnb) for gnb in agent.new_failures]
            healthy_ticks += len(state.cells) - len(state.active_failures)
            false_alarms += len(set(agent._active_recoveries) - set(state.active_failures))

    used, reference = np.array(used), np.array(reference)
    night, day, asleep, hours = np.array(night), np.array(day), np.array(asleep), np.array(hours)
    saved = lambda mask: 100 * (1 - used[mask].sum() / reference[mask].sum()) if mask.any() else 0.0
    mean = lambda mask: float(asleep[mask].mean()) if mask.any() else 0.0

    outages = find_outages(failed)
    found = match_detections(outages, declared)
    long_enough = [o["end"] - o["start"] >= 3 for o in outages]
    return {
        "energy_saved_24h_pct": float(saved(np.ones_like(night))),
        "energy_used_kwh": float(used.sum() * seconds / 3.6e6),
        "energy_all_active_kwh": float(reference.sum() * seconds / 3.6e6),
        "power_per_hour_w": [
            float(used[hours == h].mean()) if (hours == h).any() else None for h in range(24)
        ],
        "energy_saved_night_pct": float(saved(night)),
        "coverage_mean_pct": float(np.mean(coverage)),
        "coverage_min_pct": float(np.min(coverage)),
        "time_below_floor_pct": float(100 * np.mean(np.array(coverage) < 100 * floor - 1e-9)),
        "unserved_traffic_pct": 100 * unserved / offered,
        "gnbs_asleep_night": mean(night),
        "gnb_time_per_mode_night_pct": {
            mode: 100 * n / modes_night.total() for mode, n in modes_night.items()
        },
        "gnbs_asleep_day": mean(day),
        "outages": len(outages),
        "outages_detected": sum(t is not None for t in found),
        "outages_3_ticks": sum(long_enough),
        "outages_3_ticks_detected": sum(t is not None and ok for t, ok in zip(found, long_enough)),
        "healthy_gnb_ticks": healthy_ticks,
        "false_alarm_gnb_ticks": false_alarms,
        "time_to_compensation_s": [
            float((t - o["start"]) * seconds) for t, o in zip(found, outages) if t is not None
        ],
        "outage_duration_s": [float((o["end"] - o["start"]) * seconds) for o in outages],
    }


class FastForest:
    """The trained Isolation Forest, read without scikit-learn's parallel layer.

    That layer takes 98% of the benchmark time. The trees and the scores are the
    same: tests/test_benchmark.py compares them with scikit-learn, bit by bit.
    The decision time in the results is measured on the real scikit-learn model.
    """

    def __init__(self, model) -> None:
        self._offset = model.offset_
        self._trees = [
            (tree.tree_, path + average - 1.0)
            for tree, path, average in zip(
                model.estimators_, model._decision_path_lengths, model._average_path_length_per_tree
            )
        ]
        samples = model._max_samples
        average = 2.0 * (np.log(samples - 1.0) + np.euler_gamma) - 2.0 * (samples - 1.0) / samples
        self._denominator = len(self._trees) * average

    def decision_function(self, kpis: np.ndarray) -> np.ndarray:
        depths = np.zeros(len(kpis), order="F")
        for tree, depth_of_leaf in self._trees:
            depths += depth_of_leaf[tree.apply(kpis)]
        return -(2 ** (-depths / self._denominator)) - self._offset


# ---------------------------------------------------------------------------
# Variants
# ---------------------------------------------------------------------------
class NoGuard(SafetyGuard):
    """Approves everything. Only used to measure the static rule alone."""

    def validate(self, policy, current_state=None):
        return ValidationResult(True, "no guard", 0.0, 0.0, 0.0)

    def gnbs_to_wake(self):
        return []


VARIANTS = {
    # name: (energy agent, guard, energy loop, healing loop)
    # The static rule sleeps below 15% PRB, from 00:00 to 07:59 (agent_config.yaml).
    # "report_hours" is the same rule from 20:00 to 05:59
    "ai": ("ppo", SafetyGuard, True, True),
    "static_rule_with_guard": ("static", SafetyGuard, True, True),
    "static_rule_report_hours": ("static", SafetyGuard, True, True),
    "static_rule_alone": ("static", NoGuard, True, False),
    "no_control": ("static", SafetyGuard, False, False),
}
SCENARIOS = {"normal_day": [], "stress_day": None}  # None = failures from the config rate


def load_config() -> dict:
    merged = {}
    for name in ("network_config.yaml", "agent_config.yaml"):
        with open(ROOT / "config" / name, encoding="utf-8") as f:
            merged.update(yaml.safe_load(f))
    return merged


def make_session(config: dict, variant: str, scenario: str, seed: int) -> SimulationSession:
    kind, guard, energy_on, healing_on = VARIANTS[variant]
    if variant == "static_rule_report_hours":
        config = copy.deepcopy(config)
        config["baseline"]["energy"]["sleep_hours"] = [20, 21, 22, 23, 0, 1, 2, 3, 4, 5]
    if kind == "ppo":
        energy_agent = EnergySavingAgent(config)
        energy_agent.load(str(ROOT / "models" / "energy_agent_final.zip"))
    else:
        energy_agent = BaselineEnergyAgent(config)
    healing_agent = SelfHealingAgent(config)
    healing_agent.load(str(ROOT / "models" / "healing_agent"))
    failures = SCENARIOS[scenario]
    session = SimulationSession(
        config, energy_agent, healing_agent, seed,
        None if failures is None else list(failures), guard,
    )
    session.energy_on, session.healing_on = energy_on, healing_on
    return session


def run_one(job: tuple) -> dict:
    """One day in its own process."""
    import torch
    torch.set_num_threads(1)
    logging.disable(logging.WARNING)
    variant, scenario, seed = job
    config = load_config()
    session = make_session(config, variant, scenario, seed)
    session.healing_agent._model = FastForest(session.healing_agent._model)
    session.energy_xapp._decisions = []  # keep the whole day, not only the last 500
    result = measure_day(session, config)

    reasons = Counter()
    for d in session.energy_xapp._decisions if variant == "ai" else []:
        if not d["approved"]:
            reasons[_reason_family(d["reason"])] += 1
    guard = session.safety_guard.get_status()
    healing = session.healing_xapp.get_status()
    return {
        "variant": variant, "scenario": scenario, "seed": seed, **result,
        "guard_approved": guard["approved_count"], "guard_blocked": guard["blocked_count"],
        "blocked_reasons": dict(reasons),
        "healing_policies": healing["total_policies_processed"],
        "healing_policies_blocked": healing["total_policies_blocked"],
        "suppressed_policies": session.energy_rapp.get_status()["policies_suppressed"],
    }


def _reason_family(reason: str) -> str:
    for text in ("limit for sleep", "must compensate", "floor", "coverage drop", "power increase"):
        if text in reason:
            return text
    return "other"


def measure_decision_time(config: dict) -> dict:
    """Time of decide() alone, one process, after 20 warm-up calls."""
    session = make_session(config, "ai", "normal_day", FIRST_SEED)
    result = {}
    state = session.simulator.get_state()
    for name, agent in (("ppo_decision_ms", session.energy_agent),
                        ("isolation_forest_check_ms", session.healing_agent)):
        times = []
        for _ in range(520):
            start = time.perf_counter()
            agent.decide(state)
            times.append(1000 * (time.perf_counter() - start))
        times = times[20:]
        result[name] = {
            "median": round(statistics.median(times), 3),
            "p95": round(float(np.percentile(times, 95)), 3),
            "calls": len(times),
        }
    return result


def measure_signal_gain(config: dict) -> list[dict]:
    """Best SS-RSRP at the site of each failed gNB, before and after the boost."""
    rows = []
    for failed in config["cells"]:
        sim = NetworkSimulator(config)
        sim.reset()
        site = list(sim._cell_configs).index(failed["id"]) * 25 + 12  # centre of its 5x5 grid
        others = [i for i, c in enumerate(sim._cell_configs) if c != failed["id"]]
        nominal = np.array([c["nominal_tx_power_dbm"] for c in config["cells"]])
        boosted = nominal + np.array([
            config["healing_agent"]["power_boost_db"] if c["id"] in failed["neighbors"] else 0.0
            for c in config["cells"]
        ])
        best = lambda tx: float((tx - sim._path_loss[site])[others].max())
        rows.append({
            "failed_gnb": failed["id"],
            "during_failure_dbm": round(best(nominal), 1),
            "after_boost_dbm": round(best(boosted), 1),
        })
    return rows


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def summarise(days: list[dict]) -> dict:
    """Mean and standard deviation over the seeds."""
    def stat(values):
        return {
            "mean": round(statistics.fmean(values), 3),
            "std": round(statistics.stdev(values), 3) if len(values) > 1 else 0.0,
            "min": round(min(values), 3),
            "max": round(max(values), 3),
        }

    total = lambda name: sum(d[name] for d in days)
    pooled = lambda name: [v for d in days for v in d[name]]
    summary = {name: stat([d[name] for d in days]) for name in (
        "energy_saved_24h_pct", "energy_saved_night_pct", "energy_used_kwh",
        "energy_all_active_kwh", "coverage_mean_pct", "coverage_min_pct",
        "time_below_floor_pct", "unserved_traffic_pct", "gnbs_asleep_night", "gnbs_asleep_day",
        "guard_approved", "guard_blocked",
    )}
    summary["power_per_hour_w"] = [
        round(statistics.fmean(d["power_per_hour_w"][h] for d in days)) for h in range(24)
    ]
    summary["gnb_time_per_mode_night_pct"] = {
        mode: round(statistics.fmean(d["gnb_time_per_mode_night_pct"][mode] for d in days), 2)
        for mode in SLEEP_MODES
    }
    summary["days_with_zero_coverage"] = sum(d["coverage_min_pct"] == 0 for d in days)
    summary["healing_policies"] = total("healing_policies")
    summary["healing_policies_blocked"] = total("healing_policies_blocked")
    summary["outages"] = total("outages")
    if total("outages") and total("healthy_gnb_ticks"):
        summary["detection_rate_pct"] = round(100 * total("outages_detected") / total("outages"), 2)
        summary["detection_rate_3_ticks_pct"] = round(
            100 * total("outages_3_ticks_detected") / total("outages_3_ticks"), 2)
        summary["outages_shorter_than_3_ticks"] = total("outages") - total("outages_3_ticks")
        if pooled("time_to_compensation_s"):
            summary["time_to_compensation_s"] = stat(pooled("time_to_compensation_s"))
    if total("outages"):
        summary["outage_duration_s"] = stat(pooled("outage_duration_s"))
    if total("healthy_gnb_ticks"):
        summary["false_alarm_rate_pct"] = round(
            100 * total("false_alarm_gnb_ticks") / total("healthy_gnb_ticks"), 4)
    reasons = Counter()
    for d in days:
        reasons.update(d["blocked_reasons"])
    if reasons:
        summary["blocked_reasons"] = dict(reasons.most_common())
    summary["suppressed_policies"] = stat([d["suppressed_policies"] for d in days])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the closed loop")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", default=str(ROOT / "results" / "measured.json"))
    args = parser.parse_args()

    logging.disable(logging.WARNING)
    config = load_config()
    seeds = list(range(FIRST_SEED, FIRST_SEED + args.seeds))
    jobs = [(v, s, seed) for v in VARIANTS for s in SCENARIOS for seed in seeds]
    start = time.time()
    timing = measure_decision_time(config)  # before the other processes start
    from concurrent.futures import ProcessPoolExecutor  # not available in a browser

    with ProcessPoolExecutor(args.workers) as pool:
        days = list(pool.map(run_one, jobs))

    result = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "seeds": seeds,
        "episode": "24 simulated hours, 8640 ticks of 10 s",
        "failures_per_day_stress": config["failure_model"]["failures_per_day"],
        "definitions": DEFINITIONS,
        "results": {
            s: {v: summarise([d for d in days if d["variant"] == v and d["scenario"] == s])
                for v in VARIANTS}
            for s in SCENARIOS
        },
        "decision_time": timing,
        "signal_at_failed_site": measure_signal_gain(config),
        "manual_reference": "720 s, assumption: 120 s detection + 600 s recovery, from agent_config.yaml. Not measured",
        "days": [{k: v for k, v in d.items() if not isinstance(v, list)} for d in days],
    }
    Path(args.output).write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"{len(jobs)} days in {time.time() - start:.0f} s -> {args.output}")
    for s in SCENARIOS:
        for v in VARIANTS:
            r = result["results"][s][v]
            print(f"{s:11s} {v:23s} saved {r['energy_saved_24h_pct']['mean']:5.1f}%  "
                  f"night {r['energy_saved_night_pct']['mean']:5.1f}%  "
                  f"coverage mean {r['coverage_mean_pct']['mean']:5.1f}% min {r['coverage_min_pct']['min']:5.1f}%  "
                  f"unserved {r['unserved_traffic_pct']['mean']:4.1f}%")


if __name__ == "__main__":
    main()
