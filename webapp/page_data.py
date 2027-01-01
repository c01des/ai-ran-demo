"""What the page reads once: the configuration and the measured results."""

import json
from pathlib import Path

import yaml

from simulator import traffic_model
from simulator.network_simulator import SLEEP_MODES, NetworkSimulator
from webapp.architecture import describe_architecture
from webapp.demo_session import SPEEDS
from webapp.recorder import KPIS
from webapp.simulated_day import FAILURE_DURATIONS, FAILURE_TYPES, SCENARIOS

ROOT = Path(__file__).resolve().parent.parent


def describe_config(config: dict, model_facts: dict) -> dict:
    """Return the part of the YAML files that the page needs, and facts of the trained models."""
    kpi, energy, simulation = config["kpi_thresholds"], config["energy_model"], config["simulation"]
    guard = config["safety_guard"]
    fractions = energy["sleep_mode_power_fractions"]
    idle = energy["idle_watts_per_gnb"]
    seconds = simulation["tick_interval_healing_seconds"]
    simulator = NetworkSimulator(config)
    simulator.reset()
    examples = yaml.safe_load((ROOT / "intent" / "intent_examples.yaml").read_text(encoding="utf-8"))
    return {
        "gnbs": [
            {
                "id": c["id"], "x_m": c["x_m"], "y_m": c["y_m"], "neighbours": c["neighbors"],
                "nominal_tx_power_dbm": c["nominal_tx_power_dbm"],
                "max_tx_power_dbm": c["max_tx_power_dbm"],
                "bandwidth_mhz": c["bwp_bandwidth_mhz"],
            }
            for c in config["cells"]
        ],
        "modes": [
            {
                "id": mode,
                "name": mode.replace("_", " ").capitalize(),
                # Active power is not one value: it follows the load
                "power_w": round(idle * fractions[mode], 1) if mode in fractions else None,
            }
            for mode in SLEEP_MODES
        ],
        "limits": {
            "coverage_floor_pct": 100 * kpi["coverage_floor_pct"],
            "sleep_load_pct": 100 * kpi["prb_utilization_low"],
            "confidence_pct": 100 * config["energy_agent"]["confidence_threshold"],
            "coverage_drop_points": 100 * guard["max_coverage_drop_pct"],
            "power_increase_pct": 100 * guard["max_energy_increase_pct"],
            "anomaly_score": config["healing_agent"]["anomaly_threshold"],
            "checks_in_a_row": config["healing_agent"]["consecutive_anomaly_ticks"],
            "ss_rsrp_dbm": kpi["rsrp_min_dbm"],
        },
        "architecture": describe_architecture(),
        "kpis": KPIS,
        "coverage_points": [{"x_m": x, "y_m": y} for x, y in simulator.sample_points],
        "failure_types": FAILURE_TYPES,
        "failure_durations": [{"ticks": t, "seconds": t * seconds} for t in FAILURE_DURATIONS],
        "intent_examples": [
            {"text": text, "valid": group != "invalid"}
            for group, texts in examples["examples"].items() for text in texts if text
        ],
        "models": model_facts,
        "traffic": {
            "night_pct": 100 * traffic_model.NIGHT_LOAD,
            "day_pct": 100 * traffic_model.DAY_LOAD,
            "midday_pct": round(100 * traffic_model.mean_load(14), 1),
            "noise_points": 100 * traffic_model.NOISE_STD,
        },
        "settings": {name: config[name] for name in (
            "energy_agent", "healing_agent", "training", "baseline", "safety_guard",
            "kpi_thresholds", "energy_model", "failure_model", "simulation",
        )},
        "seconds_per_tick": seconds,
        "seconds_per_decision": simulation["tick_interval_energy_seconds"],
        "ticks_per_day": simulation["total_ticks"],
        "speeds": SPEEDS,
        "scenarios": [
            {"id": key, "name": s["name"], "description": s["description"]}
            for key, s in SCENARIOS.items()
        ],
    }


def read_results() -> dict:
    """Return the benchmark of results/measured.json, without the 200 single days.

    "rule_any_hour" comes from results/explain_checks.json: the static rule without hours.
    """
    measured = json.loads((ROOT / "results" / "measured.json").read_text(encoding="utf-8"))
    checks = json.loads((ROOT / "results" / "explain_checks.json").read_text(encoding="utf-8"))
    measured["rule_any_hour"] = {
        day: checks["results"][f"prb_rule_any_hour, {day}"] for day in measured["results"]
    }
    days = measured.pop("days")
    measured["energy_saved_per_day"] = {
        scenario: {
            variant: [
                round(d["energy_saved_24h_pct"], 3)
                for d in days if (d["scenario"], d["variant"]) == (scenario, variant)
            ]
            for variant in variants
        }
        for scenario, variants in measured["results"].items()
    }
    return measured
