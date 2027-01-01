"""Tests of the simulation session and of the measures used by the benchmark."""

import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents.self_healing_agent import SelfHealingAgent
from benchmark.run_benchmark import find_outages, match_detections, measure_day
from orchestration.simulation_session import SimulationSession
from simulator.failure_generator import FailureEvent, FailureType
from tests.helpers import scripted_agent


@pytest.fixture
def config():
    merged = {}
    for name in ("network_config.yaml", "agent_config.yaml"):
        with open(ROOT / "config" / name, encoding="utf-8") as f:
            merged.update(yaml.safe_load(f))
    return merged


def session(config, action=(0, 0, 0, 0, 0, 0), failures=()):
    return SimulationSession(
        config, scripted_agent(config, list(action)), SelfHealingAgent(config),
        seed=1, failures=list(failures),
    )


def test_energy_loop_runs_every_30_ticks_and_healing_every_tick(config):
    run = session(config)
    for _ in range(60):
        run.tick()
    assert run.energy_xapp.get_status()["cycle_count"] == 2
    assert run.healing_xapp.get_status()["cycle_count"] == 60


def test_same_seed_gives_the_same_day(config):
    first, second = session(config), session(config)
    for _ in range(40):
        a, b = first.tick(), second.tick()
    assert a.total_energy_watts == b.total_energy_watts


def test_session_can_switch_the_energy_loop_off(config):
    run = session(config, action=[2] * 6)
    run.energy_on = False
    for _ in range(60):
        state = run.tick()
    assert all(c.is_on for c in state.cells.values())


def test_overlapping_failures_of_one_gnb_are_one_outage():
    #        tick:   1    2      3      4   5      6
    failed = [set(), {2}, {2, 3}, {2}, set(), {2}]
    assert find_outages(failed) == [
        {"gnb": 2, "start": 2, "end": 5},
        {"gnb": 2, "start": 6, "end": 7},
        {"gnb": 3, "start": 3, "end": 4},
    ]


def test_an_outage_is_detected_only_if_declared_while_it_lasts():
    outages = [{"gnb": 2, "start": 10, "end": 20}, {"gnb": 3, "start": 10, "end": 12}]
    declared = [(12, 2), (15, 4)]  # (tick, gNB)
    assert match_detections(outages, declared) == [12, None]


def test_all_active_network_saves_nothing_and_keeps_coverage(config):
    config["simulation"]["total_ticks"] = 60
    day = measure_day(session(config), config)
    assert day["energy_saved_24h_pct"] == pytest.approx(0.0)
    assert day["coverage_mean_pct"] == pytest.approx(100.0)


def test_detected_failure_is_compensated_after_two_more_checks(config):
    config["simulation"]["total_ticks"] = 60
    failure = FailureEvent(2, 10, FailureType.HARDWARE, 20, 1.0)
    day = measure_day(session(config, failures=[failure]), config)
    assert day["outages"] == 1 and day["outages_detected"] == 1
    assert day["time_to_compensation_s"] == [20.0]   # checks at 0 s, 10 s and 20 s
    assert day["outage_duration_s"] == [200.0]


def test_fast_forest_gives_exactly_the_scores_of_scikit_learn(config):
    import numpy as np
    from benchmark.run_benchmark import FastForest

    agent = SelfHealingAgent(config)
    agent.load(str(ROOT / "models" / "healing_agent"))
    rng = np.random.default_rng(0)
    # Healthy, failed and impossible KPI vectors
    kpis = rng.uniform([-140, 0, 0, 0, 0], [-40, 1, 3800, 15, 64], (300, 5)).astype(np.float32)
    expected = agent._model.decision_function(kpis)
    np.testing.assert_array_equal(FastForest(agent._model).decision_function(kpis), expected)


def test_day_reports_energy_in_kwh_and_power_per_hour(config):
    config["simulation"]["total_ticks"] = 359  # 00:00:10 to 00:59:50
    day = measure_day(session(config), config)
    assert day["power_per_hour_w"][1:] == [None] * 23
    assert day["energy_used_kwh"] == pytest.approx(day["power_per_hour_w"][0] * 3590 / 3.6e6)
    assert day["energy_all_active_kwh"] == pytest.approx(day["energy_used_kwh"])


def test_rule_with_the_hours_of_the_report_sleeps_before_midnight(config):
    from benchmark.run_benchmark import make_session

    run = make_session(config, "static_rule_report_hours", "normal_day", 1000)
    run.healing_on = False  # not needed here, and slow
    asleep = {}
    for _ in range(8640):
        state = run.tick()
        asleep[int(state.hour)] = sum(not c.is_on for c in state.cells.values())
    assert asleep[22] > 0 and asleep[12] == 0


# ---------------------------------------------------------------------------
# Every blocked action of the day is counted, not only the last 500 decisions
# ---------------------------------------------------------------------------
def test_reasons_and_sleep_modes_cover_the_whole_day(monkeypatch):
    from benchmark import run_benchmark

    config = run_benchmark.load_config()
    config["simulation"]["total_ticks"] = 2700  # 90 cycles = 540 decisions
    monkeypatch.setattr(run_benchmark, "load_config", lambda: config)
    day = run_benchmark.run_one(("ai", "normal_day", 1000))

    assert sum(day["blocked_reasons"].values()) == day["guard_blocked"]
    shares = day["gnb_time_per_mode_night_pct"]
    assert abs(sum(shares.values()) - 100) < 1e-9
    asleep = sum(v for mode, v in shares.items() if mode != "active")
    assert abs(asleep - 100 * day["gnbs_asleep_night"] / 6) < 1e-6
