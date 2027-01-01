"""
Tests of the data behind the pages of phase 4: failures, policies, operator
actions, intents, KPI history and results.

The numbers are compared with results/measured.json where it has the same day.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from simulator.network_simulator import NetworkSimulator
from webapp.demo_session import DayFinished, DemoSession
from webapp.models import Models
from webapp.simulated_day import NotPossible

from tests.test_webapp import call, run_hours, server, session_url  # noqa: F401  (fixtures)

ROOT = Path(__file__).resolve().parent.parent
HOUR = 360  # ticks
MEASURED = json.loads((ROOT / "results" / "measured.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def models():
    return Models()


@pytest.fixture(scope="module")
def normal_day(models):
    demo = DemoSession(models, start_hour=0)
    run_hours(demo, 24)
    return demo


@pytest.fixture(scope="module")
def failure_day(models):
    demo = DemoSession(models, scenario="single_failure", start_hour=0)
    run_hours(demo, 10.5)
    return demo


def at_hour(models, hour, scenario="normal_day"):
    demo = DemoSession(models, scenario=scenario, start_hour=0)
    run_hours(demo, hour)
    return demo


def run_ticks(demo, ticks):
    run_hours(demo, ticks / HOUR)


def failures(demo):
    return [o for o in demo.message()["outages"] if o["kind"] == "failure"]


def benchmark_day(scenario, seed=1000):
    return next(
        d for d in MEASURED["days"]
        if (d["variant"], d["scenario"], d["seed"]) == ("ai", scenario, seed)
    )


# ---------------------------------------------------------------------------
# Self-healing
# ---------------------------------------------------------------------------
def test_story_of_the_single_failure(failure_day):
    """Failure at 10:00:00, 3 checks, +3 dB, end after 12 min, boost removed."""
    [outage] = failures(failure_day)
    assert (outage["gnb"], outage["type"], outage["by_operator"]) == (2, "HARDWARE", False)
    assert (outage["start_tick"], outage["declared_tick"], outage["boost_tick"]) == (3600, 3602, 3602)
    assert outage["boosted"] == [0, 1, 5]
    assert (outage["end_tick"], outage["boost_removed_tick"]) == (3672, 3672)
    assert (outage["compensation_s"], outage["duration_s"]) == (20, 720)
    assert outage["state"] == "ended"


def test_score_streak_and_power_around_the_failure(failure_day):
    [outage] = failures(failure_day)
    detail = failure_day.day.outage(outage["index"])
    at = {tick: i for i, tick in enumerate(detail["ticks"])}
    assert detail["scores"][at[3599]] > 0 > detail["scores"][at[3600]]
    assert [detail["streaks"][at[t]] for t in (3599, 3600, 3601, 3602)] == [0, 1, 2, 3]
    power = detail["tx_power_dbm"]["0"]
    assert [power[at[t]] for t in (3601, 3602, 3671, 3672)] == [43, 46, 46, 43]


def test_signal_maps_agree_with_the_benchmark(failure_day):
    """The site of gNB 2 is the middle point of its 5 x 5 points."""
    [outage] = failures(failure_day)
    maps = failure_day.day.outage(outage["index"])["maps"]
    expected = next(r for r in MEASURED["signal_at_failed_site"] if r["failed_gnb"] == 2)
    site = 2 * 25 + 12
    assert maps["during"]["signal_dbm"][site] == expected["during_failure_dbm"]
    assert maps["after"]["signal_dbm"][site] == expected["after_boost_dbm"]
    assert maps["before"]["signal_dbm"][site] > maps["during"]["signal_dbm"][site]
    assert all(len(m["signal_dbm"]) == 150 for m in maps.values())


def test_signal_map_and_coverage_use_the_same_points(models):
    simulator = NetworkSimulator(models.config)
    state = simulator.reset()
    assert len(simulator.sample_points) == 150
    limit = models.config["kpi_thresholds"]["rsrp_min_dbm"]
    covered = [value >= limit for value in simulator.signal_map(state.cells)]
    assert sum(covered) / 150 == state.coverage_pct


def test_false_alarms_are_shown(normal_day):
    """A healthy gNB declared failed must be in the list, not hidden."""
    outages = normal_day.message()["outages"]
    assert {o["kind"] for o in outages} == {"false_alarm"}
    assert len(outages) >= benchmark_day("normal_day")["healing_policies"] > 0
    assert all(o["type"] is None and o["state"] == "false_alarm" for o in outages)


def test_false_alarm_can_wake_the_neighbours(normal_day):
    """The cost of a false alarm is visible: 00:49, gNB 5 sleeps and is declared failed."""
    message = normal_day.message()
    alarm = message["outages"][0]
    assert (alarm["gnb"], alarm["declared_tick"]) == (5, 294)
    assert alarm["woken"] and set(alarm["woken"]) <= set(alarm["boosted"])
    woken = [c["gnb"] for c in message["mode_changes"] if c["tick"] == 294 and c["mode"] == "active"]
    assert woken == alarm["woken"]


def test_live_checks_have_a_limited_length(normal_day):
    checks = normal_day.message()["checks"]
    assert [c["tick"] for c in checks] == list(range(8640 - 179, 8641))
    assert all(len(c["scores"]) == len(c["streaks"]) == 6 for c in checks)


def test_only_new_checks_are_sent(models):
    demo = at_hour(models, 1)
    first = demo.message()
    run_ticks(demo, 2)
    second = demo.message(after=first)
    assert [c["tick"] for c in second["checks"]] == [361, 362]
    assert second["outages"] is None  # nothing changed in the list


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------
def test_every_verdict_of_the_guard_is_in_the_policy_list(normal_day):
    policies = normal_day.message()["policies"]
    expected = benchmark_day("normal_day")
    assert sum(p["approved"] for p in policies) == expected["guard_approved"]
    assert sum(p["blocked"] for p in policies) == expected["guard_blocked"]
    assert sum(p["type"] == "SELF_HEALING" for p in policies) == expected["healing_policies"]


def test_policy_detail_has_the_complete_chain(normal_day):
    rows = normal_day.message()["policies"]
    row = next(p for p in rows if p["type"] == "ENERGY_SAVING" and p["blocked"] and p["e2_sent"])
    detail = normal_day.day.policy(row["index"])
    assert detail["policy_id"].startswith("energy-") and detail["source"] == "energy_rapp"
    assert [c["gnbs"] for c in detail["checks"]] and len(detail["checks"]) == 6
    blocked = [c for c in detail["checks"] if not c["approved"]]
    assert len(blocked) == row["blocked"] and all(c["reason"] for c in blocked)
    assert row["risk"] == max(c["risk"] for c in detail["checks"])
    assert row["predicted_coverage_pct"] == min(c["predicted_coverage_pct"] for c in detail["checks"])
    assert len(detail["actions"]) == row["e2_sent"]
    refused = {c["gnbs"][0] for c in blocked}
    assert refused.isdisjoint(a["gnb"] for a in detail["actions"])


def test_healing_policy_is_linked_to_its_failure(failure_day):
    [outage] = failures(failure_day)
    detail = failure_day.day.policy(outage["policy"])
    assert detail["source"] == "healing_rapp" and detail["failed_gnbs"] == [2]
    assert [(a["gnb"], a["parameters"]["tx_power_delta_db"]) for a in detail["actions"]] == [
        (0, 3.0), (1, 3.0), (5, 3.0)]


# ---------------------------------------------------------------------------
# Operator
# ---------------------------------------------------------------------------
def test_guard_blocks_an_operator_who_asks_for_too_much(models):
    """Story 3: all gNBs in extreme deep sleep, at night."""
    demo = at_hour(models, 2)
    modes = [c["mode"] for c in demo.message()["cells"]]
    answer = demo.act(lambda day: day.request_mode([0, 1, 2, 3, 4, 5], "extreme_deep_sleep"))
    blocked = [c for c in answer["checks"] if not c["approved"]]
    refused = [c["gnbs"][0] for c in blocked]
    assert answer["source"] == "operator" and blocked
    assert any("floor 95.0%" in c["reason"] for c in blocked)
    message = demo.message()
    assert message["coverage_pct"] >= 95
    assert message["tick"] == 2 * HOUR                      # the clock did not move
    assert message["policies"][-1]["source"] == "operator"
    for gnb in refused:
        assert message["cells"][gnb]["mode"] == modes[gnb] != "extreme_deep_sleep"


def test_guard_blocks_sleep_by_day(models):
    demo = at_hour(models, 9)
    answer = demo.act(lambda day: day.request_mode([3], "deep_sleep"))
    [check] = answer["checks"]
    assert not check["approved"] and "limit for sleep 15%" in check["reason"]
    assert answer["actions"] == []


def test_operator_can_always_wake_a_gnb_up(models):
    demo = at_hour(models, 3)
    asleep = [c["id"] for c in demo.message()["cells"] if c["mode"] != "active"]
    answer = demo.act(lambda day: day.request_mode(asleep, "active"))
    assert all(c["approved"] for c in answer["checks"])
    assert all(c["mode"] == "active" for c in demo.message()["cells"])


def test_operator_request_just_after_a_decision(models):
    """The xApp must compare with the present modes, not with the modes before the decision."""
    demo = at_hour(models, 3)  # tick 1080 = a decision of PPO
    for mode in ("active", "shallow_sleep"):
        demo.act(lambda day: day.request_mode([1], mode))
        assert demo.message()["cells"][1]["mode"] == mode


def test_injected_failure(models):
    demo = at_hour(models, 9)
    demo.act(lambda day: day.inject_failure(4, "OVERLOAD", 6))
    run_ticks(demo, 10)
    [outage] = failures(demo)
    assert (outage["gnb"], outage["type"], outage["by_operator"]) == (4, "OVERLOAD", True)
    assert (outage["start_tick"], outage["duration_s"]) == (9 * HOUR + 1, 60)


def test_failure_shorter_than_three_checks_is_not_declared(models):
    demo = at_hour(models, 9)
    demo.act(lambda day: day.inject_failure(1, "HARDWARE", 1))
    run_ticks(demo, 5)
    [outage] = failures(demo)
    assert outage["state"] == "missed" and outage["boosted"] == []


def test_failure_that_is_not_possible(models):
    demo = at_hour(models, 9)
    demo.act(lambda day: day.inject_failure(1, "HARDWARE", 72))
    with pytest.raises(NotPossible):   # it starts at the next tick
        demo.act(lambda day: day.inject_failure(1, "HARDWARE", 72))
    run_ticks(demo, 3)
    with pytest.raises(NotPossible):
        demo.act(lambda day: day.inject_failure(1, "HARDWARE", 72))
    with pytest.raises(NotPossible):
        demo.act(lambda day: day.inject_failure(9, "HARDWARE", 72))
    with pytest.raises(NotPossible):
        demo.act(lambda day: day.request_mode([9], "deep_sleep"))


def test_healing_loop_off_gives_no_boost(models):
    demo = at_hour(models, 9)
    demo.act(lambda day: day.set_loops(energy=True, healing=False))
    demo.act(lambda day: day.inject_failure(2, "HARDWARE", 6))
    run_ticks(demo, 10)
    [outage] = failures(demo)
    assert outage["declared_tick"] is None and outage["boost_tick"] is None
    assert demo.message()["checks"][-1]["scores"] is None


def test_energy_loop_off_stops_ppo_but_not_the_guard(models):
    demo = at_hour(models, 5)
    decisions = demo.message()["decision_count"]
    demo.act(lambda day: day.set_loops(energy=False, healing=True))
    assert demo.message()["gnbs_asleep"] > 0
    run_hours(demo, 3)  # the load comes back at 06:30
    message = demo.message()
    assert message["decision_count"] == decisions
    assert message["loops"] == {"energy": False, "healing": True}
    assert message["gnbs_asleep"] == 0


def test_no_action_after_the_end_of_the_day(normal_day):
    with pytest.raises(DayFinished):
        normal_day.act(lambda day: day.request_mode([1], "active"))


# ---------------------------------------------------------------------------
# Intents
# ---------------------------------------------------------------------------
ENERGY_INTENT = "Reduce energy by 30% at night while keeping 97% coverage"


def test_intent_changes_the_limits_of_the_guard(models):
    demo = at_hour(models, 6)
    answer = demo.act(lambda day: day.submit_intent(ENERGY_INTENT))
    assert answer["accepted"] and answer["errors"] == []
    assert answer["fields"]["coverage_floor_pct"] == 97
    assert answer["fields"]["active_hours"] == list(range(8))
    message = demo.message()
    assert message["guard_limits"] == {"coverage_floor_pct": 97, "sleep_hours": list(range(8))}
    status = message["intents"]["energy_saving"]
    assert status["accepted_tick"] == 6 * HOUR
    assert status["saved_pct"] is None and status["energy_met"] is None  # nothing measured yet


def test_intent_is_compared_with_the_result(models):
    demo = at_hour(models, 6)
    demo.act(lambda day: day.submit_intent(ENERGY_INTENT))
    run_hours(demo, 4)
    message = demo.message()
    rows = [i for i in message["intervals"] if 6 * HOUR < i["tick"] <= 8 * HOUR]
    used, twin = (sum(i[k] for i in rows) for k in ("power_w", "all_active_w"))
    status = message["intents"]["energy_saving"]
    assert status["saved_pct"] == pytest.approx(100 * (1 - used / twin), abs=0.01)
    assert status["energy_met"] is (status["saved_pct"] >= 30)
    assert status["lowest_coverage_pct"] == min(
        i["coverage_min_pct"] for i in message["intervals"] if i["tick"] > 6 * HOUR)


def test_intent_hours_keep_the_gnbs_awake(models):
    """"At night" is 00:00 to 07:59 for the parser, so nobody sleeps at 23:00."""
    demo = at_hour(models, 20)
    demo.act(lambda day: day.submit_intent(ENERGY_INTENT))
    run_hours(demo, 3)
    assert demo.message()["gnbs_asleep"] == 0


def test_healing_intent_counts_the_outages(models):
    demo = at_hour(models, 9, "single_failure")
    demo.act(lambda day: day.submit_intent("Automatically recover from cell failures within 2 minutes"))
    assert demo.message()["intents"]["self_healing"]["outages"] == 0
    run_hours(demo, 2)
    status = demo.message()["intents"]["self_healing"]
    assert (status["outages"], status["outages_within_limit"]) == (1, 0)
    assert status["longest_outage_s"] == 720 and status["met"] is False


def test_rejected_intent_changes_nothing(models):
    demo = at_hour(models, 6)
    answer = demo.act(lambda day: day.submit_intent("Reduce energy by 95% at night"))
    assert not answer["accepted"] and answer["errors"]
    message = demo.message()
    assert message["intents"] == {"energy_saving": None, "self_healing": None}
    assert message["guard_limits"] == {"coverage_floor_pct": 95, "sleep_hours": None}


def test_text_of_the_visitor_is_not_kept(models):
    demo = at_hour(models, 6)
    text = ENERGY_INTENT + " zebra"
    answer = demo.act(lambda day: day.submit_intent(text))
    assert "zebra" not in json.dumps(answer) + json.dumps(demo.message())


def test_remove_intent_and_reset(models):
    demo = at_hour(models, 6)
    for clean in (lambda: demo.act(lambda day: day.remove_intents()), lambda: demo.reset("normal_day")):
        demo.act(lambda day: day.submit_intent(ENERGY_INTENT))
        demo.act(lambda day: day.set_loops(energy=False, healing=False))
        clean()
        message = demo.message()
        assert message["guard_limits"]["coverage_floor_pct"] == 95
        assert message["intents"]["energy_saving"] is None
    assert message["loops"] == {"energy": True, "healing": True}


# ---------------------------------------------------------------------------
# History of the KPIs and events
# ---------------------------------------------------------------------------
def test_history_has_every_kpi(normal_day):
    from webapp.recorder import KPIS

    intervals = normal_day.message()["intervals"]
    noon, last = intervals[143], intervals[-1]
    for kpi in KPIS:
        values = last[kpi["id"]]
        assert len(values) == 6 if kpi["scope"] == "gnb" else isinstance(values, (int, float)), kpi["id"]
    assert sum(last["gnb_power_w"]) == pytest.approx(last["power_w"], abs=0.5)
    asleep = [c["id"] for c in normal_day.message()["cells"] if c["mode"] != "active"]
    assert asleep and all(last["cqi"][g] is None for g in asleep)  # no signal, so no value
    assert None not in noon["cqi"]


def test_events_tell_the_story_of_the_failure(failure_day):
    events = [e for e in failure_day.message()["events"] if 3600 <= e["tick"] <= 3672]
    texts = [e["text"] for e in events if e["kind"] in ("failure", "healing")]
    assert texts == [
        "gNB 2 failed, type HARDWARE",
        "gNB 2 declared failed after 3 checks. gNB 0, 1, 5: +3 dB",
        "gNB 2 is active again after 720 s. Tx power of gNB 0, 1, 5 is nominal again",
    ]


def test_events_give_the_reason_of_the_guard(normal_day):
    events = [e for e in normal_day.message()["events"] if e["kind"] == "blocked"]
    assert any(e["text"].startswith("gNB 0 blocked, shallow sleep: coverage 0.0%, floor 95.0%") for e in events)


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
def test_results_are_the_measured_file(server):
    results = call(server + "/api/results")[1]
    assert results["date"] == MEASURED["date"] and results["seeds"] == MEASURED["seeds"]
    assert results["results"] == MEASURED["results"]
    assert results["definitions"] == MEASURED["definitions"]

    # The page says that the rule without hours saves more than the AI
    checks = json.loads((ROOT / "results" / "explain_checks.json").read_text(encoding="utf-8"))
    for day in ("normal_day", "stress_day"):
        rule = results["rule_any_hour"][day]
        assert rule == checks["results"][f"prb_rule_any_hour, {day}"]
        assert rule["energy_saved_24h_pct"]["mean"] > results["results"][day]["ai"]["energy_saved_24h_pct"]["mean"]
    ai = results["energy_saved_per_day"]["normal_day"]["ai"]
    assert len(ai) == 20 and ai[0] == round(benchmark_day("normal_day")["energy_saved_24h_pct"], 3)
    assert "days" not in results


def test_config_has_the_settings_of_the_about_page(server):
    config = call(server + "/api/config")[1]
    assert config["settings"]["energy_agent"]["learning_rate"] == 0.0001
    assert config["settings"]["safety_guard"]["max_coverage_drop_pct"] == 0.05
    assert len(config["coverage_points"]) == 150
    assert config["models"]["ppo"]["hidden_layers"] == [64, 64]
    examples = {example["text"]: example["valid"] for example in config["intent_examples"]}
    assert examples["Save 25% energy during off-peak hours"] is True
    assert examples["random text with no meaning"] is False
    assert [f["ticks"] for f in config["failure_durations"]] == [1, 3, 6, 30, 72]


def test_operator_over_http(server, session_url):
    call(session_url + "/reset", "POST", {"scenario": "normal_day"})
    assert call(session_url + "/loops", "PUT", {"energy": False, "healing": True})[0] == 204
    status, answer = call(session_url + "/mode-requests", "POST", {"gnbs": [1], "mode": "active"})
    assert status == 200 and answer["source"] == "operator"
    assert call(f"{session_url}/policies/{answer['index']}")[1]["policy_id"] == answer["policy_id"]
    failure = {"gnb": 2, "type": "HARDWARE", "duration_ticks": 72}
    assert call(session_url + "/failures", "POST", failure)[1]["start_tick"] > 0
    status, answer = call(session_url + "/failures", "POST", failure)
    assert status == 409 and "gNB 2" in answer["detail"]
    status, answer = call(session_url + "/intent", "POST", {"text": "Save 25% energy during off-peak hours"})
    assert status == 200 and answer["accepted"]
    assert call(session_url + "/intent", "DELETE")[0] == 204


@pytest.mark.parametrize("path, method, body", [
    ("/failures", "POST", {"gnb": 2, "type": "FIRE", "duration_ticks": 72}),
    ("/failures", "POST", {"gnb": 2, "type": "HARDWARE", "duration_ticks": 9999}),
    ("/failures", "POST", {"gnb": "2; rm", "type": "HARDWARE", "duration_ticks": 72}),
    ("/mode-requests", "POST", {"gnbs": [], "mode": "active"}),
    ("/mode-requests", "POST", {"gnbs": [1], "mode": "off"}),
    ("/intent", "POST", {"text": "x" * 201}),
    ("/intent", "POST", {"text": ""}),
    ("/loops", "PUT", {"energy": "yes", "healing": True}),
])
def test_wrong_operator_input_is_refused(session_url, path, method, body):
    assert call(session_url + path, method, body)[0] == 422


def test_details_that_do_not_exist(session_url):
    assert call(session_url + "/outages/100000")[0] == 404
    assert call(session_url + "/policies/-1")[0] == 404


def test_very_long_request_is_refused(session_url):
    assert call(session_url + "/intent", "POST", {"text": "x" * 5000})[0] == 413


def test_two_false_alarms_in_one_policy(normal_day):
    """06:59:10: gNB 0 and gNB 3 are declared in the same check. Each has its own neighbours."""
    alarms = {o["gnb"]: o for o in normal_day.message()["outages"] if o["declared_tick"] == 2515}
    assert alarms[0]["boosted"] == [1, 2, 3] and alarms[3]["boosted"] == [0, 4, 5]
    assert alarms[0]["policy"] == alarms[3]["policy"]


# ---------------------------------------------------------------------------
# Page About: facts of the trained models, and equations written on the page
# ---------------------------------------------------------------------------
def test_model_facts_come_from_the_saved_models(models):
    """505 training days: 145,408 decisions / 288 decisions per day."""
    facts = models.facts
    assert facts["ppo"] == {"training_decisions": 145408, "inputs": 60, "hidden_layers": [64, 64]}
    assert facts["isolation_forest"] == {"trees": 100, "samples_per_tree": 256, "inputs": 5}


def test_isolation_forest_uses_only_the_load(models):
    """The pages say why a failed gNB is found: its load is 0, not its alarm.

    In the training day no gNB failed and no Tx power changed. So the alarm (input 2)
    and the SS-RSRP (input 1) had one value, and no tree can split on them.
    """
    splits = {int(i) for tree, _ in models._forest._trees for i in tree.feature if i >= 0}
    assert splits == {0, 3, 4}  # PRB load, handover estimate, throughput estimate

    edge = (43 - 38.4 - 35 * math.log10(500) + 140) / 100
    failed, failed_without_alarm, no_traffic = models._forest.decision_function(
        np.array([[0, 0, 1, 0, 0], [0, 0, 0, 0, 0], [0, edge, 0, 0, 0]], dtype=np.float32))
    assert failed == failed_without_alarm == no_traffic < 0

    for page in ("about_page.js", "results_page.js"):
        text = (ROOT / "webapp" / "static" / "js" / page).read_text(encoding="utf-8")
        assert "because its load is 0" in text
        assert "alarm of the simulator, which is on" not in text

    # The throughput estimate also contains the SS-RSRP, so the page must not say "only the load".
    def score(load, rsrp_dbm):
        signal = (rsrp_dbm + 140) / 100
        return models._forest.decision_function(np.array(
            [[load, signal, 0, 1 - 2 * abs(load - 0.5), load * signal]], dtype=np.float32))[0]
    assert score(0.5, -140.0) < 0 < score(0.5, -89.87)
    about = (ROOT / "webapp" / "static" / "js" / "about_page.js").read_text(encoding="utf-8")
    assert "throughput (from the load and the SS-RSRP)" in about


def test_equations_of_the_about_page(models):
    """The page writes these formulas as text. Here the engine must give the same values."""
    page = (ROOT / "webapp" / "static" / "js" / "about_page.js").read_text(encoding="utf-8")
    simulator = NetworkSimulator(models.config)
    simulator.reset()

    assert "38.4 + 35 x log10(distance in m)" in page
    assert simulator.compute_rsrp(0, 43.0) == pytest.approx(43 - 38.4 - 35 * math.log10(500))

    assert "-3 - 12 x PRB load" in page and "15 - 10 x PRB load" in page and "2 x CQI" in page
    for load in (0.1, 0.33, 0.5, 0.97):
        assert simulator._compute_ss_rsrq(load) == pytest.approx(-3 - 12 * load, abs=0.051)
        assert simulator._compute_cqi(load) == round(15 - 10 * load)
    assert simulator._compute_mcs(9) == 18

    assert "0.5 point for each gNB in deep sleep and 1.5 points for each gNB in extreme deep sleep or failed" in page
    state = simulator.apply_actions({1: {"sleep_mode": "deep_sleep"}, 2: {"sleep_mode": "extreme_deep_sleep"}})
    assert state.coverage_pct == pytest.approx(1 - 0.005 - 0.015)


def test_traffic_of_the_about_page(server):
    config = call(server + "/api/config")[1]
    assert config["traffic"] == {"night_pct": 10.0, "day_pct": 45.0, "midday_pct": 55.0, "noise_points": 5.0}
