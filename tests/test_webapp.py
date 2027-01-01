"""
Tests of the web demo (webapp/).

The most important one is test_day_equals_the_benchmark: the numbers of the page
are the numbers of results/measured.json, because both use the same engine.
"""

import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from webapp.demo_session import SCENARIOS, DemoSession
from webapp.models import Models
from webapp.session_store import NoFreeSession, SessionStore
from webapp.simulated_day import SimulatedDay

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "webapp" / "static"
TICKS_PER_HOUR = 360


class FakeClock:
    """A clock that moves only when the test says so."""

    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


@pytest.fixture(scope="module")
def models():
    return Models()


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def demo(models, clock):
    return DemoSession(models, start_hour=0, clock=clock)


def run_hours(demo, hours):
    """Calculate a part of the day at once, without waiting."""
    demo.skip(demo.tick + int(hours * TICKS_PER_HOUR))
    while demo.skipping:
        demo.catch_up()


@pytest.fixture(scope="module")
def full_day(models):
    demo = DemoSession(models, start_hour=0)
    run_hours(demo, 24)
    return demo


# ---------------------------------------------------------------------------
# The numbers
# ---------------------------------------------------------------------------
def test_day_equals_the_benchmark(full_day):
    days = json.loads((ROOT / "results" / "measured.json").read_text(encoding="utf-8"))["days"]
    expected = next(
        d for d in days
        if (d["variant"], d["scenario"], d["seed"]) == ("ai", "normal_day", 1000)
    )
    totals = full_day.message()["totals"]
    for name in ("energy_used_kwh", "energy_all_active_kwh", "energy_saved_pct",
                 "coverage_min_pct", "unserved_traffic_pct"):
        source = "energy_saved_24h_pct" if name == "energy_saved_pct" else name
        assert totals[name] == pytest.approx(expected[source], abs=0.001), name


def test_one_interval_every_5_minutes(full_day):
    intervals = full_day.message()["intervals"]
    assert [i["tick"] for i in intervals] == list(range(30, 8641, 30))
    assert all(len(i["prb_pct"]) == 6 for i in intervals)


def test_intervals_add_up_to_the_energy_of_the_day(full_day):
    message = full_day.message()
    kwh = sum(i["power_w"] for i in message["intervals"]) * 300 / 3.6e6
    assert kwh == pytest.approx(message["totals"]["energy_used_kwh"], abs=0.01)


def test_interval_gives_the_share_saved(full_day):
    for interval in full_day.message()["intervals"]:
        expected = 100 * (1 - interval["power_w"] / interval["all_active_w"])
        assert interval["saved_pct"] == pytest.approx(expected, abs=0.01)


def test_number_of_sleeping_gnbs(full_day):
    message = full_day.message()
    asleep = [c for c in message["cells"] if c["mode"] not in ("active", "failed")]
    assert message["gnbs_asleep"] == len(asleep) > 0


def test_mode_history_ends_with_the_present_modes(full_day):
    message = full_day.message()
    last = {change["gnb"]: change["mode"] for change in message["mode_changes"]}
    assert last == {cell["id"]: cell["mode"] for cell in message["cells"]}


def test_a_decision_has_inputs_verdict_and_result(full_day):
    message = full_day.message()
    assert message["decision_count"] == 288
    blocked = 0
    for index in range(288):
        decision = full_day.decision(index)
        assert decision["tick"] == 30 * (index + 1)
        assert 0 <= decision["confidence_pct"] <= 100
        for gnb in decision["gnbs"]:
            if gnb["verdict"] == "blocked":
                blocked += 1
                assert gnb["reason"] and not gnb["reason"].startswith("BLOCKED")
                assert gnb["mode_after"] in (gnb["mode_before"], "active")
            if gnb["verdict"] == "approved" and not gnb["woken_by_guard"]:
                assert gnb["mode_after"] == gnb["proposed"]
    assert blocked > 0


def test_decision_inputs_are_the_ones_the_agent_read(full_day):
    """The load in the table is the 5-minute mean of the chart at the same tick."""
    intervals = full_day.message()["intervals"]
    for index in (0, 77, 287):
        table = [g["load_pct"] for g in full_day.decision(index)["gnbs"]]
        assert table == pytest.approx(intervals[index]["prb_pct"], abs=0.01)


def test_decision_that_does_not_exist(full_day):
    with pytest.raises(IndexError):
        full_day.decision(288)
    with pytest.raises(IndexError):
        full_day.decision(-1)


def test_same_scenario_gives_the_same_day(models):
    first, second = (DemoSession(models, start_hour=0) for _ in range(2))
    run_hours(first, 3)
    run_hours(second, 3)
    assert first.message()["intervals"] == second.message()["intervals"]


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------
def test_single_failure_is_on_gnb_2(models):
    demo = DemoSession(models, scenario="single_failure", start_hour=0)
    run_hours(demo, 11)
    failed = [c for c in demo.message()["mode_changes"] if c["mode"] == "failed"]
    assert [(c["gnb"], c["tick"]) for c in failed] == [(2, 10 * TICKS_PER_HOUR)]


def test_stress_day_has_failures(models):
    demo = DemoSession(models, scenario="stress_day", start_hour=0)
    run_hours(demo, 6)
    assert any(c["mode"] == "failed" for c in demo.message()["mode_changes"])


def test_reset_starts_another_scenario(demo):
    run_hours(demo, 1)
    run_before = demo.message()["run"]
    demo.reset("stress_day")
    message = demo.message()
    assert message["scenario"] == "stress_day"
    assert message["tick"] == 0 and message["intervals"] == []
    assert message["run"] != run_before


def test_unknown_scenario(models):
    with pytest.raises(ValueError):
        DemoSession(models, scenario="weekend")
    assert set(SCENARIOS) == {"normal_day", "single_failure", "stress_day"}


# ---------------------------------------------------------------------------
# The clock
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("speed, seconds, ticks", [(1, 10, 1), (10, 10, 10), (60, 10, 60)])
def test_speed(demo, clock, speed, seconds, ticks):
    """x60 means 60 simulated seconds per second. One tick is 10 simulated seconds."""
    demo.set_clock(running=True, speed=speed)
    for _ in range(seconds * 4):
        clock.now += 0.25
        demo.catch_up()
    assert demo.tick == ticks


def test_pause(demo, clock):
    demo.set_clock(running=False, speed=60)
    clock.now += 0.9
    demo.catch_up()
    assert demo.tick == 0


def test_simulation_waits_when_nobody_watches(demo, clock):
    demo.set_clock(running=True, speed=60)
    clock.now += 3600
    demo.catch_up()
    assert demo.tick <= 6


def test_opens_with_the_night_already_calculated(models):
    demo = DemoSession(models, start_hour=6)
    while demo.skipping:
        demo.catch_up()
    assert demo.tick == 6 * TICKS_PER_HOUR
    assert len(demo.message()["intervals"]) == 72


def test_day_stops_at_24_hours(models, clock):
    demo = DemoSession(models, start_hour=0, clock=clock)
    demo.skip(99999)
    while demo.skipping:
        demo.catch_up()
    assert demo.tick == 8640
    clock.now += 1
    demo.catch_up()
    message = demo.message()
    assert demo.tick == 8640
    assert message["finished"] is True and message["running"] is False


def test_wrong_speed(demo):
    with pytest.raises(ValueError):
        demo.set_clock(running=True, speed=1000)


# ---------------------------------------------------------------------------
# Only the new part of the day is sent
# ---------------------------------------------------------------------------
def test_second_message_contains_only_new_intervals(demo):
    run_hours(demo, 1)
    first = demo.message()
    assert demo.message(after=first) is None
    run_hours(demo, 1)
    second = demo.message(after=first)
    assert [i["tick"] for i in second["intervals"]] == list(range(390, 721, 30))


def test_everything_is_sent_again_after_a_reset(demo):
    run_hours(demo, 2)
    first = demo.message()
    demo.reset("normal_day")
    run_hours(demo, 1)
    assert len(demo.message(after=first)["intervals"]) == 12


# ---------------------------------------------------------------------------
# Several visitors
# ---------------------------------------------------------------------------
def test_visitors_do_not_share_a_simulation(models):
    store = SessionStore(models, max_sessions=2)
    a, b = store.create("normal_day"), store.create("normal_day")
    assert a != b
    store.get(a).set_clock(running=False, speed=1)
    assert store.get(b).message()["running"] is True


def test_visitors_at_the_same_moment_get_their_own_decision(models, full_day):
    """PPO keeps its last answer in the network object, so visitors cannot share this object."""
    states = [SimulatedDay(models, "normal_day").state, full_day.day.state]
    agents = [models.new_agents()[0] for _ in states]

    def answer(agent, state):
        decision = agent.decide(state)
        return decision.actions, decision.confidence

    alone = [answer(agent, state) for agent, state in zip(agents, states)]
    assert alone[0] != alone[1]
    mixed = [[], []]

    def visitor(i):
        for _ in range(400):
            mixed[i].append(answer(agents[i], states[i]))

    threads = [threading.Thread(target=visitor, args=(i,)) for i in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    wrong = [sum(got != alone[i] for got in mixed[i]) for i in (0, 1)]
    assert wrong == [0, 0]
    assert len(mixed[0]) == len(mixed[1]) == 400


def test_number_of_sessions_is_limited(models):
    store = SessionStore(models, max_sessions=1)
    store.create("normal_day")
    with pytest.raises(NoFreeSession):
        store.create("normal_day")


def test_inactive_session_is_removed(models, clock):
    store = SessionStore(models, max_sessions=1, idle_seconds=600, clock=clock)
    old = store.create("normal_day")
    clock.now += 601
    new = store.create("normal_day")
    assert new != old
    with pytest.raises(KeyError):
        store.get(old)


def test_full_server_gives_the_place_of_a_visitor_who_left(models, clock):
    store = SessionStore(models, max_sessions=2, clock=clock)
    left = store.create("normal_day")
    clock.now += 30
    present = store.create("normal_day")
    clock.now += 31   # "left" is idle for 61 s, "present" for 31 s
    store.create("normal_day")
    with pytest.raises(KeyError):
        store.get(left)
    store.get(present)


# ---------------------------------------------------------------------------
# The web server, called over HTTP
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def server(models):
    import uvicorn
    from webapp.server import create_app

    app = create_app(models, max_sessions=3)
    web = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
    thread = threading.Thread(target=web.run, daemon=True)
    thread.start()
    while not web.started:
        time.sleep(0.02)
    yield f"http://127.0.0.1:{web.servers[0].sockets[0].getsockname()[1]}"
    web.should_exit = True
    thread.join(timeout=5)


def call(url, method="GET", body=None):
    """Return (status, body). A JSON body is decoded."""
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(
        url, data=data, method=method, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as answer:
            status, raw = answer.status, answer.read()
    except urllib.error.HTTPError as error:
        status, raw = error.code, error.read()
    try:
        return status, json.loads(raw)
    except ValueError:
        return status, raw.decode("utf-8", "replace")


@pytest.fixture(scope="module")
def session_url(server):
    status, answer = call(f"{server}/api/sessions", "POST", {"scenario": "normal_day"})
    assert status == 201
    return f"{server}/api/sessions/{answer['id']}"


def test_page_and_health(server):
    status, html = call(server + "/")
    assert status == 200 and "AI-RAN Autonomous Operations" in html
    assert call(server + "/api/health")[1] == {"status": "ok"}


def test_config_comes_from_the_yaml_files(server):
    config = call(server + "/api/config")[1]
    assert [g["id"] for g in config["gnbs"]] == [0, 1, 2, 3, 4, 5]
    assert config["limits"]["coverage_floor_pct"] == 95
    assert config["limits"]["sleep_load_pct"] == 15
    assert config["limits"]["confidence_pct"] == 50
    watts = {m["id"]: m["power_w"] for m in config["modes"]}
    assert (watts["shallow_sleep"], watts["deep_sleep"], watts["extreme_deep_sleep"]) == (240, 120, 40)


def test_stream_sends_the_day(session_url):
    with urllib.request.urlopen(session_url + "/stream", timeout=20) as stream:
        assert stream.headers["Content-Type"].startswith("text/event-stream")
        line = next(l for l in stream if l.startswith(b"data: "))
    message = json.loads(line[6:])
    assert {"run", "tick", "totals", "cells", "intervals", "mode_changes"} <= message.keys()


def test_controls(session_url):
    assert call(session_url + "/clock", "PUT", {"running": False, "speed": 10})[0] == 204
    assert call(session_url + "/skip", "POST", {"to": "next_hour"})[0] == 204
    assert call(session_url + "/reset", "POST", {"scenario": "stress_day"})[0] == 204


@pytest.mark.parametrize("path, method, body", [
    ("/clock", "PUT", {"running": True, "speed": 61}),
    ("/clock", "PUT", {"running": "<script>", "speed": 1}),
    ("/skip", "POST", {"to": "2027"}),
    ("/reset", "POST", {"scenario": "../../etc/passwd"}),
    ("/reset", "POST", {}),
])
def test_wrong_input_is_refused(session_url, path, method, body):
    assert call(session_url + path, method, body)[0] == 422


def test_unknown_session_and_decision(server, session_url):
    assert call(server + "/api/sessions/nothing/decisions/0")[0] == 404
    assert call(server + "/api/sessions/nothing/stream")[0] == 404
    assert call(session_url + "/decisions/100000")[0] == 404


def test_server_says_when_it_is_full(server, session_url):
    answers = [call(f"{server}/api/sessions", "POST", {"scenario": "normal_day"}) for _ in range(4)]
    status, body = answers[-1]
    assert status == 503
    assert "3" in body["detail"]


# ---------------------------------------------------------------------------
# The files of the page
# ---------------------------------------------------------------------------
def page_files():
    files = [p for p in STATIC.rglob("*") if p.suffix in {".html", ".css", ".js"}]
    assert files
    return files


def test_page_has_no_invented_value():
    refused = ["Math.random", "28.4", "96.2", "18.3", "98.5%", "94.5", "5,700", "5700", "33.3",
               "zero-touch", "AI-powered", "seamless", "next-gen"]
    for path in page_files():
        text = path.read_text(encoding="utf-8")
        for word in refused:
            assert word.lower() not in text.lower(), f"{word} in {path.name}"


def test_page_loads_nothing_from_another_site():
    for path in page_files():
        text = path.read_text(encoding="utf-8").replace("http://www.w3.org/2000/svg", "")
        assert not re.search(r"https?://|//cdn", text), path.name
