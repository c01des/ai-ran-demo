"""
Test of the page Architecture: the drawing must show what the program does.

The test writes down every call between two blocks during a real simulated day, and
compares it with the arrows and the steps of webapp/architecture.py. An arrow that the
program does not use, or a call that the drawing does not show, is an error.
"""

import functools
import inspect
import re
import sys
from pathlib import Path
from typing import Optional

import pytest

from intent.intent_parser import IntentParser
from intent.intent_validator import IntentValidator
from orchestration.simulation_session import SimulationSession
from orchestration.state_manager import StateManager
from ric.near_rt_ric.e2_client import E2Client
from ric.near_rt_ric.safety_guard import SafetyGuard
from ric.near_rt_ric.xapp_energy import EnergyXApp
from ric.near_rt_ric.xapp_healing import HealingXApp
from ric.non_rt_ric.a1_client import A1Client
from ric.non_rt_ric.rapp_energy import EnergyRApp
from ric.non_rt_ric.rapp_healing import HealingRApp
from simulator.network_simulator import NetworkSimulator
from webapp.architecture import BLOCKS, FLOWS
from webapp.models import Models
from webapp.simulated_day import SimulatedDay

ROOT = Path(__file__).resolve().parent.parent
CLASSES = {
    "parser": IntentParser, "validator": IntentValidator, "state": StateManager,
    "energy_rapp": EnergyRApp, "healing_rapp": HealingRApp, "a1": A1Client,
    "energy_xapp": EnergyXApp, "healing_xapp": HealingXApp, "guard": SafetyGuard,
    "e2": E2Client, "simulator": NetworkSimulator,
}
BLOCK_OF = {cls: block for block, cls in CLASSES.items()}

# Method -> direction of the data. "in": from the caller to the block. "out": back to the caller
DIRECTION = {
    "state.get_network_state": "out", "state.get_state": "out", "state.get_tick_info": "out",
    "a1.send_policy": "in", "a1.get_policies": "out",
    "guard.validate": "in", "guard.gnbs_to_wake": "in", "guard.set_intent_constraints": "in",
    "e2.send_action": "in",
    "simulator.apply_actions": "in", "simulator.get_state": "out", "simulator.dry_run": "out",
    "parser.parse": "in", "validator.validate": "in",
}
# Calls without an arrow, with the reason
NOT_DRAWN = {
    "state.add_decision_entries": "a log, nobody reads it in the demo",
    "a1.track_policy": "the log of the policies",
    "a1.acknowledge_policy": "takes the finished policy out of the queue",
    "a1.queue_size": "a number for the status of the rApp",
    "simulator.get_kpi_report": "the E2 client reads the gNB before and after its own action",
    "simulator.get_neighbor_cells": "a fixed list of the configuration",
    "energy_rapp.set_intent": "the target is only compared with the result",
    "healing_rapp.set_intent": "the recovery time is only compared with the result",
}


class Trace:
    """Writes down the calls between the blocks, as "from>to"."""

    def __init__(self, patch: pytest.MonkeyPatch) -> None:
        self.arrows: list[str] = []
        self.unknown: set[str] = set()
        for block, cls in CLASSES.items():
            for name, method in list(vars(cls).items()):
                if inspect.isfunction(method) and not name.startswith("_"):
                    patch.setattr(cls, name, self._watched(block, name, method))

    def _watched(self, block: str, name: str, method):
        @functools.wraps(method)
        def call(*args, **kwargs):
            caller = type(sys._getframe(1).f_locals.get("self"))
            place = len(self.arrows)  # a call is written down where it begins
            result = method(*args, **kwargs)
            arrow = self._arrow(caller, block, name, result)
            if arrow:
                self.arrows.insert(place, arrow)
            return result
        return call

    def _arrow(self, caller: type, block: str, name: str, result) -> Optional[str]:
        method = f"{block}.{name}"
        if caller is SimulationSession and method == "state.update":
            return "simulator>state"     # state_manager.update(simulator.step())
        if caller is SimulationSession and method == "a1.send_policy":
            return "dashboard>a1"        # the request of an operator
        if caller.__name__ == "IntentDesk":
            source = {"parser": "dashboard", "validator": "parser"}.get(block, "validator")
        elif caller in BLOCK_OF and BLOCK_OF[caller] != block:
            source = BLOCK_OF[caller]
        else:
            return None                  # the page that reads the logs, the clock, or the block itself
        if method in NOT_DRAWN:
            return None
        if method not in DIRECTION:
            self.unknown.add(f"{caller.__name__} calls {method}")
            return None
        if method in ("a1.get_policies", "guard.gnbs_to_wake") and not result:
            return None                  # nothing in the queue, nobody to wake up
        return f"{source}>{block}" if DIRECTION[method] == "in" else f"{block}>{source}"

    def take(self) -> list[str]:
        """Return the calls since the last time."""
        arrows, self.arrows = self.arrows, []
        return arrows


def first_time(arrows: list) -> list:
    return list(dict.fromkeys(arrows))


def arrows_of(flow: str, steps=slice(None)) -> list:
    return [arrow for step in FLOWS[flow][steps] for arrow in step["arrows"]]


def without(arrows: list, loop: str) -> list:
    return [a for a in arrows if loop not in a]


@pytest.fixture(scope="module")
def traced():
    """The calls of a day with one failure, an intent and a request of the operator."""
    with pytest.MonkeyPatch.context() as patch:
        trace = Trace(patch)
        day = SimulatedDay(Models(), "single_failure")
        parts = {"everything": trace.take()}

        def run_to(tick):
            while day.state.tick < tick:
                trace.take()
                day.run_tick()
                parts["everything"] += trace.arrows
            return trace.take()

        sent = 0  # the first decision with an E2 action of the energy xApp
        while not sent:
            decision = run_to(day.state.tick + 1)
            sent = decision.count("energy_xapp>e2")
        parts["energy"] = decision
        day.submit_intent("Reduce energy by 20% keeping 96% coverage at night")
        parts["intent"] = trace.take()
        day.request_mode([1], "shallow_sleep")
        day.request_mode([1], "active")
        parts["request"] = trace.take()
        parts["healing"] = run_to(3602)   # gNB 2 is declared failed
        parts["end"] = run_to(3672)       # gNB 2 is active again
        for name in ("intent", "request"):
            parts["everything"] += parts[name]
        parts["unknown"] = trace.unknown
    return parts


def test_every_call_between_two_blocks_is_known(traced):
    assert traced["unknown"] == set()


def test_drawing_has_exactly_the_arrows_of_the_program(traced):
    drawn = {arrow for flow in FLOWS for arrow in arrows_of(flow)}
    assert drawn == set(traced["everything"])


@pytest.mark.parametrize("flow, other_loop", [("energy", "healing"), ("intent", "healing"), ("request", "healing")])
def test_steps_are_in_the_order_of_the_program(traced, flow, other_loop):
    assert arrows_of(flow) == first_time(without(traced[flow], other_loop))


def test_steps_of_the_healing_loop(traced):
    """The last step is the end of the failure, 12 minutes later."""
    assert arrows_of("healing", slice(None, -1)) == first_time(without(traced["healing"], "energy"))
    end = first_time(without(traced["end"], "energy"))
    assert arrows_of("healing", slice(-1, None)) == [a for a in end if "rapp" not in a and a != "simulator>state"]


def test_blocks_name_their_file():
    assert set(CLASSES) | {"dashboard"} == set(BLOCKS)
    for block, cls in CLASSES.items():
        assert BLOCKS[block]["file"] == Path(inspect.getfile(cls)).relative_to(ROOT).as_posix()
        assert f"class {cls.__name__}" in (ROOT / BLOCKS[block]["file"]).read_text(encoding="utf-8")
    assert (ROOT / BLOCKS["dashboard"]["file"]).is_file()


def test_page_explains_every_block_arrow_and_step():
    """The texts are in JavaScript. Each block, arrow and step needs one."""
    page = (ROOT / "webapp" / "static" / "js" / "architecture_texts.js").read_text(encoding="utf-8")

    def keys(name):
        part = re.search(rf"export const {name} = .*?\n}}\)?;", page, re.S).group()
        return set(re.findall(r'^  "?([\w>.]+)"?: ', part, re.M))

    assert keys("BLOCK_TEXTS") == set(BLOCKS)
    assert keys("ARROW_TEXTS") == {a for flow in FLOWS for a in arrows_of(flow)}
    assert keys("STEP_TEXTS") == {f"{flow}.{step['id']}" for flow in FLOWS for step in FLOWS[flow]}
