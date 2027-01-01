"""
One simulated day: the engine of the project, its history and the operator.

DemoSession (demo_session.py) decides when a tick runs. This file decides what
is recorded, and what an operator can do between two ticks.
"""

import uuid
from typing import TYPE_CHECKING, Optional

from benchmark.run_benchmark import FIRST_SEED
from orchestration.simulation_session import SimulationSession
from ric.near_rt_ric.e2_client import gnb_number
from ric.non_rt_ric.a1_client import A1Policy, PolicyType
from simulator.failure_generator import FailureEvent, FailureType
from webapp.intents import IntentDesk
from webapp.outage_log import OutageLog
from webapp.policy_log import PolicyLog
from webapp.recorder import DayRecorder, count_asleep, describe_decision, mode_of

if TYPE_CHECKING:  # models.py loads PyTorch. The version in the browser has its own models
    from webapp.models import Models

# The seed is the first seed of the benchmark, so the page and results/measured.json
# describe the same day. "failures" is the failure list; None = random failures
# from failure_model.failures_per_day in config/network_config.yaml.
SCENARIOS = {
    "normal_day": {
        "name": "Normal day",
        "description": "No failure",
        "failures": [],
    },
    "single_failure": {
        "name": "Single failure",
        "description": "gNB 2 fails at 10:00 for 12 minutes, type HARDWARE",
        # 72 ticks (12 min) is the longest outage that the failure model can draw
        "failures": [FailureEvent(2, 3600, FailureType.HARDWARE, duration_ticks=72, severity=1.0)],
    },
    "stress_day": {
        "name": "Stress day",
        "description": "Random failures, 28.8 per day on average",
        "failures": None,
    },
}
FAILURE_TYPES = [t.name for t in FailureType]
FAILURE_DURATIONS = (1, 3, 6, 30, 72)  # ticks. The failure model draws 1 to 72


class NotPossible(Exception):
    """The operator asked for something that the present state does not allow."""


def gnb_list(gnbs: list) -> str:
    return "gNB " + ", ".join(str(g) for g in gnbs)


class SimulatedDay:
    """Engine, history and operator actions of one day."""

    def __init__(self, models: "Models", scenario: str) -> None:
        config = models.config
        simulation = config["simulation"]
        self.seconds_per_tick = simulation["tick_interval_healing_seconds"]
        self.ticks_per_decision = simulation["tick_interval_energy_seconds"] // self.seconds_per_tick
        self.last_tick = simulation["total_ticks"]

        failures = SCENARIOS[scenario]["failures"]
        energy_agent, healing_agent = models.new_agents()
        self._engine = SimulationSession(
            config, energy_agent, healing_agent, FIRST_SEED,
            None if failures is None else list(failures),
        )
        self.state = self._engine.simulator.get_state()
        self._recorder = DayRecorder(self.state, self.seconds_per_tick, self.ticks_per_decision)
        self._policies = PolicyLog(self._engine)
        neighbours = {c["id"]: c["neighbors"] for c in config["cells"]}
        self._outages = OutageLog(self._engine, neighbours, self.state, self.last_tick, self.seconds_per_tick)
        self._intents = IntentDesk(self._engine, config)
        self._injected: list[FailureEvent] = []
        self._events: list[dict] = []
        self._last_block: dict[int, str] = {}  # gNB -> mode refused at the last decision

    # ------------------------------------------------------------------
    # Clock
    # ------------------------------------------------------------------
    def run_tick(self) -> None:
        """Run one tick of the engine and write it in the history."""
        engine = self._engine
        policies_sent = engine.energy_rapp.get_status()["policies_sent"]
        actions_sent = engine.energy_xapp.get_status()["total_e2_actions_sent"]
        state = engine.tick()
        after = engine.simulator.get_state()

        scores = list(engine.healing_agent.last_scores.values()) if engine.healing_on else None
        self._recorder.add_tick(state, after, scores)
        if state.tick % self.ticks_per_decision == 0 and engine.energy_on:
            self._recorder.add_decision(describe_decision(
                state, after, engine,
                policy_sent=engine.energy_rapp.get_status()["policies_sent"] > policies_sent,
                e2_actions=engine.energy_xapp.get_status()["total_e2_actions_sent"] - actions_sent,
            ))
        if self._intents.energy:
            # Tick 2880 is the last 10 seconds before 08:00, so it belongs to hour 7
            hour = (state.tick - 1) * self.seconds_per_tick // 3600
            self._intents.energy.add_tick(state, hour)

        policies, loose_actions = self._policies.read_new(state.tick)
        news = self._outages.add_tick(after, policies, loose_actions, self._injected)
        self.state = after
        self._tell_outages(news, policies)
        self._tell_policies(policies, loose_actions)

    # ------------------------------------------------------------------
    # Operator
    # ------------------------------------------------------------------
    def inject_failure(self, gnb: int, failure_type: str, duration_ticks: int) -> dict:
        """Take a gNB out of service from the next tick on. A test, not a policy."""
        self._check_gnbs([gnb])
        start = self.state.tick + 1
        if self.state.cells[gnb].is_failed:
            raise NotPossible(f"gNB {gnb} has already failed.")
        if any(e.cell_id == gnb and e.tick >= start for e in self._injected):
            raise NotPossible(f"A failure of gNB {gnb} is already requested.")
        event = FailureEvent(gnb, start, FailureType[failure_type], duration_ticks, severity=1.0)
        self._engine.simulator.add_failure(event)
        self._injected.append(event)
        seconds = duration_ticks * self.seconds_per_tick
        self._tell("operator", f"Operator: failure of gNB {gnb} for {seconds} s, type {failure_type}", gnb)
        return {"start_tick": start}

    def request_mode(self, gnbs: list, mode: str) -> dict:
        """Ask for a mode. The request is an A1 policy, tested by the Safety Guard."""
        self._check_gnbs(gnbs)
        policy = A1Policy(
            policy_id=f"operator-{uuid.uuid4().hex[:8]}",
            policy_type=PolicyType.ENERGY_SAVING,
            target_cell_ids=sorted(gnbs),
            parameters={},
            scope={"cells": {f"cell_{g}": {"sleep_mode": mode} for g in sorted(gnbs)}},
        )
        self._tell("operator", f"Operator: {mode.replace('_', ' ')} requested for {gnb_list(sorted(gnbs))}")
        self._engine.execute(policy)
        self.state = self._engine.simulator.get_state()
        self._recorder.note_modes(self.state)
        self._outages.refresh(self.state)
        policies, loose_actions = self._policies.read_new(self.state.tick)
        self._tell_policies(policies, loose_actions)
        return policies[0]

    def set_loops(self, energy: bool, healing: bool) -> None:
        """Switch the two control loops on or off."""
        engine = self._engine
        if healing and not engine.healing_on:
            engine.healing_agent.restart_checks()
        for name, now, wanted in (("energy", engine.energy_on, energy), ("healing", engine.healing_on, healing)):
            if now != wanted:
                self._tell("operator", f"Operator: {name} loop switched {'on' if wanted else 'off'}")
        engine.energy_on, engine.healing_on = energy, healing

    def submit_intent(self, text: str) -> dict:
        """Apply an intent written in English. The text itself is not kept."""
        answer = self._intents.submit(text, self.state.tick)
        if not answer["accepted"]:
            self._tell("operator", "Operator: intent rejected")
        elif answer["type"] == "energy_saving":
            self._tell("operator", f"Operator: energy intent accepted, coverage floor "
                                   f"{answer['fields']['coverage_floor_pct']:g}%")
        else:
            self._tell("operator", f"Operator: healing intent accepted, recovery within "
                                   f"{answer['fields']['mttr_sla_seconds']} s")
        return answer

    def remove_intents(self) -> None:
        self._intents.remove()
        self._tell("operator", "Operator: intents removed, limits of the configuration again")

    def _check_gnbs(self, gnbs: list) -> None:
        for gnb in gnbs:
            if gnb not in self.state.cells:
                raise NotPossible(f"gNB {gnb} does not exist.")

    # ------------------------------------------------------------------
    # Event list
    # ------------------------------------------------------------------
    def _tell(self, kind: str, text: str, gnb: Optional[int] = None) -> None:
        self._events.append({"tick": self.state.tick, "kind": kind, "gnb": gnb, "text": text})

    def _tell_outages(self, news: list, policies: list) -> None:
        checks = self._engine.healing_agent.consecutive_checks
        for item in news:
            outage = item["outage"]
            gnb, boosted = outage["gnb"], gnb_list(outage["boosted"]) if outage["boosted"] else ""
            if item["what"] == "failed":
                self._tell("failure", f"gNB {gnb} failed, type {outage['type']}", gnb)
                continue
            if item["what"] == "ended":
                text = f"gNB {gnb} is active again after {outage['duration_s']} s"
                if outage["declared_tick"] is None:
                    text += ". It was not declared failed"
                elif outage["boost_removed_tick"]:
                    text += f". Tx power of {boosted} is nominal again"
                self._tell("healing", text, gnb)
                continue
            boost = ""
            if boosted:
                policy = next(p for p in policies if p["index"] == outage["policy"])
                boost = f"+{policy['actions'][0]['parameters']['tx_power_delta_db']:g} dB"
            woken = f". {gnb_list(outage['woken'])} woken up to help" if outage["woken"] else ""
            if item["what"] == "declared":
                result = f"{boosted}: {boost}" if boosted else "No power boost was possible"
                self._tell("healing", f"gNB {gnb} declared failed after {checks} checks. {result}{woken}", gnb)
            else:
                result = f". {boosted}: {boost}, removed in the same check" if boosted else ""
                self._tell("false_alarm",
                           f"False alarm: gNB {gnb} works but was declared failed{result}{woken}", gnb)

    def _tell_policies(self, policies: list, loose_actions: list) -> None:
        """Mode changes and refusals. A refusal that repeats the last one is told once."""
        for policy in policies:
            if policy["type"] != "ENERGY_SAVING":
                continue
            operator = policy["source"] == "operator"
            for action in policy["actions"]:
                self._tell_mode(action["gnb"], action["parameters"]["sleep_mode"])
            blocks = {}
            for check in policy["checks"]:
                gnb, mode = check["gnbs"][0], check["request"][0]["sleep_mode"]
                if check["approved"]:
                    continue
                blocks[gnb] = mode
                if operator or self._last_block.get(gnb) != mode:
                    self._tell("blocked", f"gNB {gnb} blocked, {mode.replace('_', ' ')}: {check['reason']}", gnb)
            if not operator:
                self._last_block = blocks
        for action in loose_actions:
            if action["action_id"].startswith("guard-"):
                self._tell_mode(gnb_number(action["cell_id"]), "active", " by the Safety Guard")

    def _tell_mode(self, gnb: int, mode: str, by: str = "") -> None:
        verb = "wakes up" if not by else "is woken up"
        text = f"gNB {gnb} {verb}{by}" if mode == "active" else f"gNB {gnb} goes to {mode.replace('_', ' ')}"
        self._tell("mode", text, gnb)

    # ------------------------------------------------------------------
    # What the page receives
    # ------------------------------------------------------------------
    def decision(self, index: int) -> dict:
        """Return one energy decision. Index 0 is the first decision of the day."""
        if not 0 <= index < len(self._recorder.decisions):
            raise IndexError(index)
        return {"index": index, **self._recorder.decisions[index]}

    def policy(self, index: int) -> dict:
        """Return one policy with its complete chain."""
        if not 0 <= index < len(self._policies.policies):
            raise IndexError(index)
        return self._policies.policies[index]

    def outage(self, index: int) -> dict:
        """Return one outage or false alarm with its scores, powers and signal maps."""
        return self._outages.detail(index, self.state.tick)

    def news(self, after: Optional[dict]) -> dict:
        """Return the present state and the part of the history that is new.

        Args:
            after: The last message of the same day that the page received, or None.
        """
        def seen(name):
            return after[name] if after else 0

        state, recorder, engine = self.state, self._recorder, self._engine
        outages = self._outages.outages
        limits = engine.safety_guard.get_status()
        return {
            "tick": state.tick,
            "finished": state.tick >= self.last_tick,
            "gnbs_asleep": count_asleep(state),
            "coverage_pct": round(100 * state.coverage_pct, 2),
            "power_w": round(state.total_energy_watts),
            "loops": {"energy": engine.energy_on, "healing": engine.healing_on},
            "guard_limits": {name: limits[name] for name in ("coverage_floor_pct", "sleep_hours")},
            "intents": self._intents.status(outages),
            "totals": recorder.totals(),
            "cells": [self._describe_cell(c) for c in state.cells.values()],
            "interval_count": len(recorder.intervals),
            "intervals": recorder.intervals[seen("interval_count"):],
            "mode_change_count": len(recorder.mode_changes),
            "mode_changes": recorder.mode_changes[seen("mode_change_count"):],
            "decision_count": len(recorder.decisions),
            "decision": self.decision(len(recorder.decisions) - 1)
            if len(recorder.decisions) > seen("decision_count") else None,
            "policy_count": len(self._policies.policies),
            "policies": self._policies.rows(seen("policy_count")),
            "event_count": len(self._events),
            "events": self._events[seen("event_count"):],
            "checks": self._outages.checks(seen("tick"), state.tick),
            "outage_revision": self._outages.revision,
            "outages": [dict(o) for o in outages]
            if not after or self._outages.revision != after["outage_revision"] else None,
        }

    @staticmethod
    def _describe_cell(cell) -> dict:
        return {
            "id": cell.cell_id,
            "mode": mode_of(cell),
            "prb_pct": round(100 * cell.prb_utilization, 1),
            "load_pct": round(100 * cell.load, 1),
            "power_w": round(cell.energy_watts),
            "tx_power_dbm": round(cell.tx_power_dbm, 1),
            "ss_rsrp_dbm": round(cell.rsrp_dbm, 1),
            "ss_rsrq_db": round(cell.ss_rsrq_db, 1),
            "cqi": cell.cqi,
            "mcs": cell.mcs,
            "mimo_layers": cell.mimo_layers_active,
        }
