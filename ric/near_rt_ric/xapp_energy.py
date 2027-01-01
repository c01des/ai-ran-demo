"""
Energy saving xApp (Near-RT RIC).

    A1 policy -> Safety Guard -> E2 action -> gNB

A policy contains one sleep mode per gNB. The xApp handles the gNBs one by one:
wake-ups first, then sleep requests. Each sleep request is tested with the gNBs
already accepted, so one unsafe gNB does not block the others.

At the end of each cycle, a gNB that is not allowed to sleep any more (its load
came back, or a neighbour failed) is woken up, even without a new policy.
"""

import threading
from collections import deque

from ric.near_rt_ric.e2_client import E2Action, E2ActionType, E2Response


class EnergyXApp:
    """Executes ENERGY_SAVING policies."""

    def __init__(self, config: dict, a1_client, e2_client, safety_guard, state_manager):
        self._config = config
        self._a1_client = a1_client
        self._e2_client = e2_client
        self._safety_guard = safety_guard
        self._state_manager = state_manager

        self._lock = threading.Lock()
        self._cycle_count = 0
        self._total_policies_processed = 0
        self._total_policies_approved = 0   # every gNB of the policy accepted
        self._total_policies_blocked = 0    # at least one gNB refused
        self._total_e2_actions_sent = 0
        self._decisions: deque = deque(maxlen=500)  # one line per gNB, for the operator

    def run_cycle(self) -> list[E2Response]:
        """Execute the waiting policies and return the E2 responses."""
        responses: list[E2Response] = []
        for policy in self._a1_client.get_policies(policy_type="ENERGY_SAVING"):
            blocked = 0
            for cell_id, parameters in self._wake_ups_first(policy):
                response, approved = self._execute(policy, cell_id, parameters)
                blocked += not approved
                if response is not None:
                    responses.append(response)
            self._a1_client.acknowledge_policy(policy["policy_id"])
            with self._lock:
                self._total_policies_processed += 1
                if blocked:
                    self._total_policies_blocked += 1
                else:
                    self._total_policies_approved += 1

        for cid in self._safety_guard.gnbs_to_wake():
            responses.append(self._send("guard", f"cell_{cid}", {"sleep_mode": "active"}))

        with self._lock:
            self._cycle_count += 1
            self._total_e2_actions_sent += len(responses)
        return responses

    @staticmethod
    def _wake_ups_first(policy: dict) -> list:
        cells = policy.get("scope", {}).get("cells", {})
        return sorted(cells.items(), key=lambda item: item[1].get("sleep_mode") != "active")

    def _execute(self, policy: dict, cell_id: str, parameters: dict):
        """Check one gNB, then send the E2 action if something changes."""
        state = self._state_manager.get_state()
        one_gnb = {**policy, "scope": {"cells": {cell_id: parameters}}}
        verdict = self._safety_guard.validate(one_gnb, state)

        present = state.get(cell_id, {})
        changes = parameters.get("sleep_mode") != present.get("sleep_mode")
        response = None
        if verdict.approved and changes and not present.get("failed"):
            response = self._send(policy["policy_id"], cell_id, parameters)
        self._decisions.append({
            "policy_id": policy["policy_id"],
            "cell_id": cell_id,
            "requested": parameters,
            "approved": verdict.approved,
            "reason": verdict.reason,
            "predicted_coverage_pct": verdict.predicted_coverage_pct,
            "executed": response is not None and response.success,
        })
        return response, verdict.approved

    def _send(self, policy_id: str, cell_id: str, parameters: dict) -> E2Response:
        return self._e2_client.send_action(E2Action(
            action_id=f"{policy_id}-{cell_id}",
            cell_id=cell_id,
            action_type=E2ActionType.POWER_CONTROL,
            parameters=parameters,
            source_xapp="EnergyXApp",
        ))

    def get_decisions(self, n: int = 20) -> list[dict]:
        """Return the last n per-gNB verdicts."""
        return list(self._decisions)[-n:]

    def get_status(self) -> dict:
        """Return the counters of the xApp."""
        with self._lock:
            return {
                "xapp_type": "EnergyXApp",
                "cycle_count": self._cycle_count,
                "total_policies_processed": self._total_policies_processed,
                "total_policies_approved": self._total_policies_approved,
                "total_policies_blocked": self._total_policies_blocked,
                "total_e2_actions_sent": self._total_e2_actions_sent,
            }
