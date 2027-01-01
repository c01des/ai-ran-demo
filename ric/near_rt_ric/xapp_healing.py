"""
Self-healing xApp (Near-RT RIC).

    1. Read the SELF_HEALING policy from A1.
    2. Check it with the Safety Guard (relaxed limit: 15 points of coverage).
    3. Raise the transmit power of the neighbours (+3 dB) through E2.
    4. When the failed gNB is back, set the neighbours to nominal power again.

The xApp compensates a failure. It does not repair the gNB: the length of the
outage is decided by the simulator. All times are simulated seconds.
"""

import threading

from ric.near_rt_ric.e2_client import E2Action, E2ActionType, E2Response, gnb_number


class HealingXApp:
    """Executes SELF_HEALING policies."""

    def __init__(self, config: dict, a1_client, e2_client, safety_guard, state_manager):
        self._config = config
        self._a1_client = a1_client
        self._e2_client = e2_client
        self._safety_guard = safety_guard
        self._state_manager = state_manager

        self._cells = {c["id"]: c for c in config.get("cells", [])}
        self._tick_seconds = config.get("simulation", {}).get("tick_interval_healing_seconds", 10)

        self._lock = threading.Lock()
        self._cycle_count = 0
        self._total_policies_processed = 0
        self._total_policies_approved = 0
        self._total_policies_blocked = 0
        self._total_e2_actions_sent = 0
        # gNB number -> {"failure_tick", "boost_tick"}
        self._active_recoveries: dict[int, dict] = {}
        self._mttr_history: list[dict] = []

    def run_cycle(self) -> list[E2Response]:
        """Execute the waiting policies, then look for gNBs that are back."""
        responses: list[E2Response] = []
        for policy in self._a1_client.get_policies(policy_type="SELF_HEALING"):
            verdict = self._safety_guard.validate(policy, self._state_manager.get_state())
            if verdict.approved:
                responses += self._boost_neighbours(policy)
            else:
                print(f"[HealingXApp] {policy['policy_id']} {verdict.reason}")
            self._a1_client.acknowledge_policy(policy["policy_id"])
            with self._lock:
                self._total_policies_processed += 1
                if verdict.approved:
                    self._total_policies_approved += 1
                else:
                    self._total_policies_blocked += 1

        responses += self._check_completed_recoveries()
        with self._lock:
            self._cycle_count += 1
            self._total_e2_actions_sent += len(responses)
        return responses

    def _boost_neighbours(self, policy: dict) -> list[E2Response]:
        scope = policy["scope"]
        responses = [
            self._set_tx_power(f"{policy['policy_id']}-{cell_id}", cell_id, parameters)
            for cell_id, parameters in scope["cells"].items()
        ]
        tick = self._state_manager.get_tick_info()["tick"]
        for cell_id, failure_tick in scope.get("failed_cells", {}).items():
            self._active_recoveries[gnb_number(cell_id)] = {
                "failure_tick": failure_tick, "boost_tick": tick,
            }
        return responses

    def _check_completed_recoveries(self) -> list[E2Response]:
        """Remove the boost for every gNB that is not failed any more."""
        state = self._state_manager.get_state()
        responses: list[E2Response] = []
        for cid in list(self._active_recoveries):
            if not state.get(f"cell_{cid}", {}).get("failed", False):
                responses += self.revert_compensation(f"cell_{cid}", state)
        return responses

    def revert_compensation(self, cell_id: str, state: dict) -> list[E2Response]:
        """Set the neighbours of a recovered gNB back to nominal power.

        A neighbour that still helps another failed gNB keeps its boost.
        """
        cid = gnb_number(cell_id)
        recovery = self._active_recoveries.pop(cid, None)
        still_needed = {
            n for other in self._active_recoveries for n in self._cells[other]["neighbors"]
        }
        responses = [
            self._set_tx_power(
                f"revert-{cell_id}-cell_{n}", f"cell_{n}",
                {"tx_power_dbm": self._cells[n]["nominal_tx_power_dbm"]},
            )
            for n in self._cells[cid]["neighbors"] if n not in still_needed
        ]
        if recovery is not None:
            now = self._state_manager.get_tick_info()["tick"]
            with self._lock:
                self._mttr_history.append({
                    "cell_id": cell_id,
                    **recovery,
                    "recovered_tick": now,
                    "compensation_seconds":
                        (recovery["boost_tick"] - recovery["failure_tick"]) * self._tick_seconds,
                    "mttr_seconds": (now - recovery["failure_tick"]) * self._tick_seconds,
                })
        return responses

    def _set_tx_power(self, action_id: str, cell_id: str, parameters: dict) -> E2Response:
        return self._e2_client.send_action(E2Action(
            action_id=action_id,
            cell_id=cell_id,
            action_type=E2ActionType.TX_POWER_ADJUST,
            parameters=parameters,
            source_xapp="HealingXApp",
        ))

    def get_status(self) -> dict:
        """Return the counters of the xApp and the last recoveries."""
        with self._lock:
            durations = [r["mttr_seconds"] for r in self._mttr_history]
            return {
                "xapp_type": "HealingXApp",
                "cycle_count": self._cycle_count,
                "total_policies_processed": self._total_policies_processed,
                "total_policies_approved": self._total_policies_approved,
                "total_policies_blocked": self._total_policies_blocked,
                "total_e2_actions_sent": self._total_e2_actions_sent,
                "active_recoveries": len(self._active_recoveries),
                "completed_recoveries": len(self._mttr_history),
                "avg_mttr_seconds": round(sum(durations) / len(durations), 2) if durations else 0.0,
                "mttr_history": list(self._mttr_history[-10:]),
            }

    def get_mttr_history(self) -> list[dict]:
        """Return all completed recoveries."""
        with self._lock:
            return list(self._mttr_history)
