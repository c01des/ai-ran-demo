"""Self-healing rApp for the Non-RT RIC.

The HealingRApp monitors the RAN state, runs the SelfHealingAgent to
detect anomalies, and publishes A1 policies for recovery actions
immediately when anomalies are found (no confidence gate — healing
decisions must not be delayed).

Tracks active recoveries with start times and durations, and logs
MTTR when recoveries complete.
"""

import logging
import time
import uuid
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

from agents.base_agent import AgentDecision
from agents.self_healing_agent import SelfHealingAgent
from ric.non_rt_ric.a1_client import A1Client, A1Policy, PolicyType


class HealingRApp:
    """Self-healing rApp that runs on the Non-RT RIC.

    Orchestrates the SelfHealingAgent: reads state from the state manager,
    runs anomaly detection, and publishes A1 policies for recovery
    actions.  Unlike the EnergyRApp, healing policies are sent immediately
    without a confidence gate.

    Attributes:
        config: Full configuration dictionary.
        agent: Trained SelfHealingAgent.
        a1_client: A1Client for sending policies to Near-RT RIC.
        state_manager: Object providing get_network_state().
    """

    def __init__(
        self,
        config: dict,
        agent: SelfHealingAgent,
        a1_client: A1Client,
        state_manager: Any,
    ) -> None:
        """Initialise the Healing rApp.

        Args:
            config: Configuration dictionary (network + agent config).
            agent: Pre-trained SelfHealingAgent.
            a1_client: A1Client for policy transport.
            state_manager: Object with get_network_state() -> NetworkState.
        """
        self._config = config
        self._agent = agent
        self._a1_client = a1_client
        self._state_manager = state_manager

        # Internal state
        self._cycle_count = 0
        self._policies_sent = 0
        self._anomalies_detected = 0
        self._active_recoveries: Dict[int, dict] = {}
        self._completed_recoveries: List[dict] = []
        self._last_policy: Optional[A1Policy] = None
        self._last_decision: Optional[AgentDecision] = None
        self._start_time = time.time()
        self._intent: Optional[Dict[str, Any]] = None
        self._tick_seconds = config.get("simulation", {}).get("tick_interval_healing_seconds", 10)
        self._neighbours = {c["id"]: c.get("neighbors", []) for c in config.get("cells", [])}

        logger.info("HealingRApp initialised")

    def set_intent(self, intent: Dict[str, Any]) -> None:
        """Store the operator's healing intent.

        The recovery time is compared with each outage. It is not a command:
        the simulator decides how long an outage lasts.

        Args:
            intent: {"mttr_sla_seconds": 120, "auto_healing": True}
        """
        self._intent = intent
        logger.info("HealingRApp intent set: %s", intent)

    def run_cycle(self) -> Optional[A1Policy]:
        """Execute one complete self-healing decision cycle.

        Steps:
            1. Get current network state from state manager
            2. Invoke agent.decide() to detect anomalies and compute recovery
            3. Close the recoveries that are finished
            4. For each new failure, send one A1Policy immediately

        Returns:
            A1Policy if anomalies were found and a policy was sent, None otherwise.
        """
        self._cycle_count += 1
        start_ms = time.time()

        # Step 1: Get current state
        try:
            state = self._state_manager.get_network_state()
        except Exception as exc:
            logger.error("Failed to get network state: %s", exc)
            return None

        # Step 2: Agent decision
        decision = self._agent.decide(state)
        self._last_decision = decision

        # Step 3: Close the recoveries of the gNBs that are back
        for cid in self._agent.recovered_cells:
            self._close_recovery(cid, state.tick)

        # Step 4: One policy per new failure, sent at once (no confidence gate)
        new_failures = self._agent.new_failures
        if not new_failures:
            return None

        self._anomalies_detected += len(new_failures)
        policy = self._decision_to_policy(decision, new_failures)
        if policy is None:
            logger.warning("Failure of %s: no neighbour can help", sorted(new_failures))
            return None
        if not self._a1_client.send_policy(policy):
            logger.error("Failed to send healing policy")
            return None

        self._a1_client.track_policy(policy)
        self._last_policy = policy
        self._policies_sent += 1
        for cid, failure_tick in new_failures.items():
            self._active_recoveries[cid] = {
                "cell_id": cid,
                "failure_tick": failure_tick,
                "detected_tick": state.tick,
                "policy_id": policy.policy_id,
            }
        logger.info("Healing policy sent: id=%s, failed gNBs=%s",
                    policy.policy_id, sorted(new_failures))
        return policy

    def get_active_recoveries(self) -> List[dict]:
        """Return the failures that are detected and not finished."""
        return [dict(r) for r in self._active_recoveries.values()]

    def get_status(self) -> dict:
        """Return the current rApp status dictionary.

        Returns:
            Dict with cycle_count, anomalies_detected, policies_sent,
            active_recoveries count, completed_recoveries count,
            uptime_seconds, and recovery details.
        """
        uptime = time.time() - self._start_time
        active = self.get_active_recoveries()

        return {
            "rapp_type": "self_healing",
            "cycle_count": self._cycle_count,
            "anomalies_detected": self._anomalies_detected,
            "policies_sent": self._policies_sent,
            "active_recovery_count": len(active),
            "completed_recovery_count": len(self._completed_recoveries),
            "uptime_seconds": uptime,
            "active_recoveries": active,
            "last_policy": self._last_policy.to_dict() if self._last_policy else None,
            "last_decision": {
                "reasoning": self._last_decision.reasoning,
                "n_actions": len(self._last_decision.actions),
            }
            if self._last_decision
            else None,
            "pending_queue_size": self._a1_client.queue_size(),
        }

    def _decision_to_policy(
        self, decision: AgentDecision, new_failures: Dict[int, int]
    ) -> Optional[A1Policy]:
        """Build the A1 policy: boost (and wake) the neighbours that can help."""
        cells = {
            cell_id: {
                "sleep_mode": action["sleep_mode"],
                "tx_power_delta_db": action["tx_power_delta_db"],
            }
            for cell_id, action in decision.actions.items()
            if action["action"] == "boost" and self._helps(cell_id, new_failures)
        }
        if not cells:
            return None
        return A1Policy(
            policy_id=f"healing-{uuid.uuid4().hex[:8]}",
            policy_type=PolicyType.SELF_HEALING,
            target_cell_ids=[int(c.replace("cell_", "")) for c in cells],
            parameters={
                # Isolation Forest score minus the learned limit, negative = anomaly.
                # Empty when no model is loaded (alarm rule).
                "anomaly_scores": {
                    f"cell_{c}": round(self._agent.last_scores[c], 4)
                    for c in new_failures if c in self._agent.last_scores
                },
                "reasoning": decision.reasoning,
            },
            ttl_seconds=self._tick_seconds * 6,
            scope={
                "cells": cells,
                "failed_cells": {f"cell_{c}": tick for c, tick in new_failures.items()},
            },
        )

    def _helps(self, cell_id: str, new_failures: Dict[int, int]) -> bool:
        """True if this gNB is a neighbour of one of the new failures."""
        cid = int(cell_id.replace("cell_", ""))
        return any(cid in self._neighbours.get(failed, []) for failed in new_failures)

    def _close_recovery(self, cid: int, tick: int) -> None:
        """Move a finished failure to the history. Times are simulated seconds."""
        recovery = self._active_recoveries.pop(cid, None)
        if recovery is None:
            return
        outage_seconds = (tick - recovery["failure_tick"]) * self._tick_seconds
        recovery["mttr_seconds"] = outage_seconds
        recovery["end_tick"] = tick
        sla = (self._intent or {}).get("mttr_sla_seconds")
        recovery["within_sla"] = None if sla is None else outage_seconds <= sla
        self._completed_recoveries.append(recovery)
