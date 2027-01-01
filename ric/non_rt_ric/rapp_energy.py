"""Energy-saving rApp for the Non-RT RIC.

The EnergyRApp periodically queries the RAN state, invokes the
EnergySavingAgent to decide which gNBs to power down, and publishes
the resulting policy via the A1 interface to the Near-RT RIC.

A confidence threshold gates policy publication: if the agent's
confidence is below the configured minimum, the decision is logged
but not sent.
"""

import logging
import time
import uuid
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

from agents.base_agent import AgentDecision
from agents.energy_saving_agent import EnergySavingAgent
from ric.non_rt_ric.a1_client import A1Client, A1Policy, PolicyType


class EnergyRApp:
    """Energy-saving rApp that runs on the Non-RT RIC.

    Orchestrates the EnergySavingAgent: reads state from the state manager,
    runs the agent's decision loop, checks confidence, and publishes A1
    policies for gNBs to power down or wake up.

    Attributes:
        config: Full configuration dictionary.
        agent: Trained EnergySavingAgent.
        a1_client: A1Client for sending policies to Near-RT RIC.
        state_manager: Object providing get_network_state().
    """

    def __init__(
        self,
        config: dict,
        agent: EnergySavingAgent,
        a1_client: A1Client,
        state_manager: Any,
    ) -> None:
        """Initialise the Energy rApp.

        Args:
            config: Configuration dictionary (network + agent config).
            agent: Pre-trained EnergySavingAgent.
            a1_client: A1Client for policy transport.
            state_manager: Object with get_network_state() -> NetworkState.
        """
        self._config = config
        self._agent = agent
        self._a1_client = a1_client
        self._state_manager = state_manager

        # Confidence threshold from config
        agent_cfg = config.get("energy_agent", {})
        self._confidence_threshold = agent_cfg.get("confidence_threshold", 0.5)

        # Internal state
        self._last_policy: Optional[A1Policy] = None
        self._last_decision: Optional[AgentDecision] = None
        self._cycle_count = 0
        self._policies_sent = 0
        self._policies_suppressed = 0
        self._start_time = time.time()

        self._intent: Optional[Dict[str, Any]] = None

        logger.info(
            "EnergyRApp initialised: confidence_threshold=%.2f",
            self._confidence_threshold,
        )

    def run_cycle(self) -> Optional[A1Policy]:
        """Execute one complete energy-saving decision cycle.

        Steps:
            1. Get current network state from state manager
            2. Invoke agent.decide() to get actions
            3. Check confidence against threshold
            4. If above threshold, package as A1Policy and send
            5. If below threshold, log and suppress the decision

        Returns:
            A1Policy if a decision was sent, None otherwise.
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

        # Build per-gNB reasoning log entries for the AI Decision Log panel
        decision_entries = []
        for cid, action in decision.actions.items():
            sleep_mode = action.get("sleep_mode", "active")
            cell = state.cells.get(int(cid))
            if cell is not None:
                prb_pct = round(cell.prb_utilization * 100)
                cqi = cell.cqi
                if sleep_mode == "active" and cell.prb_utilization > 0.30:
                    reason = "High traffic, keeping active"
                elif sleep_mode == "active":
                    reason = "Moderate traffic, maintaining service"
                elif sleep_mode == "shallow_sleep":
                    reason = "Low traffic, quick-sleep capable"
                elif sleep_mode == "deep_sleep":
                    reason = "Very low traffic, deep sleep savings"
                elif sleep_mode == "extreme_deep_sleep":
                    reason = "Near-zero traffic, cell shutdown"
                else:
                    reason = "Policy-driven decision"
                entry = "gNB {} -> {} | PRB={}% | CQI={} | {}".format(
                    cid, sleep_mode, prb_pct, cqi, reason,
                )
            else:
                entry = "gNB {} -> {} | no cell data".format(cid, sleep_mode)
            decision_entries.append({
                "timestamp": time.time(),
                "decision": entry,
                "sleep_mode": sleep_mode,
                "cell_id": int(cid),
            })
        self._state_manager.add_decision_entries(decision_entries)

        logger.info(
            "EnergyRApp cycle %d: confidence=%.3f, reasoning=%s, time=%.1fms",
            self._cycle_count,
            decision.confidence,
            decision.reasoning,
            decision.decision_time_ms,
        )

        # Step 3: Check confidence threshold
        if decision.confidence < self._confidence_threshold:
            self._policies_suppressed += 1
            logger.warning(
                "Policy suppressed: confidence %.3f < threshold %.3f",
                decision.confidence,
                self._confidence_threshold,
            )
            return None

        # Step 4: Package and send
        policy = self._decision_to_policy(decision)
        if policy is None:
            return None

        success = self._a1_client.send_policy(policy)
        if success:
            self._a1_client.track_policy(policy)
            self._last_policy = policy
            self._policies_sent += 1
            logger.info(
                "Policy sent: id=%s, gNBs=%d, time=%.1fms",
                policy.policy_id,
                len(policy.target_cell_ids),
                (time.time() - start_ms) * 1000,
            )
        else:
            logger.error("Failed to send policy")

        return policy

    @property
    def last_decision(self) -> Optional[AgentDecision]:
        """Last answer of the agent, also when it was not sent."""
        return self._last_decision

    def set_intent(self, intent: Dict[str, Any]) -> None:
        """Store the operator's energy intent.

        The Safety Guard enforces the coverage floor and the hours. The energy
        target is not a constraint: it is only compared with the result.

        Args:
            intent: {"target_energy_reduction_pct": 20, "min_coverage_pct": 0.98}
        """
        self._intent = intent
        logger.info("Intent set: %s", intent)

    def get_status(self) -> dict:
        """Return the current rApp status dictionary.

        Returns:
            Dict with cycle_count, policies_sent, policies_suppressed,
            uptime_seconds, last_policy, last_decision, confidence_threshold.
        """
        uptime = time.time() - self._start_time
        return {
            "rapp_type": "energy_saving",
            "cycle_count": self._cycle_count,
            "policies_sent": self._policies_sent,
            "policies_suppressed": self._policies_suppressed,
            "uptime_seconds": uptime,
            "confidence_threshold": self._confidence_threshold,
            "last_policy": self._last_policy.to_dict() if self._last_policy else None,
            "last_decision": {
                "confidence": self._last_decision.confidence,
                "reasoning": self._last_decision.reasoning,
                "n_actions": len(self._last_decision.actions),
            }
            if self._last_decision
            else None,
            "pending_queue_size": self._a1_client.queue_size(),
            "intent": self._intent,
        }

    def _decision_to_policy(self, decision: AgentDecision) -> Optional[A1Policy]:
        """Convert an AgentDecision into an A1Policy for the A1 interface.

        Args:
            decision: AgentDecision from EnergySavingAgent.decide().

        Returns:
            A1Policy ready to send, or None if conversion fails.
        """
        cells = {}
        for cid, action in decision.actions.items():
            # The static baseline answers on/off, PPO answers a sleep mode
            on_off = "active" if action.get("power_state", True) else "deep_sleep"
            cells[f"cell_{cid}"] = {"sleep_mode": action.get("sleep_mode", on_off)}
        return A1Policy(
            policy_id=f"energy-{uuid.uuid4().hex[:8]}",
            policy_type=PolicyType.ENERGY_SAVING,
            target_cell_ids=[int(cid) for cid in decision.actions],
            parameters={"confidence": decision.confidence, "reasoning": decision.reasoning},
            ttl_seconds=self._config.get("simulation", {}).get(
                "tick_interval_energy_seconds", 300
            ) * 2,
            scope={"cells": cells},
        )
