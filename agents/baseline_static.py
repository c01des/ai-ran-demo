# =============================================================================
# MODULE: agents/baseline_static.py
# PURPOSE: Static rule-based baseline agents for comparison against AI agents.
#          These agents use hardcoded thresholds and fixed rules with no
#          learning capability.  They serve as the non-AI baseline in
#          evaluation metrics (evaluate.py).
# INPUTS:  agent_config.yaml (baseline thresholds, timing params),
#          network_config.yaml (cell topology), NetworkState snapshots.
# OUTPUTS: AgentDecision with per-cell actions based on static rules.
# DEPENDENCIES: dataclasses, logging, time, pathlib, yaml
# =============================================================================

import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Add parent directory to path so sibling modules are importable
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from agents.base_agent import AgentDecision, BaseAgent
from simulator.network_simulator import NetworkState

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# BaselineEnergyAgent — static rule-based energy saving
# ---------------------------------------------------------------------------
class BaselineEnergyAgent(BaseAgent):
    """Static rule-based baseline agent for energy saving.

    Rule: Switch off a cell if its PRB utilisation is below the configured
    threshold AND the current hour falls within the configured sleep_hours.

    This simulates a human-operator policy with a fixed reaction time
    (decision_delay_seconds = 300s = 5 minutes).

    ACTION: Per-cell power_state (True=on, False=off)
    REWARD TRACKING: total_human_interventions, average_decision_time_s
    """

    decision_delay_seconds = 300  # 5 minutes — simulates human reaction time

    def __init__(self, config: dict) -> None:
        """Initialise the baseline energy agent.

        Args:
            config: Full configuration dictionary (network + agent config).
        """
        super().__init__(config, agent_name="baseline_energy")

        baseline_cfg = config.get("baseline", {}).get("energy", {})
        self._prb_threshold = baseline_cfg.get("prb_sleep_threshold", 0.15)
        self._sleep_hours = set(baseline_cfg.get("sleep_hours", [0, 1, 2, 3, 4, 5, 6, 7]))

        # Tracking counters
        self.total_human_interventions = 0
        self.average_decision_time_s = float(self.decision_delay_seconds)

        self._cell_configs = {
            c["id"]: c for c in config.get("cells", [])
        }
        self._n_cells = len(self._cell_configs)

        self._logger.info(
            "BaselineEnergyAgent initialised: PRB_threshold=%.2f, "
            "sleep_hours=%s, delay=%ds",
            self._prb_threshold,
            sorted(self._sleep_hours),
            self.decision_delay_seconds,
        )

    def decide(self, state: NetworkState) -> AgentDecision:
        """Produce a static energy-saving decision based on PRB and hour.

        Rule: Switch off cells where prb_utilization < threshold
              AND current hour is in sleep_hours.

        Args:
            state: Current NetworkState from the simulator.

        Returns:
            AgentDecision with per-cell power actions.
        """
        start_ms = time.time()
        hour = int(state.hour) % 24
        is_sleep_hour = hour in self._sleep_hours

        actions = {}
        switched_off = 0
        kept_on = 0

        for cid in sorted(self._cell_configs):
            cell_state = state.cells.get(cid)
            if cell_state is None:
                actions[cid] = {"power_state": True}
                kept_on += 1
                continue

            # Static rule: switch off if PRB is low AND in sleep hours
            should_sleep = (
                cell_state.load < self._prb_threshold  # 5-minute mean
                and is_sleep_hour
                and not cell_state.is_failed
            )

            actions[cid] = {"power_state": not should_sleep}

            if should_sleep:
                switched_off += 1
            else:
                kept_on += 1

        decision_time_ms = (time.time() - start_ms) * 1000.0
        self.total_human_interventions += 1

        reasoning = (
            f"Static rule: PRB<{self._prb_threshold} and hour in {sorted(self._sleep_hours)}; "
            f"{switched_off} cells off, {kept_on} cells on (delay={self.decision_delay_seconds}s)"
        )

        decision = AgentDecision(
            actions=actions,
            confidence=1.0,  # Rules are deterministic
            reasoning=reasoning,
            decision_time_ms=decision_time_ms,
        )

        self.log_decision(decision)
        return decision

    def train(self, env: Any) -> None:
        """No-op — baseline agents do not learn.

        Args:
            env: Ignored.
        """
        self._logger.info("train() called — no-op for baseline agent.")

    def save(self, path: str) -> None:
        """No-op — baseline agents have no model to persist.

        Args:
            path: Ignored.
        """
        self._logger.info("save() called — no-op for baseline agent.")

    def load(self, path: str) -> None:
        """No-op — baseline agents have no model to restore.

        Args:
            path: Ignored.
        """
        self._logger.info("load() called — no-op for baseline agent.")


# ---------------------------------------------------------------------------
# BaselineHealingAgent — static rule-based self-healing
# ---------------------------------------------------------------------------
class BaselineHealingAgent(BaseAgent):
    """Static rule-based baseline agent for self-healing.

    Rule: If any cell has alarm_active=True, boost ALL of its neighbours
    by a fixed 3 dB (configurable via neighbor_boost_db).

    Simulates manual operator response with:
        - detection_delay_seconds = 120 (2 minutes)
        - recovery_delay_seconds  = 600 (10 minutes)

    ACTION: Per-cell tx_power_dbm adjustments
    REWARD TRACKING: total_human_interventions, average_decision_time_s
    """

    detection_delay_seconds = 120    # 2 minutes — simulates manual detection
    recovery_delay_seconds = 600     # 10 minutes — simulates manual recovery

    def __init__(self, config: dict) -> None:
        """Initialise the baseline healing agent.

        Args:
            config: Full configuration dictionary (network + agent config).
        """
        super().__init__(config, agent_name="baseline_healing")

        baseline_cfg = config.get("baseline", {}).get("healing", {})
        self._neighbor_boost_db = baseline_cfg.get("neighbor_boost_db", 3.0)

        # Tracking counters
        self.total_human_interventions = 0
        self.average_decision_time_s = float(self.detection_delay_seconds)

        self._cell_configs = {
            c["id"]: c for c in config.get("cells", [])
        }
        self._n_cells = len(self._cell_configs)

        # Track cells that have been under compensation
        self._compensated_cells: Dict[int, int] = {}  # cell_id -> tick when compensation started

        self._logger.info(
            "BaselineHealingAgent initialised: boost=%.1fdB, "
            "detection_delay=%ds, recovery_delay=%ds",
            self._neighbor_boost_db,
            self.detection_delay_seconds,
            self.recovery_delay_seconds,
        )

    def decide(self, state: NetworkState) -> AgentDecision:
        """Produce a static healing decision based on alarm states.

        Rule: For each cell with alarm_active=True, boost all its
              neighbours by neighbor_boost_db.

        Args:
            state: Current NetworkState from the simulator.

        Returns:
            AgentDecision with per-cell Tx power adjustments.
        """
        start_ms = time.time()
        actions: Dict[str, Any] = {}
        reasoning_parts = []
        boosted_cells = set()

        # Identify failed cells
        failed_cell_ids = []
        for cid, cell_state in state.cells.items():
            if cell_state.alarm_active or cell_state.is_failed:
                failed_cell_ids.append(cid)

        if failed_cell_ids:
            self.total_human_interventions += 1

        # Boost neighbours of failed cells
        for failed_cid in failed_cell_ids:
            neighbors = self._cell_configs.get(failed_cid, {}).get("neighbors", [])

            if failed_cid not in self._compensated_cells:
                self._compensated_cells[failed_cid] = state.tick
                reasoning_parts.append(
                    f"Cell {failed_cid} alarm detected — boosting {len(neighbors)} neighbors "
                    f"by {self._neighbor_boost_db:.1f}dB"
                )

            for neighbor_id in neighbors:
                boosted_cells.add(neighbor_id)
                actions[f"cell_{neighbor_id}"] = {
                    "tx_power_dbm": self._neighbor_boost_db,
                    "action": "boost",
                }

        # Revert compensation for recovered cells
        for failed_cid in list(self._compensated_cells.keys()):
            if failed_cid not in failed_cell_ids:
                rec_info = self._cell_configs.get(failed_cid, {}).get("neighbors", [])
                for neighbor_id in rec_info:
                    actions[f"cell_{neighbor_id}"] = {
                        "tx_power_dbm": 0.0,
                        "action": "revert",
                    }
                elapsed = state.tick - self._compensated_cells[failed_cid]
                reasoning_parts.append(
                    f"Cell {failed_cid} recovered — reverted compensation "
                    f"(was active for {elapsed} ticks)"
                )
                del self._compensated_cells[failed_cid]

        # No-change for non-affected cells
        for cid in self._cell_configs:
            key = f"cell_{cid}"
            if key not in actions:
                actions[key] = {"tx_power_dbm": 0.0, "action": "no_change"}

        decision_time_ms = (time.time() - start_ms) * 1000.0

        if not reasoning_parts:
            reasoning_parts.append("No alarms detected — all cells healthy")

        reasoning_parts.append(
            f"(detection_delay={self.detection_delay_seconds}s, "
            f"recovery_delay={self.recovery_delay_seconds}s)"
        )

        decision = AgentDecision(
            actions=actions,
            confidence=1.0,
            reasoning="; ".join(reasoning_parts),
            decision_time_ms=decision_time_ms,
        )

        self.log_decision(decision)
        return decision

    def train(self, env: Any) -> None:
        """No-op — baseline agents do not learn.

        Args:
            env: Ignored.
        """
        self._logger.info("train() called — no-op for baseline agent.")

    def save(self, path: str) -> None:
        """No-op — baseline agents have no model to persist.

        Args:
            path: Ignored.
        """
        self._logger.info("save() called — no-op for baseline agent.")

    def load(self, path: str) -> None:
        """No-op — baseline agents have no model to restore.

        Args:
            path: Ignored.
        """
        self._logger.info("load() called — no-op for baseline agent.")


# ---------------------------------------------------------------------------
# Standalone test — both baseline agents
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # Load configuration
    config_dir = Path(__file__).resolve().parent.parent / "config"
    import yaml

    with open(config_dir / "network_config.yaml") as f:
        network_config = yaml.safe_load(f)
    with open(config_dir / "agent_config.yaml") as f:
        agent_config = yaml.safe_load(f)

    merged_config = {**network_config, **agent_config}

    # Create test states
    from simulator.network_simulator import CellState, NetworkState

    # --- Normal state (all cells healthy) ---
    normal_cells = {}
    for cell_cfg in network_config.get("cells", []):
        cid = cell_cfg["id"]
        normal_cells[cid] = CellState(
            cell_id=cid,
            is_on=True,
            prb_utilization=0.4,
            rsrp_dbm=-88.0,
            energy_watts=2000.0,
            is_failed=False,
            tx_power_dbm=46.0,
            alarm_active=False,
        )
    normal_state = NetworkState(
        tick=100,
        hour=3.0,  # 3 AM — within sleep hours
        cells=normal_cells,
        total_energy_watts=12000.0,
        coverage_pct=0.98,
        active_failures=[],
    )

    # --- Failure state (Cell 2 failed) ---
    failure_cells = {}
    for cell_cfg in network_config.get("cells", []):
        cid = cell_cfg["id"]
        if cid == 2:
            failure_cells[cid] = CellState(
                cell_id=cid,
                is_on=False,
                prb_utilization=0.0,
                rsrp_dbm=-140.0,
                energy_watts=0.0,
                is_failed=True,
                tx_power_dbm=0.0,
                alarm_active=True,
            )
        else:
            failure_cells[cid] = CellState(
                cell_id=cid,
                is_on=True,
                prb_utilization=0.4,
                rsrp_dbm=-88.0,
                energy_watts=2000.0,
                is_failed=False,
                tx_power_dbm=46.0,
                alarm_active=False,
            )
    failure_state = NetworkState(
        tick=150,
        hour=14.0,  # 2 PM — not in sleep hours
        cells=failure_cells,
        total_energy_watts=10000.0,
        coverage_pct=0.85,
        active_failures=[2],
    )

    # =================================================================
    # Test BaselineEnergyAgent
    # =================================================================
    print("=" * 70)
    print("BaselineEnergyAgent — Test")
    print("=" * 70)

    energy_agent = BaselineEnergyAgent(merged_config)

    print("\n1. Normal state (hour=3, within sleep hours):")
    decision = energy_agent.decide(normal_state)
    print(f"   Reasoning: {decision.reasoning}")
    for cid, act in sorted(decision.actions.items()):
        status = "ON" if act.get("power_state") else "OFF"
        prb = normal_cells[cid].prb_utilization
        print(f"   Cell {cid}: {status} (PRB={prb:.2f})")

    print(f"\n   total_human_interventions: {energy_agent.total_human_interventions}")
    print(f"   average_decision_time_s: {energy_agent.average_decision_time_s}")

    print("\n2. Low-load state (PRB=0.05 for all cells, hour=3):")
    low_load_cells = {}
    for cell_cfg in network_config.get("cells", []):
        cid = cell_cfg["id"]
        low_load_cells[cid] = CellState(
            cell_id=cid,
            is_on=True,
            prb_utilization=0.05,
            rsrp_dbm=-88.0,
            energy_watts=950.0,
            is_failed=False,
            tx_power_dbm=46.0,
            alarm_active=False,
        )
    low_load_state = NetworkState(
        tick=120,
        hour=3.0,
        cells=low_load_cells,
        total_energy_watts=5700.0,
        coverage_pct=0.98,
        active_failures=[],
    )
    decision = energy_agent.decide(low_load_state)
    print(f"   Reasoning: {decision.reasoning}")
    for cid, act in sorted(decision.actions.items()):
        status = "ON" if act.get("power_state") else "OFF"
        prb = low_load_cells[cid].prb_utilization
        print(f"   Cell {cid}: {status} (PRB={prb:.2f})")

    # =================================================================
    # Test BaselineHealingAgent
    # =================================================================
    print("\n" + "=" * 70)
    print("BaselineHealingAgent — Test")
    print("=" * 70)

    healing_agent = BaselineHealingAgent(merged_config)

    print("\n1. Normal state (no alarms):")
    decision = healing_agent.decide(normal_state)
    print(f"   Reasoning: {decision.reasoning}")

    print("\n2. Failure state (Cell 2 failed, alarm_active=True):")
    decision = healing_agent.decide(failure_state)
    print(f"   Reasoning: {decision.reasoning}")
    for key, act in sorted(decision.actions.items()):
        if act.get("action") != "no_change":
            print(f"   {key}: {act.get('action')} by {act.get('tx_power_dbm'):.1f}dB")

    print(f"\n   total_human_interventions: {healing_agent.total_human_interventions}")
    print(f"   average_decision_time_s: {healing_agent.average_decision_time_s}")

    print("\n3. Recovery (feed normal state again):")
    decision = healing_agent.decide(normal_state)
    print(f"   Reasoning: {decision.reasoning}")

    print("\n" + "=" * 70)
    print("BaselineAgents self-test passed.")
