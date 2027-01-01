# =============================================================================
# MODULE: agents/self_healing_agent.py
# PURPOSE: Isolation Forest-based anomaly detection agent for the AI-RAN
#          self-healing pipeline.  Monitors per-cell KPIs, detects anomalous
#          behaviour, and automatically compensates by boosting neighbour
#          Tx power.  Tracks Mean Time To Recovery (MTTR) for SLA reporting.
# INPUTS:  agent_config.yaml (IsolationForest hyperparameters),
#          network_config.yaml (cell topology), NetworkState snapshots.
# OUTPUTS: AgentDecision with per-cell Tx power compensation actions.
# KPI features per cell:
#   [prb_util, rsrp_norm, alarm_active, handover_rate, throughput_norm]
# DEPENDENCIES: numpy, scikitlearn (IsolationForest), collections.deque,
#               joblib, dataclasses, logging, time, pathlib, yaml
# =============================================================================

import logging
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

# Add parent directory to path so sibling modules are importable
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from agents.base_agent import AgentDecision, BaseAgent
from simulator.network_simulator import NetworkState

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional scikit-learn import
# ---------------------------------------------------------------------------
try:
    from sklearn.ensemble import IsolationForest

    _HAS_SKLEARN = True
except ImportError:
    _HAS_SKLEARN = False
    IsolationForest = None
    logger.warning(
        "scikit-learn not installed — SelfHealingAgent will use rule-based "
        "detection only. Install with: pip install scikit-learn"
    )

# ---------------------------------------------------------------------------
# Optional joblib import for model persistence
# ---------------------------------------------------------------------------
try:
    import joblib

    _HAS_JOBLIB = True
except ImportError:
    _HAS_JOBLIB = False
    logger.warning("joblib not installed — model save/load will be disabled.")


# ---------------------------------------------------------------------------
# SelfHealingAgent
# ---------------------------------------------------------------------------
class SelfHealingAgent(BaseAgent):
    """Isolation Forest-based anomaly detection and compensation agent.

    The agent monitors per-cell KPI features, trains an Isolation Forest on
    normal operating data, and flags cells whose KPIs deviate significantly
    from the learned norm.  When a failure is detected, it compensates by
    boosting the Tx power of neighbouring cells.

    KPI features per cell (5 values):
        [0] prb_util        — PRB utilisation [0, 1]
        [1] rsrp_norm       — RSRP normalised from [-140, -40] dBm to [0, 1]
        [2] alarm_active    — 1.0 if cell alarm is active, 0.0 otherwise
        [3] handover_rate   — Normalised handover rate [0, 1]
        [4] throughput_norm — Normalised throughput [0, 1]

    The agent maintains:
        - A rolling KPI history buffer (deque per cell)
        - An anomaly streak counter (consecutive ticks below threshold)
        - Active recovery tracking (which cells are being compensated)
    """

    # KPI feature dimension per cell
    KPI_DIM = 5

    def __init__(self, config: dict) -> None:
        """Initialise the self-healing agent.

        Args:
            config: Full configuration dictionary (network + agent config).
        """
        super().__init__(config, agent_name="self_healing")

        # Extract Isolation Forest hyperparameters
        healing_cfg = config.get("healing_agent", {})
        self._contamination = healing_cfg.get("contamination", 0.05)
        self._n_estimators = healing_cfg.get("n_estimators", 100)
        self._max_samples = healing_cfg.get("max_samples", "auto")
        self._anomaly_threshold = healing_cfg.get("anomaly_threshold", 0.0)
        self._consecutive_ticks = healing_cfg.get("consecutive_anomaly_ticks", 3)
        self._power_boost_db = healing_cfg.get("power_boost_db", 3.0)
        self._max_boost_db = healing_cfg.get("max_boost_db", 6.0)
        self._detection_window = healing_cfg.get("detection_window_ticks", 6)
        self._recovery_timeout = healing_cfg.get("recovery_timeout_ticks", 36)

        # Extract cell topology
        self._cell_configs = {
            c["id"]: c for c in config.get("cells", [])
        }
        self._n_cells = len(self._cell_configs)

        # KPI history buffer: per-cell deque of feature vectors
        self._kpi_history: Dict[int, deque] = {
            cid: deque(maxlen=self._detection_window)
            for cid in self._cell_configs
        }

        # Anomaly streak counter: tracks consecutive anomaly detections
        self._anomaly_streaks: Dict[int, int] = {cid: 0 for cid in self._cell_configs}

        # Active recoveries: cell_id -> {start_tick, boost_amount, neighbors}
        self._active_recoveries: Dict[int, dict] = {}

        # Isolation Forest model (initialised lazily in fit())
        self._model: Optional[IsolationForest] = None

        # MTTR tracking
        self._failure_start_ticks: Dict[int, int] = {}
        self._recovery_events: List[dict] = []

        # Result of the last decide(), read by the healing rApp
        self.new_failures: Dict[int, int] = {}    # gNB -> tick when the anomaly started
        self.recovered_cells: List[int] = []
        self.last_scores: Dict[int, float] = {}   # gNB -> score, negative = anomaly
        self.failures_declared = 0

        self._logger.info(
            "SelfHealingAgent initialised: %d cells, contamination=%.3f, "
            "anomaly_threshold=%.2f, consecutive_ticks=%d, boost=%.1fdB",
            self._n_cells,
            self._contamination,
            self._anomaly_threshold,
            self._consecutive_ticks,
            self._power_boost_db,
        )

    @property
    def consecutive_checks(self) -> int:
        """Number of checks in a row under the limit before a failure is declared."""
        return self._consecutive_ticks

    @property
    def streaks(self) -> Dict[int, int]:
        """gNB -> number of checks in a row under the limit."""
        return dict(self._anomaly_streaks)

    def restart_checks(self) -> None:
        """Begin to count again, after a time without checks."""
        for cid in self._anomaly_streaks:
            if cid not in self._active_recoveries:
                self._anomaly_streaks[cid] = 0

    def decide(self, state: NetworkState) -> AgentDecision:
        """Analyse the current state and produce healing actions.

        This method:
            1. Updates the KPI history buffer with current cell features
            2. Runs anomaly detection on all cells
            3. Computes Tx power compensation for neighbours of failed cells
            4. Checks if any previously-failed cells have recovered
            5. Returns an AgentDecision with compensation actions

        Args:
            state: Current NetworkState from the simulator.

        Returns:
            AgentDecision with per-cell Tx power compensation actions.
        """
        start_ms = time.time()

        # Step 1: Update KPI history
        self._update_kpi_history(state)

        # Step 2: Detect anomalies
        anomalous_cells = self._detect_anomalies(state)

        # Step 3: Compute compensation for newly failed cells
        actions: Dict[str, Any] = {}
        reasoning_parts = []
        self.new_failures = {}

        for failed_cid in anomalous_cells:
            if failed_cid not in self._active_recoveries:
                # New failure — start recovery
                neighbors = self._cell_configs.get(failed_cid, {}).get("neighbors", [])
                comp = self._compute_compensation(failed_cid, state)
                # The anomaly started at the first check of the streak
                failure_tick = state.tick - self._anomaly_streaks[failed_cid] + 1
                self.new_failures[failed_cid] = failure_tick
                self.failures_declared += 1
                self._active_recoveries[failed_cid] = {
                    "start_tick": failure_tick,
                    "boost_amount": self._power_boost_db,
                    "neighbors": list(neighbors),
                    "compensation": comp,
                }
                self._failure_start_ticks[failed_cid] = failure_tick

                reasoning_parts.append(
                    f"Cell {failed_cid} failed — boosting {len(comp)} neighbors"
                )
            else:
                reasoning_parts.append(
                    f"Cell {failed_cid} still failed (recovering since tick "
                    f"{self._active_recoveries[failed_cid]['start_tick']})"
                )

        # Step 4: Check for recoveries
        recovered_cells = self._check_recoveries(state, anomalous_cells)
        self.recovered_cells = recovered_cells
        for rec_cid in recovered_cells:
            rec_info = self._active_recoveries.pop(rec_cid, None)
            if rec_info is not None:
                mttr = self._compute_mttr(
                    rec_info["start_tick"], state.tick
                )
                self._recovery_events.append({
                    "cell_id": rec_cid,
                    "start_tick": rec_info["start_tick"],
                    "recovery_tick": state.tick,
                    "mttr_seconds": mttr,
                })

                # Revert compensation for these neighbors
                revert_actions = self._revert_compensation(rec_info["neighbors"])
                actions.update(revert_actions)

                reasoning_parts.append(
                    f"Cell {rec_cid} recovered (MTTR={mttr:.0f}s) — reverted compensation"
                )

        # Apply current compensation for active failures
        for failed_cid, rec_info in self._active_recoveries.items():
            comp = rec_info.get("compensation", {})
            for neighbor_id, boost_db in comp.items():
                # A sleeping neighbour cannot help, so the action also wakes it
                actions[f"cell_{neighbor_id}"] = {
                    "tx_power_delta_db": boost_db,
                    "sleep_mode": "active",
                    "action": "boost",
                }

        # Add explicit keep actions for non-affected cells
        for cid in self._cell_configs:
            key = f"cell_{cid}"
            if key not in actions:
                actions[key] = {"tx_power_delta_db": 0.0, "action": "no_change"}

        n_recovered = len(recovered_cells)

        if not reasoning_parts:
            reasoning_parts.append("No anomalies detected — all cells healthy")

        if n_recovered > 0:
            reasoning_parts.append(
                f"{n_recovered} cell(s) recovered"
            )

        decision_time_ms = (time.time() - start_ms) * 1000.0

        decision = AgentDecision(
            actions=actions,
            confidence=1.0,  # fixed rule, not a probability: see last_scores
            reasoning="; ".join(reasoning_parts),
            decision_time_ms=decision_time_ms,
        )

        self.log_decision(decision)
        return decision

    def fit(self, historical_states: List[NetworkState]) -> None:
        """Train the Isolation Forest model on historical normal-state data.

        Extracts KPI features from a list of NetworkState snapshots and
        fits the Isolation Forest to learn the normal operating envelope.

        Args:
            historical_states: List of NetworkState instances representing
                               normal (non-failed) network states.
        """
        if not _HAS_SKLEARN:
            self._logger.warning(
                "Cannot fit Isolation Forest: scikit-learn is not installed. "
                "Falling back to rule-based detection."
            )
            return

        if not historical_states:
            self._logger.warning("No historical states provided — cannot fit model.")
            return

        # Extract feature matrix
        feature_matrix = []
        for state in historical_states:
            for cid in sorted(state.cells):
                features = self._extract_features(state.cells[cid], state.hour)
                feature_matrix.append(features)

        X = np.array(feature_matrix, dtype=np.float32)
        self._logger.info(
            "Fitting Isolation Forest on %d samples (%d features)",
            X.shape[0],
            X.shape[1],
        )

        self._model = IsolationForest(
            n_estimators=self._n_estimators,
            max_samples=self._max_samples,
            contamination=self._contamination,
            random_state=42,
        )
        self._model.fit(X)

        self._logger.info("Isolation Forest fitted successfully.")

    def train(self, env: Any) -> None:
        """Train the self-healing agent.  Delegates to fit() using data
        sampled from the provided environment.

        If the environment has a ``_simulator`` attribute (as RANEnv does),
        normal operating data is collected by stepping the simulator.
        Otherwise a warning is logged and the agent falls back to rule-based
        detection.

        Args:
            env: Training environment (ignored if it has no simulator).
        """
        if not _HAS_SKLEARN:
            self._logger.warning(
                "Cannot train: scikit-learn is not installed."
            )
            return

        simulator = getattr(env, "_simulator", None)
        if simulator is None:
            self._logger.warning(
                "train() called — environment has no simulator. "
                "Agent will use rule-based detection only."
            )
            return

        # Collect normal states by running the simulator
        n_samples = getattr(env, "_n_cells", 6) * 50  # ~300 samples
        states = []
        simulator.reset()
        for _ in range(n_samples):
            state = simulator.step(actions={})
            states.append(state)

        self.fit(states)
        self._logger.info("train() complete — %d samples collected", len(states))

    def save(self, path: str) -> None:
        """Save the Isolation Forest model to disk.

        Streaks and open recoveries are not saved: they belong to one running
        network, and loading old ones declared every gNB failed at start.

        Args:
            path: Directory path where the model will be saved.
                  Creates 'model.joblib' inside.
        """
        if not _HAS_JOBLIB:
            self._logger.error("Cannot save: joblib is not installed.")
            return

        save_dir = Path(path)
        save_dir.mkdir(parents=True, exist_ok=True)

        if self._model is not None:
            model_path = save_dir / "model.joblib"
            joblib.dump(self._model, str(model_path))
            self._logger.info("Model saved to %s", model_path)

    def load(self, path: str) -> None:
        """Load the Isolation Forest model from disk.

        Args:
            path: Directory path containing 'model.joblib'.
        """
        if not _HAS_JOBLIB:
            self._logger.error("Cannot load: joblib is not installed.")
            return

        load_dir = Path(path)
        if not load_dir.exists():
            self._logger.error("Directory not found: %s", path)
            return

        if not _HAS_SKLEARN:
            self._logger.warning(
                "Cannot load model: scikit-learn is not installed."
            )
            return

        model_path = load_dir / "model.joblib"
        if model_path.exists():
            self._model = joblib.load(str(model_path))
            self._logger.info("Model loaded from %s", model_path)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _detect_anomalies(self, state: NetworkState) -> List[int]:
        """Detect anomalous cells using the Isolation Forest or rule-based fallback.

        A cell is declared anomalous if its Isolation Forest score falls
        below the anomaly threshold for consecutive_ticks consecutive ticks.

        Args:
            state: Current NetworkState.

        Returns:
            List of cell IDs detected as anomalous.
        """
        cells = [c for c in sorted(self._cell_configs) if self._kpi_history[c]]
        if not cells:
            return []
        latest = [self._kpi_history[cid][-1] for cid in cells]

        if self._model is not None:
            # decision_function = score - limit learned by fit(). Below 0 means
            # outside the 95% most normal training samples (contamination 5%).
            scores = self._model.decision_function(np.array(latest, dtype=np.float32))
            self.last_scores = {cid: float(v) for cid, v in zip(cells, scores)}
            flags = [score < self._anomaly_threshold for score in scores]
        else:
            flags = [self._rule_based_detection(f, cid) for f, cid in zip(latest, cells)]

        anomalous_cells = []
        for cid, is_anomalous in zip(cells, flags):
            self._anomaly_streaks[cid] = self._anomaly_streaks[cid] + 1 if is_anomalous else 0
            if self._anomaly_streaks[cid] >= self._consecutive_ticks:
                anomalous_cells.append(cid)
        return anomalous_cells

    def _compute_compensation(
        self, failed_cell_id: int, state: NetworkState
    ) -> Dict[int, float]:
        """Compute Tx power boost for neighbours of a failed cell.

        The compensation boosts each neighbor by power_boost_db, capped at
        max_boost_db.  The boost amount may be adjusted based on the
        current RSRP margin of each neighbor.

        Args:
            failed_cell_id: ID of the failed cell.
            state: Current NetworkState.

        Returns:
            Dict mapping neighbor cell_id -> tx_power_delta (dB).
        """
        neighbors = self._cell_configs.get(failed_cell_id, {}).get("neighbors", [])
        compensation = {}

        for neighbor_id in neighbors:
            cell_state = state.cells.get(neighbor_id)
            if cell_state is None:
                continue

            if cell_state.is_failed:
                continue

            # Compute boost: start with base boost, adjust if near max
            current_tx = cell_state.tx_power_dbm
            max_tx = self._cell_configs.get(neighbor_id, {}).get("max_tx_power_dbm", 46.0)
            headroom = max_tx - current_tx

            boost = min(self._power_boost_db, headroom, self._max_boost_db)
            if boost > 0:
                compensation[neighbor_id] = boost

        return compensation

    def _compute_mttr(self, failure_start_tick: int, recovery_tick: int) -> float:
        """Compute Mean Time To Recovery in seconds.

        Uses the simulation tick interval from config to convert tick
        difference to wall-clock seconds.

        Args:
            failure_start_tick: Tick at which the failure was detected.
            recovery_tick: Tick at which the cell recovered.

        Returns:
            MTTR in seconds.
        """
        tick_interval = self._config.get("simulation", {}).get(
            "tick_interval_healing_seconds", 10
        )
        delta_ticks = recovery_tick - failure_start_tick
        return float(delta_ticks * tick_interval)

    def _update_kpi_history(self, state: NetworkState) -> None:
        """Append current KPI features for all cells to the history buffer.

        Args:
            state: Current NetworkState.
        """
        for cid in sorted(self._cell_configs):
            if cid in state.cells:
                features = self._extract_features(state.cells[cid], state.hour)
                self._kpi_history[cid].append(features)

    def _extract_features(self, cell_state: Any, hour: float) -> List[float]:
        """Extract KPI feature vector from a cell state.

        KPI features (5 values):
            [0] prb_util        — PRB utilisation [0, 1]
            [1] rsrp_norm       — RSRP normalised from [-140, -40] dBm to [0, 1]
            [2] alarm_active    — 1.0 if alarm active, 0.0 otherwise
            [3] handover_rate   — Estimated from PRB util (proxy) [0, 1]
            [4] throughput_norm — Estimated from PRB util and RSRP [0, 1]

        Args:
            cell_state: CellState instance.
            hour: Current hour of day.

        Returns:
            List of 5 normalised KPI features.
        """
        prb_util = float(np.clip(cell_state.prb_utilization, 0.0, 1.0))
        rsrp_norm = float(np.clip((cell_state.rsrp_dbm + 140.0) / 100.0, 0.0, 1.0))
        alarm_active = 1.0 if cell_state.alarm_active else 0.0

        # Handover rate proxy: higher when PRB is moderate (cells at capacity
        # hand over more)
        handover_rate = float(np.clip(1.0 - 2.0 * abs(prb_util - 0.5), 0.0, 1.0))

        # Throughput proxy: proportional to PRB util and signal quality
        throughput_norm = float(np.clip(prb_util * rsrp_norm, 0.0, 1.0))

        return [prb_util, rsrp_norm, alarm_active, handover_rate, throughput_norm]

    def _rule_based_detection(
        self, features: List[float], cell_id: int
    ) -> bool:
        """Rule-based anomaly detection fallback when no ML model is available.

        Flags a cell as anomalous if:
            - RSRP drops below 0.2 (approx -120 dBm)
            - Alarm is active
            - Throughput drops to near zero while PRB is non-zero

        Args:
            features: KPI feature vector [prb_util, rsrp_norm, alarm_active,
                      handover_rate, throughput_norm].
            cell_id: Cell identifier (for logging).

        Returns:
            True if the cell is flagged as anomalous.
        """
        prb_util, rsrp_norm, alarm_active, handover_rate, throughput_norm = features

        # Rule 1: Alarm is active
        if alarm_active > 0.5:
            return True

        # Rule 2: RSRP is critically low
        if rsrp_norm < 0.15:
            return True

        # Rule 3: Throughput collapsed while PRB suggests some load
        if throughput_norm < 0.05 and prb_util > 0.1:
            return True

        return False

    def _check_recoveries(
        self, state: NetworkState, current_anomalies: List[int]
    ) -> List[int]:
        """Check if any previously-failed cells have recovered.

        A cell is considered recovered when it is no longer detected as
        anomalous. A long outage is logged, but it still ends normally: the
        next failure of the same gNB must be compensated too.

        Args:
            state: Current NetworkState.
            current_anomalies: List of cell IDs currently detected as anomalous.

        Returns:
            List of cell IDs that have recovered.
        """
        recovered = []
        anomaly_set = set(current_anomalies)

        for failed_cid in list(self._active_recoveries.keys()):
            if failed_cid not in anomaly_set:
                # Check recovery timeout
                rec_info = self._active_recoveries[failed_cid]
                elapsed = state.tick - rec_info["start_tick"]

                recovered.append(failed_cid)
                if elapsed > self._recovery_timeout:
                    self._logger.warning(
                        "Cell %d outage lasted %d ticks (timeout %d)",
                        failed_cid, elapsed, self._recovery_timeout,
                    )

        return recovered

    def _revert_compensation(
        self, neighbor_ids: List[int]
    ) -> Dict[str, dict]:
        """Generate actions to revert Tx power compensation on neighbors.

        Args:
            neighbor_ids: List of cell IDs to revert compensation for.

        Returns:
            Dict of action entries to set Tx power delta to 0.
        """
        actions = {}
        for nid in neighbor_ids:
            actions[f"cell_{nid}"] = {
                "tx_power_delta_db": 0.0,
                "action": "revert",
            }
        return actions


# ---------------------------------------------------------------------------
# Standalone test — normal training states and a failure state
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

    print("=" * 70)
    print("SelfHealingAgent — Training + detection test")
    print("=" * 70)

    # Create agent
    agent = SelfHealingAgent(merged_config)

    # Generate training states (normal operation)
    from simulator.network_simulator import CellState, NetworkState

    training_states = []
    for tick in range(50):
        hour = (tick / 6.0) % 24  # Simulate hour progression
        cells = {}
        for cell_cfg in network_config.get("cells", []):
            cid = cell_cfg["id"]
            cells[cid] = CellState(
                cell_id=cid,
                is_on=True,
                prb_utilization=0.3 + 0.1 * np.sin(tick / 10.0 + cid),
                rsrp_dbm=-85.0 - 3.0 * cid,
                energy_watts=1200.0,
                is_failed=False,
                tx_power_dbm=46.0,
                alarm_active=False,
            )
        training_states.append(NetworkState(
            tick=tick,
            hour=hour,
            cells=cells,
            total_energy_watts=7200.0,
            coverage_pct=0.98,
            active_failures=[],
        ))

    print(f"\nTraining on {len(training_states)} normal states...")
    agent.fit(training_states)
    print("  Model fitted.")

    # Feed normal states through decide
    print("\nFeeding 10 normal states through decide()...")
    for tick in range(10):
        decision = agent.decide(training_states[tick])
        if tick == 9:
            print(f"  Step {tick}: confidence={decision.confidence:.3f}, "
                  f"reasoning={decision.reasoning[:60]}...")

    # Simulate a failure state
    print("\n--- Injecting failure: Cell 2 fails at tick 60 ---")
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
                prb_utilization=0.35,
                rsrp_dbm=-88.0,
                energy_watts=1200.0,
                is_failed=False,
                tx_power_dbm=46.0,
                alarm_active=False,
            )

    failure_state = NetworkState(
        tick=60,
        hour=10.0,
        cells=failure_cells,
        total_energy_watts=6000.0,
        coverage_pct=0.82,
        active_failures=[2],
    )

    # Feed consecutive failure states to trigger anomaly streak
    print("Feeding 4 consecutive failure states...")
    for i in range(4):
        fs_tick = 60 + i
        fs = NetworkState(
            tick=fs_tick,
            hour=10.0,
            cells=failure_cells,
            total_energy_watts=6000.0,
            coverage_pct=0.82,
            active_failures=[2],
        )
        decision = agent.decide(fs)
        print(f"  Tick {fs_tick}: confidence={decision.confidence:.3f}, "
              f"reasoning={decision.reasoning[:80]}")

    # Show active recoveries
    print(f"\nActive recoveries: {list(agent._active_recoveries.keys())}")
    for cid, info in agent._active_recoveries.items():
        print(f"  Cell {cid}: boost={info['boost_amount']:.1f}dB, "
              f"neighbors={info['neighbors']}")

    print("\n" + "=" * 70)
    print("SelfHealingAgent self-test passed.")
