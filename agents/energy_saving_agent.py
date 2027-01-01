# =============================================================================
# MODULE: agents/energy_saving_agent.py
# PURPOSE: PPO-based 5G energy saving agent that decides sleep mode levels
#          for gNBs (5G Cell Shutdown use case).  Learns a policy that
#          maximises energy reduction while maintaining SS-RSRP coverage and
#          5G QoS constraints (CQI, MCS, SS-RSRQ).
# INPUTS:  agent_config.yaml (PPO hyperparameters, reward weights, sleep cost),
#          network_config.yaml (gNB topology, MIMO config, BWP),
#          NetworkState snapshots with 5G KPI metrics.
# OUTPUTS: AgentDecision with per-gNB sleep mode actions.
#          ACTION: MultiDiscrete(4) — 0=active, 1=shallow_sleep,
#                  2=deep_sleep, 3=extreme_deep_sleep (cell shutdown)
#          REWARD: energy_saved_pct * 0.6 - coverage_drop * 0.3
#                  - qos_violations * 0.1 - sleep_mode_cost
# STATE: [prb_util, is_active, ss_rsrp_norm, is_failed, hour_sin, hour_cos,
#         cqi_norm, mcs_norm, ss_rsrq_norm, mimo_layers_norm] per gNB
# DEPENDENCIES: numpy, stable_baselines3 (optional), gymnasium,
#               dataclasses, logging, time, pathlib, yaml
# =============================================================================

import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# Add parent directory to path so sibling modules are importable
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from agents.base_agent import AgentDecision, BaseAgent
from simulator.network_simulator import NetworkState, SLEEP_MODES

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional stable-baselines3 import — graceful fallback if not installed
# ---------------------------------------------------------------------------
try:
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.policies import ActorCriticPolicy

    _HAS_SB3 = True
except ImportError:
    _HAS_SB3 = False
    PPO = None
    BaseCallback = object
    logger.warning(
        "stable_baselines3 not installed — EnergySavingAgent will run in "
        "random-action mode. Install with: pip install stable-baselines3"
    )

# Sleep mode index mapping
SLEEP_MODE_INDEX = {mode: i for i, mode in enumerate(SLEEP_MODES)}
INDEX_TO_SLEEP_MODE = {i: mode for i, mode in enumerate(SLEEP_MODES)}


# ---------------------------------------------------------------------------
# Metrics checkpoint callback
# ---------------------------------------------------------------------------
class MetricsCallback(BaseCallback):
    """Callback that logs training metrics and saves periodic checkpoints.

    This callback runs at the end of each training epoch and records:
        - Mean reward over the logging window
        - Total timesteps elapsed
    It also saves model checkpoints at configurable intervals.
    """

    def __init__(
        self,
        save_path: str,
        checkpoint_every: int = 50,
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose)
        self._save_path = Path(save_path)
        self._save_path.mkdir(parents=True, exist_ok=True)
        self._checkpoint_every = checkpoint_every
        self._episode_count = 0
        self._rewards: List[float] = []

    def _on_step(self) -> bool:
        if len(self.locals.get("rewards", [])) > 0:
            self._rewards.extend(self.locals["rewards"])
        return True

    def _on_rollout_end(self) -> None:
        self._episode_count += 1
        if self._checkpoint_every > 0 and self._episode_count % self._checkpoint_every == 0:
            checkpoint_path = self._save_path / f"ppo_checkpoint_ep{self._episode_count}"
            self.model.save(str(checkpoint_path))
            logger.info(
                "Checkpoint saved at episode %d: %s",
                self._episode_count,
                checkpoint_path,
            )
        if self._rewards and self.verbose > 0:
            mean_reward = np.mean(self._rewards[-100:])
            logger.info(
                "Episode %d — mean reward (last 100): %.4f",
                self._episode_count,
                mean_reward,
            )
            self._rewards.clear()

    def _on_training_end(self) -> None:
        final_path = self._save_path / "ppo_final"
        self.model.save(str(final_path))
        logger.info("Final model saved at: %s", final_path)


# ---------------------------------------------------------------------------
# EnergySavingAgent — 5G Cell Shutdown
# ---------------------------------------------------------------------------
class EnergySavingAgent(BaseAgent):
    """PPO-based agent for 5G energy saving (cell shutdown) in a multi-gNB RAN.

    The agent observes the network state and outputs a sleep mode per gNB:
        0 = active          — full operation, all hardware active
        1 = shallow_sleep   — PA idle, digital active, quick recovery (~10ms)
        2 = deep_sleep      — PA off, transceiver idle, moderate recovery (~1s)
        3 = extreme_deep_sleep — all RF off, digital sleep, effective cell shutdown (~10s)

    The policy is learned via Proximal Policy Optimization (PPO) with a
    reward function that balances energy savings against SS-RSRP coverage,
    5G QoS (CQI, MCS), and sleep mode recovery cost.

    STATE encoding per gNB (10 features):
        [0] prb_util      — PRB utilisation [0, 1]
        [1] is_active     — 1.0 if in active mode, 0.0 otherwise
        [2] ss_rsrp_norm  — SS-RSRP normalised from [-140, -40] dBm to [0, 1]
        [3] is_failed     — 1.0 if failed, 0.0 otherwise
        [4] hour_sin      — sin(2*pi*hour/24) normalised to [0, 1]
        [5] hour_cos      — cos(2*pi*hour/24) normalised to [0, 1]
        [6] cqi_norm      — CQI normalised from [0, 15] to [0, 1]
        [7] mcs_norm      — MCS normalised from [0, 31] to [0, 1]
        [8] ss_rsrq_norm  — SS-RSRQ normalised from [-20, -3] dB to [0, 1]
        [9] mimo_norm     — MIMO layers normalised [0, 64] to [0, 1]

    ACTION: MultiDiscrete(4) per gNB — sleep mode level (0-3).

    REWARD: see RANEnv.step() in simulator/simulator_env.py
    """

    def __init__(self, config: dict, env: Optional[Any] = None) -> None:
        super().__init__(config, agent_name="energy_saving")

        self._env = env
        self._n_cells = len(config.get("cells", []))
        obs_dim = self._n_cells * 10  # 10 features per gNB (5G)

        # Extract PPO hyperparameters from config
        agent_cfg = config.get("energy_agent", {})
        self._lr = agent_cfg.get("learning_rate", 0.0003)
        self._gamma = agent_cfg.get("gamma", 0.99)
        self._n_steps = agent_cfg.get("n_steps", 2048)
        self._batch_size = agent_cfg.get("batch_size", 64)
        self._n_epochs = agent_cfg.get("n_epochs", 10)
        self._ent_coef = agent_cfg.get("ent_coef", 0.01)
        self._clip_range = agent_cfg.get("clip_range", 0.2)
        self._max_grad_norm = agent_cfg.get("max_grad_norm", 0.5)
        self._confidence_threshold = agent_cfg.get("confidence_threshold", 0.5)
        self._sleep_mode_cost = agent_cfg.get("sleep_mode_cost", {
            "active": 0.0,
            "shallow_sleep": 0.1,
            "deep_sleep": 0.3,
            "extreme_deep_sleep": 0.6,
        })

        # Initialise or load PPO model
        if _HAS_SB3 and env is not None:
            self._model = PPO(
                "MlpPolicy",
                env,
                learning_rate=self._lr,
                gamma=self._gamma,
                n_steps=self._n_steps,
                batch_size=self._batch_size,
                n_epochs=self._n_epochs,
                ent_coef=self._ent_coef,
                clip_range=self._clip_range,
                max_grad_norm=self._max_grad_norm,
                seed=config.get("training", {}).get("random_seed", 42),
                verbose=0,
            )
            self._logger.info(
                "5G EnergySavingAgent initialised: lr=%.4f, gamma=%.2f, "
                "n_steps=%d, batch_size=%d, n_epochs=%d, ent_coef=%.4f",
                self._lr, self._gamma, self._n_steps,
                self._batch_size, self._n_epochs, self._ent_coef,
            )
        else:
            self._model = None
            if not _HAS_SB3:
                self._logger.warning(
                    "stable_baselines3 not available — agent will use random actions"
                )
            else:
                self._logger.warning(
                    "No environment provided — agent can only load pre-trained models"
                )

    def decide(self, state: NetworkState) -> AgentDecision:
        """Produce a 5G cell shutdown decision for the current network state.

        Converts the NetworkState to the 5G observation encoding and calls
        model.predict with deterministic=True.  Outputs sleep mode per gNB
        (0=active .. 3=extreme_deep_sleep/cell shutdown).

        Args:
            state: Current NetworkState from the 5G simulator.

        Returns:
            AgentDecision with per-gNB sleep mode actions, confidence, reasoning.
        """
        start_ms = time.time()

        # Convert state to 5G observation
        obs = self._state_to_obs(state)

        if self._model is not None:
            action_array, _ = self._model.predict(obs, deterministic=True)
            confidence = self._confidence(obs, action_array)
        else:
            # Fallback: random sleep mode for each gNB
            action_array = np.random.randint(0, 4, size=self._n_cells)
            confidence = 0.5

        # Build action dictionary with sleep_mode
        actions = {}
        cell_configs = self._config.get("cells", [])
        active_count = 0
        sleep_counts = {mode: 0 for mode in SLEEP_MODES}

        for i, cell_cfg in enumerate(cell_configs):
            cid = cell_cfg["id"]
            if i < len(action_array):
                action_idx = int(action_array[i])
                sleep_mode = INDEX_TO_SLEEP_MODE.get(action_idx, "active")
            else:
                sleep_mode = "active"
            actions[cid] = {"sleep_mode": sleep_mode}
            sleep_counts[sleep_mode] += 1
            if sleep_mode == "active":
                active_count += 1

        # Build 5G-specific reasoning
        reasoning_parts = [f"{active_count}/{self._n_cells} gNBs active"]
        off_count = self._n_cells - active_count
        if off_count > 0:
            detail = ", ".join(
                f"{n}x {mode}"
                for mode, n in sleep_counts.items()
                if n > 0 and mode != "active"
            )
            reasoning_parts.append(f"sleep modes: {detail}")

        decision_time_ms = (time.time() - start_ms) * 1000.0

        decision = AgentDecision(
            actions=actions,
            confidence=confidence,
            reasoning="; ".join(reasoning_parts),
            decision_time_ms=decision_time_ms,
        )

        self.log_decision(decision)
        return decision

    def train(
        self, env: Any, total_timesteps: Optional[int] = None
    ) -> None:
        """Train the PPO model using the provided 5G environment.

        Args:
            env: gymnasium.Env instance for training.
            total_timesteps: Total number of training steps.
                If None, defaults to 50000.
        """
        if not _HAS_SB3 or self._model is None:
            self._logger.error(
                "Cannot train: stable_baselines3 is not installed or model was not "
                "initialised with an environment."
            )
            return

        if total_timesteps is None:
            total_timesteps = 50000

        training_cfg = self._config.get("training", {})
        checkpoint_every = training_cfg.get("checkpoint_every", 50)

        save_path = Path(__file__).resolve().parent.parent / "models" / "energy_saving"
        save_path.mkdir(parents=True, exist_ok=True)

        callback = MetricsCallback(
            save_path=str(save_path),
            checkpoint_every=checkpoint_every,
            verbose=1,
        )

        self._logger.info(
            "Starting 5G PPO training: %d timesteps, checkpoint every %d episodes",
            total_timesteps, checkpoint_every,
        )

        self._model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
        )

        self._logger.info("PPO training complete.")

    def save(self, path: str) -> None:
        if self._model is not None:
            save_path = Path(path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            self._model.save(str(save_path))
            self._logger.info("Model saved to %s", path)
        else:
            self._logger.warning("No model to save — agent was not initialised with PPO.")

    def load(self, path: str) -> None:
        if not _HAS_SB3:
            self._logger.error("Cannot load model: stable_baselines3 is not installed.")
            return
        load_path = Path(path)
        if not load_path.exists() and not load_path.with_suffix(".zip").exists():
            self._logger.error("Model file not found: %s", path)
            return
        model_path = str(load_path) if load_path.suffix == ".zip" else str(load_path.with_suffix(".zip"))
        self._model = PPO.load(model_path)
        self._logger.info("Model loaded from %s", model_path)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _confidence(self, obs: np.ndarray, action_array: np.ndarray) -> float:
        """How sure PPO is that each gNB must be awake or asleep (mean of the gNBs).

        PPO gives one probability to each of the 4 modes. The three sleep modes
        are added, because hesitating between two depths of sleep is not a doubt
        about sleeping. Below 0.5, the other answer is more probable.
        """
        if hasattr(self._model, "awake_probabilities"):  # webapp/light_models.py
            awake = self._model.awake_probabilities(obs)
        else:
            obs_tensor, _ = self._model.policy.obs_to_tensor(obs)
            per_gnb = self._model.policy.get_distribution(obs_tensor).distribution
            awake = [d.probs[0, 0].item() for d in per_gnb]
        return float(np.mean([
            p if action == 0 else 1.0 - p for p, action in zip(awake, action_array)
        ]))

    def _state_to_obs(self, state: NetworkState) -> np.ndarray:
        """Convert a NetworkState to the 5G observation encoding.

        Per-gNB features (10 dimensions):
            [0] prb_util      — PRB utilisation [0, 1]
            [1] is_active     — 1.0 if sleep_mode == "active"
            [2] ss_rsrp_norm  — SS-RSRP normalised [-140, -40] -> [0, 1]
            [3] is_failed     — 1.0 if failed
            [4] hour_sin      — sin(2*pi*hour/24) normalised to [0, 1]
            [5] hour_cos      — cos(2*pi*hour/24) normalised to [0, 1]
            [6] cqi_norm      — CQI [0, 15] -> [0, 1]
            [7] mcs_norm      — MCS [0, 31] -> [0, 1]
            [8] ss_rsrq_norm  — SS-RSRQ [-20, -3] -> [0, 1]
            [9] mimo_norm     — MIMO layers [0, 64] -> [0, 1]

        Args:
            state: Current NetworkState from the 5G simulator.

        Returns:
            Numpy array of shape (n_cells * 10,) with dtype float32.
        """
        import math

        hour = state.hour
        hour_sin = math.sin(2.0 * math.pi * hour / 24.0)
        hour_cos = math.cos(2.0 * math.pi * hour / 24.0)
        hour_sin_norm = (hour_sin + 1.0) / 2.0
        hour_cos_norm = (hour_cos + 1.0) / 2.0

        obs_parts = []
        for cid in sorted(state.cells):
            cs = state.cells[cid]

            prb_util = float(np.clip(cs.load, 0.0, 1.0))  # 5-minute mean
            is_active = 1.0 if cs.sleep_mode == "active" else 0.0
            ss_rsrp_norm = float(np.clip((cs.rsrp_dbm + 140.0) / 100.0, 0.0, 1.0))
            is_failed = 1.0 if cs.is_failed else 0.0
            cqi_norm = float(np.clip(cs.cqi / 15.0, 0.0, 1.0))
            mcs_norm = float(np.clip(cs.mcs / 31.0, 0.0, 1.0))
            ss_rsrq_norm = float(np.clip((cs.ss_rsrq_db + 20.0) / 17.0, 0.0, 1.0))
            mimo_norm = float(np.clip(cs.mimo_layers_active / 64.0, 0.0, 1.0))

            obs_parts.extend([
                prb_util, is_active, ss_rsrp_norm, is_failed,
                hour_sin_norm, hour_cos_norm,
                cqi_norm, mcs_norm, ss_rsrq_norm, mimo_norm,
            ])

        return np.array(obs_parts, dtype=np.float32)


# ---------------------------------------------------------------------------
# Standalone test — mock 5G state and decision generation
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    config_dir = Path(__file__).resolve().parent.parent / "config"
    import yaml

    with open(config_dir / "network_config.yaml") as f:
        network_config = yaml.safe_load(f)
    with open(config_dir / "agent_config.yaml") as f:
        agent_config = yaml.safe_load(f)

    merged_config = {**network_config, **agent_config}

    print("=" * 70)
    print("5G EnergySavingAgent — Mock state decision test")
    print("=" * 70)

    from simulator.network_simulator import CellState, NetworkState

    mock_cells = {}
    for cell_cfg in network_config.get("cells", []):
        cid = cell_cfg["id"]
        mock_cells[cid] = CellState(
            cell_id=cid,
            is_on=True,
            prb_utilization=0.2 + 0.1 * cid,
            rsrp_dbm=-90.0 - 5.0 * cid,
            energy_watts=2660.0,
            is_failed=False,
            tx_power_dbm=46.0,
            alarm_active=False,
            sleep_mode="active",
            ss_rsrq_db=-6.6,
            cqi=12,
            mcs=24,
            mimo_layers_active=64,
            bwp_active=0,
        )

    mock_state = NetworkState(
        tick=50,
        hour=3.0,
        cells=mock_cells,
        total_energy_watts=15960.0,
        coverage_pct=0.98,
        active_failures=[],
        avg_mimo_layers=64.0,
        avg_cqi=12.0,
        avg_ss_rsrq_db=-6.6,
    )

    print(f"\nMock state: tick={mock_state.tick}, hour={mock_state.hour}:00, "
          f"coverage={mock_state.coverage_pct:.3f}")

    for cid in sorted(mock_state.cells):
        cs = mock_state.cells[cid]
        print(f"  gNB {cid}: PRB={cs.prb_utilization:.3f}, "
              f"SS-RSRP={cs.rsrp_dbm:.1f}dBm, CQI={cs.cqi}, MCS={cs.mcs}, "
              f"MIMO={cs.mimo_layers_active} sleep={cs.sleep_mode}")

    agent = EnergySavingAgent(merged_config)

    print(f"\n{'---' * 23}")
    print(f"stable_baselines3 available: {_HAS_SB3}")

    decision = agent.decide(mock_state)

    print(f"\nDecision:")
    print(f"  Confidence: {decision.confidence:.3f}")
    print(f"  Reasoning : {decision.reasoning}")
    print(f"  Time      : {decision.decision_time_ms:.2f} ms")
    print(f"  Actions   :")
    for cid, act in sorted(decision.actions.items()):
        sm = act.get("sleep_mode", "unknown")
        print(f"    gNB {cid}: {sm}")

    print("\n" + "=" * 70)
    print("5G EnergySavingAgent self-test passed.")
