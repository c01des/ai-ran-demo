# =============================================================================
# MODULE: simulator/simulator_env.py
# PURPOSE: Gymnasium environment wrapper that bridges the RAN network
#          simulator with OpenAI Gym interfaces.  Provides reset(), step(),
#          render(), and observation/action spaces compatible with RL
#          training loops (stable-baselines3, RLLib, etc.).
# INPUTS:  network_config.yaml, agent_config.yaml (reward weights).
# OUTPUTS: (observation, reward, terminated, truncated, info) tuples per step.
# DEPENDENCIES: gymnasium, numpy, pathlib, yaml, logging, sys.
#               Requires: simulator/traffic_model.py,
#                         simulator/failure_generator.py,
#                         simulator/network_simulator.py
# =============================================================================

import logging
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import yaml

# Add parent directory to path so sibling modules are importable
_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from simulator.traffic_model import TrafficModel
from simulator.failure_generator import FailureGenerator
from simulator.network_simulator import NetworkSimulator, NetworkState

logger = logging.getLogger(__name__)


class RANEnv(gym.Env):
    """Gymnasium environment for the 5G AI-RAN energy-saving optimisation task.

    The environment wraps the internal NetworkSimulator and exposes a
    MultiDiscrete(4) action space where each action controls a gNB's
    sleep mode level:
        0 = active            — full operation
        1 = shallow_sleep     — PA idle, quick recovery
        2 = deep_sleep        — PA off, moderate recovery
        3 = extreme_deep_sleep — cell shutdown, slow recovery

    The observation is a normalised vector of per-gNB 5G features.

    Observation per gNB (10 values per gNB):
        [0] prb_util      — PRB utilisation normalised to [0, 1]
        [1] is_active     — 1.0 if sleep_mode == "active", 0.0 otherwise
        [2] rsrp_norm     — SS-RSRP normalised from [-140, -40] dBm to [0, 1]
        [3] is_failed     — 1.0 if gNB is in failed state, 0.0 otherwise
        [4] hour_sin      — sin(2*pi*hour/24) normalised to [0, 1]
        [5] hour_cos      — cos(2*pi*hour/24) normalised to [0, 1]
        [6] cqi_norm      — CQI [0, 15] normalised to [0, 1]
        [7] mcs_norm      — MCS [0, 31] normalised to [0, 1]
        [8] ss_rsrq_norm  — SS-RSRQ [-20, -3] dB normalised to [0, 1]
        [9] mimo_norm     — active MIMO layers [0, 64] normalised to [0, 1]

    Action per gNB (MultiDiscrete(4)):
        0 = active, 1 = shallow_sleep, 2 = deep_sleep, 3 = extreme_deep_sleep

    Reward:
        reward = energy_delta * w_e
                 - coverage_drop * w_c
                 - qos_violations * w_q
                 - sleep_mode_cost * w_s
                 + mimo_efficiency * w_m
        Weights loaded from agent_config.yaml reward_weights.
    """

    metadata = {"render_modes": ["human", "ansi"], "render_fps": 1}

    def __init__(
        self,
        config: dict,
        seed: Optional[int] = None,
        failure_schedule: Optional[list] = None,
    ) -> None:
        """Initialise the RAN Gymnasium environment.

        Args:
            config: Full configuration dictionary (merged network + agent config).
            seed: Optional random seed for reproducibility.
            failure_schedule: Optional pre-generated list of FailureEvents.
        """
        super().__init__()

        self._config = config
        self._seed = seed
        self._rng = np.random.default_rng(seed)

        # Derive the number of cells from the network config
        cell_configs = config.get("cells", [])
        self._n_cells = len(cell_configs)

        # Extract reward weights from agent_config or use defaults (5G-aware)
        agent_cfg = config.get("energy_agent", {})
        rw = agent_cfg.get("reward_weights", {})
        self._w_energy = rw.get("energy_saved_pct", 0.5)
        self._w_coverage = rw.get("coverage_penalty", 0.25)
        self._w_qos = rw.get("qos_violation_penalty", 0.1)
        self._w_sleep_cost = rw.get("sleep_mode_cost_penalty", 0.1)
        self._w_mimo = rw.get("mimo_efficiency_bonus", 0.05)

        # Sleep mode cost lookup (deeper sleep = higher recovery cost)
        self._sleep_mode_cost_map = agent_cfg.get("sleep_mode_cost", {})
        # Default costs if not in config
        self._sleep_mode_cost_map.setdefault("active", 0.0)
        self._sleep_mode_cost_map.setdefault("shallow_sleep", 0.1)
        self._sleep_mode_cost_map.setdefault("deep_sleep", 0.3)
        self._sleep_mode_cost_map.setdefault("extreme_deep_sleep", 0.6)

        # Initialise sub-simulators
        self._traffic_model = TrafficModel(config, seed=seed or 42)
        self._failure_generator = FailureGenerator(config, seed=seed or 42)

        # One step of the agent is one energy decision (300 s = 30 ticks of 10 s)
        sim_cfg = config.get("simulation", {})
        self._total_ticks = sim_cfg.get("total_ticks", 8640)
        self._ticks_per_step = int(
            sim_cfg.get("tick_interval_energy_seconds", 300)
            / sim_cfg.get("tick_interval_healing_seconds", 10)
        )

        # Without a given schedule, reset() draws new failures for each day
        self._fixed_schedule = failure_schedule is not None
        self._failure_schedule = failure_schedule if self._fixed_schedule else []

        self._simulator = NetworkSimulator(
            config,
            traffic_model=self._traffic_model,
            failure_schedule=self._failure_schedule,
            seed=seed or 42,
        )

        # Observation space: n_cells * 10 features (5G), all in [0, 1]
        obs_dim = self._n_cells * 10
        self.observation_space = gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        # Action space: MultiDiscrete(4) per gNB for multi-level sleep
        self.action_space = gym.spaces.MultiDiscrete([4] * self._n_cells)

        self._step_count = 0

        logger.info(
            "5G RANEnv initialised: %d gNBs, obs_dim=%d, "
            "reward_weights=(%.2f, %.2f, %.2f, %.2f, %.2f)",
            self._n_cells,
            obs_dim,
            self._w_energy,
            self._w_coverage,
            self._w_qos,
            self._w_sleep_cost,
            self._w_mimo,
        )

    # ------------------------------------------------------------------
    # Gymnasium API
    # ------------------------------------------------------------------
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, dict]:
        """Reset the environment to the initial state.

        Args:
            seed: Optional seed to override the environment seed.
            options: Optional dict of extra options.

        Returns:
            observation: Normalised observation vector.
            info: Additional info dictionary.
        """
        super().reset(seed=seed)
        if seed is not None:
            self._seed = seed
            self._rng = np.random.default_rng(seed)
        if not self._fixed_schedule:
            self._failure_schedule = self._failure_generator.generate_schedule(self._total_ticks)
            self._simulator._failure_schedule = self._failure_schedule

        state = self._simulator.reset()
        self._step_count = 0

        obs = self._obs_from_state(state)
        info = {
            "tick": state.tick,
            "hour": state.hour,
            "coverage_pct": state.coverage_pct,
            "total_energy_watts": state.total_energy_watts,
            "active_failures": list(state.active_failures),
        }
        return obs, info

    def step(
        self,
        action: np.ndarray,
    ) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Apply one energy decision and advance by 300 s (30 ticks).

        Args:
            action: MultiDiscrete array, one sleep mode (0-3) per gNB.

        Returns:
            observation: Normalised observation vector.
            reward: Scalar reward computed from reward components.
            terminated: Whether the episode has ended naturally.
            truncated: Whether the episode was truncated (not used here).
            info: Additional info dictionary with simulation details.
        """
        self._step_count += 1

        # Convert MultiDiscrete(4) action to per-gNB sleep_mode dict
        actions = {}
        cell_configs = self._config.get("cells", [])
        for i, cell_cfg in enumerate(cell_configs):
            cid = cell_cfg["id"]
            if i < len(action):
                sleep_idx = int(action[i])
                sleep_mode = {0: "active", 1: "shallow_sleep", 2: "deep_sleep", 3: "extreme_deep_sleep"}.get(sleep_idx, "active")
                actions[cid] = {"sleep_mode": sleep_mode}

        # Step the internal simulator: the decision holds for 30 ticks
        used, all_active = 0.0, 0.0
        for tick in range(self._ticks_per_step):
            state = self._simulator.step(actions if tick == 0 else None)
            used += state.total_energy_watts
            all_active += state.all_active_watts
        current_energy = state.total_energy_watts

        # Energy reduction from the all-active network with the same load
        # (report, equation 3.1)
        energy_delta = 1.0 - used / all_active if all_active > 0 else 0.0

        # Coverage drop: penalty when coverage drops below floor
        coverage_floor = self._config.get("kpi_thresholds", {}).get("coverage_floor_pct", 0.95)
        coverage_drop = max(0.0, coverage_floor - state.coverage_pct)
        coverage_drop = min(coverage_drop, 1.0)

        # QoS violations: number of gNBs with PRB overload, low CQI, or asleep
        # while they have traffic to serve
        qos_violations = self._simulator._count_qos_violations()

        # Sleep mode cost: penalize deeper sleep modes proportional to recovery overhead
        sleep_cost = 0.0
        for cid in sorted(state.cells):
            cs = state.cells[cid]
            mode = cs.sleep_mode
            cost = self._sleep_mode_cost_map.get(mode, 0.0)
            # Only penalize if gNB is not failed (failed = forced off, not agent's fault)
            if not cs.is_failed:
                sleep_cost += cost
        sleep_cost /= max(len(state.cells), 1)

        # MIMO efficiency: reward matching MIMO layers to PRB load
        # High MIMO + low load = waste → negative bonus (penalty)
        # Low MIMO + high load = congestion → negative bonus
        # Match = positive bonus
        mimo_bonus = 0.0
        for cid in sorted(state.cells):
            cs = state.cells[cid]
            if cs.is_failed or not cs.is_on:
                continue
            load = cs.prb_utilization
            layers = cs.mimo_layers_active
            expected_layers = int(round(load * 64.0))  # 64 layers at full load
            # Normalized mismatch: 0 = perfect, 1 = worst
            layer_mismatch = abs(layers - expected_layers) / 64.0
            mimo_bonus -= layer_mismatch * 0.5  # penalty range [-0.5, 0]
        mimo_bonus /= max(len(state.cells), 1)

        reward = self._compute_reward(
            {
                "energy_delta": energy_delta,
                "coverage_drop": coverage_drop,
                "qos_violations": qos_violations,
                "sleep_cost": sleep_cost,
                "mimo_bonus": mimo_bonus,
            }
        )

        terminated = state.tick >= self._total_ticks
        truncated = False

        obs = self._obs_from_state(state)
        info = {
            "tick": state.tick,
            "hour": state.hour,
            "coverage_pct": state.coverage_pct,
            "total_energy_watts": current_energy,
            "energy_delta": energy_delta,
            "coverage_drop": coverage_drop,
            "qos_violations": qos_violations,
            "sleep_cost": sleep_cost,
            "mimo_bonus": mimo_bonus,
            "avg_mimo_layers": state.avg_mimo_layers,
            "avg_cqi": state.avg_cqi,
            "avg_ss_rsrq_db": state.avg_ss_rsrq_db,
            "reward": reward,
            "active_failures": list(state.active_failures),
        }

        return obs, reward, terminated, truncated, info

    def render(self, mode: str = "human") -> Optional[str]:
        """Print the current network state as a human-readable table.

        Args:
            mode: 'human' prints to stdout, 'ansi' returns a string.

        Returns:
            Formatted string if mode='ansi', None otherwise.
        """
        state = self._simulator._snapshot()
        header = (
            f"{'Tick':>4s} | {'Hour':>4s} | {'gNB':>4s} | "
            f"{'Sleep':>16s} | {'PRB':>6s} | {'RSRP':>7s} | "
            f"{'CQI':>4s} | {'MCS':>4s} | {'MIMO':>5s} | "
            f"{'Energy':>8s} | {'Failed':>6s}"
        )
        separator = "-" * len(header)
        lines = [separator, header, separator]

        for cid in sorted(state.cells):
            cs = state.cells[cid]
            lines.append(
                f"{state.tick:>4d} | {state.hour:>4.1f} | {cid:>4d} | "
                f"{cs.sleep_mode:>16s} | "
                f"{cs.prb_utilization:>6.3f} | "
                f"{cs.rsrp_dbm:>7.1f} | "
                f"{cs.cqi:>4d} | "
                f"{cs.mcs:>4d} | "
                f"{cs.mimo_layers_active:>5d} | "
                f"{cs.energy_watts:>8.1f} | "
                f"{'YES' if cs.is_failed else 'no':>6s}"
            )

        lines.append(separator)
        lines.append(
            f"  Coverage: {state.coverage_pct:.3f}  |  "
            f"Total Energy: {state.total_energy_watts:.1f} W  |  "
            f"Failures: {state.active_failures}  |  "
            f"MIMO: {state.avg_mimo_layers:.1f}  |  "
            f"CQI: {state.avg_cqi:.1f}"
        )
        lines.append(separator)

        output = "\n".join(lines)

        if mode == "human":
            print(output)
            return None
        return output

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _obs_from_state(self, state: NetworkState) -> np.ndarray:
        """Convert a NetworkState snapshot to a 5G normalised observation vector.

        Each gNB contributes 10 features:
            [prb_util, is_active, ss_rsrp_norm, is_failed,
             hour_sin, hour_cos, cqi_norm, mcs_norm, ss_rsrq_norm, mimo_norm]

        Args:
            state: Current NetworkState from the 5G simulator.

        Returns:
            Numpy array of shape (n_cells * 10,) with dtype float32.
        """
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

    def _compute_reward(self, reward_components: dict) -> float:
        """Compute scalar reward from 5G normalised reward components.

        Formula:
            reward = energy_delta * w_e
                     - coverage_drop * w_c
                     - qos_violations * w_q
                     - sleep_cost * w_s
                     + mimo_bonus * w_m

        Args:
            reward_components: Dict with keys:
                - energy_delta: Energy reduction from the all-active network.
                - coverage_drop: Fraction of coverage lost.
                - qos_violations: Number of gNBs in 5G QoS violation.
                - sleep_cost: Penalty for deep sleep recovery overhead.
                - mimo_bonus: Bonus for efficient MIMO layer usage.

        Returns:
            Scalar reward value (higher is better).
        """
        energy_delta = reward_components.get("energy_delta", 0.0)
        coverage_drop = reward_components.get("coverage_drop", 0.0)
        qos_violations = reward_components.get("qos_violations", 0.0)
        sleep_cost = reward_components.get("sleep_cost", 0.0)
        mimo_bonus = reward_components.get("mimo_bonus", 0.0)

        reward = (
            energy_delta * self._w_energy
            - coverage_drop * self._w_coverage
            - qos_violations * self._w_qos
            - sleep_cost * self._w_sleep_cost
            + mimo_bonus * self._w_mimo
        )
        return float(reward)

    def _get_state(self) -> NetworkState:
        """Return the current NetworkState snapshot.

        This method is used by baseline agents in evaluate.py to access
        the raw network state for rule-based decision making.

        Returns:
            NetworkState snapshot of the current simulator state.
        """
        return self._simulator._snapshot()


# ---------------------------------------------------------------------------
# Standalone test — run 5 random steps with the environment
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    # Load configuration files
    config_dir = Path(__file__).resolve().parent.parent / "config"
    with open(config_dir / "network_config.yaml") as f:
        network_config = yaml.safe_load(f)
    with open(config_dir / "agent_config.yaml") as f:
        agent_config = yaml.safe_load(f)

    # Merge configs into one dict for the environment
    merged_config = {**network_config, **agent_config}

    # Create the environment
    env = RANEnv(merged_config, seed=42)
    print("=" * 70)
    print("5G RANEnv — Random action test (5 steps)")
    print("=" * 70)
    print(f"  Observation space: {env.observation_space}")
    print(f"  Action space     : {env.action_space}")
    print("=" * 70)

    obs, info = env.reset()
    print(f"\nInitial state — tick={info['tick']}, coverage={info['coverage_pct']:.3f}, "
          f"energy={info['total_energy_watts']:.1f}W")
    print(f"  Observation shape: {obs.shape}")
    print(f"  Observation: {obs}")

    for step_i in range(5):
        action = env.action_space.sample()  # random MultiDiscrete action
        obs, reward, terminated, truncated, info = env.step(action)

        sleep_mode_labels = ["active", "shallow_sleep", "deep_sleep", "extreme_deep_sleep"]
        action_labels = [sleep_mode_labels[int(a)] for a in action]
        print(f"\n--- Step {step_i + 1} ---")
        print(f"  Action          : {action_labels}")
        print(f"  Reward          : {reward:.6f}")
        print(f"  Tick            : {info['tick']}")
        print(f"  Coverage        : {info['coverage_pct']:.3f}")
        print(f"  Energy          : {info['total_energy_watts']:.1f} W")
        print(f"  Energy delta    : {info['energy_delta']:.3f}")
        print(f"  Sleep cost      : {info['sleep_cost']:.4f}")
        print(f"  MIMO bonus      : {info['mimo_bonus']:.4f}")
        print(f"  QoS violations  : {info['qos_violations']:.3f}")
        print(f"  Avg CQI         : {info['avg_cqi']:.1f}")
        print(f"  Avg MIMO layers : {info['avg_mimo_layers']:.1f}")
        print(f"  Terminated      : {terminated}")

        if terminated:
            print("  Episode ended.")
            break

    print("\n" + "=" * 70)
    print("Rendered 5G network state:")
    env.render(mode="human")
    print("=" * 70)
    print("5G RANEnv self-test passed.")
