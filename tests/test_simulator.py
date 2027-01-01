"""
Tests for the AI-RAN simulator components.

WHAT IS TESTED:
    - TrafficModel: load generation, peak vs off-peak patterns, 24h profiles.
    - FailureGenerator: schedule generation, failure rate sanity, is_cell_failed, get_active_failures.
    - NetworkSimulator: reset, step, energy computation, coverage, RSRP distance, neighbor cells.
    - RANEnv (SimulatorEnv): observation shape, value ranges, reward finiteness, step/info dict, reset.

WHAT IS NOT TESTED:
    - End-to-end RL training loops (PPO convergence).
    - Simulator rendering / ASCII output.
    - YAML config loading (configs are loaded via fixtures).
    - Multi-process / distributed simulation.
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

# Ensure project root is on sys.path
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from simulator.traffic_model import TrafficModel
from simulator.failure_generator import FailureGenerator
from simulator.network_simulator import NetworkSimulator
from simulator.simulator_env import RANEnv


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def config():
    """Load merged network + agent config from YAML files."""
    config_dir = _PROJECT_ROOT / "config"
    with open(config_dir / "network_config.yaml") as f:
        network_config = yaml.safe_load(f)
    with open(config_dir / "agent_config.yaml") as f:
        agent_config = yaml.safe_load(f)
    return {**network_config, **agent_config}


@pytest.fixture(scope="module")
def traffic_model(config):
    return TrafficModel(config, seed=42)


@pytest.fixture(scope="module")
def failure_generator(config):
    return FailureGenerator(config, seed=42)


@pytest.fixture(scope="module")
def simulator(config, traffic_model, failure_generator):
    sim = NetworkSimulator(
        config,
        traffic_model=traffic_model,
        failure_schedule=[],
        seed=42,
    )
    sim.reset()
    return sim


# ---------------------------------------------------------------------------
# TestTrafficModel
# ---------------------------------------------------------------------------

class TestTrafficModel:
    """Tests for the TrafficModel class."""

    def test_load_in_valid_range(self, traffic_model, config):
        """PRB load should be in [0, 1] for all cells and all hours."""
        cell_ids = [c["id"] for c in config.get("cells", [])]
        for cid in cell_ids:
            for hour in range(24):
                load = traffic_model.get_load(cid, float(hour))
                assert 0.0 <= load <= 1.0, (
                    f"Cell {cid} hour {hour}: load={load} out of [0,1]"
                )

    def test_peak_hour_higher_than_night(self, traffic_model, config):
        """Hour 12 load should be higher than hour 3 for all cells."""
        cell_ids = [c["id"] for c in config.get("cells", [])]
        for cid in cell_ids:
            load_day = traffic_model.get_load(cid, 12.0)
            load_night = traffic_model.get_load(cid, 3.0)
            assert load_day > load_night, (
                f"Cell {cid}: day({load_day:.3f}) should be > night({load_night:.3f})"
            )

    def test_load_profile_length(self, traffic_model, config):
        """Each cell's 24h profile should contain exactly 24 values."""
        cell_ids = [c["id"] for c in config.get("cells", [])]
        for cid in cell_ids:
            profile = traffic_model.get_load_profile(cid)
            assert len(profile) == 24, f"Cell {cid}: profile length {len(profile)} != 24"

    def test_load_profile_all_in_range(self, traffic_model, config):
        """All values in a 24h profile should be within [0, 1]."""
        cell_ids = [c["id"] for c in config.get("cells", [])]
        for cid in cell_ids:
            profile = traffic_model.get_load_profile(cid)
            for h, val in enumerate(profile):
                assert 0.0 <= val <= 1.0, (
                    f"Cell {cid} hour {h}: profile value {val} out of [0,1]"
                )


# ---------------------------------------------------------------------------
# TestFailureGenerator
# ---------------------------------------------------------------------------

class TestFailureGenerator:
    """Tests for the FailureGenerator class."""

    def test_generate_schedule_returns_list(self, failure_generator):
        """generate_schedule should return a list."""
        schedule = failure_generator.generate_schedule(total_ticks=288)
        assert isinstance(schedule, list)

    def test_failure_rate_reasonable(self, config):
        """Average number of failures over 288 ticks across 10 seeds should be in [0, 10]."""
        totals = []
        for seed in range(10):
            fg = FailureGenerator(config, seed=seed)
            schedule = fg.generate_schedule(total_ticks=288)
            totals.append(len(schedule))
        avg = sum(totals) / len(totals)
        assert 0 <= avg <= 10, f"Average failures {avg:.1f} not in [0, 10]"

    def test_is_cell_failed(self, failure_generator):
        """A cell should be marked failed within its failure duration and not after."""
        from simulator.failure_generator import FailureEvent, FailureType
        schedule = [
            FailureEvent(
                cell_id=0, tick=10, failure_type=FailureType.HARDWARE,
                duration_ticks=5, severity=0.8,
            ),
        ]
        # During failure
        assert failure_generator.is_cell_failed(0, 12, schedule) is True
        # After failure ended (tick 15)
        assert failure_generator.is_cell_failed(0, 16, schedule) is False
        # Different cell
        assert failure_generator.is_cell_failed(1, 12, schedule) is False

    def test_get_active_failures(self, failure_generator):
        """get_active_failures should return only currently active failures."""
        from simulator.failure_generator import FailureEvent, FailureType
        schedule = [
            FailureEvent(
                cell_id=0, tick=5, failure_type=FailureType.HARDWARE,
                duration_ticks=10, severity=0.5,
            ),
            FailureEvent(
                cell_id=1, tick=20, failure_type=FailureType.INTERFERENCE,
                duration_ticks=3, severity=0.3,
            ),
        ]
        # At tick 8: only cell 0 active
        active = failure_generator.get_active_failures(8, schedule)
        assert len(active) == 1
        assert active[0].cell_id == 0
        # At tick 21: only cell 1 active
        active = failure_generator.get_active_failures(21, schedule)
        assert len(active) == 1
        assert active[0].cell_id == 1
        # At tick 0: none active
        active = failure_generator.get_active_failures(0, schedule)
        assert len(active) == 0
        # At tick 100: none active
        active = failure_generator.get_active_failures(100, schedule)
        assert len(active) == 0


# ---------------------------------------------------------------------------
# TestNetworkSimulator
# ---------------------------------------------------------------------------

class TestNetworkSimulator:
    """Tests for the NetworkSimulator class."""

    def test_reset_all_cells_on(self, simulator, config):
        """After reset, all cells should be powered on and not failed."""
        state = simulator.reset()
        cell_ids = [c["id"] for c in config.get("cells", [])]
        for cid in cell_ids:
            cs = state.cells[cid]
            assert cs.is_on is True, f"Cell {cid} not on after reset"
            assert cs.is_failed is False, f"Cell {cid} failed after reset"

    def test_switching_cell_off_reduces_energy(self, simulator, config):
        """Turning a cell off should reduce total energy."""
        simulator.reset()
        state_on = simulator.step()
        energy_before = state_on.total_energy_watts
        # Turn off cell 0
        state_off = simulator.step(actions={0: {"power_state": False}})
        assert state_off.total_energy_watts < energy_before, (
            f"Energy after off ({state_off.total_energy_watts:.1f}) "
            f"should be < before ({energy_before:.1f})"
        )

    def test_coverage_after_reset(self, simulator):
        """Coverage after reset should be > 90%."""
        state = simulator.reset()
        assert state.coverage_pct > 0.90, (
            f"Coverage after reset {state.coverage_pct:.3f} <= 0.90"
        )

    def test_step_advances_tick(self, simulator):
        """Calling step() should increment the tick counter by 1."""
        simulator.reset()
        state1 = simulator.step()
        state2 = simulator.step()
        assert state2.tick == state1.tick + 1

    def test_compute_rsrp_decreases_with_distance(self, simulator):
        """RSRP should decrease as distance increases (via cell config)."""
        # RSRP at cell 0 with default tx_power
        rsrp_default = simulator.compute_rsrp(0, 46.0)
        # RSRP at same cell but lower tx power should be lower
        rsrp_lower = simulator.compute_rsrp(0, 30.0)
        assert rsrp_lower < rsrp_default, (
            f"RSRP at 30dBm ({rsrp_lower:.1f}) should be < RSRP at 46dBm ({rsrp_default:.1f})"
        )

    def test_get_neighbor_cells(self, simulator, config):
        """get_neighbor_cells should return the configured neighbors."""
        for cell_cfg in config.get("cells", []):
            cid = cell_cfg["id"]
            expected = set(cell_cfg.get("neighbors", []))
            actual = set(simulator.get_neighbor_cells(cid))
            assert actual == expected, (
                f"Cell {cid}: neighbors {actual} != expected {expected}"
            )


# ---------------------------------------------------------------------------
# TestSimulatorEnv
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def env(config):
    """Create a RANEnv for testing."""
    e = RANEnv(config, seed=42)
    return e


class TestSimulatorEnv:
    """Tests for the RANEnv (Gymnasium environment)."""

    def test_observation_shape(self, env, config):
        """Observation shape should be (n_cells * 10,) for 5G features."""
        obs, info = env.reset()
        n_cells = len(config.get("cells", []))
        expected_dim = n_cells * 10
        assert obs.shape == (expected_dim,), (
            f"Obs shape {obs.shape} != expected ({expected_dim},)"
        )

    def test_observation_values_in_range(self, env):
        """All observation values should be in [0, 1]."""
        obs, info = env.reset()
        assert np.all(obs >= 0.0), "Observation has negative values"
        assert np.all(obs <= 1.0), "Observation has values > 1.0"

    def test_reward_is_finite(self, env):
        """Reward after a step should be a finite float."""
        obs, info = env.reset()
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert np.isfinite(reward), f"Reward is not finite: {reward}"

    def test_step_returns_info_dict(self, env):
        """step() should return an info dict with expected keys."""
        obs, info = env.reset()
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert isinstance(info, dict)
        assert "tick" in info
        assert "coverage_pct" in info
        assert "total_energy_watts" in info

    def test_reset_returns_obs_and_info(self, env):
        """reset() should return (observation, info) tuple."""
        result = env.reset()
        assert isinstance(result, tuple)
        assert len(result) == 2
        obs, info = result
        assert isinstance(obs, np.ndarray)
        assert isinstance(info, dict)
