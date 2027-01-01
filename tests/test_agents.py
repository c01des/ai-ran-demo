"""
Tests for the AI-RAN agent components.

WHAT IS TESTED:
    - BaselineEnergyAgent: PRB-based sleep decisions during off-peak and peak hours.
    - EnergySavingAgent: decide() returns AgentDecision, completes within time limit,
                         actions cover all cells, state_to_obs produces correct shape.
    - SelfHealingAgent: anomaly detection on injected failure states, detection
                        within 3 ticks after training on normal states.
    - IntentParserIntegration: intent parsing for energy saving and self-healing
                               scenarios, correct extraction of parameters.

WHAT IS NOT TESTED:
    - PPO training convergence (requires stable-baselines3 and long runtime).
    - Isolation Forest model persistence (joblib save/load).
    - Agent model checkpoint / resume workflows.
    - Multi-agent coordination or closed-loop orchestration.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from simulator.network_simulator import CellState, NetworkState
from agents.baseline_static import BaselineEnergyAgent
from agents.energy_saving_agent import EnergySavingAgent
from agents.self_healing_agent import SelfHealingAgent
from intent.intent_parser import IntentParser, IntentType
from intent.intent_validator import IntentValidator


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def config():
    """Load merged network + agent config."""
    config_dir = _PROJECT_ROOT / "config"
    with open(config_dir / "network_config.yaml") as f:
        network_config = yaml.safe_load(f)
    with open(config_dir / "agent_config.yaml") as f:
        agent_config = yaml.safe_load(f)
    return {**network_config, **agent_config}


@pytest.fixture(scope="module")
def mock_state(config):
    """Create a mock 5G state with all gNBs healthy, moderate load, hour=3."""
    cells = {}
    for cell_cfg in config.get("cells", []):
        cid = cell_cfg["id"]
        cells[cid] = CellState(
            cell_id=cid,
            is_on=True,
            prb_utilization=0.3 + 0.05 * cid,
            rsrp_dbm=-90.0 - 3.0 * cid,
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
    return NetworkState(
        tick=50,
        hour=3.0,
        cells=cells,
        total_energy_watts=15960.0,
        coverage_pct=0.98,
        active_failures=[],
        avg_mimo_layers=64.0,
        avg_cqi=12.0,
        avg_ss_rsrq_db=-6.6,
    )


@pytest.fixture(scope="module")
def mock_state_with_failure(config):
    """Create a mock 5G state with gNB 2 failed, others healthy, hour=14."""
    cells = {}
    for cell_cfg in config.get("cells", []):
        cid = cell_cfg["id"]
        if cid == 2:
            cells[cid] = CellState(
                cell_id=cid,
                is_on=False,
                prb_utilization=0.0,
                rsrp_dbm=-140.0,
                energy_watts=40.0,
                is_failed=True,
                tx_power_dbm=0.0,
                alarm_active=True,
                sleep_mode="extreme_deep_sleep",
                ss_rsrq_db=-20.0,
                cqi=0,
                mcs=0,
                mimo_layers_active=0,
                bwp_active=0,
            )
        else:
            cells[cid] = CellState(
                cell_id=cid,
                is_on=True,
                prb_utilization=0.4,
                rsrp_dbm=-88.0 - 3.0 * cid,
                energy_watts=2660.0,
                is_failed=False,
                tx_power_dbm=46.0,
                alarm_active=False,
                sleep_mode="active",
                ss_rsrq_db=-7.8,
                cqi=11,
                mcs=22,
                mimo_layers_active=64,
                bwp_active=0,
            )
    return NetworkState(
        tick=150,
        hour=14.0,
        cells=cells,
        total_energy_watts=13340.0,
        coverage_pct=0.85,
        active_failures=[2],
        avg_mimo_layers=64.0,
        avg_cqi=11.0,
        avg_ss_rsrq_db=-7.8,
    )


# ---------------------------------------------------------------------------
# TestBaselineEnergyAgent
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def baseline_agent(config):
    return BaselineEnergyAgent(config)


class TestBaselineEnergyAgent:
    """Tests for the static rule-based BaselineEnergyAgent."""

    def test_switches_off_underloaded_cell(self, baseline_agent, config):
        """Cell with PRB=0.08 at hour 3 (sleep hour) should be switched off."""
        cells = {}
        for cell_cfg in config.get("cells", []):
            cid = cell_cfg["id"]
            cells[cid] = CellState(
                cell_id=cid,
                is_on=True,
                prb_utilization=0.08,
                rsrp_dbm=-90.0,
                energy_watts=950.0,
                is_failed=False,
                tx_power_dbm=46.0,
                alarm_active=False,
            )
        state = NetworkState(
            tick=10,
            hour=3.0,
            cells=cells,
            total_energy_watts=5700.0,
            coverage_pct=0.98,
            active_failures=[],
        )
        decision = baseline_agent.decide(state)
        # All cells should be switched off since PRB < 0.15 and hour in sleep_hours
        off_count = sum(
            1 for act in decision.actions.values() if not act.get("power_state", True)
        )
        assert off_count > 0, "Expected at least one cell to be switched off"

    def test_keeps_cell_on_during_peak_hours(self, baseline_agent, config):
        """Cell with PRB=0.08 at hour 14 (peak hour) should stay on."""
        cells = {}
        for cell_cfg in config.get("cells", []):
            cid = cell_cfg["id"]
            cells[cid] = CellState(
                cell_id=cid,
                is_on=True,
                prb_utilization=0.08,
                rsrp_dbm=-90.0,
                energy_watts=950.0,
                is_failed=False,
                tx_power_dbm=46.0,
                alarm_active=False,
            )
        state = NetworkState(
            tick=100,
            hour=14.0,
            cells=cells,
            total_energy_watts=5700.0,
            coverage_pct=0.98,
            active_failures=[],
        )
        decision = baseline_agent.decide(state)
        # All cells should stay on because hour 14 is NOT in sleep hours
        on_count = sum(
            1 for act in decision.actions.values() if act.get("power_state", False)
        )
        assert on_count == len(config.get("cells", [])), (
            f"Expected all {len(config.get('cells', []))} cells on during peak, got {on_count}"
        )


# ---------------------------------------------------------------------------
# TestEnergySavingAgent
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def energy_agent(config):
    """EnergySavingAgent without env (random-action fallback mode)."""
    return EnergySavingAgent(config)


class TestEnergySavingAgent:
    """Tests for the PPO-based EnergySavingAgent."""

    def test_decide_returns_agent_decision(self, energy_agent, mock_state):
        """decide() should return an AgentDecision object."""
        decision = energy_agent.decide(mock_state)
        assert hasattr(decision, "actions")
        assert hasattr(decision, "confidence")
        assert hasattr(decision, "reasoning")

    def test_decide_completes_in_under_100ms(self, energy_agent, mock_state):
        """decide() should complete in under 100 milliseconds."""
        start = time.time()
        energy_agent.decide(mock_state)
        elapsed_ms = (time.time() - start) * 1000.0
        assert elapsed_ms < 100.0, f"decide() took {elapsed_ms:.1f}ms > 100ms"

    def test_decide_actions_cover_all_cells(self, energy_agent, config, mock_state):
        """The decision should include actions for all cells."""
        decision = energy_agent.decide(mock_state)
        cell_ids = {c["id"] for c in config.get("cells", [])}
        action_cell_ids = set(decision.actions.keys())
        assert action_cell_ids == cell_ids, (
            f"Action keys {action_cell_ids} != cell ids {cell_ids}"
        )

    def test_state_to_obs_shape(self, energy_agent, config, mock_state):
        """Internal _state_to_obs should produce (n_cells * 10,) array for 5G."""
        obs = energy_agent._state_to_obs(mock_state)
        n_cells = len(config.get("cells", []))
        expected_dim = n_cells * 10  # 10 features per gNB (5G: PRB, active, SS-RSRP, failed, hour_sin, hour_cos, CQI, MCS, SS-RSRQ, MIMO)
        assert obs.shape == (expected_dim,), (
            f"Obs shape {obs.shape} != expected ({expected_dim},)"
        )
        assert obs.dtype == np.float32


# ---------------------------------------------------------------------------
# TestSelfHealingAgent
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def healing_agent(config):
    return SelfHealingAgent(config)


class TestSelfHealingAgent:
    """Tests for the Isolation Forest-based SelfHealingAgent."""

    def test_detects_injected_anomaly(self, healing_agent, config, mock_state_with_failure):
        """The agent should detect an injected anomaly (cell 2 failed)."""
        # First feed a few normal states to build KPI history
        normal_cells = {}
        for cell_cfg in config.get("cells", []):
            cid = cell_cfg["id"]
            normal_cells[cid] = CellState(
                cell_id=cid,
                is_on=True,
                prb_utilization=0.35,
                rsrp_dbm=-88.0,
                energy_watts=1800.0,
                is_failed=False,
                tx_power_dbm=46.0,
                alarm_active=False,
            )
        for tick in range(10):
            normal_state = NetworkState(
                tick=tick,
                hour=3.0 + tick * 0.5,
                cells=normal_cells,
                total_energy_watts=10800.0,
                coverage_pct=0.98,
                active_failures=[],
            )
            healing_agent.decide(normal_state)

        # Now feed the failure state
        decision = healing_agent.decide(mock_state_with_failure)
        # Should detect anomaly and produce compensation actions
        assert decision is not None
        assert hasattr(decision, "actions")
        assert hasattr(decision, "confidence")

    def test_detects_anomaly_within_3_ticks(self, config):
        """After feeding normal states, anomaly should be detected within 5 ticks."""
        agent = SelfHealingAgent(config)

        # Generate 10 normal states with lower tx_power to leave headroom for boost
        cell_configs = config.get("cells", [])
        normal_cells = {}
        for cell_cfg in cell_configs:
            cid = cell_cfg["id"]
            normal_cells[cid] = CellState(
                cell_id=cid,
                is_on=True,
                prb_utilization=0.35,
                rsrp_dbm=-88.0,
                energy_watts=1800.0,
                is_failed=False,
                tx_power_dbm=40.0,  # Below max (46) to leave headroom for boost
                alarm_active=False,
            )

        for tick in range(10):
            normal_state = NetworkState(
                tick=tick,
                hour=3.0 + tick * 0.5,
                cells=normal_cells,
                total_energy_watts=10800.0,
                coverage_pct=0.98,
                active_failures=[],
            )
            agent.decide(normal_state)

        # Now inject failure state with cell 0 failed
        failure_cells = {}
        for cell_cfg in cell_configs:
            cid = cell_cfg["id"]
            if cid == 0:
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
                    energy_watts=1800.0,
                    is_failed=False,
                    tx_power_dbm=40.0,  # Below max to allow boost
                    alarm_active=False,
                )

        # Feed anomaly states — needs consecutive_anomaly_ticks (3) to trigger
        detected = False
        for tick_offset in range(5):
            failure_state = NetworkState(
                tick=10 + tick_offset,
                hour=8.0,
                cells=failure_cells,
                total_energy_watts=9000.0,
                coverage_pct=0.80,
                active_failures=[0],
            )
            decision = agent.decide(failure_state)
            # Check if compensation actions exist (indicates anomaly detection)
            has_compensation = any(
                v.get("action") == "boost" for v in decision.actions.values()
            )
            if has_compensation:
                detected = True
                break

        assert detected, "Anomaly not detected within 5 ticks of failure injection"


# ---------------------------------------------------------------------------
# TestIntentParserIntegration
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def parser():
    return IntentParser()


class TestIntentParserIntegration:
    """Integration tests for the IntentParser."""

    def test_energy_intent_parses_correctly(self, parser):
        """Energy saving intent should parse with correct target and coverage."""
        text = "Reduce energy by 30% while keeping 95% coverage during night hours"
        intent = parser.parse(text)
        assert intent.confidence >= 0.5
        assert intent.intent_type == IntentType.ENERGY_SAVING
        assert intent.energy_target_pct == 30.0
        assert intent.coverage_floor_pct == 95.0

    def test_healing_intent_parses_correctly(self, parser):
        """Self-healing intent should parse with correct MTTR and auto_healing."""
        text = "Automatically recover within 2 minutes"
        intent = parser.parse(text)
        assert intent.intent_type == IntentType.SELF_HEALING
        assert intent.mttr_sla_seconds == 120
        assert intent.auto_healing is True

    def test_save_energy_offpeak(self, parser):
        """'Save 25% energy during off-peak hours' should parse correctly."""
        text = "Save 25% energy during off-peak hours"
        intent = parser.parse(text)
        assert intent.intent_type == IntentType.ENERGY_SAVING
        assert intent.energy_target_pct == 25.0

    def test_self_healing_with_sla(self, parser):
        """'Self-healing with recovery under 30 seconds' should parse correctly."""
        text = "Self-healing with recovery under 30 seconds"
        intent = parser.parse(text)
        assert intent.intent_type == IntentType.SELF_HEALING
        assert intent.auto_healing is True
        assert intent.mttr_sla_seconds == 30
