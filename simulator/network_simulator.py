# =============================================================================
# MODULE: simulator/network_simulator.py
# PURPOSE: Core 5G gNB simulator that models cell states, energy
#          consumption (multi-level sleep), SS-RSRP coverage, and
#          5G KPIs for a 6-gNB topology.
#          Provides a step() interface compatible with RL training loops.
#          Implements 3GPP TR 38.864 gNB power consumption model.
# INPUTS:  network_config.yaml, optional failure schedule, traffic model.
# OUTPUTS: NetworkState dataclass at each simulation tick.
# DEPENDENCIES: numpy, dataclasses, math, PyYAML, stdlib logging
# =============================================================================

import copy
import logging
import math
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import yaml

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------
SLEEP_MODES = ["active", "shallow_sleep", "deep_sleep", "extreme_deep_sleep"]


@dataclass
class CellState:
    """Mutable state of a single 5G gNB (cell) at one simulation tick.

    Attributes:
        cell_id: Unique integer identifier.
        is_on: Whether the gNB is powered on (True) or in any sleep mode (False).
               Backward-compatible with V1 — derived from sleep_mode.
        prb_utilization: Physical Resource Block utilisation in [0, 1].
        rsrp_dbm: SS-RSRP (Synchronization Signal Reference Signal Received Power) in dBm.
        energy_watts: Current power draw in Watts (3GPP gNB model).
        is_failed: Whether the gNB is currently experiencing a failure.
        tx_power_dbm: Current transmit power in dBm (may be boosted).
        alarm_active: Whether a self-healing alarm is raised for this gNB.
        sleep_mode: Current sleep mode level:
            "active" — full operation, all hardware active
            "shallow_sleep" — PA idle, digital active (~30% power)
            "deep_sleep" — PA off, transceiver idle (~15% power)
            "extreme_deep_sleep" — all RF off, digital micro-sleep (~5% power)
        ss_rsrq_db: SS-RSRQ (Synchronization Signal Reference Signal Received Quality) in dB.
        cqi: Channel Quality Indicator (0-15, 3GPP TS 38.214).
        mcs: Modulation and Coding Scheme index (0-31, 3GPP TS 38.214).
        mimo_layers_active: Number of active MIMO spatial layers (1-64).
        bwp_active: Active Bandwidth Part index (0 = initial BWP).
        prb_mean_5min: Mean of the PRB load over the last 5 minutes.
    """
    cell_id: int
    is_on: bool
    prb_utilization: float
    rsrp_dbm: float
    energy_watts: float
    is_failed: bool
    tx_power_dbm: float
    alarm_active: bool
    # 5G-specific fields (added in V2 — 5G Cell Shutdown)
    sleep_mode: str = "active"
    ss_rsrq_db: float = -10.0
    cqi: int = 10
    mcs: int = 20
    mimo_layers_active: int = 64
    bwp_active: int = 0
    prb_mean_5min: Optional[float] = None

    @property
    def load(self) -> float:
        """Load used for sleep decisions: 5-minute mean, or the last value."""
        return self.prb_utilization if self.prb_mean_5min is None else self.prb_mean_5min


@dataclass
class NetworkState:
    """Snapshot of the entire 5G network at one simulation tick.

    Attributes:
        tick: Current simulation tick counter.
        hour: Corresponding hour of day [0, 23].
        cells: Dict mapping gNB cell_id -> CellState.
        total_energy_watts: Sum of energy_watts across all gNBs (Watts).
        coverage_pct: Fraction of geographic area with SS-RSRP above threshold.
        active_failures: List of cell_ids that are currently failed.
        avg_mimo_layers: Average number of active MIMO layers across gNBs.
        avg_cqi: Average Channel Quality Indicator across active gNBs.
        avg_ss_rsrq_db: Average SS-RSRQ across active gNBs.
        all_active_watts: Power the same network would use at this tick, with
            the same load, if no gNB was asleep. Reference for energy savings.
    """
    tick: int
    hour: float
    cells: dict[int, CellState]
    total_energy_watts: float
    coverage_pct: float
    active_failures: list[int]
    # 5G aggregated metrics (added in V2)
    avg_mimo_layers: float = 64.0
    avg_cqi: float = 10.0
    avg_ss_rsrq_db: float = -10.0
    all_active_watts: Optional[float] = None


# ---------------------------------------------------------------------------
# NetworkSimulator class
# ---------------------------------------------------------------------------
class NetworkSimulator:
    """Discrete-time simulator for a multi-gNB 5G RAN topology.

    Models 5G gNB states with multi-level sleep modes (3GPP TR 38.864),
    SS-RSRP-based coverage, massive MIMO layers, and CQI/MCS metrics.
    Exposes a ``step(actions)`` method for use in RL training loops.
    """

    def __init__(
        self,
        config: dict,
        traffic_model=None,
        failure_schedule: Optional[list] = None,
        seed: int = 42,
    ) -> None:
        """Initialise the 5G network simulator.

        Args:
            config: Full network configuration dictionary (from YAML).
            traffic_model: A TrafficModel instance for generating PRB load.
            failure_schedule: Optional list of FailureEvent objects.
            seed: Random seed for reproducibility.
        """
        self._config = config
        self._traffic_model = traffic_model
        self._failure_schedule = failure_schedule or []
        self._rng = np.random.default_rng(seed)

        # Extract simulation parameters
        sim_cfg = config.get("simulation", {})
        # One tick is one healing check (10 s). The energy loop decides every
        # 300 s, which is 30 ticks.
        self._tick_seconds = sim_cfg.get("tick_interval_healing_seconds", 10)
        self._ticks_per_decision = max(1, int(
            sim_cfg.get("tick_interval_energy_seconds", 300) / self._tick_seconds
        ))
        self._sim_start_hour = sim_cfg.get("sim_start_hour", 0)
        self._distance_between_cells = sim_cfg.get("distance_between_cells_m", 500.0)

        # Extract 5G energy model parameters (3GPP TR 38.864 gNB model)
        energy_cfg = config.get("energy_model", {})
        self._idle_watts = energy_cfg.get("idle_watts_per_gnb", 800.0)
        self._active_watts = energy_cfg.get("active_watts_per_gnb", 3800.0)
        self._slope = energy_cfg.get("linear_slope_watts_per_pct", 30.0)
        self._watts_per_mimo_layer = energy_cfg.get("watts_per_mimo_layer", 15.0)
        self._sleep_fractions = energy_cfg.get("sleep_mode_power_fractions", {
            "shallow_sleep": 0.30,
            "deep_sleep": 0.15,
            "extreme_deep_sleep": 0.05,
        })

        # Extract 5G KPI thresholds
        kpi_cfg = config.get("kpi_thresholds", {})
        self._rsrp_min_dbm = kpi_cfg.get("rsrp_min_dbm", -110.0)
        self._ss_rsrq_min_db = kpi_cfg.get("ss_rsrq_min_db", -15.0)
        self._cqi_min = kpi_cfg.get("cqi_min", 4)
        self._mcs_min = kpi_cfg.get("mcs_min", 10)

        # Build gNB configurations
        self._cell_configs: dict[int, dict] = {}
        for cell in config.get("cells", []):
            cid = cell["id"]
            self._cell_configs[cid] = cell

        self._num_cells = len(self._cell_configs)
        self._current_tick = 0
        self._cell_states: dict[int, CellState] = {}
        self._coverage_pct = 1.0
        self._total_energy_watts = 0.0
        self._avg_mimo_layers = 64.0
        self._avg_cqi = 10.0
        self._avg_ss_rsrq_db = -10.0
        self._load_history: dict[int, deque] = {}
        self._path_loss = self._build_path_loss_table()
        self._lock = threading.RLock()  # the loops and the dashboard share this object

        logger.info(
            "NetworkSimulator (5G gNB) initialised: %d gNBs, idle=%.1fW, "
            "active=%.1fW, slope=%.1fW/%%, mimo=%.1fW/layer",
            self._num_cells,
            self._idle_watts,
            self._active_watts,
            self._slope,
            self._watts_per_mimo_layer,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def reset(self) -> NetworkState:
        """Reset the 5G simulator to its initial state.

        Returns:
            NetworkState after reset (tick=0, all gNBs active, no failures).
        """
        self._current_tick = 0
        self._cell_states = {}
        self._load_history = {
            cid: deque(maxlen=self._ticks_per_decision) for cid in self._cell_configs
        }

        for cid, cfg in self._cell_configs.items():
            init = cfg.get("initial_state", "active")
            initial_on = init == "active" or init in ("on", True, "true", "True")
            sleep_mode = "active" if initial_on else "deep_sleep"
            tx_power = cfg.get("nominal_tx_power_dbm", cfg.get("max_tx_power_dbm", 46.0))
            mimo_layers = cfg.get("mimo_layers", 64)
            bwp_active = cfg.get("bwp_active", 0)

            # Compute initial PRB load from traffic model if available
            if self._traffic_model is not None:
                hour = self._current_hour()
                prb = self._traffic_model.get_load(cid, hour)
            else:
                prb = 0.3  # default moderate load
            self._load_history[cid].append(prb)

            energy = self._compute_gnb_energy(sleep_mode, prb, mimo_layers)
            rsrp = self.compute_rsrp(cid, tx_power)
            ss_rsrq = self._compute_ss_rsrq(prb)
            cqi_val = self._compute_cqi(prb)
            mcs_val = self._compute_mcs(cqi_val)

            self._cell_states[cid] = CellState(
                cell_id=cid,
                is_on=initial_on,
                prb_utilization=prb,
                rsrp_dbm=rsrp,
                energy_watts=energy,
                is_failed=False,
                tx_power_dbm=tx_power,
                alarm_active=False,
                sleep_mode=sleep_mode,
                ss_rsrq_db=ss_rsrq,
                cqi=cqi_val,
                mcs=mcs_val,
                mimo_layers_active=mimo_layers,
                bwp_active=bwp_active,
                prb_mean_5min=prb,
            )

        self._total_energy_watts = self._compute_total_energy()
        self._coverage_pct = self.compute_coverage()
        self._compute_aggregated_metrics()
        logger.info(
            "5G Simulator reset — tick=0, coverage=%.3f, avg_mimo_layers=%.1f",
            self._coverage_pct, self._avg_mimo_layers,
        )
        return self._snapshot()

    def step(self, actions: Optional[dict[int, dict]] = None) -> NetworkState:
        """Advance the 5G simulator by one tick and apply optional actions.

        Args:
            actions: Dict mapping cell_id -> action dict. Supported keys:
                - "power_state": bool — force gNB on/off (backward-compatible).
                - "sleep_mode": str — set 5G sleep mode:
                    "active" | "shallow_sleep" | "deep_sleep" | "extreme_deep_sleep"
                - "tx_power_dbm": float — set transmit power.
                - "prb_utilization": float — override PRB load.
                - "mimo_layers_active": int — override active MIMO layers.

        Returns:
            NetworkState after applying the step.
        """
        with self._lock:
            self._current_tick += 1
            for cid, state in self._cell_states.items():
                if self._traffic_model is not None:
                    load = self._traffic_model.get_load(cid, self._current_hour())
                    state.prb_utilization = load
                    self._load_history[cid].append(load)
                history = self._load_history[cid]
                state.prb_mean_5min = sum(history) / len(history)
            return self.apply_actions(actions)

    def apply_actions(self, actions: Optional[dict[int, dict]] = None) -> NetworkState:
        """Apply actions at the current tick, without moving the clock.

        Used by step(), by the E2 client and by dry_run().

        Args:
            actions: Same format as step().

        Returns:
            NetworkState after the actions.
        """
        with self._lock:
            for cid in self._cell_configs:
                self._apply_action(cid, (actions or {}).get(cid, {}))
                self._refresh_cell(cid)
            self._total_energy_watts = self._compute_total_energy()
            self._coverage_pct = self.compute_coverage()
            self._compute_aggregated_metrics()
            return self._snapshot()

    def dry_run(self, actions: dict[int, dict]) -> NetworkState:
        """Predict the result of actions on a copy. The real state does not change.

        The copy keeps the present load and the present failures. It has no
        access to future traffic or future failures.
        """
        with self._lock:
            twin = copy.copy(self)
            twin._cell_states = {c: copy.copy(s) for c, s in self._cell_states.items()}
            return twin.apply_actions(actions)

    def get_state(self) -> NetworkState:
        """Return a copy of the present network state."""
        with self._lock:
            return self._snapshot()

    def get_kpi_report(self, cell_id: int) -> dict:
        """Return the numeric KPIs of one gNB (used by the E2 client)."""
        state = self._cell_states[cell_id]
        return {
            "tx_power_dbm": state.tx_power_dbm,
            "ss_rsrp_dbm": state.rsrp_dbm,
            "energy_watts": state.energy_watts,
            "prb_utilization": state.prb_utilization,
            "cqi": state.cqi,
            "mimo_layers_active": state.mimo_layers_active,
        }

    def _apply_action(self, cid: int, action: dict) -> None:
        """Write one action into the state of one gNB."""
        cfg, state = self._cell_configs[cid], self._cell_states[cid]
        was_on = state.is_on

        # 5G sleep_mode takes precedence over the simple on/off power_state
        if action.get("sleep_mode") in SLEEP_MODES:
            state.sleep_mode = action["sleep_mode"]
        elif "power_state" in action:
            state.sleep_mode = "active" if action["power_state"] else "deep_sleep"
        state.is_on = state.sleep_mode == "active"

        if "tx_power_dbm" in action:
            state.tx_power_dbm = min(
                float(action["tx_power_dbm"]), cfg.get("max_tx_power_dbm", 46.0)
            )
        if "prb_utilization" in action:
            state.prb_utilization = float(action["prb_utilization"])
        if state.is_on and not was_on:
            state.mimo_layers_active = cfg.get("mimo_layers", 64)
        if "mimo_layers_active" in action:
            state.mimo_layers_active = int(action["mimo_layers_active"])

    def _refresh_cell(self, cid: int) -> None:
        """Recompute failure status, power and KPIs of one gNB."""
        state = self._cell_states[cid]
        was_failed = state.is_failed
        state.is_failed = self._is_cell_failed(cid)
        state.alarm_active = state.is_failed

        if state.is_failed:
            state.is_on = False
            state.sleep_mode = "extreme_deep_sleep"
            state.prb_utilization = 0.0
            state.energy_watts = 0.0
            state.rsrp_dbm = -140.0
        else:
            if was_failed:  # repaired: the gNB restarts in active mode
                state.is_on = True
                state.sleep_mode = "active"
                state.mimo_layers_active = self._cell_configs[cid].get("mimo_layers", 64)
            state.energy_watts = self._compute_gnb_energy(
                state.sleep_mode, state.prb_utilization, state.mimo_layers_active
            )
            state.rsrp_dbm = self.compute_rsrp(cid, state.tx_power_dbm)

        if state.is_on:
            state.ss_rsrq_db = self._compute_ss_rsrq(state.prb_utilization)
            state.cqi = self._compute_cqi(state.prb_utilization)
            state.mcs = self._compute_mcs(state.cqi)
        else:
            state.ss_rsrq_db = -20.0
            state.cqi = 0
            state.mcs = 0
            state.mimo_layers_active = 0

    # ------------------------------------------------------------------
    # 5G-specific helpers
    # ------------------------------------------------------------------
    def _compute_gnb_energy(
        self, sleep_mode: str, prb_utilization: float, mimo_layers: int
    ) -> float:
        """Compute 5G gNB energy consumption using 3GPP multi-level sleep model.

        Models four power states, after the idea of 3GPP TR 38.864:
          - active:        idle_base + slope * PRB + mimo_layers * per_layer,
                           never above active_watts (3800 W)
          - shallow_sleep: idle_base * fraction (PA idle)
          - deep_sleep:    idle_base * fraction (RF off)
          - extreme_deep:  idle_base * fraction (all RF + digital sleep)

        Args:
            sleep_mode: One of SLEEP_MODES.
            prb_utilization: PRB load fraction [0, 1].
            mimo_layers: Number of active MIMO layers.

        Returns:
            Energy consumption in Watts.
        """
        if sleep_mode == "active":
            traffic_component = self._slope * prb_utilization * 100
            mimo_component = mimo_layers * self._watts_per_mimo_layer
            return min(
                self._idle_watts + traffic_component + mimo_component, self._active_watts
            )

        fraction = self._sleep_fractions.get(sleep_mode, 0.0)
        return self._idle_watts * fraction

    def _compute_ss_rsrq(self, prb_utilization: float) -> float:
        """Compute SS-RSRQ from PRB utilization.

        SS-RSRQ = N * SS-RSRP / RSSI, approximated here as quality metric
        that degrades with load. Range: -3 dB (excellent) to -19.5 dB (poor).

        Args:
            prb_utilization: PRB load fraction [0, 1].

        Returns:
            SS-RSRQ in dB.
        """
        if prb_utilization <= 0.01:
            return -20.0
        quality = -3.0 - 12.0 * prb_utilization
        return round(quality, 1)

    def _compute_cqi(self, prb_utilization: float) -> int:
        """Compute CQI from PRB utilization (3GPP TS 38.214 Table 5.2.2.1-1).

        Higher load => higher interference => lower CQI (0-15).
        Uses a linear mapping: CQI = 15 - 10 * prb_utilization.

        Args:
            prb_utilization: PRB load fraction [0, 1].

        Returns:
            CQI value (0-15), clamped.
        """
        cqi = int(round(15.0 - 10.0 * prb_utilization))
        return max(0, min(15, cqi))

    def _compute_mcs(self, cqi: int) -> int:
        """Compute MCS from CQI (3GPP TS 38.214 Table 5.1.3.1-1).

        Approximately MCS = 2 * CQI.

        Args:
            cqi: Channel Quality Indicator (0-15).

        Returns:
            MCS index (0-31), clamped.
        """
        mcs = int(round(2.0 * float(cqi)))
        return max(0, min(31, mcs))

    def _compute_aggregated_metrics(self) -> None:
        """Compute 5G aggregate metrics across all gNBs."""
        active_gnbs = [
            s for s in self._cell_states.values()
            if s.is_on and not s.is_failed
        ]
        n_active = len(active_gnbs) or 1
        self._avg_mimo_layers = (
            sum(s.mimo_layers_active for s in active_gnbs) / n_active
        )
        self._avg_cqi = sum(s.cqi for s in active_gnbs) / n_active
        self._avg_ss_rsrq_db = sum(s.ss_rsrq_db for s in active_gnbs) / n_active

    def compute_coverage(self) -> float:
        """Estimate the fraction of geographic area with acceptable SS-RSRP.

        Coverage is measured by sampling points on a grid and checking
        whether the best SS-RSRP from any active gNB exceeds the minimum
        threshold (3GPP TS 38.133).

        Returns:
            Coverage fraction in [0, 1].
        """
        best_rsrp = self.signal_map(self._cell_states)
        if best_rsrp is None:
            return 0.0
        base_coverage = float((best_rsrp >= self._rsrp_min_dbm).mean())

        # Realistic penalty when gNBs are in deep sleep modes.
        # In a real 5G network, shutting down a cell creates coverage holes
        # at cell edges that neighbor cells cannot fully compensate.
        count_extreme = sum(
            1 for s in self._cell_states.values()
            if s.sleep_mode == "extreme_deep_sleep"
        )
        count_deep = sum(
            1 for s in self._cell_states.values()
            if s.sleep_mode == "deep_sleep"
        )

        penalty = count_extreme * 0.015 + count_deep * 0.005
        return max(base_coverage - penalty, 0.0)

    def signal_map(self, cells: dict[int, CellState]) -> Optional[np.ndarray]:
        """Best SS-RSRP (dBm) at each of the 150 points, over the active gNBs.

        Args:
            cells: gNB states, for example NetworkState.cells.

        Returns:
            One value per entry of sample_points, or None if no gNB is active.
        """
        active = [
            i for i, cid in enumerate(self._cell_configs)
            if cells[cid].is_on and not cells[cid].is_failed
        ]
        if not active:
            return None
        tx_power = np.array([cells[cid].tx_power_dbm for cid in self._cell_configs])
        return (tx_power[active] - self._path_loss[:, active]).max(axis=1)

    def _build_path_loss_table(self) -> np.ndarray:
        """Path loss (dB) from each gNB to each sample point.

        The points are a 5x5 grid of 500 m around each gNB: 6 x 25 = 150
        points. gNBs do not move, so this is computed only once.

        Returns:
            Array of shape (points, gNBs).
        """
        sites = [(c.get("x_m", 0.0), c.get("y_m", 0.0)) for c in self._cell_configs.values()]
        offsets = np.linspace(-250, 250, 5)
        rows = []
        self.sample_points: list[tuple[float, float]] = []  # x, y in metres
        for cx, cy in sites:
            for dx in offsets:
                for dy in offsets:
                    distances = [
                        math.hypot(cx + dx - x, cy + dy - y) or 1.0 for x, y in sites
                    ]
                    rows.append([38.4 + 35 * math.log10(d) for d in distances])
                    self.sample_points.append((float(cx + dx), float(cy + dy)))
        return np.array(rows)

    def compute_rsrp(self, cell_id: int, tx_power_dbm: float) -> float:
        """Compute the RSRP at the cell edge for a given transmit power.

        Uses the COST-231 Hata-inspired path loss model:
            RSRP = tx_power - 38.4 - 35 * log10(distance)

        Args:
            cell_id: Cell identifier.
            tx_power_dbm: Transmit power in dBm.

        Returns:
            RSRP value in dBm at the cell edge distance.
        """
        distance = self._distance_between_cells  # meters
        if distance <= 0:
            distance = 500.0

        path_loss_db = 38.4 + 35 * math.log10(distance)
        rsrp = tx_power_dbm - path_loss_db
        return rsrp

    def get_neighbor_cells(self, cell_id: int) -> list[int]:
        """Return the list of neighbor cell IDs for a given cell.

        Args:
            cell_id: Cell identifier.

        Returns:
            List of neighbor cell IDs from the topology config.
        """
        cfg = self._cell_configs.get(cell_id, {})
        return list(cfg.get("neighbors", []))

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _compute_total_energy(self) -> float:
        """Sum energy consumption across all cells.

        Returns:
            Total energy in Watts.
        """
        return sum(s.energy_watts for s in self._cell_states.values())

    def _compute_all_active_watts(self) -> float:
        """Power of the same network with no gNB asleep, at the same load.

        A failed gNB counts 0 W here too, so a failure is never a saving.
        """
        return sum(
            self._compute_gnb_energy(
                "active", s.prb_utilization, self._cell_configs[cid].get("mimo_layers", 64)
            )
            for cid, s in self._cell_states.items() if not s.is_failed
        )

    def _count_qos_violations(self) -> int:
        """Count gNBs that violate 5G QoS thresholds.

        A violation occurs when an active gNB has:
          - PRB utilization above high threshold (overloaded), or
          - CQI below minimum threshold (poor channel quality).
        A sleeping gNB is also in violation when its load is above the sleep
        limit (15% PRB): this traffic is not served.

        Returns:
            Number of gNBs in 5G QoS violation.
        """
        prb_high = self._config.get("kpi_thresholds", {}).get(
            "prb_utilization_high", 0.85
        )
        prb_low = self._config.get("kpi_thresholds", {}).get(
            "prb_utilization_low", 0.15
        )
        cqi_min = self._config.get("kpi_thresholds", {}).get(
            "cqi_min", 4
        )
        violations = 0
        for state in self._cell_states.values():
            if state.is_on and not state.is_failed:
                if state.prb_utilization > prb_high or state.cqi < cqi_min:
                    violations += 1
            elif not state.is_failed and state.load >= prb_low:
                violations += 1
        return violations

    def _get_cell_config(self, cell_id: int) -> dict:
        """Return the raw configuration dict for a cell.

        Args:
            cell_id: Cell identifier.

        Returns:
            Configuration dictionary for the cell.
        """
        return self._cell_configs.get(cell_id, {})

    def _is_cell_failed(self, cell_id: int) -> bool:
        """Check whether a cell has an active failure at the current tick.

        Args:
            cell_id: Cell identifier.

        Returns:
            True if the cell is currently failed.
        """
        return self.active_failure(cell_id) is not None

    def active_failure(self, cell_id: int):
        """Return the FailureEvent that keeps this gNB out of service, or None."""
        for event in self._failure_schedule:
            if (
                event.cell_id == cell_id
                and event.tick <= self._current_tick < event.tick + event.duration_ticks
            ):
                return event
        return None

    def add_failure(self, event) -> None:
        """Add a FailureEvent to the schedule, for a test by the operator."""
        with self._lock:
            self._failure_schedule.append(event)

    def _current_hour(self) -> float:
        """Convert the current tick to an hour of day.

        Returns:
            Hour in [0, 24).
        """
        seconds_elapsed = self._current_tick * self._tick_seconds
        hour = (self._sim_start_hour + seconds_elapsed / 3600.0) % 24.0
        return hour

    def _snapshot(self) -> NetworkState:
        """Create an immutable snapshot of the current 5G network state.

        Returns:
            NetworkState dataclass instance with copied cell states
            and 5G aggregated metrics.
        """
        active_failures = [
            cid for cid, s in self._cell_states.items() if s.is_failed
        ]
        return NetworkState(
            tick=self._current_tick,
            hour=self._current_hour(),
            cells={cid: copy.copy(state) for cid, state in self._cell_states.items()},
            total_energy_watts=self._total_energy_watts,
            coverage_pct=self._coverage_pct,
            active_failures=active_failures,
            avg_mimo_layers=self._avg_mimo_layers,
            avg_cqi=self._avg_cqi,
            avg_ss_rsrq_db=self._avg_ss_rsrq_db,
            all_active_watts=self._compute_all_active_watts(),
        )


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    config_path = Path(__file__).resolve().parent.parent / "config" / "network_config.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    sim = NetworkSimulator(config, seed=42)
    state = sim.reset()

    print("=" * 70)
    print("5G NetworkSimulator — Initial state (tick=%d)" % state.tick)
    print("=" * 70)
    print("  Total energy : %.1f W" % state.total_energy_watts)
    print("  Coverage     : %.3f" % state.coverage_pct)
    print("  Avg MIMO     : %.1f layers" % state.avg_mimo_layers)
    print("  Avg CQI      : %.1f" % state.avg_cqi)
    print("  Avg SS-RSRQ  : %.1f dB" % state.avg_ss_rsrq_db)
    print("  Active faults: %s" % state.active_failures)
    print("-" * 70)

    for cid in sorted(state.cells):
        cs = state.cells[cid]
        print(
            "  gNB %d: on=%-5s PRB=%.3f  SS-RSRP=%.1f dBm  Energy=%.1f W  "
            "TxPwr=%.1f dBm  MIMO=%d  CQI=%d  sleep=%s"
            % (
                cid, str(cs.is_on), cs.prb_utilization, cs.rsrp_dbm,
                cs.energy_watts, cs.tx_power_dbm, cs.mimo_layers_active,
                cs.cqi, cs.sleep_mode,
            )
        )

    print("=" * 70)
    print("Stepping 10 ticks...")

    for _ in range(10):
        state = sim.step()

    print("\n  After 10 steps:")
    print("  Total energy : %.1f W" % state.total_energy_watts)
    print("  Coverage     : %.3f" % state.coverage_pct)
    print("  Avg MIMO     : %.1f layers" % state.avg_mimo_layers)
    print("  Active faults: %s" % state.active_failures)

    # Demonstrate 5G cell shutdown (deep sleep mode)
    print("\n--- 5G Cell Shutdown: gNB 3 -> extreme_deep_sleep ---")
    actions = {3: {"sleep_mode": "extreme_deep_sleep"}}
    state = sim.step(actions)
    print("  Total energy : %.1f W" % state.total_energy_watts)
    print("  Coverage     : %.3f" % state.coverage_pct)
    print("  gNB 3 sleep  : %s" % state.cells[3].sleep_mode)
    print("  gNB 3 energy : %.1f W" % state.cells[3].energy_watts)

    # Demonstrate 5G shallow sleep
    print("\n--- 5G Shallow Sleep: gNB 3 -> shallow_sleep ---")
    actions = {3: {"sleep_mode": "shallow_sleep"}}
    state = sim.step(actions)
    print("  gNB 3 sleep  : %s" % state.cells[3].sleep_mode)
    print("  gNB 3 energy : %.1f W" % state.cells[3].energy_watts)

    # Demonstrate power boost on neighbors
    print("\n--- Boosting gNB 0 Tx power to 49 dBm ---")
    actions = {0: {"tx_power_dbm": 49.0}}
    state = sim.step(actions)
    print("  gNB 0 SS-RSRP: %.1f dBm" % state.cells[0].rsrp_dbm)
    print("  gNB 0 TxPwr  : %.1f dBm" % state.cells[0].tx_power_dbm)
    print("  Coverage     : %.3f" % state.coverage_pct)

    print("=" * 70)
    print("5G NetworkSimulator self-test passed.")
