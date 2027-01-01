# =============================================================================
# MODULE: simulator/failure_generator.py
# PURPOSE: Synthesise realistic cell failure events for stress-testing
#          the self-healing agent.  Failures arrive according to a Poisson
#          process (constant hazard rate) and are assigned a random type,
#          duration, and severity.
# INPUTS:  network_config.yaml (cell list), agent_config.yaml (healing
#          params), seed for reproducibility.
# OUTPUTS: A list of FailureEvent dicts and helper query methods.
# DEPENDENCIES: numpy, enum, dataclasses, PyYAML, stdlib logging
# =============================================================================

import logging
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Optional

import numpy as np
import yaml


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Failure type enumeration
# ---------------------------------------------------------------------------
class FailureType(Enum):
    """Categories of cell failure with different impact profiles."""
    HARDWARE = auto()         # radio unit / baseband card failure
    INTERFERENCE = auto()     # external interference source
    OVERLOAD = auto()         # traffic surge beyond capacity


# ---------------------------------------------------------------------------
# Failure event dataclass
# ---------------------------------------------------------------------------
@dataclass
class FailureEvent:
    """Immutable record of a single cell failure.

    Attributes:
        cell_id: Which cell failed.
        tick: Simulation tick at which the failure started.
        failure_type: Category from the FailureType enum.
        duration_ticks: How many ticks the failure persists.
        severity: Float in [0, 1] — 1.0 means total loss of service.
    """
    cell_id: int
    tick: int
    failure_type: FailureType
    duration_ticks: int
    severity: float


# ---------------------------------------------------------------------------
# FailureGenerator class
# ---------------------------------------------------------------------------
class FailureGenerator:
    """Generate and query failure schedules using a Poisson arrival process."""

    def __init__(self, config: dict, seed: int = 42) -> None:
        """Initialise the failure generator.

        Args:
            config: Full network configuration dictionary.
            seed: Random seed for reproducible failure generation.
        """
        self._config = config
        self._num_cells = len(config.get("cells", []))
        self._rng = np.random.default_rng(seed)
        # Poisson rate per tick, from the number of failures per day in the config
        tick_seconds = config.get("simulation", {}).get("tick_interval_healing_seconds", 10)
        failures_per_day = config.get("failure_model", {}).get("failures_per_day", 28.8)
        self._lambda_per_tick = failures_per_day * tick_seconds / 86400.0
        logger.info(
            "FailureGenerator initialised for %d cells (lambda=%.4f/tick, seed=%d)",
            self._num_cells,
            self._lambda_per_tick,
            seed,
        )

    def generate_schedule(self, total_ticks: int) -> list[FailureEvent]:
        """Generate a complete failure schedule for the simulation horizon.

        Failures arrive according to a Poisson process.  Each arrival is
        assigned a random cell, failure type, duration, and severity.

        Args:
            total_ticks: Number of simulation ticks to generate failures for.

        Returns:
            Sorted list of FailureEvent objects.
        """
        events: list[FailureEvent] = []

        # Generate inter-arrival times from exponential distribution
        t = 0.0
        while t < total_ticks:
            inter_arrival = self._rng.exponential(1.0 / self._lambda_per_tick)
            t += inter_arrival
            if t >= total_ticks:
                break

            tick = int(t)
            cell_id = int(self._rng.integers(0, self._num_cells))
            failure_type = self._rng.choice(list(FailureType))

            # Duration: log-normal distribution, clipped to [1, 72] ticks
            raw_duration = self._rng.lognormal(mean=2.0, sigma=0.8)
            duration = int(np.clip(raw_duration, 1, 72))

            # Severity: beta distribution skewed toward moderate failures
            severity = float(np.clip(self._rng.beta(2, 5), 0.0, 1.0))

            event = FailureEvent(
                cell_id=cell_id,
                tick=tick,
                failure_type=failure_type,
                duration_ticks=duration,
                severity=severity,
            )
            events.append(event)

        events.sort(key=lambda e: e.tick)
        logger.info(
            "Generated %d failure events over %d ticks",
            len(events),
            total_ticks,
        )
        return events

    def get_active_failures(
        self, current_tick: int, schedule: list[FailureEvent]
    ) -> list[FailureEvent]:
        """Return all failures that are active at a given tick.

        A failure is active if current_tick is within [event.tick,
        event.tick + event.duration_ticks).

        Args:
            current_tick: The simulation tick to query.
            schedule: Full list of FailureEvent objects.

        Returns:
            List of FailureEvent objects currently active.
        """
        active = [
            e
            for e in schedule
            if e.tick <= current_tick < e.tick + e.duration_ticks
        ]
        return active

    def is_cell_failed(
        self, cell_id: int, current_tick: int, schedule: list[FailureEvent]
    ) -> bool:
        """Check whether a specific cell is currently failed.

        Args:
            cell_id: Cell identifier to check.
            current_tick: The simulation tick to query.
            schedule: Full list of FailureEvent objects.

        Returns:
            True if the cell has an active failure at this tick.
        """
        return any(
            e.cell_id == cell_id
            and e.tick <= current_tick < e.tick + e.duration_ticks
            for e in schedule
        )

    def get_cell_failure_impact(
        self, cell_id: int, current_tick: int, schedule: list[FailureEvent]
    ) -> Optional[FailureEvent]:
        """Retrieve the active failure event for a cell, if any.

        Args:
            cell_id: Cell identifier to check.
            current_tick: The simulation tick to query.
            schedule: Full list of FailureEvent objects.

        Returns:
            The active FailureEvent, or None if the cell is healthy.
        """
        for event in schedule:
            if (
                event.cell_id == cell_id
                and event.tick <= current_tick < event.tick + event.duration_ticks
            ):
                return event
        return None


# ---------------------------------------------------------------------------
# Standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    config_path = Path(__file__).resolve().parent.parent / "config" / "network_config.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    generator = FailureGenerator(config, seed=42)
    schedule = generator.generate_schedule(total_ticks=288)

    print("=" * 70)
    print(f"Failure schedule — {len(schedule)} events over 288 ticks")
    print("=" * 70)

    for event in schedule:
        end_tick = event.tick + event.duration_ticks
        print(
            f"  Cell {event.cell_id} | tick {event.tick:>3d}-{end_tick:>3d} "
            f"| {event.failure_type.name:<14s} | severity={event.severity:.3f}"
        )

    print("=" * 70)

    # Query active failures at a few sample ticks
    for sample_tick in [0, 50, 100, 150, 200]:
        active = generator.get_active_failures(sample_tick, schedule)
        print(f"  Tick {sample_tick:>3d}: {len(active)} active failure(s)")
        for a in active:
            print(f"    -> Cell {a.cell_id} ({a.failure_type.name}, "
                  f"severity={a.severity:.3f})")
