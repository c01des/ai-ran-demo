# =============================================================================
# MODULE: simulator/traffic_model.py
# PURPOSE: Generates realistic cell-level traffic load profiles using a
#          sinusoidal diurnal pattern: low load at night (about 10%),
#          business-hours load of 45-55% with the maximum at 14:00.
# INPUTS:  network_config.yaml (cell list), seed for reproducibility.
# OUTPUTS: PRB utilisation in [0, 1] for any (cell_id, hour) pair.
# DEPENDENCIES: numpy, PyYAML, stdlib logging
# =============================================================================

import logging
import math
from pathlib import Path

import numpy as np
import yaml

logger = logging.getLogger(__name__)

NIGHT_LOAD = 0.10      # 22:00-06:00
DAY_LOAD = 0.45        # at 08:00 and 20:00
MIDDAY_EXTRA = 0.10    # added at 14:00
NOISE_STD = 0.05


def mean_load(hour: float) -> float:
    """Return the load curve without noise for an hour in [0, 24)."""
    if 8 <= hour <= 20:
        return DAY_LOAD + MIDDAY_EXTRA * math.sin(math.pi * (hour - 8) / 12)
    if hour >= 22 or hour <= 6:
        return NIGHT_LOAD
    # Two-hour transitions: 06:00-08:00 rises, 20:00-22:00 falls
    progress = (hour - 6) / 2 if hour < 8 else (22 - hour) / 2
    return NIGHT_LOAD + (DAY_LOAD - NIGHT_LOAD) * (1 - math.cos(math.pi * progress)) / 2


class TrafficModel:
    """Generate per-cell traffic load profiles over a 24-hour cycle.

    Report section 4.2: 40-60% between 08:00 and 20:00, 5-15% between
    22:00 and 06:00, with Gaussian noise of standard deviation 0.05.
    """

    def __init__(self, config: dict, seed: int = 42) -> None:
        """Initialise the traffic model.

        Args:
            config: Full network configuration dictionary (loaded from YAML).
            seed: Random seed for reproducible noise generation.
        """
        self._config = config
        self._rng = np.random.default_rng(seed)
        self._num_cells = len(config.get("cells", []))
        logger.info(
            "TrafficModel initialised for %d cells (seed=%d)",
            self._num_cells,
            seed,
        )

    def get_load(self, cell_id: int, hour: float, weekend: bool = False) -> float:
        """Return the PRB utilisation for a single cell at a given hour.

        Args:
            cell_id: Integer cell identifier (all gNBs share the same curve).
            hour: Hour of day in [0, 24).
            weekend: If True, scale the result by 0.80 (lower weekend traffic).

        Returns:
            PRB utilisation clipped to [0, 1].
        """
        load = mean_load(hour % 24)
        if weekend:
            load *= 0.80
        load += self._rng.normal(0, NOISE_STD)
        return float(min(max(load, 0.0), 1.0))

    def get_load_profile(self, cell_id: int) -> list[float]:
        """Return a full 24-hour load profile (one value per hour).

        Args:
            cell_id: Integer cell identifier.

        Returns:
            List of 24 floats representing hourly PRB utilisation.
        """
        return [self.get_load(cell_id, float(hour)) for hour in range(24)]


# ---------------------------------------------------------------------------
# Standalone test — prints an ASCII bar chart of the 24-hour load profile
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    config_path = Path(__file__).resolve().parent.parent / "config" / "network_config.yaml"
    with open(config_path) as f:
        config = yaml.safe_load(f)

    model = TrafficModel(config, seed=42)

    print("=" * 60)
    print("24-hour traffic load profile — Cell 0 (weekday)")
    print("=" * 60)

    profile = model.get_load_profile(cell_id=0)

    for hour, load in enumerate(profile):
        bar_len = int(round(load * 50))
        bar = "#" * bar_len
        print(f"  {hour:02d}:00 | {bar:<50s} {load:.3f}")

    print("=" * 60)
    print(f"  Min: {min(profile):.3f}   Max: {max(profile):.3f}   "
          f"Avg: {sum(profile) / len(profile):.3f}")
