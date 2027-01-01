"""Training script for the Self-Healing Agent (Isolation Forest).

Generates normal operating data from the network simulator (no failures),
fits an Isolation Forest to learn the normal KPI envelope, then evaluates
detection performance on synthetic failure data.

Usage:
    python training/train_healing.py --config config/network_config.yaml
    python training/train_healing.py --config config/network_config.yaml --n-normal 500 --n-failure 200
    python training/train_healing.py --seed 123
"""

import argparse
import csv
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from agents.self_healing_agent import SelfHealingAgent
from simulator.network_simulator import CellState, NetworkState, NetworkSimulator
from simulator.failure_generator import FailureGenerator
from simulator.traffic_model import TrafficModel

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
        "scikit-learn not installed. Install with: pip install scikit-learn"
    )


def generate_normal_data(
    simulator: NetworkSimulator,
    n_ticks: int = 500,
) -> List[NetworkState]:
    """Run the simulator with no failures to collect normal KPI states.

    Args:
        simulator: Configured NetworkSimulator instance (no failure schedule).
        n_ticks: Number of ticks to simulate.

    Returns:
        List of NetworkState snapshots representing normal operation.
    """
    simulator.reset()
    states: List[NetworkState] = []

    for _ in range(n_ticks):
        state = simulator.step(actions={})
        states.append(state)

    logger.info("Generated %d normal-state snapshots", len(states))
    return states


def generate_failure_data(
    simulator: NetworkSimulator,
    failure_gen: FailureGenerator,
    n_ticks: int = 200,
) -> tuple[List[NetworkState], Dict[int, List[int]]]:
    """Run the simulator with injected failures to collect failure KPI states.

    Args:
        simulator: Configured NetworkSimulator (with failure_schedule).
        failure_gen: FailureGenerator for reference (not directly used).
        n_ticks: Number of ticks to simulate.

    Returns:
        Tuple of (list of NetworkState, dict of tick -> list of failed cell_ids).
    """
    simulator.reset()
    states: List[NetworkState] = []
    ground_truth: Dict[int, List[int]] = {}

    for tick in range(1, n_ticks + 1):
        # Simulator already handles failures through its internal failure_schedule
        state = simulator.step(actions={})
        states.append(state)

        failed_cells = [cid for cid, cs in state.cells.items() if cs.is_failed]
        if failed_cells:
            ground_truth[tick] = failed_cells

    logger.info(
        "Generated %d failure-state snapshots, %d ticks with failures",
        len(states),
        len(ground_truth),
    )
    return states, ground_truth


def evaluate_detection(
    agent: SelfHealingAgent,
    failure_states: List[NetworkState],
    ground_truth_failures: Dict[int, List[int]],
) -> dict:
    """Compare the agent with the ground truth, tick by tick.

    Each gNB is counted at each tick. The first two ticks of a failure can
    never be detected, because three checks in a row are required.
    The rates per failure are measured by benchmark/run_benchmark.py.

    Args:
        agent: Trained SelfHealingAgent with fitted Isolation Forest.
        failure_states: List of NetworkState with injected failures.
        ground_truth_failures: Dict mapping tick -> list of failed cell_ids.
    """
    failed_ticks = detected_ticks = 0
    healthy_ticks = false_alarms = 0

    for tick, state in enumerate(failure_states, start=1):
        failed = set(ground_truth_failures.get(tick, []))
        agent.decide(state)
        declared = set(agent._active_recoveries)

        failed_ticks += len(failed)
        detected_ticks += len(failed & declared)
        healthy_ticks += len(state.cells) - len(failed)
        false_alarms += len(declared - failed)

    return {
        "failed_gnb_ticks": failed_ticks,
        "detected_gnb_ticks": detected_ticks,
        "healthy_gnb_ticks": healthy_ticks,
        "false_alarm_gnb_ticks": false_alarms,
        "detected_time_share": detected_ticks / max(failed_ticks, 1),
        "false_alarm_rate": false_alarms / max(healthy_ticks, 1),
        "outages_detected": agent.failures_declared,
    }


def print_evaluation_report(metrics: dict) -> None:
    """Print an ASCII-formatted evaluation report table."""
    width = 60
    print("\n" + "=" * width)
    print("SELF-HEALING AGENT — EVALUATION REPORT")
    print("=" * width)
    print(f"  {'Metric':<30s}  {'Value':>20s}")
    print("-" * width)
    for name, value in metrics.items():
        text = f"{value:.4f}" if isinstance(value, float) else str(value)
        print(f"  {name:<30s}  {text:>20s}")
    print("=" * width)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Self-Healing Agent")
    parser.add_argument(
        "--config",
        type=str,
        default=str(_project_root / "config" / "network_config.yaml"),
        help="Path to network_config.yaml",
    )
    parser.add_argument(
        "--n-normal",
        type=int,
        default=8640,
        help="Number of failure-free ticks to generate (8640 = one day)",
    )
    parser.add_argument(
        "--n-failure",
        type=int,
        default=8640,
        help="Number of ticks with failures, for the evaluation",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    args = parser.parse_args()

    if not _HAS_SKLEARN:
        print("ERROR: scikit-learn is required but not installed.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Load configuration
    # ------------------------------------------------------------------
    config_path = Path(args.config)
    
    # If a directory is provided, use the default network_config.yaml
    if config_path.is_dir():
        config_path = config_path / "network_config.yaml"
    
    if not config_path.exists():
        print(f"Config not found: {config_path}")
        sys.exit(1)

    with open(config_path) as f:
        network_config = yaml.safe_load(f)

    agent_config_path = config_path.parent / "agent_config.yaml"
    if agent_config_path.exists():
        with open(agent_config_path) as f:
            agent_cfg = yaml.safe_load(f)
    else:
        agent_cfg = {}

    config = {**network_config, **agent_cfg}

    np.random.seed(args.seed)

    # ------------------------------------------------------------------
    # Generate normal data
    # ------------------------------------------------------------------
    print(f"\nGenerating {args.n_normal} normal-state ticks...")
    normal_sim = NetworkSimulator(config, TrafficModel(config, seed=args.seed), seed=args.seed)
    normal_states = generate_normal_data(normal_sim, n_ticks=args.n_normal)

    # ------------------------------------------------------------------
    # Create and fit agent
    # ------------------------------------------------------------------
    agent = SelfHealingAgent(config)
    print("Fitting Isolation Forest on normal data...")
    start_time = time.time()
    agent.fit(normal_states)
    fit_time = time.time() - start_time
    print(f"Isolation Forest fitted in {fit_time:.2f}s")

    # ------------------------------------------------------------------
    # Generate failure data
    # ------------------------------------------------------------------
    print(f"\nGenerating {args.n_failure} failure-state ticks...")
    
    failure_gen = FailureGenerator(config, seed=args.seed + 1000)
    failure_schedule = failure_gen.generate_schedule(total_ticks=args.n_failure)
    print(f"  Generated {len(failure_schedule)} failure events")

    failure_sim = NetworkSimulator(
        config,
        TrafficModel(config, seed=args.seed + 1000),
        failure_schedule=failure_schedule,
        seed=args.seed + 1000,
    )

    failure_states, ground_truth = generate_failure_data(
        failure_sim, failure_gen, n_ticks=args.n_failure
    )
    
    print(f"  Failure data: {len(failure_states)} states, {len(ground_truth)} ticks with failures")

    # ------------------------------------------------------------------
    # Evaluate detection
    # ------------------------------------------------------------------
    print("\nEvaluating detection performance...")
    metrics = evaluate_detection(agent, failure_states, ground_truth)
    print_evaluation_report(metrics)

    # ------------------------------------------------------------------
    # Save model
    # ------------------------------------------------------------------
    models_dir = _project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "healing_agent"
    agent.save(str(model_path))
    print(f"\nModel saved to {models_dir / 'healing_agent'}")

    # ------------------------------------------------------------------
    # Save training log CSV
    # ------------------------------------------------------------------
    results_dir = _project_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "training_log_healing.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "metric",
            "value",
        ])
        for key, value in metrics.items():
            writer.writerow([key, value])
        writer.writerow(["fit_time_seconds", fit_time])
        writer.writerow(["n_normal_ticks", args.n_normal])
        writer.writerow(["n_failure_ticks", args.n_failure])
        writer.writerow(["seed", args.seed])

    print(f"Training log saved to {csv_path}")
    print("\nSelf-healing agent training complete.")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    main()
