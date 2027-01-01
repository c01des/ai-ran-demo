"""Training script for the Energy Saving Agent (PPO).

Trains a Proximal Policy Optimization (PPO) agent to decide which RAN
cells to power down in order to maximise energy savings while maintaining
coverage and QoS thresholds.  One episode is one simulated day: 288 energy
decisions of 5 minutes.

Usage:
    python training/train_energy.py --config config/network_config.yaml --episodes 500
    python training/train_energy.py --config config/network_config.yaml --episodes 500 --resume models/energy_agent_final.zip
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import yaml

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from agents.energy_saving_agent import EnergySavingAgent
from simulator.simulator_env import RANEnv

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Optional stable-baselines3 imports
# ---------------------------------------------------------------------------
try:
    from stable_baselines3.common.monitor import Monitor

    _HAS_SB3 = True
except ImportError:
    _HAS_SB3 = False
    Monitor = None
    logger.warning(
        "stable_baselines3 not installed. Install with: "
        "pip install stable-baselines3"
    )


def build_env(config: dict, seed: int = 42):
    """Build and wrap a RANEnv with Monitor."""
    env = RANEnv(config=config, seed=seed)
    if Monitor is not None:
        env = Monitor(env)
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Energy Saving Agent (PPO)")
    parser.add_argument(
        "--config",
        type=str,
        default=str(_project_root / "config" / "network_config.yaml"),
        help="Path to network_config.yaml",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=500,
        help="Number of training episodes",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to a pre-trained .zip model to resume from",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    args = parser.parse_args()

    if not _HAS_SB3:
        print("ERROR: stable_baselines3 is required but not installed.")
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

    # ------------------------------------------------------------------
    # Build environment
    # ------------------------------------------------------------------
    train_env = build_env(config, seed=args.seed)

    # ------------------------------------------------------------------
    # Create or resume agent
    # ------------------------------------------------------------------
    agent = EnergySavingAgent(config, env=train_env)

    if args.resume is not None:
        resume_path = Path(args.resume)
        if not resume_path.exists() and not resume_path.with_suffix(".zip").exists():
            print(f"Resume model not found: {args.resume}")
            sys.exit(1)
        model_path = (
            str(resume_path)
            if resume_path.suffix == ".zip"
            else str(resume_path.with_suffix(".zip"))
        )
        agent.load(model_path)
        print(f"Resumed model from {model_path}")

    # ------------------------------------------------------------------
    # Compute total timesteps
    # ------------------------------------------------------------------
    sim_cfg = config["simulation"]
    steps_per_episode = int(
        sim_cfg["total_ticks"] * sim_cfg["tick_interval_healing_seconds"]
        / sim_cfg["tick_interval_energy_seconds"]
    )
    total_timesteps = args.episodes * steps_per_episode

    models_dir = _project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    print(f"\nStarting PPO training: {args.episodes} episodes, "
          f"{total_timesteps} total timesteps")
    print(f"Config: {config_path}")
    print(f"Seed: {args.seed}")
    print()

    start_time = time.time()
    agent.train(train_env, total_timesteps=total_timesteps)
    elapsed = time.time() - start_time

    # ------------------------------------------------------------------
    # Save final model
    # ------------------------------------------------------------------
    final_path = models_dir / "energy_agent_final"
    agent.save(str(final_path))
    print(f"\nFinal model saved to {final_path}.zip")
    print(f"Training time: {elapsed:.1f}s ({elapsed / 60:.1f} min)")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    main()
