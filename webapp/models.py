"""
The configuration and the two trained models, loaded once for all visitors.

Each visitor gets new agent objects, because an agent remembers what it saw.
Each visitor also gets a copy of the PPO network: Stable-Baselines3 keeps the last
answer inside the network object, so with one object for all, a visitor could
receive the decision of another visitor. The Isolation Forest is only read.
"""

import copy

import torch

from agents.energy_saving_agent import EnergySavingAgent
from agents.self_healing_agent import SelfHealingAgent
from benchmark.run_benchmark import ROOT, FastForest, load_config


class Models:
    """Configuration, PPO weights and Isolation Forest."""

    def __init__(self) -> None:
        torch.set_num_threads(1)  # the PPO network is small, more threads are slower

        self.config = load_config()
        energy = EnergySavingAgent(self.config)
        energy.load(str(ROOT / "models" / "energy_agent_final.zip"))
        healing = SelfHealingAgent(self.config)
        healing.load(str(ROOT / "models" / "healing_agent"))
        if energy._model is None or healing._model is None:
            # Without its model an agent uses random or fixed answers. Never show that.
            raise RuntimeError("a trained model is missing in the folder models/")

        self._ppo = energy._model
        policy, forest = self._ppo.policy, healing._model
        self.facts = {
            "ppo": {
                "training_decisions": self._ppo.num_timesteps,
                "inputs": self._ppo.observation_space.shape[0],
                "hidden_layers": policy.net_arch["pi"],
            },
            "isolation_forest": {
                "trees": len(forest.estimators_),
                "samples_per_tree": forest.max_samples_,
                "inputs": forest.n_features_in_,
            },
        }
        self._forest = FastForest(healing._model)  # same scores, faster (see its docstring)

    def new_agents(self) -> tuple[EnergySavingAgent, SelfHealingAgent]:
        """Return an energy agent and a healing agent for one simulation."""
        energy, healing = EnergySavingAgent(self.config), SelfHealingAgent(self.config)
        energy._model, healing._model = copy.copy(self._ppo), self._forest
        energy._model.policy = copy.deepcopy(self._ppo.policy)
        return energy, healing
