"""
The two trained models, read with numpy only (no PyTorch, no scikit-learn).

The version of the demo that runs in the browser of the visitor uses this file. The
numbers come from models/light_models.npz, written by training/export_light_models.py
from the original models. tests/test_browser_app.py compares both.
"""

import numpy as np

from agents.energy_saving_agent import EnergySavingAgent
from agents.self_healing_agent import SelfHealingAgent
from benchmark.run_benchmark import ROOT, load_config


class LightPPO:
    """The policy network: 60 inputs, two hidden layers (tanh), 4 numbers for each gNB."""

    def __init__(self, arrays) -> None:
        self._layers = [(arrays[f"ppo_w{i}"], arrays[f"ppo_b{i}"]) for i in range(3)]

    def _scores(self, observation: np.ndarray) -> np.ndarray:
        x = np.asarray(observation, dtype=np.float32).reshape(-1)
        *hidden, (weights, bias) = self._layers
        for w, b in hidden:
            x = np.tanh(w @ x + b)
        return (weights @ x + bias).reshape(-1, 4)  # one line per gNB, one column per mode

    def predict(self, observation, deterministic: bool = True):
        """Return the mode with the highest score for each gNB, like Stable-Baselines3."""
        return self._scores(observation).argmax(axis=1), None

    def awake_probabilities(self, observation) -> list[float]:
        """Return the probability of the mode "active" for each gNB (softmax)."""
        scores = self._scores(observation)
        powers = np.exp(scores - scores.max(axis=1, keepdims=True))
        return [float(p) for p in powers[:, 0] / powers.sum(axis=1)]


class LightForest:
    """The 100 trees of the Isolation Forest as tables: one line per tree, one column per node."""

    def __init__(self, arrays) -> None:
        self._input = arrays["tree_input"]          # which KPI the node compares, -1 = end of the path
        self._limit = arrays["tree_limit"]
        self._children = arrays["tree_children"]    # [tree, node, 0 = KPI <= limit, 1 = KPI > limit]
        self._depth = arrays["tree_depth"]          # value of the last node of a path
        self._offset, self._denominator = arrays["forest_numbers"]

    def decision_function(self, kpis: np.ndarray) -> np.ndarray:
        kpis = np.asarray(kpis, dtype=np.float32)
        trees = np.arange(len(self._input))[:, None]
        samples = np.arange(len(kpis))[None, :]
        node = np.zeros((len(self._input), len(kpis)), dtype=np.intp)
        while True:
            wanted = self._input[trees, node]
            inside = wanted >= 0
            if not inside.any():
                break
            right = kpis[samples, wanted] > self._limit[trees, node]
            node = np.where(inside, self._children[trees, node, right.astype(np.intp)], node)
        depths = np.zeros(len(kpis))
        for line in self._depth[trees, node]:
            depths += line
        return -(2 ** (-depths / self._denominator)) - self._offset


class LightModels:
    """The configuration and the two models. Same use as Models in models.py."""

    def __init__(self) -> None:
        self.config = load_config()
        with np.load(ROOT / "models" / "light_models.npz") as file:
            arrays = {name: file[name] for name in file.files}
        self._ppo, self._forest = LightPPO(arrays), LightForest(arrays)

    def new_agents(self) -> tuple[EnergySavingAgent, SelfHealingAgent]:
        """Return an energy agent and a healing agent for one simulation."""
        energy, healing = EnergySavingAgent(self.config), SelfHealingAgent(self.config)
        energy._model, healing._model = self._ppo, self._forest
        return energy, healing
