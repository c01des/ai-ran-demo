"""A PPO agent with a fixed answer, for the tests."""

import numpy as np

from agents.energy_saving_agent import EnergySavingAgent


class ScriptedPPO:
    """Stands in for the trained network only: always returns the same action."""

    def __init__(self, action):
        self.action = np.array(action)

    def predict(self, obs, deterministic=True):
        return self.action, None


def scripted_agent(config, action):
    """The real energy agent, with a fixed action and full confidence."""
    agent = EnergySavingAgent(config)
    agent._model = ScriptedPPO(action)
    agent._confidence = lambda obs, action: 1.0
    return agent
