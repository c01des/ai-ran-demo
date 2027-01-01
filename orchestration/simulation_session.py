"""
One complete simulated network with its two control loops, on one clock.

    every tick (10 s)      simulator -> healing rApp -> A1 -> healing xApp -> E2
    every 30 ticks (300 s) energy rApp -> A1 -> energy xApp -> guard -> E2

There are no threads: tick() does everything in a fixed order, so the same seed
always gives the same day. The benchmark uses this class.
"""

import copy
from typing import Any, Optional

from orchestration.state_manager import StateManager
from ric.near_rt_ric.e2_client import E2Client
from ric.near_rt_ric.safety_guard import SafetyGuard
from ric.near_rt_ric.xapp_energy import EnergyXApp
from ric.near_rt_ric.xapp_healing import HealingXApp
from ric.non_rt_ric.a1_client import A1Client, A1Policy
from ric.non_rt_ric.rapp_energy import EnergyRApp
from ric.non_rt_ric.rapp_healing import HealingRApp
from simulator.failure_generator import FailureGenerator
from simulator.network_simulator import NetworkSimulator, NetworkState
from simulator.traffic_model import TrafficModel


class SimulationSession:
    """Simulator, agents, RIC and guard, driven tick by tick."""

    def __init__(
        self,
        config: dict,
        energy_agent: Any,
        healing_agent: Any,
        seed: int,
        failures: Optional[list] = None,
        guard_class: type = SafetyGuard,
    ) -> None:
        """Build the network.

        Args:
            config: Merged network and agent configuration.
            energy_agent: PPO agent or static baseline.
            healing_agent: Isolation Forest agent.
            seed: Seed of the traffic and of the failures.
            failures: Failure list. None = random failures from the config rate.
            guard_class: The benchmark also measures the baseline without guard.
        """
        config = copy.deepcopy(config)  # an intent must not change other sessions
        sim_cfg = config["simulation"]
        self._ticks_per_decision = int(
            sim_cfg["tick_interval_energy_seconds"] / sim_cfg["tick_interval_healing_seconds"]
        )
        if failures is None:
            failures = FailureGenerator(config, seed=seed).generate_schedule(sim_cfg["total_ticks"])

        self.energy_on = True
        self.healing_on = True
        self.simulator = NetworkSimulator(
            config, TrafficModel(config, seed=seed), failure_schedule=failures, seed=seed
        )
        self.state_manager = StateManager()
        self.state_manager.update(self.simulator.reset())
        self.a1_client = A1Client()
        self.e2_client = E2Client(self.simulator)
        self.safety_guard = guard_class(config, self.simulator)
        self.energy_agent = energy_agent
        self.healing_agent = healing_agent

        shared = (self.a1_client, self.e2_client, self.safety_guard, self.state_manager)
        self.energy_rapp = EnergyRApp(config, energy_agent, self.a1_client, self.state_manager)
        self.healing_rapp = HealingRApp(config, healing_agent, self.a1_client, self.state_manager)
        self.energy_xapp = EnergyXApp(config, *shared)
        self.healing_xapp = HealingXApp(config, *shared)

    def tick(self) -> NetworkState:
        """Advance by 10 simulated seconds and run the loops that are due.

        Returns:
            The network state of this tick, before the new decisions.
        """
        state = self.simulator.step()
        self.state_manager.update(state)
        # A loop that is switched off makes no new decision. Its xApp still works: it
        # removes the boost of a finished failure and wakes up the gNBs with load.
        if self.healing_on:
            self.healing_rapp.run_cycle()
        self.healing_xapp.run_cycle()
        if state.tick % self._ticks_per_decision == 0:
            if self.energy_on:
                self.energy_rapp.run_cycle()
            self.energy_xapp.run_cycle()
        return state

    def execute(self, policy: A1Policy) -> None:
        """Send a policy of the operator between two ticks: A1, energy xApp, guard, E2."""
        self.state_manager.refresh(self.simulator.get_state())
        self.a1_client.send_policy(policy)
        self.a1_client.track_policy(policy)
        self.energy_xapp.run_cycle()
