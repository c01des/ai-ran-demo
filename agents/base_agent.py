# =============================================================================
# MODULE: agents/base_agent.py
# PURPOSE: Abstract base class for all AI-RAN agents.  Defines the common
#          interface (decide, train, save, load) and provides shared
#          utilities such as decision logging and history tracking.
# INPUTS:  Configuration dictionary from agent_config.yaml, agent name string.
# OUTPUTS: AgentDecision dataclass instances from decide() calls.
# DEPENDENCIES: abc, dataclasses, logging, time
# =============================================================================

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Decision dataclass
# ---------------------------------------------------------------------------
@dataclass
class AgentDecision:
    """Immutable record of a single agent decision.

    Attributes:
        actions: Dictionary mapping target identifiers (e.g., cell_id) to
                 the action value (e.g., power_state, tx_power_dbm).
        confidence: Scalar in [0, 1] representing how confident the agent
                    is in this decision.
        reasoning: Human-readable explanation of why this decision was made.
        timestamp: Unix epoch time at which the decision was generated
                   (defaults to time.time() if not provided).
        decision_time_ms: Wall-clock time in milliseconds taken to compute
                          this decision.
    """
    actions: Dict[str, Any]
    confidence: float
    reasoning: str
    timestamp: float = field(default_factory=time.time)
    decision_time_ms: float = 0.0


# ---------------------------------------------------------------------------
# BaseAgent abstract class
# ---------------------------------------------------------------------------
class BaseAgent(ABC):
    """Abstract base class for all AI-RAN agents.

    Every concrete agent must implement:
        - decide(state) -> AgentDecision: produce an action for the current state
        - train(env): learn from experience (no-op for baseline agents)
        - save(path): persist model weights / state to disk
        - load(path): restore model weights / state from disk

    The base class handles decision logging and history management.
    """

    def __init__(self, config: dict, agent_name: str) -> None:
        """Initialise the base agent.

        Args:
            config: Full configuration dictionary (from YAML).
            agent_name: Human-readable name for logging (e.g., 'energy_saving').
        """
        self._config = config
        self._agent_name = agent_name
        self._decision_history: List[AgentDecision] = []
        self._logger = logging.getLogger(f"agent.{agent_name}")
        self._logger.info("Agent '%s' initialised", agent_name)

    @abstractmethod
    def decide(self, state: Any) -> AgentDecision:
        """Produce a decision for the current network state.

        Args:
            state: The current network state (e.g., NetworkState from the
                   simulator, or a domain-specific representation).

        Returns:
            AgentDecision containing actions, confidence, and reasoning.
        """
        ...

    @abstractmethod
    def train(self, env: Any) -> None:
        """Train the agent using the provided environment.

        Args:
            env: Training environment (e.g., gymnasium.Env for RL agents,
                 or a dataset for supervised/unsupervised models).
        """
        ...

    @abstractmethod
    def save(self, path: str) -> None:
        """Persist the agent model to disk.

        Args:
            path: File path where the model should be saved.
        """
        ...

    @abstractmethod
    def load(self, path: str) -> None:
        """Restore the agent model from disk.

        Args:
            path: File path from which the model should be loaded.
        """
        ...

    # ------------------------------------------------------------------
    # Shared utilities (concrete implementations)
    # ------------------------------------------------------------------
    def log_decision(self, decision: AgentDecision) -> None:
        """Log a decision and append it to the history.

        Args:
            decision: The AgentDecision instance produced by decide().
        """
        self._decision_history.append(decision)
        self._logger.info(
            "[%.4fs] %s decision — confidence=%.3f, actions=%s, reasoning=%s",
            decision.timestamp,
            self._agent_name,
            decision.confidence,
            decision.actions,
            decision.reasoning,
        )

    def get_decision_history(self, n: Optional[int] = None) -> List[AgentDecision]:
        """Return recent decision history.

        Args:
            n: Number of most recent decisions to return.
               If None, returns the full history.

        Returns:
            List of AgentDecision instances, most recent last.
        """
        if n is None:
            return list(self._decision_history)
        return list(self._decision_history[-n:])

    def clear_history(self) -> None:
        """Clear all recorded decision history."""
        self._decision_history.clear()
        self._logger.info("Decision history cleared for agent '%s'", self._agent_name)
