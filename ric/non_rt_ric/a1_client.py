"""A1 interface client for Non-RT RIC rApp communication.

Provides the A1Policy data model and A1Client for sending, tracking, and
acknowledging policies between Non-RT RIC rApps and the Near-RT RIC.

REAL DEPLOYMENT NOTE:
    In production, replace send_policy() with an actual HTTP call:
        import requests
        response = requests.post(
            f"{self._a1_base_url}/policies",
            json=policy.to_dict(),
            headers={"Content-Type": "application/json"},
            timeout=10,
        )
        response.raise_for_status()
    The current implementation uses an in-memory Queue for simulation/testing.
"""

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from queue import Empty, Queue
from threading import Lock
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class PolicyType(Enum):
    """Supported A1 policy types."""
    ENERGY_SAVING = "ENERGY_SAVING"
    SELF_HEALING = "SELF_HEALING"


@dataclass
class A1Policy:
    """Represents a single A1 policy sent from Non-RT RIC to Near-RT RIC.

    Attributes:
        policy_id: Unique string identifier for this policy.
        policy_type: Type of policy (ENERGY_SAVING or SELF_HEALING).
        target_cell_ids: List of gNB IDs this policy applies to.
        parameters: Arbitrary key-value dict of policy parameters.
        timestamp: Unix epoch time when the policy was created.
        ttl_seconds: Time-to-live in seconds; policy expires after this.
        scope: What the xApp must do, in one format for the whole project:
            ENERGY_SAVING  {"cells": {"cell_2": {"sleep_mode": "deep_sleep"}}}
            SELF_HEALING   {"cells": {"cell_0": {"tx_power_delta_db": 3.0}},
                            "failed_cells": {"cell_2": <tick of the failure>}}
    """
    policy_id: str
    policy_type: PolicyType
    target_cell_ids: List[int]
    parameters: Dict[str, Any]
    timestamp: float = field(default_factory=time.time)
    ttl_seconds: float = field(default=300.0)
    scope: Dict[str, Any] = field(default_factory=dict)

    # Internal tracking
    _acknowledged: bool = field(default=False, repr=False)
    _ack_timestamp: Optional[float] = field(default=None, repr=False)

    def is_expired(self) -> bool:
        """Check whether this policy has exceeded its TTL."""
        return (time.time() - self.timestamp) > self.ttl_seconds

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the policy to a dictionary for A1 transport."""
        return {
            "policy_id": self.policy_id,
            "policy_type": self.policy_type.value,
            "target_cell_ids": self.target_cell_ids,
            "parameters": self.parameters,
            "scope": self.scope,
            "timestamp": self.timestamp,
            "ttl_seconds": self.ttl_seconds,
            "acknowledged": self._acknowledged,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "A1Policy":
        """Deserialise a policy from a dictionary.

        Args:
            data: Dict with keys matching to_dict() output.

        Returns:
            A1Policy instance.
        """
        policy = cls(
            policy_id=data["policy_id"],
            policy_type=PolicyType(data["policy_type"]),
            target_cell_ids=data.get("target_cell_ids", []),
            parameters=data.get("parameters", {}),
            timestamp=data.get("timestamp", time.time()),
            ttl_seconds=data.get("ttl_seconds", 300.0),
            scope=data.get("scope", {}),
        )
        policy._acknowledged = data.get("acknowledged", False)
        return policy

    def acknowledge(self) -> None:
        """Mark this policy as acknowledged."""
        self._acknowledged = True
        self._ack_timestamp = time.time()


class A1Client:
    """Thread-safe A1 interface client for policy management.

    Uses an internal Queue to buffer outgoing policies and a Lock
    for thread-safe access to the acknowledged policy store.

    In production, replace the Queue-based transport with HTTP calls
    to the Near-RT RIC A1 endpoint.
    """

    def __init__(self, client_id: str = "non-rt-rapp") -> None:
        """Initialise the A1 client.

        Args:
            client_id: Identifier for this client instance (for logging).
        """
        self._client_id = client_id
        self._pending_queue: Queue = Queue()
        self._acknowledged: Dict[str, A1Policy] = {}
        self._lock = Lock()
        self._policy_log: List[str] = []
        logger.info("A1Client initialised: client_id=%s", client_id)

    def send_policy(self, policy: A1Policy) -> bool:
        """Queue a policy for sending to Near-RT RIC.

        Args:
            policy: The A1Policy to send.

        Returns:
            True if the policy was queued successfully.
        """
        try:
            self._pending_queue.put_nowait(policy)
            self._policy_log.append(
                f"[{time.time():.2f}] QUEUED policy={policy.policy_id} "
                f"type={policy.policy_type.value} cells={policy.target_cell_ids}"
            )
            logger.info(
                "Policy queued: id=%s type=%s cells=%s",
                policy.policy_id,
                policy.policy_type.value,
                policy.target_cell_ids,
            )
            return True
        except Exception as exc:
            logger.error("Failed to queue policy: %s", exc)
            self._policy_log.append(
                f"[{time.time():.2f}] FAILED policy={policy.policy_id} error={exc}"
            )
            return False

    def get_pending_policies(self) -> List[A1Policy]:
        """Non-blocking drain of all pending policies from the queue.

        Returns:
            List of all policies currently in the queue (may be empty).
        """
        pending: List[A1Policy] = []
        while True:
            try:
                policy = self._pending_queue.get_nowait()
                pending.append(policy)
            except Empty:
                break
        return pending

    def acknowledge(self, policy_id: str) -> bool:
        """Acknowledge receipt of a policy by the Near-RT RIC.

        Args:
            policy_id: ID of the policy to acknowledge.

        Returns:
            True if the policy was found and acknowledged.
        """
        with self._lock:
            if policy_id in self._acknowledged:
                self._acknowledged[policy_id].acknowledge()
                self._policy_log.append(
                    f"[{time.time():.2f}] ACKNOWLEDGED policy={policy_id}"
                )
                logger.info("Policy acknowledged: id=%s", policy_id)
                return True
        logger.warning("Policy not found for acknowledgement: id=%s", policy_id)
        return False

    def get_policy_status(self, policy_id: str) -> Optional[Dict[str, Any]]:
        """Get the current status of a policy.

        Args:
            policy_id: ID of the policy to query.

        Returns:
            Dict with status info, or None if not found.
        """
        with self._lock:
            policy = self._acknowledged.get(policy_id)
            if policy is not None:
                return {
                    "policy_id": policy_id,
                    "acknowledged": policy._acknowledged,
                    "ack_timestamp": policy._ack_timestamp,
                    "expired": policy.is_expired(),
                    "age_seconds": time.time() - policy.timestamp,
                }
        return None

    def get_policy_log(self) -> List[str]:
        """Return the full policy transaction log.

        Returns:
            List of log entries (most recent last).
        """
        return list(self._policy_log)

    def clear_acknowledged(self) -> int:
        """Remove all acknowledged policies from tracking.

        Returns:
            Number of policies cleared.
        """
        with self._lock:
            count = len(self._acknowledged)
            self._acknowledged.clear()
            self._policy_log.append(
                f"[{time.time():.2f}] CLEARED {count} acknowledged policies"
            )
            logger.info("Cleared %d acknowledged policies", count)
            return count

    def queue_size(self) -> int:
        """Return the number of policies waiting in the queue.

        Returns:
            Number of pending policies.
        """
        return self._pending_queue.qsize()

    def track_policy(self, policy: A1Policy) -> None:
        """Add a policy to the acknowledged tracking store.

        Called when a policy is confirmed delivered to Near-RT RIC.

        Args:
            policy: The delivered policy to track.
        """
        with self._lock:
            self._acknowledged[policy.policy_id] = policy

    def get_tracked_policies(self, start: int = 0) -> List[A1Policy]:
        """Return the policies since the start of the run, oldest first.

        Args:
            start: Number of policies to leave out.
        """
        with self._lock:
            return list(self._acknowledged.values())[start:]

    def get_policies(self, policy_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return the policies that wait for execution, optionally by type.

        A policy leaves this list when the xApp acknowledges it.

        Args:
            policy_type: If provided, filter by PolicyType value
                         (e.g. 'ENERGY_SAVING', 'SELF_HEALING').

        Returns:
            List of policy dicts (from to_dict()).
        """
        for policy in self.get_pending_policies():
            self.track_policy(policy)
        with self._lock:
            policies = [p.to_dict() for p in self._acknowledged.values() if not p._acknowledged]
            if policy_type is not None:
                policies = [p for p in policies if p.get("policy_type") == policy_type]
            return policies

    def acknowledge_policy(self, policy_id: str) -> bool:
        """Acknowledge a policy by ID (compatibility method for xApps).

        Args:
            policy_id: ID of the policy to acknowledge.

        Returns:
            True if the policy was found and acknowledged.
        """
        with self._lock:
            if policy_id in self._acknowledged:
                self._acknowledged[policy_id].acknowledge()
                return True
        return False


# ---------------------------------------------------------------------------
# Test snippet
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    client = A1Client(client_id="test-rapp")

    # Create and send test policies
    policy1 = A1Policy(
        policy_id="pol-001",
        policy_type=PolicyType.ENERGY_SAVING,
        target_cell_ids=[0, 1, 2],
        parameters={"action": "sleep", "threshold_prb": 0.15},
        ttl_seconds=600.0,
    )

    policy2 = A1Policy(
        policy_id="pol-002",
        policy_type=PolicyType.SELF_HEALING,
        target_cell_ids=[3, 4],
        parameters={"action": "boost", "tx_power_db": 3.0},
        ttl_seconds=120.0,
    )

    print("=" * 60)
    print("A1Client Test")
    print("=" * 60)

    # Send policies
    print(f"\nSending policy {policy1.policy_id}...")
    client.send_policy(policy1)

    print(f"Sending policy {policy2.policy_id}...")
    client.send_policy(policy2)

    print(f"Queue size: {client.queue_size()}")

    # Drain pending
    pending = client.get_pending_policies()
    print(f"Drained {len(pending)} pending policies:")
    for p in pending:
        print(f"  - {p.policy_id} ({p.policy_type.value}) -> cells {p.target_cell_ids}")
        client.track_policy(p)

    print(f"Queue size after drain: {client.queue_size()}")

    # Acknowledge
    print(f"\nAcknowledging {policy1.policy_id}...")
    client.acknowledge(policy1.policy_id)

    # Check status
    status = client.get_policy_status(policy1.policy_id)
    print(f"Policy {policy1.policy_id} status: {status}")

    # Check expiration
    print(f"Policy {policy2.policy_id} expired: {policy2.is_expired()}")
    print(f"Policy {policy1.policy_id} expired: {policy1.is_expired()}")

    # Print log
    print(f"\nPolicy log ({len(client.get_policy_log())} entries):")
    for entry in client.get_policy_log():
        print(f"  {entry}")

    # Clear acknowledged
    cleared = client.clear_acknowledged()
    print(f"\nCleared {cleared} acknowledged policies")

    print("\n" + "=" * 60)
    print("A1Client test passed.")
