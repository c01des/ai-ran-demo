"""
E2 client: carries xApp actions to the gNBs.

This is a simulation. A real E2 interface sends E2AP messages over SCTP to the
gNB (O-RAN.WG3.E2AP). Here the client calls the network simulator directly.

This file also defines the only action format of the project. The Safety Guard
and the E2 client both use to_sim_action(), so the guard always tests exactly
what will be executed.
"""

import re
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class E2ActionType(Enum):
    POWER_CONTROL = "power_control"      # sleep mode of a gNB
    TX_POWER_ADJUST = "tx_power_adjust"  # transmit power of a gNB
    HANDOVER_PREP = "handover_prep"


def gnb_number(cell_id: Any) -> int:
    """Return 2 for 2, "2", "cell_2" and "cell-2"."""
    return int(re.sub(r"^cell[_-]", "", str(cell_id)))


def to_sim_action(parameters: dict[str, Any], current_tx_dbm: float) -> dict[str, Any]:
    """Convert policy or E2 parameters into one simulator action.

    An unknown parameter raises an error. Without this, a wrong name would be
    ignored in silence and the decision would never reach the gNB.
    """
    action: dict[str, Any] = {}
    for name, value in parameters.items():
        if name == "sleep_mode":
            action["sleep_mode"] = value
        elif name in ("active", "power_state"):
            action["sleep_mode"] = "active" if value else "deep_sleep"
        elif name == "tx_power_dbm":
            action["tx_power_dbm"] = float(value)
        elif name in ("tx_power_delta_db", "delta_db"):
            action["tx_power_dbm"] = current_tx_dbm + float(value)
        elif name != "source":
            raise ValueError(f"unknown action parameter: {name}")
    return action


@dataclass
class E2Action:
    action_id: str
    cell_id: str
    action_type: E2ActionType
    parameters: dict[str, Any]
    source_xapp: str
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "action_id": self.action_id,
            "cell_id": self.cell_id,
            "action_type": self.action_type.value,
            "parameters": self.parameters,
            "source_xapp": self.source_xapp,
            "timestamp": self.timestamp,
        }


@dataclass
class E2Response:
    action_id: str
    success: bool
    applied_at: float
    kpi_delta: dict[str, Any]
    error_msg: str | None
    send_time: float
    apply_time: float
    cell_id: str = ""
    parameters: dict[str, Any] = field(default_factory=dict)

    @property
    def latency_ms(self) -> float:
        return (self.apply_time - self.send_time) * 1000.0


class E2Client:
    """Simulated E2 client used by the xApps and by the dashboard."""

    def __init__(self, simulator):
        self._simulator = simulator
        self._lock = threading.Lock()
        self._action_log: list[E2Response] = []
        self._total_latency_ms = 0.0
        self._latency_count = 0

    def send_action(self, action: E2Action) -> E2Response:
        """Apply one action to one gNB. The simulation clock does not move."""
        send_time = time.time()
        kpi_delta: dict[str, Any] = {}
        error_msg = None
        try:
            cid = gnb_number(action.cell_id)
            before = self._simulator.get_kpi_report(cid)
            sim_action = to_sim_action(action.parameters, before["tx_power_dbm"])
            self._simulator.apply_actions({cid: sim_action})
            after = self._simulator.get_kpi_report(cid)
            kpi_delta = {name: after[name] - before[name] for name in after}
        except KeyError as exc:
            error_msg = f"unknown gNB: {exc}"
        except Exception as exc:
            error_msg = str(exc)

        apply_time = time.time()
        response = E2Response(
            action_id=action.action_id,
            success=error_msg is None,
            applied_at=apply_time,
            kpi_delta=kpi_delta,
            error_msg=error_msg,
            send_time=send_time,
            apply_time=apply_time,
            cell_id=action.cell_id,
            parameters=action.parameters,
        )
        with self._lock:
            self._action_log.append(response)
            self._total_latency_ms += response.latency_ms
            self._latency_count += 1
        return response

    def get_kpi_report(self, cell_id: str) -> dict[str, Any]:
        """Return the KPI report of one gNB."""
        return self._simulator.get_kpi_report(gnb_number(cell_id))

    @property
    def action_count(self) -> int:
        """Number of actions since the start."""
        return len(self._action_log)

    def get_action_log(self, n: int = 10) -> list[dict]:
        """Return the last n action responses as dictionaries."""
        with self._lock:
            entries = self._action_log[-n:]
        return [
            {
                "action_id": r.action_id,
                "success": r.success,
                "latency_ms": r.latency_ms,
                "error_msg": r.error_msg,
                "cell_id": r.cell_id,
                "parameters": r.parameters,
            }
            for r in entries
        ]

    def get_average_latency_ms(self) -> float:
        """Return the average action latency in milliseconds."""
        with self._lock:
            if self._latency_count == 0:
                return 0.0
            return self._total_latency_ms / self._latency_count
