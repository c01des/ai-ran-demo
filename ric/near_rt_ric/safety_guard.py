"""
Safety Guard: tests every policy on a digital twin before it is executed.

The twin is a copy of the network simulator with the present load. The guard
applies the policy to the copy and compares coverage, power, signal and CQI
before and after. The real network does not change during the test.

Rules (values in config/agent_config.yaml and config/network_config.yaml):
    1. Coverage must stay above the floor (95%, or the floor of the intent).
    2. Coverage must not drop by more than 5 points (15 for self-healing).
    3. Power must not rise by more than 5%, except to wake up a gNB.
    4. A gNB may sleep only if its 5-minute mean load is below 15% PRB, only
       during the hours of the intent, and not while a neighbour is failed.
    5. An active gNB in the policy keeps 3 dB of SS-RSRP margin and CQI >= 4.

Waking a gNB up is always allowed: it uses more power, but it restores service.
"""

import threading
import time
from dataclasses import dataclass
from typing import Any, Iterable, Optional

from ric.near_rt_ric.e2_client import gnb_number, to_sim_action


@dataclass
class ValidationResult:
    approved: bool
    reason: str
    predicted_coverage_pct: float
    predicted_energy_watts: float
    risk_score: float  # 0.0 = safe, 1.0 = dangerous


class SafetyGuard:
    """Checks A1 policies against the safety limits before execution."""

    def __init__(self, config: dict, simulator):
        self._simulator = simulator
        self._config = config

        limits = config.get("safety_guard", {})
        kpi = config.get("kpi_thresholds", {})
        # The config file stores fractions (0.05). The guard works in percent.
        self._max_coverage_drop_pct = 100 * limits.get("max_coverage_drop_pct", 0.05)
        self._max_healing_drop_pct = 100 * limits.get("max_coverage_drop_healing_pct", 0.15)
        self._max_energy_increase_pct = 100 * limits.get("max_energy_increase_pct", 0.05)
        self._min_rsrp_dbm = kpi.get("rsrp_min_dbm", -110.0) + limits.get("min_rsrp_margin_db", 3.0)
        self._min_cqi = limits.get("min_cqi_after_action", 4)
        self._max_sleep_load = kpi.get("prb_utilization_low", 0.15)

        self._neighbours = {c["id"]: c.get("neighbors", []) for c in config.get("cells", [])}

        # An intent can change these two
        self.configured_floor_pct = 100 * kpi.get("coverage_floor_pct", 0.95)
        self._coverage_floor_pct = self.configured_floor_pct
        self._sleep_hours: Optional[set[int]] = None  # None = every hour

        self._lock = threading.Lock()
        self._validation_count = 0
        self._approved_count = 0
        self._blocked_count = 0
        self._validation_log: list[dict] = []

    def set_intent_constraints(self, coverage_floor_pct: float, active_hours: Iterable[int]) -> None:
        """Use the coverage floor and the hours asked for by the operator."""
        with self._lock:
            self._coverage_floor_pct = float(coverage_floor_pct)
            self._sleep_hours = set(active_hours)

    def remove_intent_constraints(self) -> None:
        """Use the limits of the configuration again."""
        with self._lock:
            self._coverage_floor_pct = self.configured_floor_pct
            self._sleep_hours = None

    def validate(self, policy: dict, current_state: Any = None) -> ValidationResult:
        """Test a policy on the digital twin.

        Args:
            policy: A1 policy dict with scope.cells = {"cell_2": {...}, ...}.
            current_state: Not used. The guard reads the simulator itself.
                Kept because every caller passes it.

        Returns:
            ValidationResult with the verdict and the predicted values.
        """
        cells = {gnb_number(c): p for c, p in policy.get("scope", {}).get("cells", {}).items()}
        before = self._simulator.get_state()

        unknown = [c for c in cells if c not in before.cells]
        if not cells or unknown:
            reason = f"unknown gNB {unknown}" if unknown else "the policy has no target gNB"
            result = ValidationResult(
                False, f"BLOCKED: {reason}", 100 * before.coverage_pct,
                before.total_energy_watts, 0.0,
            )
            return self._record(policy, result)

        actions = {c: to_sim_action(p, before.cells[c].tx_power_dbm) for c, p in cells.items()}
        after = self._simulator.dry_run(actions)

        healing = policy.get("policy_type") == "SELF_HEALING"
        problems = self._check_sleep(actions, before)
        problems += self._check_network(actions, before, after, healing)

        if problems:
            reason = "BLOCKED: " + "; ".join(problems)
        else:
            reason = "PASS: all limits respected"
        result = ValidationResult(
            approved=not problems,
            reason=reason,
            predicted_coverage_pct=100 * after.coverage_pct,
            predicted_energy_watts=after.total_energy_watts,
            risk_score=self._risk_score(before, after),
        )
        return self._record(policy, result)

    def gnbs_to_wake(self) -> list[int]:
        """Return the sleeping gNBs that are not allowed to sleep any more."""
        state = self._simulator.get_state()
        return [
            cid for cid, cell in state.cells.items()
            if not cell.is_on and not cell.is_failed
            and self._check_sleep({cid: {"sleep_mode": cell.sleep_mode}}, state)
        ]

    def _check_sleep(self, actions: dict, before) -> list[str]:
        """Rule 4: only quiet gNBs may sleep, in the allowed hours."""
        problems = []
        for cid, action in actions.items():
            if action.get("sleep_mode", "active") == "active":
                continue
            load = before.cells[cid].load
            if load >= self._max_sleep_load:
                problems.append(
                    f"gNB {cid} load {100 * load:.0f}% PRB, limit for sleep "
                    f"{100 * self._max_sleep_load:.0f}%"
                )
            if self._sleep_hours is not None and int(before.hour) not in self._sleep_hours:
                problems.append(f"gNB {cid} sleep not allowed at {int(before.hour):02d}:00 by the intent")
            for failed in before.active_failures:
                if cid in self._neighbours.get(failed, []):
                    problems.append(f"gNB {cid} must compensate the failed gNB {failed}")
        return problems

    def _check_network(self, actions: dict, before, after, healing: bool) -> list[str]:
        """Rules 1, 2, 3 and 5: compare the twin with the present network."""
        problems = []
        coverage_before, coverage_after = 100 * before.coverage_pct, 100 * after.coverage_pct
        drop = coverage_before - coverage_after
        if not healing and drop > 1e-9 and coverage_after < self._coverage_floor_pct - 1e-9:
            problems.append(f"coverage {coverage_after:.1f}%, floor {self._coverage_floor_pct:.1f}%")
        max_drop = self._max_healing_drop_pct if healing else self._max_coverage_drop_pct
        if drop > max_drop + 1e-9:
            problems.append(f"coverage drop {drop:.1f} points, limit {max_drop:.1f}")

        wakes_up = any(after.cells[c].is_on and not before.cells[c].is_on for c in actions)
        increase = self._energy_increase_pct(before, after)
        if not wakes_up and increase > self._max_energy_increase_pct:
            problems.append(
                f"power increase {increase:.1f}%, limit {self._max_energy_increase_pct:.1f}%"
            )

        for cid in actions:
            cell = after.cells[cid]
            if not cell.is_on:
                continue
            if cell.rsrp_dbm < self._min_rsrp_dbm:
                problems.append(
                    f"gNB {cid} edge SS-RSRP {cell.rsrp_dbm:.1f} dBm, limit {self._min_rsrp_dbm:.1f}"
                )
            if cell.cqi < self._min_cqi:
                problems.append(f"gNB {cid} CQI {cell.cqi}, limit {self._min_cqi}")
        return problems

    @staticmethod
    def _energy_increase_pct(before, after) -> float:
        if before.total_energy_watts <= 0:
            return 0.0
        change = after.total_energy_watts - before.total_energy_watts
        return 100 * change / before.total_energy_watts

    def _risk_score(self, before, after) -> float:
        """0.6 * coverage risk (20 points = 1) + 0.4 * power risk (50% = 1)."""
        drop = max(0.0, 100 * (before.coverage_pct - after.coverage_pct))
        increase = max(0.0, self._energy_increase_pct(before, after))
        return round(0.6 * min(1.0, drop / 20.0) + 0.4 * min(1.0, increase / 50.0), 4)

    def _record(self, policy: dict, result: ValidationResult) -> ValidationResult:
        with self._lock:
            self._validation_count += 1
            if result.approved:
                self._approved_count += 1
            else:
                self._blocked_count += 1
            self._validation_log.append({
                "timestamp": time.time(),
                "policy_id": policy.get("policy_id", "unknown"),
                "approved": result.approved,
                "reason": result.reason,
                "risk_score": result.risk_score,
                "cells": policy.get("scope", {}).get("cells", {}),
                "predicted_coverage_pct": result.predicted_coverage_pct,
                "predicted_energy_watts": result.predicted_energy_watts,
            })
            del self._validation_log[:-1000]
        return result

    def get_status(self) -> dict:
        """Return counters and the limits in use."""
        with self._lock:
            return {
                "validation_count": self._validation_count,
                "approved_count": self._approved_count,
                "blocked_count": self._blocked_count,
                "max_coverage_drop_pct": self._max_coverage_drop_pct,
                "max_energy_increase_pct": self._max_energy_increase_pct,
                "coverage_floor_pct": self._coverage_floor_pct,
                "sleep_hours": sorted(self._sleep_hours) if self._sleep_hours is not None else None,
            }

    def get_validation_log(self, n: int = 10) -> list[dict]:
        """Return the last n verdicts."""
        with self._lock:
            return list(self._validation_log[-n:])
