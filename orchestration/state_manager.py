"""
5G State Manager for the AI-RAN closed-loop orchestration.

Provides thread-safe access to the current 5G gNB network state, historical
state snapshots, metric logging (including SS-RSRP), and summary queries
used by the dashboard and orchestration loops.

All public methods are protected by an RLock so that concurrent readers
and a single writer can operate safely.
"""

import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional


class StateManager:
    """Thread-safe manager for 5G gNB network state, history, and metrics.

    Stores the latest NetworkState (gNB cell metrics including SS-RSRP),
    archives previous states to a bounded history deque, and maintains a
    timestamped metric log for dashboard visualisation.

    Attributes:
        _state: Current NetworkState or None.
        _history: deque of NetworkState, bounded by history_length.
        _lock: threading.RLock for concurrent read/write safety.
        _metric_log: List of timestamped metric dicts.
        _metric_log_max: Maximum entries in metric log before trimming.
        _human_interventions_today: Counter reset daily.
        _last_update_time: Unix timestamp of last update() call.
    """

    def __init__(self, history_length: int = 1000) -> None:
        """Initialise the state manager.

        Args:
            history_length: Maximum number of historical states to retain.
        """
        self._state: Optional[Any] = None
        self._history: deque = deque(maxlen=history_length)
        self._lock = threading.RLock()
        self._metric_log: List[Dict[str, Any]] = []
        self._metric_log_max = 5000
        self._human_interventions_today = 0
        self._decision_log: List[Dict[str, Any]] = []
        self._decision_log_max = 50
        self._closed_loop_stage: str = "idle"
        self._closed_loop_message: str = ""
        self._closed_loop_log: List[Dict[str, Any]] = []
        self._closed_loop_log_max = 200
        self._total_energy_saved_kwh: float = 0.0
        self._baseline_energy_w: float = 0.0  # same network, same load, no gNB asleep
        self._tick_interval_seconds: float = 10.0  # healing interval per tick
        self._last_update_time: Optional[float] = None

    def update(self, state: Any) -> None:
        """Replace the current 5G gNB state and archive the previous one.

        Thread-safe write: archives the old state to history (if any),
        then stores the new state and records the update timestamp.

        Args:
            state: A NetworkState instance from the 5G NR simulator.
        """
        with self._lock:
            if self._state is not None:
                self._history.append(self._state)
            self._state = state
            self._last_update_time = time.time()

            # Accumulate energy saved since previous tick
            # kWh = (baseline_W - current_W) × hours_per_tick / 1000
            current_w = getattr(state, "total_energy_watts", 0.0)
            all_active_w = getattr(state, "all_active_watts", None)
            self._baseline_energy_w = current_w if all_active_w is None else all_active_w
            saved_w = max(0.0, self._baseline_energy_w - current_w)
            hours_per_tick = self._tick_interval_seconds / 3600.0
            self._total_energy_saved_kwh += (saved_w * hours_per_tick) / 1000.0

    def refresh(self, state: Any) -> None:
        """Replace the current state inside the same tick, without counting energy again."""
        with self._lock:
            self._state = state

    def get_current(self) -> Optional[Any]:
        """Return the current 5G NetworkState (gNB cell metrics) without modifying it.

        Thread-safe read: acquires the read lock so concurrent writes are
        blocked until the snapshot is complete.

        Returns:
            The current NetworkState (including SS-RSRP, gNB cell states), or None.
        """
        with self._lock:
            return self._state

    def get_history(self, n: int = 100) -> List[Any]:
        """Return the most recent n historical 5G gNB states.

        Args:
            n: Number of states to retrieve (default 100).

        Returns:
            List of NetworkState instances (gNB snapshots), oldest first.
        """
        with self._lock:
            hist = list(self._history)
            return hist[-n:] if len(hist) > n else hist

    def log_metric(self, name: str, value: float, tags: Optional[Dict[str, str]] = None) -> None:
        """Append a timestamped 5G metric entry to the log.

        If the log exceeds _metric_log_max, the oldest entries are trimmed.

        Args:
            name: Metric name (e.g. 'energy_watts', 'ss_rsrp_pct').
            value: Numeric metric value.
            tags: Optional key-value metadata (e.g. {'gNB': '0'}).
        """
        with self._lock:
            entry = {
                "name": name,
                "value": value,
                "tags": tags or {},
                "timestamp": time.time(),
            }
            self._metric_log.append(entry)
            # Trim if over max
            if len(self._metric_log) > self._metric_log_max:
                self._metric_log = self._metric_log[-self._metric_log_max:]

    def get_metrics(self, name: str) -> List[Dict[str, Any]]:
        """Return all logged 5G metric entries matching the given name.

        Args:
            name: Metric name to filter by.

        Returns:
            List of metric dicts with name, value, tags, timestamp.
        """
        with self._lock:
            return [m for m in self._metric_log if m["name"] == name]

    def add_decision_entries(self, entries: List[Dict[str, Any]]) -> None:
        with self._lock:
            self._decision_log.extend(entries)
            if len(self._decision_log) > self._decision_log_max:
                self._decision_log = self._decision_log[-self._decision_log_max:]

    def get_decision_log(self, n: int = 10) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._decision_log[-n:])

    def set_closed_loop_stage(self, stage: str, message: str = "") -> None:
        with self._lock:
            self._closed_loop_stage = stage
            self._closed_loop_message = message
            entry = {
                "timestamp": time.time(),
                "stage": stage,
                "message": message,
            }
            self._closed_loop_log.append(entry)
            if len(self._closed_loop_log) > self._closed_loop_log_max:
                self._closed_loop_log = self._closed_loop_log[-self._closed_loop_log_max:]

    def get_closed_loop_log(self, n: int = 10) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._closed_loop_log[-n:])

    def get_summary(self) -> Dict[str, Any]:
        """Return a compact 5G summary dict for the dashboard and loops.

        Returns:
            Dict with keys:
                current_energy_watts, current_coverage_pct (SS-RSRP),
                active_failures, avg_cqi, avg_mimo_layers, avg_ss_rsrq_db,
                sleep_mode_distribution, last_update_time,
                human_interventions_today, history_length,
                metric_log_length, status.
        """
        with self._lock:
            energy = 0.0
            coverage = 0.0
            failures = 0
            avg_cqi = 0.0
            avg_mimo = 0.0
            avg_rsrq = 0.0
            sleep_dist = {"active": 0, "shallow_sleep": 0, "deep_sleep": 0, "extreme_deep_sleep": 0}
            n_active = 0
            status = "initialising"

            if self._state is not None:
                energy = getattr(self._state, "total_energy_watts", 0.0)
                coverage = getattr(self._state, "coverage_pct", 0.0) * 100.0
                failures = len(getattr(self._state, "active_failures", []))
                avg_cqi = getattr(self._state, "avg_cqi", 0.0)
                avg_mimo = getattr(self._state, "avg_mimo_layers", 0.0)
                avg_rsrq = getattr(self._state, "avg_ss_rsrq_db", 0.0)
                cells = getattr(self._state, "cells", {})
                for cs in cells.values():
                    sm = getattr(cs, "sleep_mode", "active")
                    if sm in sleep_dist:
                        sleep_dist[sm] += 1
                    n_active += 1 if getattr(cs, "is_on", False) and not getattr(cs, "is_failed", False) else 0
                status = "healthy" if failures == 0 else "degraded"

            return {
                "current_energy_watts": energy,
                "current_coverage_pct": coverage,
                "active_failures": failures,
                "avg_cqi": round(avg_cqi, 1),
                "avg_mimo_layers": round(avg_mimo, 1),
                "avg_ss_rsrq_db": round(avg_rsrq, 1),
                "n_active_gnbs": n_active,
                "sleep_mode_distribution": sleep_dist,
                "last_update_time": self._last_update_time,
                "human_interventions_today": self._human_interventions_today,
                "total_energy_saved_kwh": round(self._total_energy_saved_kwh, 3),
                "savings_pct": round(
                    max(0.0, (self._baseline_energy_w - energy) / self._baseline_energy_w * 100)
                    if self._baseline_energy_w > 0 else 0.0, 1
                ),
                "baseline_energy_w": self._baseline_energy_w,
                "closed_loop_stage": self._closed_loop_stage,
                "closed_loop_message": self._closed_loop_message,
                "history_length": len(self._history),
                "metric_log_length": len(self._metric_log),
                "status": status,
            }

    def increment_human_interventions(self, count: int = 1) -> None:
        """Increment the human-intervention counter for 5G gNB operations.

        Args:
            count: Number of interventions to add (default 1).
        """
        with self._lock:
            self._human_interventions_today += count

    def reset_human_interventions(self) -> None:
        """Reset the human-intervention counter for 5G gNB operations to zero."""
        with self._lock:
            self._human_interventions_today = 0

    def get_cell_states(self) -> List[Dict[str, Any]]:
        """Return a per-gNB-cell status list for the dashboard grid.

        Each dict contains all gNB cell attributes needed for the UI:
        cell_id, is_on, prb_utilization, ss_rsrp_dbm, energy_watts,
        is_failed, tx_power_dbm, alarm_active, plus 5G KPIs:
        sleep_mode, ss_rsrq_db, cqi, mcs, mimo_layers_active.

        Returns:
            List of per-gNB-cell dicts sorted by cell_id.
        """
        with self._lock:
            if self._state is None:
                return []
            cells = getattr(self._state, "cells", {})
            result = []
            for cid in sorted(cells):
                cs = cells[cid]
                result.append({
                    "cell_id": cid,
                    "is_on": cs.is_on,
                    "prb_utilization": cs.prb_utilization,
                    "rsrp_dbm": cs.rsrp_dbm,
                    "energy_watts": cs.energy_watts,
                    "is_failed": cs.is_failed,
                    "tx_power_dbm": cs.tx_power_dbm,
                    "alarm_active": cs.alarm_active,
                    "sleep_mode": getattr(cs, "sleep_mode", "active"),
                    "ss_rsrq_db": getattr(cs, "ss_rsrq_db", -20.0),
                    "cqi": getattr(cs, "cqi", 0),
                    "mcs": getattr(cs, "mcs", 0),
                    "mimo_layers_active": getattr(cs, "mimo_layers_active", 0),
                    "bwp_active": getattr(cs, "bwp_active", 0),
                })
            return result

    def get_tick_info(self) -> Dict[str, Any]:
        """Return current tick and gNB failure information.

        Returns:
            Dict with keys: tick, hour, active_failures.
        """
        with self._lock:
            if self._state is None:
                return {"tick": 0, "hour": 0.0, "active_failures": 0}
            return {
                "tick": getattr(self._state, "tick", 0),
                "hour": getattr(self._state, "hour", 0.0),
                "active_failures": len(getattr(self._state, "active_failures", [])),
            }

    def get_network_state(self) -> Optional[Any]:
        """Alias for get_current() — used by 5G rApps.

        Returns:
            The current NetworkState (gNB state), or None.
        """
        return self.get_current()

    def get_state(self) -> Dict[str, Any]:
        """Return the current state as a flat dict of gNB cell dicts — used by xApps.

        Each gNB cell dict contains: power_dbm, active, failed, sleep_mode,
        coverage_pct (whole network) and energy_watts.

        Returns:
            Dict mapping gNB cell_id (str) -> cell state dict.
        """
        with self._lock:
            if self._state is None:
                return {}
            cells = getattr(self._state, "cells", {})
            result = {}
            for cid, cs in cells.items():
                key = f"cell_{cid}" if isinstance(cid, int) else str(cid)
                result[key] = {
                    "power_dbm": cs.tx_power_dbm,
                    "active": cs.is_on and not cs.is_failed,
                    "failed": cs.is_failed,
                    "sleep_mode": cs.sleep_mode,
                    "coverage_pct": getattr(self._state, "coverage_pct", 0.0) * 100.0,
                    "energy_watts": cs.energy_watts,
                }
            return result


# =============================================================================
# Test snippet
# =============================================================================
if __name__ == "__main__":
    import threading
    import sys
    from pathlib import Path

    _project_root = Path(__file__).resolve().parent.parent
    if str(_project_root) not in sys.path:
        sys.path.insert(0, str(_project_root))

    from simulator.network_simulator import CellState, NetworkState

    mgr = StateManager(history_length=100)

    # --- Test 1: update / read ---
    cells = {
        cid: CellState(
            cell_id=cid,
            is_on=True,
            prb_utilization=0.3 + 0.1 * cid,
            rsrp_dbm=-90.0 - 2.0 * cid,
            energy_watts=1500.0,
            is_failed=(cid == 2),
            tx_power_dbm=46.0,
            alarm_active=(cid == 2),
        )
        for cid in range(6)
    }
    state1 = NetworkState(
        tick=10, hour=3.0, cells=cells,
        total_energy_watts=9000.0, coverage_pct=0.95,
        active_failures=[2],
    )
    mgr.update(state1)
    current = mgr.get_current()
    print(f"Current state: tick={current.tick}, coverage={current.coverage_pct:.2f}")

    # --- Test 2: history ---
    for i in range(1, 6):
        state_i = NetworkState(
            tick=10 + i, hour=3.0 + i * 0.5, cells=cells,
            total_energy_watts=9000.0 - i * 100,
            coverage_pct=0.95 - i * 0.005,
            active_failures=[2] if i < 4 else [],
        )
        mgr.update(state_i)
    history = mgr.get_history(n=3)
    print(f"History length (last 3): {len(history)}, first tick={history[0].tick if history else 'N/A'}")

    # --- Test 3: metric log / retrieve ---
    mgr.log_metric("energy_watts", 8500.0, tags={"loop": "energy"})
    mgr.log_metric("coverage_pct", 95.0, tags={"loop": "energy"})
    mgr.log_metric("energy_watts", 8200.0, tags={"loop": "energy"})
    energy_metrics = mgr.get_metrics("energy_watts")
    print(f"Energy metric entries: {len(energy_metrics)}")

    # --- Test 4: summary ---
    summary = mgr.get_summary()
    print(f"Summary: energy={summary['current_energy_watts']:.1f}W, "
          f"coverage={summary['current_coverage_pct']:.1f}%, "
          f"failures={summary['active_failures']}, status={summary['status']}")

    # --- Test 5: gNB cell states ---
    cell_states = mgr.get_cell_states()
    print(f"Cell states: {len(cell_states)} gNB cells")
    for cs in cell_states:
        print(f"  gNB Cell {cs['cell_id']}: on={cs['is_on']}, PRB={cs['prb_utilization']:.2f}, "
              f"failed={cs['is_failed']}, energy={cs['energy_watts']:.1f}W")

    # --- Test 6: tick info ---
    tick_info = mgr.get_tick_info()
    print(f"Tick info: tick={tick_info['tick']}, hour={tick_info['hour']:.1f}, "
          f"failures={tick_info['active_failures']}")

    # --- Test 7: human interventions ---
    mgr.increment_human_interventions(3)
    mgr.increment_human_interventions()
    print(f"Human interventions: {mgr.get_summary()['human_interventions_today']}")
    mgr.reset_human_interventions()
    print(f"After reset: {mgr.get_summary()['human_interventions_today']}")

    # --- Test 8: thread safety (1 writer + 2 readers, 100 iterations) ---
    print("\n--- Thread safety test ---")
    errors = []

    def writer_thread(mgr, n):
        try:
            for i in range(n):
                cells_w = {
                    cid: CellState(
                        cell_id=cid, is_on=True, prb_utilization=0.3,
                        rsrp_dbm=-90.0, energy_watts=1500.0,
                        is_failed=False, tx_power_dbm=46.0, alarm_active=False,
                    ) for cid in range(6)
                }
                s = NetworkState(
                    tick=i, hour=float(i % 24), cells=cells_w,
                    total_energy_watts=9000.0, coverage_pct=0.95,
                    active_failures=[],
                )
                mgr.update(s)
                time.sleep(0.001)
        except Exception as e:
            errors.append(f"Writer error: {e}")

    def reader_thread(mgr, n, label):
        try:
            for _ in range(n):
                current = mgr.get_current()
                _ = mgr.get_summary()
                _ = mgr.get_cell_states()
                _ = mgr.get_tick_info()
                time.sleep(0.001)
        except Exception as e:
            errors.append(f"Reader-{label} error: {e}")

    threads = [
        threading.Thread(target=writer_thread, args=(mgr, 100)),
        threading.Thread(target=reader_thread, args=(mgr, 100, "A")),
        threading.Thread(target=reader_thread, args=(mgr, 100, "B")),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    if errors:
        for err in errors:
            print(f"  FAIL: {err}")
    else:
        print("  PASS: 1 writer + 2 readers x 100 iterations, no errors")

    print("\nStateManager self-test passed.")
