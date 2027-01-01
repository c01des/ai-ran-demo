"""
Keeps the history of one simulated day, for the charts and the tables.

It only reads the engine. The energy numbers are added tick by tick, exactly as
in measure_day() of benchmark/run_benchmark.py.
"""

JOULES_PER_KWH = 3.6e6


def kpi(kpi_id: str, name: str, unit: str, decimals: int, scope: str = "gnb") -> dict:
    return {"id": kpi_id, "name": name, "unit": unit, "decimals": decimals, "scope": scope}


# The values of one interval of 5 minutes. Scope "gnb" = one value per gNB.
KPIS = [
    kpi("power_w", "Power of the network, mean", "W", 0, "network"),
    kpi("all_active_w", "Power of the twin with no gNB asleep, mean", "W", 0, "network"),
    kpi("saved_pct", "Power saved against the twin", "%", 1, "network"),
    kpi("coverage_min_pct", "Coverage, lowest value", "%", 1, "network"),
    kpi("gnbs_asleep", "gNBs asleep, at the end", "", 0, "network"),
    kpi("prb_pct", "PRB load, mean", "%", 1),
    kpi("gnb_power_w", "Power, mean", "W", 0),
    kpi("tx_power_dbm", "Tx power, at the end", "dBm", 1),
    kpi("ss_rsrp_dbm", "SS-RSRP at the cell edge, at the end", "dBm", 1),
    kpi("ss_rsrq_db", "SS-RSRQ, at the end", "dB", 1),
    kpi("cqi", "CQI, at the end", "", 0),
    kpi("mcs", "MCS, at the end", "", 0),
    kpi("mimo_layers", "MIMO layers, at the end", "", 0),
    kpi("score_min", "Anomaly score, lowest value", "", 3),
]


def share(part: float, whole: float):
    """Return a percentage, or None if there is nothing to compare with."""
    return round(100 * part / whole, 3) if whole else None


def mode_of(cell) -> str:
    """Return the mode to display: a failed gNB is not "asleep"."""
    return "failed" if cell.is_failed else cell.sleep_mode


def count_asleep(state) -> int:
    return sum(not c.is_on and not c.is_failed for c in state.cells.values())


def signal_values(cell) -> dict:
    """Radio values of one gNB. A gNB that is asleep or failed sends no signal: None."""
    sends = cell.is_on and not cell.is_failed
    return {
        "tx_power_dbm": round(cell.tx_power_dbm, 1) if sends else None,
        "ss_rsrp_dbm": round(cell.rsrp_dbm, 1) if sends else None,
        "ss_rsrq_db": round(cell.ss_rsrq_db, 1) if sends else None,
        "cqi": cell.cqi if sends else None,
        "mcs": cell.mcs if sends else None,
        "mimo_layers": cell.mimo_layers_active if sends else None,
    }


class DayRecorder:
    """History of one day: intervals of 5 minutes, mode changes and decisions."""

    def __init__(self, first_state, seconds_per_tick: int, ticks_per_interval: int) -> None:
        self._seconds = seconds_per_tick
        self._ticks_per_interval = ticks_per_interval

        self.intervals: list[dict] = []
        self.mode_changes: list[dict] = []
        self.decisions: list[dict] = []

        self._used = self._all_active = 0.0            # W, sum of all ticks
        self._start_interval(len(first_state.cells))
        self._offered = self._unserved = 0.0           # PRB load, sum of all ticks
        self._lowest_coverage = first_state.coverage_pct
        self._modes: dict[int, str] = {}
        self.note_modes(first_state)

    def _start_interval(self, gnb_count: int) -> None:
        self._interval_used = self._interval_all_active = 0.0  # W, sum of this interval
        self._interval_gnb_power = [0.0] * gnb_count
        self._interval_coverage = 1.0
        self._interval_scores: list = [None] * gnb_count

    def add_tick(self, state, after, scores=None) -> None:
        """Record one tick.

        Args:
            state: Network during this tick. Its power is the power to count.
            after: Network after the decisions of this tick.
            scores: Anomaly score per gNB, None if the healing loop is off.
        """
        self._used += state.total_energy_watts
        self._all_active += state.all_active_watts
        self._interval_used += state.total_energy_watts
        self._interval_all_active += state.all_active_watts
        for i, cell in enumerate(state.cells.values()):
            self._interval_gnb_power[i] += cell.energy_watts
            self._offered += cell.prb_utilization
            if not cell.is_on and not cell.is_failed:
                self._unserved += cell.prb_utilization
        self._lowest_coverage = min(self._lowest_coverage, state.coverage_pct)
        self._interval_coverage = min(self._interval_coverage, state.coverage_pct)
        if scores:
            self._interval_scores = [
                value if low is None else min(low, value)
                for low, value in zip(self._interval_scores, scores)
            ]
        self.note_modes(after)

        if state.tick % self._ticks_per_interval == 0:
            signals = [signal_values(c) for c in after.cells.values()]
            self.intervals.append({
                "tick": state.tick,
                "power_w": round(self._interval_used / self._ticks_per_interval, 1),
                "all_active_w": round(self._interval_all_active / self._ticks_per_interval, 1),
                "saved_pct": share(
                    self._interval_all_active - self._interval_used, self._interval_all_active
                ),
                "coverage_min_pct": round(100 * self._interval_coverage, 2),
                "gnbs_asleep": count_asleep(after),
                "prb_pct": [round(100 * c.load, 2) for c in state.cells.values()],
                "gnb_power_w": [
                    round(total / self._ticks_per_interval, 1) for total in self._interval_gnb_power
                ],
                **{name: [s[name] for s in signals] for name in signals[0]},
                "score_min": [None if v is None else round(v, 4) for v in self._interval_scores],
                "decision": None,  # number of the energy decision of this tick
            })
            self._start_interval(len(state.cells))

    def add_decision(self, decision: dict) -> None:
        """Record the energy decision of the interval that has just ended."""
        self.intervals[-1]["decision"] = len(self.decisions)
        self.decisions.append(decision)

    def note_modes(self, state) -> None:
        for cid, cell in state.cells.items():
            if self._modes.get(cid) != mode_of(cell):
                self._modes[cid] = mode_of(cell)
                self.mode_changes.append({"tick": state.tick, "gnb": cid, "mode": mode_of(cell)})

    def totals(self) -> dict:
        """Return the sums since 00:00. A share is None before the first tick."""
        return {
            "energy_used_kwh": round(self._used * self._seconds / JOULES_PER_KWH, 3),
            "energy_all_active_kwh": round(self._all_active * self._seconds / JOULES_PER_KWH, 3),
            "energy_saved_pct": share(self._all_active - self._used, self._all_active),
            "unserved_traffic_pct": share(self._unserved, self._offered),
            "coverage_min_pct": round(100 * self._lowest_coverage, 2),
        }


def describe_decision(state, after, engine, policy_sent: bool, e2_actions: int) -> dict:
    """Return the last energy decision: what PPO read, what it proposed, what happened.

    Args:
        state: Network that PPO read.
        after: Network after the decision was applied.
        engine: The SimulationSession that has just run the energy loop.
        policy_sent: False if the confidence was too low to send the policy.
        e2_actions: Number of E2 actions sent by the energy xApp in this cycle.
    """
    decision = engine.energy_rapp.last_decision
    verdicts = {}
    if policy_sent:
        for line in engine.energy_xapp.get_decisions(len(state.cells)):
            verdicts[int(line["cell_id"].removeprefix("cell_"))] = line
    # The wake-ups decided by the guard itself carry its name (see EnergyXApp.run_cycle)
    log = engine.e2_client.get_action_log(e2_actions) if e2_actions else []
    woken = {a["action_id"] for a in log if a["action_id"].startswith("guard-")}

    gnbs = []
    for cid, cell in state.cells.items():
        line = verdicts.get(cid)
        gnbs.append({
            "id": cid,
            "load_pct": round(100 * cell.load, 2),
            "mode_before": mode_of(cell),
            "ss_rsrp_dbm": round(cell.rsrp_dbm, 1),
            "ss_rsrq_db": round(cell.ss_rsrq_db, 1),
            "cqi": cell.cqi,
            "mcs": cell.mcs,
            "mimo_layers": cell.mimo_layers_active,
            "proposed": decision.actions[cid]["sleep_mode"],
            "verdict": "not_sent" if line is None else "approved" if line["approved"] else "blocked",
            "reason": "" if line is None or line["approved"] else line["reason"].removeprefix("BLOCKED: "),
            "woken_by_guard": f"guard-cell_{cid}" in woken,
            "mode_after": mode_of(after.cells[cid]),
        })
    return {
        "tick": state.tick,
        "confidence_pct": round(100 * decision.confidence, 1),
        "decision_time_ms": round(decision.decision_time_ms, 2),
        "policy_sent": policy_sent,
        "power_before_w": round(state.total_energy_watts),
        "power_after_w": round(after.total_energy_watts),
        "coverage_before_pct": round(100 * state.coverage_pct, 2),
        "coverage_after_pct": round(100 * after.coverage_pct, 2),
        "gnbs": gnbs,
    }
