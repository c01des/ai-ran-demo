"""
The work of the healing loop: anomaly checks, outages, false alarms, signal maps.

An outage is a gNB that the simulator takes out of service. Its duration is decided
by the simulator: the AI detects it and compensates it, it does not repair the gNB.
A false alarm is a healthy gNB that the agent declared failed.
"""

from typing import Optional

import numpy as np

from webapp.recorder import mode_of

LIVE_CHECKS = 180    # 30 minutes of checks are sent to the page
MARGIN_TICKS = 12    # the detail of an outage begins 2 minutes before and ends 2 minutes after


class OutageLog:
    """Checks and outages of one day."""

    def __init__(self, engine, neighbours: dict, first_state, last_tick: int, seconds_per_tick: int) -> None:
        self._engine = engine
        self._seconds = seconds_per_tick
        self._neighbours = neighbours
        self._previous = first_state
        self.outages: list[dict] = []
        self._details: list[dict] = []       # same index: maps of the signal
        self.revision = 0                    # changes when a line of the list changes

        # One line per tick, one column per gNB. NaN = not measured
        shape = (last_tick + 1, len(first_state.cells))
        self._scores = np.full(shape, np.nan, dtype=np.float32)
        self._streaks = np.zeros(shape, dtype=np.int32)
        self._tx_power = np.full(shape, np.nan, dtype=np.float32)
        self._note_power(first_state)

    # ------------------------------------------------------------------
    # Writing
    # ------------------------------------------------------------------
    def add_tick(self, after, policies: list, loose_actions: list, injected: list) -> list[dict]:
        """Record one tick.

        Args:
            after: Network after the decisions of this tick.
            policies: New policies of this tick (see PolicyLog).
            loose_actions: E2 actions without policy. "revert-cell_2-cell_0" means
                that gNB 0 stops the compensation of gNB 2.
            injected: Failures that the operator added.

        Returns:
            What happened, for the event list: {"what": ..., "outage": ...}.
        """
        tick, agent = after.tick, self._engine.healing_agent
        if self._engine.healing_on:
            streaks = agent.streaks
            for i, cid in enumerate(after.cells):
                self._scores[tick, i] = agent.last_scores.get(cid, np.nan)
                self._streaks[tick, i] = streaks[cid]
        self._note_power(after)

        news = []
        for cid, cell in after.cells.items():
            if cell.is_failed and not self._previous.cells[cid].is_failed:
                news.append({"what": "failed", "outage": self._open(after, cid, injected)})

        if self._engine.healing_on:
            for cid, first_check in agent.new_failures.items():
                policy = next((p for p in policies if cid in p["failed_gnbs"]), None)
                news.append(self._declare(after, cid, first_check, policy))

        reverted = {int(a["action_id"].split("-")[1].removeprefix("cell_"))
                    for a in loose_actions if a["action_id"].startswith("revert-")}
        for outage in self.outages:
            if outage["gnb"] in reverted and outage["boost_tick"] and not outage["boost_removed_tick"]:
                outage["boost_removed_tick"] = tick
                self.revision += 1

        for outage in self.outages:
            if outage["state"] in ("failed", "compensated") and not after.cells[outage["gnb"]].is_failed:
                outage["state"] = "missed" if outage["declared_tick"] is None else "ended"
                outage["end_tick"] = tick
                outage["duration_s"] = (tick - outage["start_tick"]) * self._seconds
                self.revision += 1
                news.append({"what": "ended", "outage": outage})
        self._previous = after
        return news

    def refresh(self, after) -> None:
        """The operator changed the network inside the same tick."""
        self._previous = after
        self._note_power(after)

    def _note_power(self, state) -> None:
        self._tx_power[state.tick] = [
            c.tx_power_dbm if c.is_on and not c.is_failed else np.nan for c in state.cells.values()
        ]

    def _add(self, gnb: int, kind: str, start_tick: int, maps: dict, **fields) -> dict:
        outage = {
            "index": len(self.outages), "gnb": gnb, "kind": kind, "type": None,
            "by_operator": False, "state": kind, "start_tick": start_tick,
            "declared_tick": None, "boost_tick": None, "boosted": [], "woken": [],
            "boost_removed_tick": None,
            "end_tick": None, "compensation_s": None, "duration_s": None, "policy": None,
            **fields,
        }
        self.outages.append(outage)
        self._details.append(maps)
        self.revision += 1
        return outage

    def _open(self, after, cid: int, injected: list) -> dict:
        event = self._engine.simulator.active_failure(cid)
        maps = {"before": self._map(self._previous), "during": self._map(after), "after": None}
        return self._add(
            cid, "failure", after.tick, maps, state="failed",
            type=event.failure_type.name, by_operator=any(event is e for e in injected),
        )

    def _declare(self, after, cid: int, first_check: int, policy: Optional[dict]) -> dict:
        """The agent declares a gNB failed after 3 checks in a row. It can be wrong."""
        if after.cells[cid].is_failed:
            what = "declared"
            outage = next(o for o in reversed(self.outages) if o["gnb"] == cid)
            outage["state"] = "compensated" if policy and policy["e2_sent"] else "failed"
        else:
            what = "false_alarm"
            outage = self._add(cid, "false_alarm", first_check, {"before": None, "during": None, "after": None})
        outage["declared_tick"] = after.tick
        if policy:
            outage["policy"] = policy["index"]
            # One policy can help two gNBs: keep the neighbours of this one
            outage["boosted"] = sorted(
                a["gnb"] for a in policy["actions"] if a["success"] and a["gnb"] in self._neighbours[cid]
            )
            outage["woken"] = [  # a neighbour that sleeps must wake up to help
                g for g in outage["boosted"] if after.cells[g].is_on and not self._previous.cells[g].is_on
            ]
        if outage["boosted"]:
            outage["boost_tick"] = after.tick
            outage["compensation_s"] = (after.tick - outage["start_tick"]) * self._seconds
            if what == "declared":
                self._details[outage["index"]]["after"] = self._map(after)
        self.revision += 1
        return {"what": what, "outage": outage}

    def _map(self, state) -> dict:
        """Best SS-RSRP at the 150 points of the simulator, for this network state."""
        signal = self._engine.simulator.signal_map(state.cells)
        return {
            "tick": state.tick,
            "coverage_pct": round(100 * state.coverage_pct, 2),
            "modes": [mode_of(c) for c in state.cells.values()],
            "signal_dbm": None if signal is None else [round(float(v), 1) for v in signal],
        }

    # ------------------------------------------------------------------
    # Reading
    # ------------------------------------------------------------------
    @staticmethod
    def _values(row, decimals: int) -> list:
        return [None if np.isnan(v) else round(float(v), decimals) for v in row]

    def checks(self, after_tick: int, now: int) -> list[dict]:
        """Return the checks after a tick, at most the last 30 minutes."""
        first = max(after_tick + 1, now - LIVE_CHECKS + 1, 1)
        return [
            {"tick": t, "scores": None, "streaks": None}
            if np.isnan(self._scores[t]).all() else
            {"tick": t, "scores": self._values(self._scores[t], 4), "streaks": self._streaks[t].tolist()}
            for t in range(first, now + 1)
        ]

    def detail(self, index: int, now: int) -> dict:
        """Return one outage with its scores, powers and signal maps."""
        if not 0 <= index < len(self.outages):
            raise IndexError(index)
        outage = self.outages[index]
        # A false alarm has no end: the gNB never stopped
        end = outage["end_tick"] or (outage["declared_tick"] if outage["kind"] == "false_alarm" else now)
        first = max(0, outage["start_tick"] - MARGIN_TICKS)
        last = min(now, end + MARGIN_TICKS)
        rows, gnb = slice(first, last + 1), outage["gnb"]
        gnbs = self._engine.simulator.get_state().cells
        column = list(gnbs).index(gnb)
        return {
            **outage,
            "ticks": list(range(first, last + 1)),
            "scores": self._values(self._scores[rows, column], 4),
            "streaks": self._streaks[rows, column].tolist(),
            "tx_power_dbm": {
                str(cid): self._values(self._tx_power[rows, i], 1)
                for i, cid in enumerate(gnbs) if cid != gnb
            },
            "maps": self._details[index],
        }
