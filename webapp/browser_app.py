"""
The demo without a server. Pyodide runs this file in the browser of the visitor.

browser/engine_worker.js calls two functions:
    answer(name, arguments)  one function of browser/api.js, for example "setClock"
    news()                   the message that the server sends 4 times per second

The simulation, its checks and its texts are the same as with the server (server.py).
"""

import json
from typing import Any, Optional

from webapp.demo_session import SPEEDS, DayFinished, DemoSession
from webapp.light_models import LightModels
from webapp.simulated_day import FAILURE_DURATIONS, FAILURE_TYPES, SCENARIOS, NotPossible
from simulator.network_simulator import SLEEP_MODES

LONGEST_INTENT = 200


class WrongValue(Exception):
    """The value is not in the list of possible values."""


def check(condition: bool) -> None:
    if not condition:
        raise WrongValue


class BrowserApp:
    """One visitor, one simulation."""

    def __init__(self) -> None:
        self._models = LightModels()
        self._demo: Optional[DemoSession] = None
        self._last: Optional[dict] = None
        self._actions = {
            "startSession": self._start,
            "getDecision": lambda _, index: self._day().decision(index),
            "getPolicy": lambda _, index: self._day().policy(index),
            "getOutage": lambda _, index: self._day().outage(index),
            "setClock": self._set_clock,
            "skip": self._skip,
            "reset": self._reset,
            "setLoops": self._set_loops,
            "injectFailure": self._inject_failure,
            "requestMode": self._request_mode,
            "sendIntent": self._send_intent,
            "removeIntents": lambda _: self._act(lambda day: day.remove_intents()),
        }

    # ------------------------------------------------------------------
    # Calls of the page
    # ------------------------------------------------------------------
    def answer(self, name: str, arguments: str) -> str:
        """Execute one call. Arguments and answer are JSON texts."""
        try:
            check(name in self._actions)
            content = self._actions[name](*json.loads(arguments))
            status = 201 if name == "startSession" else 204 if content is None else 200
        except (WrongValue, TypeError):
            status, content = 422, {"detail": "This value is not possible."}
        except (IndexError, KeyError):
            status, content = 404, {"detail": "There is no entry with this number."}
        except NotPossible as problem:
            status, content = 409, {"detail": str(problem)}
        except DayFinished:
            status, content = 409, {"detail": "The day is finished. Press Reset to start it again."}
        return json.dumps({"status": status, "content": content})

    def news(self) -> Optional[str]:
        """Run the ticks that are due. Return the new message, or None if nothing changed."""
        if self._demo is None:
            return None
        self._demo.catch_up()
        message = self._demo.message(after=self._last)
        if message is None:
            return None
        self._last = message
        return json.dumps(message, separators=(",", ":"))

    def forget(self) -> None:
        """The next message contains the complete day again."""
        self._last = None

    @property
    def skipping(self) -> bool:
        return self._demo is not None and self._demo.skipping

    # ------------------------------------------------------------------
    # The actions. The first argument "_" is the number of the simulation
    # ------------------------------------------------------------------
    def _day(self) -> DemoSession:
        if self._demo is None:
            raise KeyError("no simulation")
        return self._demo.day

    def _act(self, action) -> Any:
        self._day()
        return self._demo.act(action)

    def _start(self, scenario: str) -> dict:
        check(scenario in SCENARIOS)
        self._demo, self._last = DemoSession(self._models, scenario), None
        return {"id": "browser"}

    def _set_clock(self, _, running: bool, speed: int) -> None:
        check(isinstance(running, bool) and speed in SPEEDS)
        self._day()
        self._demo.set_clock(running, speed)

    def _skip(self, _, to: str) -> None:
        check(to in ("next_hour", "end_of_day"))
        self._day()
        self._demo.skip_to_next_hour() if to == "next_hour" else self._demo.skip_to_end_of_day()

    def _reset(self, _, scenario: str) -> None:
        check(scenario in SCENARIOS)
        self._day()
        self._demo.reset(scenario)

    def _set_loops(self, _, loops: dict) -> None:
        check(set(loops) == {"energy", "healing"} and all(isinstance(on, bool) for on in loops.values()))
        self._act(lambda day: day.set_loops(loops["energy"], loops["healing"]))

    def _inject_failure(self, _, gnb: int, failure_type: str, ticks: int) -> dict:
        check(failure_type in FAILURE_TYPES and ticks in FAILURE_DURATIONS)
        return self._act(lambda day: day.inject_failure(gnb, failure_type, ticks))

    def _request_mode(self, _, gnbs: list, mode: str) -> dict:
        check(0 < len(gnbs) <= 6 and mode in SLEEP_MODES)
        return self._act(lambda day: day.request_mode(sorted(set(gnbs)), mode))

    def _send_intent(self, _, text: str) -> dict:
        check(0 < len(text) <= LONGEST_INTENT)
        return self._act(lambda day: day.submit_intent(text))
