"""
The simulation of one visitor: a clock for one simulated day (simulated_day.py).

The clock has no thread. The page asks for news four times per second, and
catch_up() runs the ticks that are due. When nobody watches, nothing runs.
"""

import threading
import time
from itertools import count
from typing import TYPE_CHECKING, Any, Callable, Optional

from webapp.simulated_day import SCENARIOS, SimulatedDay

if TYPE_CHECKING:  # models.py loads PyTorch. The version in the browser has its own models
    from webapp.models import Models

SPEEDS = (1, 10, 60)          # simulated seconds per real second
LONGEST_GAP_S = 1.0           # after a longer silence the clock waits, it does not jump
CALCULATION_TIME_S = 0.15     # longest time of one catch_up() when it skips forward

_run_numbers = count(1)


class DayFinished(Exception):
    """The day is at 24:00, so nothing can change any more."""


class DemoSession:
    """One simulated day that can be played, paused, skipped and restarted."""

    def __init__(
        self,
        models: "Models",
        scenario: str = "normal_day",
        start_hour: int = 6,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Create the simulation.

        Args:
            models: Trained models, shared by all visitors.
            scenario: A key of SCENARIOS.
            start_hour: The day always begins at 00:00. The hours before
                start_hour are calculated at once, so the page is not empty.
            clock: Real time in seconds. The tests use their own clock.
        """
        self._models = models
        self._clock = clock
        self._start_hour = start_hour
        self._lock = threading.RLock()  # the stream and the buttons use the same object

        self._revision = 0
        self.last_used = clock()
        self.speed = SPEEDS[-1]
        self.reset(scenario)

    # ------------------------------------------------------------------
    # Buttons
    # ------------------------------------------------------------------
    def reset(self, scenario: str) -> None:
        """Start the day again, with the same or with another scenario."""
        if scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario: {scenario}")
        day = SimulatedDay(self._models, scenario)
        with self._lock:
            self.scenario = scenario
            self._run = next(_run_numbers)
            self.day = day
            self._owed = 0.0            # ticks that are due, with their fraction
            self._last_call = self._clock()
            self._target: Optional[int] = None
            self.running = True
            self._touch()
            if self._start_hour:
                self.skip(self._start_hour * self._ticks_per_hour)

    def set_clock(self, running: bool, speed: int) -> None:
        """Play or pause, and choose the speed."""
        if speed not in SPEEDS:
            raise ValueError(f"unknown speed: {speed}")
        with self._lock:
            self.running = running and self.tick < self.day.last_tick
            self.speed = speed
            self._owed = 0.0
            self._last_call = self._clock()
            self._touch()

    def skip(self, tick: int) -> None:
        """Calculate forward to a tick without waiting. No tick is left out."""
        with self._lock:
            target = min(tick, self.day.last_tick)
            self._target = target if target > self.tick else None
            self._touch()

    def skip_to_next_hour(self) -> None:
        self.skip((self.tick // self._ticks_per_hour + 1) * self._ticks_per_hour)

    def skip_to_end_of_day(self) -> None:
        self.skip(self.day.last_tick)

    # ------------------------------------------------------------------
    # Clock
    # ------------------------------------------------------------------
    @property
    def tick(self) -> int:
        return self.day.state.tick

    @property
    def skipping(self) -> bool:
        return self._target is not None

    @property
    def _ticks_per_hour(self) -> int:
        return 3600 // self.day.seconds_per_tick

    def catch_up(self) -> None:
        """Run the ticks that are due since the last call."""
        with self._lock:
            now = self._clock()
            elapsed, self._last_call = min(now - self._last_call, LONGEST_GAP_S), now
            if self.skipping:
                due = self._target - self.tick
            elif self.running:
                self._owed += elapsed * self.speed / self.day.seconds_per_tick
                due = int(self._owed + 1e-9)
                self._owed -= due
            else:
                due = 0

            stop_at = time.monotonic() + CALCULATION_TIME_S
            for _ in range(min(due, self.day.last_tick - self.tick)):
                self.day.run_tick()
                if time.monotonic() > stop_at:
                    break
            if due:
                self._touch()
            if self.skipping and self.tick >= self._target:
                self._target = None
            if self.tick >= self.day.last_tick and self.running:
                self.running = False
                self._touch()

    def _touch(self) -> None:
        self._revision += 1
        self.last_used = self._clock()

    # ------------------------------------------------------------------
    # Operator and page
    # ------------------------------------------------------------------
    def act(self, action: Callable[[SimulatedDay], Any]) -> Any:
        """Execute an action of the operator between two ticks."""
        with self._lock:
            if self.tick >= self.day.last_tick:
                raise DayFinished
            result = action(self.day)
            self._touch()
            return result

    def read(self, question: Callable[[SimulatedDay], Any]) -> Any:
        """Read a detail of the day while no tick runs."""
        with self._lock:
            return question(self.day)

    def decision(self, index: int) -> dict:
        return self.read(lambda day: day.decision(index))

    def message(self, after: Optional[dict] = None) -> Optional[dict]:
        """Return the present state and the part of the history that is new.

        Args:
            after: The last message that this visitor received. None = first one.

        Returns:
            The message, or None if nothing changed.
        """
        with self._lock:
            if after and after["revision"] == self._revision:
                return None
            same_day = after is not None and after["run"] == self._run
            return {
                "run": self._run,
                "revision": self._revision,
                "scenario": self.scenario,
                "running": self.running,
                "speed": self.speed,
                "skipping_to": self._target,
                **self.day.news(after if same_day else None),
            }
