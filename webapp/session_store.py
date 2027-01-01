"""The simulations of all visitors, with a limit and an expiry time."""

import secrets
import threading
import time
from typing import Callable

from webapp.demo_session import DemoSession
from webapp.models import Models


IDLE_WHEN_FULL_S = 60  # when the server is full, a place is free after this time


class NoFreeSession(Exception):
    """The maximum number of simulations is reached."""


class SessionStore:
    """Creates, finds and removes DemoSession objects."""

    def __init__(
        self,
        models: Models,
        max_sessions: int = 8,
        idle_seconds: float = 600,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_sessions = max_sessions
        self._models = models
        self._idle_seconds = idle_seconds
        self._clock = clock
        self._sessions: dict[str, DemoSession] = {}
        self._lock = threading.Lock()

    def create(self, scenario: str) -> str:
        """Start a simulation and return its identifier."""
        with self._lock:
            self._remove_inactive(self._idle_seconds)
            if len(self._sessions) >= self.max_sessions:
                self._remove_inactive(IDLE_WHEN_FULL_S)
            if len(self._sessions) >= self.max_sessions:
                raise NoFreeSession
            session_id = secrets.token_urlsafe(16)
            self._sessions[session_id] = DemoSession(self._models, scenario, clock=self._clock)
            return session_id

    def get(self, session_id: str) -> DemoSession:
        """Return a simulation. Raises KeyError if it is unknown or removed."""
        with self._lock:
            self._remove_inactive(self._idle_seconds)
            return self._sessions[session_id]

    def _remove_inactive(self, idle_seconds: float) -> None:
        """Remove the simulations that did not move and got no click for this time."""
        oldest = self._clock() - idle_seconds
        self._sessions = {k: s for k, s in self._sessions.items() if s.last_used > oldest}
