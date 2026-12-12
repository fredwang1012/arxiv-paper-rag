"""Request limits: questions per client per hour and per day across all clients (POST /api/ask), and PDF requests.

In memory, per process: enough for one small server. Behind a proxy, run uvicorn with --proxy-headers (and
--forwarded-allow-ips set to the proxy) so the client address is the visitor's, not the proxy's.
"""
import threading
import time
from collections import defaultdict, deque

HOUR, DAY = 3600.0, 86400.0
MAX_CLIENTS = 10_000  # past this many, idle clients are forgotten at once rather than at the hourly sweep


class RateLimiter:
    def __init__(self, per_client_hour: int, per_day: int, clock=time.monotonic):
        self.per_client_hour, self.per_day, self._clock = per_client_hour, per_day, clock
        self._clients: dict[str, deque[float]] = defaultdict(deque)
        self._all: deque[float] = deque()
        self._lock = threading.Lock()
        self._swept = clock()

    def check(self, client: str) -> float | None:
        """Record one question and return None, or return the seconds to wait when a limit is reached."""
        return self.admit(client)[0]

    def admit(self, client: str) -> tuple[float | None, float | None]:
        """As check, and also the stamp it recorded (None when refused), for refund."""
        now = self._clock()
        with self._lock:
            mine = self._clients[client]
            while mine and now - mine[0] >= HOUR:
                mine.popleft()
            while self._all and now - self._all[0] >= DAY:
                self._all.popleft()
            if self.per_day and len(self._all) >= self.per_day:
                return DAY - (now - self._all[0]), None
            if self.per_client_hour and len(mine) >= self.per_client_hour:
                return HOUR - (now - mine[0]), None
            mine.append(now)
            self._all.append(now)
            self._forget_idle(now)
            return None, now

    def refund(self, client: str, stamp: float) -> None:
        """Take back a question recorded at stamp (it failed before the model wrote anything, so cost nothing)."""
        with self._lock:
            for stamps in (self._clients.get(client), self._all):
                if stamps is not None:
                    try:
                        stamps.remove(stamp)
                    except ValueError:  # already expired from the window
                        pass

    def _forget_idle(self, now: float) -> None:
        """Drop clients whose last question is an hour old: they hold nothing the hourly limit still counts.

        A client's own stamps are trimmed only when it asks again, so an idle client must be found by a sweep. The
        sweep runs once an hour, or at once when the table is over MAX_CLIENTS. Caller holds the lock.
        """
        if now - self._swept < HOUR and len(self._clients) <= MAX_CLIENTS:
            return
        self._swept = now
        for key in [k for k, v in self._clients.items() if not v or now - v[-1] >= HOUR]:
            del self._clients[key]
