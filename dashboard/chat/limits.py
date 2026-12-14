"""How many questions the public chat answers: per client and in total.

The dashboard needs no login. The limits are there against floods — a script
hammering the chat, a denial of service — not to ration people: an answer
takes tens of seconds, so no one asking questions by hand comes near them.
Sliding windows of one hour, held in the process and shared by every session.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

WINDOW = 3600.0


@dataclass
class RateLimiter:
    per_client: int
    total: int
    clock: Callable[[], float] = time.monotonic
    _clients: dict[str, deque[float]] = field(default_factory=dict, init=False, repr=False)
    _all: deque[float] = field(default_factory=deque, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def allow(self, client: str) -> str | None:
        """Count one question from *client*; ``None`` when allowed, else why not."""
        now = self.clock()
        with self._lock:
            self._expire(now)
            mine = self._clients.setdefault(client, deque())
            if len(mine) >= self.per_client:
                wait = int((mine[0] + WINDOW - now) // 60) + 1
                return f"You have asked {self.per_client} questions this hour. Please try again in {wait} min."
            if len(self._all) >= self.total:
                return "The chat is answering too many questions right now. Please try again later."
            mine.append(now)
            self._all.append(now)
        return None

    def _expire(self, now: float) -> None:
        horizon = now - WINDOW
        while self._all and self._all[0] <= horizon:
            self._all.popleft()
        for key in list(self._clients):
            q = self._clients[key]
            while q and q[0] <= horizon:
                q.popleft()
            if not q:
                del self._clients[key]
