"""Per-upstream request limits (sliding windows) and failure cooldowns."""

from __future__ import annotations

from collections import deque

MINUTE = 60.0
DAY = 86400.0


class RateLimiter:
    """Sliding-window counter for requests per minute and per day.

    All methods take the current time explicitly so tests can control the clock.
    """

    def __init__(self, rpm: int | None = None, rpd: int | None = None) -> None:
        self.rpm = rpm
        self.rpd = rpd
        self._stamps: deque[float] = deque()

    def _prune(self, now: float) -> None:
        while self._stamps and now - self._stamps[0] >= DAY:
            self._stamps.popleft()

    def _wait(self, now: float, limit: int | None, window: float) -> float:
        if limit is None:
            return 0.0
        recent = [t for t in self._stamps if now - t < window]
        if len(recent) < limit:
            return 0.0
        return recent[-limit] + window - now

    def retry_after(self, now: float) -> float:
        """Seconds until one more request is allowed; 0 if it is allowed now."""
        self._prune(now)
        return max(self._wait(now, self.rpm, MINUTE), self._wait(now, self.rpd, DAY), 0.0)

    def record(self, now: float) -> None:
        self._prune(now)
        self._stamps.append(now)

    def used_last_minute(self, now: float) -> int:
        return sum(1 for t in self._stamps if now - t < MINUTE)


class Cooldown:
    """Exponential pause after consecutive failures of one upstream."""

    def __init__(self, base_s: float, max_s: float) -> None:
        self.base_s = base_s
        self.max_s = max_s
        self.failures = 0
        self._until = 0.0

    def remaining(self, now: float) -> float:
        return max(self._until - now, 0.0)

    def fail(self, now: float, retry_after: float | None = None) -> float:
        """Register a failure and return the length of the new pause.

        A Retry-After value sent by the upstream is honoured, still capped by max_s.
        """
        self.failures += 1
        pause = min(self.base_s * 2 ** (self.failures - 1), self.max_s)
        if retry_after is not None:
            pause = min(max(pause, retry_after), self.max_s)
        self._until = now + pause
        return pause

    def success(self) -> None:
        self.failures = 0
        self._until = 0.0
