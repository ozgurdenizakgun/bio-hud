"""Notices long uninterrupted stretches in front of the screen."""

from __future__ import annotations

from typing import Optional

from bio_hud.config import BreakConfig


class BreakMonitor:
    def __init__(self, config: BreakConfig) -> None:
        self._config = config
        self._last_seen: Optional[float] = None
        self._next_reminder = 0.0

    def update(self, present: bool, now: float) -> bool:
        """Return True while a reminder should be shown."""
        config = self._config
        if not present:
            return False
        if self._last_seen is None or now - self._last_seen >= config.rest_s:
            self._next_reminder = now + config.work_s
        self._last_seen = now
        if now >= self._next_reminder + config.reminder_s:
            self._next_reminder = now + config.snooze_s
        return now >= self._next_reminder
