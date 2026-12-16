"""Typing rhythm without ever seeing what is typed.

macOS keeps a running total of key presses. Reading that total tells when a key went
down, not which one. The delete key is the only key whose state is looked at.
"""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from bio_hud.config import TypingConfig

log = logging.getLogger(__name__)

_FRAMEWORK = "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
_COMBINED_SESSION = 0
_KEY_DOWN = 10
_DELETE_KEY = 51


@dataclass(frozen=True)
class TypingSummary:
    """Rates are None until the window holds enough keys."""

    keys: int = 0
    idle_s: float = float("inf")
    # Presses of the delete key per key.
    error_rate: Optional[float] = None
    # Spread of the pauses between keys, relative to the typical pause.
    variability: Optional[float] = None


class TypingStats:
    """Sliding window over key times. No key identities are kept."""

    def __init__(self, config: TypingConfig) -> None:
        self._config = config
        # (time, keys, deletes, pause since the previous key or NaN)
        self._events: deque[tuple[float, int, int, float]] = deque()
        self._last_key: Optional[float] = None

    def record(self, now: float, keys: int, deletes: int) -> None:
        if not keys and not deletes:
            return
        pause = float("nan")
        # Two keys within one poll have no measurable pause between them.
        if keys == 1 and self._last_key is not None:
            gap = now - self._last_key
            if gap <= self._config.max_pause_s:
                pause = gap
        self._last_key = now
        self._events.append((now, keys, deletes, pause))

    def summary(self, now: float) -> TypingSummary:
        horizon = now - self._config.window_s
        while self._events and self._events[0][0] < horizon:
            self._events.popleft()
        idle = float("inf") if self._last_key is None else now - self._last_key
        keys = sum(event[1] for event in self._events)
        if keys < self._config.min_keys:
            return TypingSummary(keys, idle)
        deletes = sum(event[2] for event in self._events)
        pauses = np.array([event[3] for event in self._events])
        pauses = pauses[~np.isnan(pauses)]
        variability = None
        if len(pauses) >= self._config.min_keys // 2:
            low, middle, high = np.percentile(pauses, (25, 50, 75))
            variability = float((high - low) / middle)
        return TypingSummary(keys, idle, deletes / keys, variability)


class _MacKeyCounter:
    """Needs no permission: neither call reveals which other keys are pressed."""

    def __init__(self) -> None:
        library = ctypes.CDLL(_FRAMEWORK)
        self._count = library.CGEventSourceCounterForEventType
        self._count.restype = ctypes.c_uint32
        self._count.argtypes = [ctypes.c_int32, ctypes.c_uint32]
        self._pressed = library.CGEventSourceKeyState
        self._pressed.restype = ctypes.c_bool
        self._pressed.argtypes = [ctypes.c_int32, ctypes.c_uint16]
        self._total = self._count(_COMBINED_SESSION, _KEY_DOWN)
        self._deleting = False

    def poll(self) -> tuple[int, int]:
        """Return new key presses and new presses of the delete key."""
        total = self._count(_COMBINED_SESSION, _KEY_DOWN)
        keys = (total - self._total) & 0xFFFFFFFF
        self._total = total
        deleting = self._pressed(_COMBINED_SESSION, _DELETE_KEY)
        started = deleting and not self._deleting
        self._deleting = deleting
        return keys, int(started)


class TypingRhythm:
    """Polls on a daemon thread while started."""

    def __init__(self, config: TypingConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._stats = TypingStats(config)
        self._stop: Optional[threading.Event] = None

    @staticmethod
    def supported() -> bool:
        return sys.platform == "darwin"

    def start(self) -> None:
        if self._stop is not None or not self.supported():
            return
        self._stop = threading.Event()
        threading.Thread(
            target=self._run, args=(self._stop,), name="typing-rhythm", daemon=True
        ).start()

    def stop(self) -> None:
        """Stop counting and forget the window."""
        if self._stop is not None:
            self._stop.set()
            self._stop = None
        with self._lock:
            self._stats = TypingStats(self._config)

    def summary(self) -> TypingSummary:
        with self._lock:
            return self._stats.summary(time.monotonic())

    def _run(self, stop: threading.Event) -> None:
        try:
            counter = _MacKeyCounter()
        except (OSError, AttributeError):
            log.exception("Typing rhythm is unavailable")
            return
        while not stop.wait(self._config.poll_s):
            keys, deletes = counter.poll()
            if keys or deletes:
                with self._lock:
                    self._stats.record(time.monotonic(), keys, deletes)
