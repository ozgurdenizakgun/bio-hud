"""Closed-loop interventions: audio ducking with cooldown and clean restore."""

from __future__ import annotations

import logging
import queue
import subprocess
import sys
import threading
import time
from typing import Callable, Optional

from bio_hud.config import InterventionConfig, Status

log = logging.getLogger(__name__)


class SystemVolume:
    """System output volume, 0-100. Does nothing on platforms without support."""

    def get(self) -> Optional[int]:
        output = self._osascript("output volume of (get volume settings)")
        # Outputs without software volume (HDMI, some DACs) report "missing value".
        return int(output) if output and output.isdigit() else None

    def set(self, level: int) -> None:
        self._osascript(f"set volume output volume {max(0, min(100, level))}")

    @staticmethod
    def _osascript(script: str) -> Optional[str]:
        if sys.platform != "darwin":
            return None
        try:
            result = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True,
                text=True,
                timeout=2.0,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        return result.stdout.strip() if result.returncode == 0 else None


class AudioDucker:
    """Runs volume ramps on its own thread and never fights the user's slider."""

    _DUCK, _RESTORE, _STOP = "duck", "restore", "stop"

    def __init__(self, config: InterventionConfig, volume: Optional[SystemVolume] = None) -> None:
        self._config = config
        self._volume = volume or SystemVolume()
        self._commands: queue.Queue[str] = queue.Queue()
        self._interrupt = threading.Event()
        self._level = config.duck_volume
        # Touched only by the ducker thread.
        self._original: Optional[int] = None
        self._last_set: Optional[int] = None
        self._thread = threading.Thread(target=self._run, name="audio-ducker", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def set_level(self, level: int) -> None:
        """Volume to lower to, from the next time on."""
        self._level = level

    def duck(self) -> None:
        self._submit(self._DUCK)

    def restore(self) -> None:
        self._submit(self._RESTORE)

    def stop(self, timeout: float = 5.0) -> None:
        """Put the volume back at once and end the thread."""
        self._submit(self._STOP)
        if self._thread.is_alive():
            self._thread.join(timeout)

    def _submit(self, command: str) -> None:
        self._commands.put(command)
        self._interrupt.set()

    def _run(self) -> None:
        while True:
            command = self._commands.get()
            self._interrupt.clear()
            # A command queued just before the clear must still cut the ramp short.
            if not self._commands.empty():
                self._interrupt.set()
            if command == self._DUCK:
                self._do_duck()
            elif command == self._RESTORE:
                self._do_restore(self._config.restore_duration_s)
            else:
                self._do_restore(0.0)
                return

    def _do_duck(self) -> None:
        current = self._volume.get()
        if current is None or current <= self._level:
            return
        if self._original is None or self._user_moved(current):
            self._original = current
        self._last_set = current
        self._ramp(current, self._level, self._config.duck_duration_s)

    def _do_restore(self, duration: float) -> None:
        if self._original is None:
            return
        # One slow system call must not leave the user with a quiet computer.
        current = next(
            (level for level in (self._volume.get() for _ in range(3)) if level is not None), None
        )
        if current is None:
            log.warning("Could not read the volume to restore it")
            return
        if self._user_moved(current):
            self._release()
            return
        if self._ramp(current, self._original, duration):
            self._release()

    def _ramp(self, start: int, target: int, duration: float) -> bool:
        """Return True once the target is reached, False if cut short."""
        steps = self._config.ramp_steps if duration > 0 else 1
        for step in range(1, steps + 1):
            if duration > 0:
                if self._interrupt.wait(duration / steps):
                    return False
                current = self._volume.get()
                if current is None or self._user_moved(current):
                    self._release()
                    return False
            level = round(start + (target - start) * step / steps)
            self._volume.set(level)
            self._last_set = level
        return True

    def _user_moved(self, current: int) -> bool:
        return (
            self._last_set is not None
            and abs(current - self._last_set) > self._config.user_change_tolerance
        )

    def _release(self) -> None:
        self._original = None
        self._last_set = None


class InterventionManager:
    """Decides when to intervene. Cheap; every method runs on the GUI thread.

    The visual alert is always on unless muted. Lowering the volume is opt-in.
    """

    _TRACKED = (Status.OPTIMAL, Status.ELEVATED, Status.OVERLOAD)

    def __init__(
        self,
        config: InterventionConfig,
        ducker: AudioDucker,
        on_alert: Callable[[], None],
        clock: Callable[[], float] = time.monotonic,
        audio_enabled: bool = False,
    ) -> None:
        self._config = config
        self._ducker = ducker
        self._on_alert = on_alert
        self._clock = clock
        self._audio_enabled = audio_enabled
        self._blocked = False
        self._muted_until = float("-inf")
        self._previous = Status.NO_TARGET
        self._armed = False
        self._active = False
        self._last_fired = float("-inf")
        self._last_tracked = float("-inf")
        self._optimal_since: Optional[float] = None

    @property
    def active(self) -> bool:
        """True while the volume is lowered."""
        return self._active

    @property
    def muted(self) -> bool:
        return self._clock() < self._muted_until

    @property
    def blocked(self) -> bool:
        return self._blocked

    def set_audio_enabled(self, enabled: bool) -> None:
        self._audio_enabled = enabled
        if not enabled:
            self.release()

    def set_blocked(self, blocked: bool) -> None:
        """No interventions while an excluded application is in front."""
        self._blocked = blocked
        if blocked:
            self.release()

    def mute(self, seconds: float) -> None:
        self._muted_until = self._clock() + seconds
        self.release()

    def unmute(self) -> None:
        self._muted_until = float("-inf")

    def release(self) -> None:
        """Put the volume back now."""
        if self._active:
            self._active = False
            self._ducker.restore()

    def tick(self) -> None:
        """Call regularly, also when no readings arrive: never leave the volume down."""
        if not self._active:
            return
        now = self._clock()
        if now - self._last_tracked >= self._config.signal_lost_s:
            log.info("Pulse lost; restoring audio")
            self.release()
        elif now - self._last_fired >= self._config.max_active_s:
            log.info("Longest intervention reached; restoring audio")
            self.release()

    def update(self, status: Status) -> None:
        now = self._clock()
        if status in self._TRACKED:
            self._last_tracked = now
        if status is Status.OVERLOAD:
            # An overload that begins during cooldown fires when the cooldown ends.
            if self._previous is not Status.OVERLOAD:
                self._armed = True
            ready = self._armed and now - self._last_fired >= self._config.cooldown_s
            if ready and not self._blocked and not self.muted:
                self._fire(now)
        else:
            self._armed = False

        if status is Status.OPTIMAL:
            if self._optimal_since is None:
                self._optimal_since = now
            if self._active and now - self._optimal_since >= self._config.recovery_s:
                log.info("Recovery confirmed; restoring audio")
                self.release()
        else:
            self._optimal_since = None
        self._previous = status
        self.tick()

    def _fire(self, now: float) -> None:
        log.info("Overload alert triggered")
        self._armed = False
        self._last_fired = now
        if self._audio_enabled:
            self._active = True
            self._ducker.duck()
        self._on_alert()
