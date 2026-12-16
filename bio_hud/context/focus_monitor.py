"""Flow detection, and early signs of fatigue from typing together with the pulse."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from bio_hud.config import FatigueConfig, FlowConfig, Status
from bio_hud.context.typing_rhythm import TypingSummary
from bio_hud.context.window_watcher import MEDIA, SOCIAL
from bio_hud.dsp.rppg_engine import BiometricSnapshot


class FlowMonitor:
    """True while the user should be left alone."""

    def __init__(self, config: FlowConfig) -> None:
        self._config = config
        self._app = ""
        self._since = 0.0
        self._away_since: Optional[float] = None
        self._raised_at = float("-inf")
        self._entered: Optional[float] = None

    @property
    def active(self) -> bool:
        return self._entered is not None

    def focused_s(self, now: float) -> float:
        """How long the current application has been in front."""
        return now - self._since if self._app else 0.0

    def reset(self) -> None:
        self._app = ""
        self._entered = None
        self._away_since = None

    def update(
        self, app: str, category: str, status: Status, typing: TypingSummary, now: float
    ) -> bool:
        config = self._config
        self._follow(app, now)
        if status in (Status.ELEVATED, Status.OVERLOAD):
            self._raised_at = now
        working = bool(self._app) and category not in (MEDIA, SOCIAL)
        if self._entered is not None:
            ended = (
                not working
                or status is Status.OVERLOAD
                or typing.idle_s > config.max_idle_s
                or now - self._entered >= config.max_flow_s
            )
            if ended:
                # The next flow has to be earned again.
                self._entered = None
                self._since = now
        elif (
            working
            and self._away_since is None
            and now - self._since >= config.enter_s
            and now - self._raised_at >= config.calm_s
            and typing.keys >= config.min_keys
            and typing.idle_s <= config.enter_idle_s
        ):
            self._entered = now
        return self.active

    def _follow(self, app: str, now: float) -> None:
        """A short look at another window does not end the stretch."""
        if app == self._app:
            self._away_since = None
        elif not self._app:
            self._app, self._since = app, now
        elif self._away_since is None:
            self._away_since = now
        elif now - self._away_since >= self._config.detour_s:
            self._app, self._since, self._away_since = app, now, None
            self._entered = None


@dataclass(frozen=True)
class FatigueAlert:
    error_rise_pct: float
    # True: HRV fell. False: HRV was not measurable, but the pulse rose.
    hrv_dropped: bool


class FatigueMonitor:
    """Fires only when typing and pulse both leave the personal normal."""

    def __init__(self, config: FatigueConfig, samples: list[float]) -> None:
        self._config = config
        # Error rates of earlier calm windows; the caller stores them.
        self.samples = list(samples[-config.max_samples :])
        self._next_sample: Optional[float] = None
        self._suspect_since: Optional[float] = None
        self._alert: Optional[FatigueAlert] = None
        self._alert_until = float("-inf")
        self._quiet_until = float("-inf")

    @property
    def baseline(self) -> Optional[float]:
        if len(self.samples) < self._config.min_samples:
            return None
        return float(np.median(self.samples))

    def update(
        self, typing: TypingSummary, snapshot: BiometricSnapshot, now: float
    ) -> Optional[FatigueAlert]:
        """Return the alert while it should be shown."""
        config = self._config
        if now < self._alert_until:
            return self._alert
        finding = self._evaluate(typing, snapshot)
        if finding is None:
            self._suspect_since = None
            self._learn(typing, snapshot, now)
            return None
        if self._suspect_since is None:
            self._suspect_since = now
        if now - self._suspect_since < config.confirm_s or now < self._quiet_until:
            return None
        self._alert = finding
        self._alert_until = now + config.show_s
        self._quiet_until = now + config.cooldown_s
        return finding

    def _evaluate(
        self, typing: TypingSummary, snapshot: BiometricSnapshot
    ) -> Optional[FatigueAlert]:
        config, baseline = self._config, self.baseline
        if baseline is None or typing.error_rate is None or snapshot.baseline_bpm is None:
            return None
        rise = typing.error_rate - baseline
        # The second bar keeps 1 % against 0.7 % from counting as a 40 % rise.
        if rise < config.error_rise * baseline or rise < config.min_error_rise:
            return None
        percent = 100.0 * rise / max(baseline, config.min_error_rise)
        if snapshot.rmssd is not None and snapshot.baseline_rmssd is not None:
            dropped = snapshot.rmssd <= (1.0 - config.hrv_drop) * snapshot.baseline_rmssd
            return FatigueAlert(percent, True) if dropped else None
        if snapshot.bpm is None or snapshot.bpm < snapshot.baseline_bpm + config.bpm_rise:
            return None
        return FatigueAlert(percent, False)

    def _learn(self, typing: TypingSummary, snapshot: BiometricSnapshot, now: float) -> None:
        if self._next_sample is None:
            self._next_sample = now + self._config.sample_s
        raised = snapshot.status in (Status.ELEVATED, Status.OVERLOAD)
        if now < self._next_sample or typing.error_rate is None or raised:
            return
        self._next_sample = now + self._config.sample_s
        self.samples = [*self.samples, round(typing.error_rate, 4)][-self._config.max_samples :]
