"""Detects illumination changes that would corrupt colour-based appearance metrics."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from bio_hud.config import LightingConfig


@dataclass(frozen=True)
class LightingState:
    lighting_stable: bool = False
    ambient_luma: float = 0.0
    luma_delta: float = 0.0


class LightingGuard:
    """Tracks mean CIELAB L* (0-100) of the whole frame."""

    def __init__(self, config: LightingConfig) -> None:
        self._config = config
        self._previous: Optional[float] = None
        self._reference: Optional[float] = None
        self._last_timestamp = 0.0
        self._unstable_until = float("-inf")

    def process(self, frame_bgr: np.ndarray, timestamp: float) -> LightingState:
        thumbnail = cv2.resize(frame_bgr, (64, 48), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(thumbnail.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
        luma = float(lab[..., 0].mean())

        if self._previous is None or self._reference is None:
            self._previous = self._reference = luma
            self._last_timestamp = timestamp
            # Cameras ramp their exposure right after opening.
            self._unstable_until = timestamp + self._config.settle_s
            return LightingState(False, luma, 0.0)

        delta = luma - self._previous
        elapsed = max(timestamp - self._last_timestamp, 0.0)
        gain = 1.0 - math.exp(-elapsed / self._config.reference_tau_s)
        self._reference += gain * (luma - self._reference)
        self._previous = luma
        self._last_timestamp = timestamp

        # The slow reference catches ramps that auto-exposure spreads over frames.
        if (
            abs(delta) > self._config.max_frame_delta
            or abs(luma - self._reference) > self._config.max_drift
        ):
            self._unstable_until = timestamp + self._config.settle_s

        usable = self._config.min_luma <= luma <= self._config.max_luma
        return LightingState(usable and timestamp >= self._unstable_until, luma, delta)
