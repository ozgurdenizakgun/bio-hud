"""Follows a weak pulse by adding up evidence over time.

One noisy window cannot tell a weak pulse from chance, but a real pulse keeps
returning to the same rate while chance peaks wander. A probability over all rates
is therefore carried from second to second instead of judging every window alone.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from bio_hud.config import DspConfig


class PulseTracker:
    """Feed the newest pulse wave about once a second."""

    def __init__(self, config: DspConfig) -> None:
        self._config = config
        low, high = (60.0 * hz for hz in config.band_hz)
        self.rates = np.arange(low, high + 0.5, 1.0)
        distance = self.rates[:, None] - self.rates[None, :]
        drift = np.exp(-0.5 * (distance / config.track_drift_bpm) ** 2)
        self._drift = drift / drift.sum(axis=0)
        self._near = np.abs(distance) <= config.track_tolerance_bpm
        self._uniform = np.full(len(self.rates), 1.0 / len(self.rates))
        self._updated: Optional[float] = None
        self.reset()

    def reset(self) -> None:
        self._belief = self._uniform.copy()
        self._updated = None

    def update(self, bvp: np.ndarray, now: float) -> None:
        """Add the last seconds of `bvp`; calls in between are ignored."""
        config = self._config
        if self._updated is not None and now - self._updated < 1.0:
            return
        elapsed = 1.0 if self._updated is None else now - self._updated
        self._updated = now
        self._forget(elapsed)
        segment = bvp[-int(config.track_segment_s * config.resample_hz) :]
        belief = np.log(self._belief) + self._evidence(segment)
        belief = np.exp(belief - belief.max())
        self._belief = belief / belief.sum()

    def estimate(self) -> tuple[float, float]:
        """Most likely rate in BPM and the probability that it is about right."""
        mass = self._near @ self._belief
        best = int(np.argmax(mass))
        weights = self._belief * self._near[best]
        return float(weights @ self.rates / weights.sum()), float(mass[best])

    def _forget(self, elapsed: float) -> None:
        for _ in range(min(int(round(elapsed)), 60)):
            self._belief = self._drift @ self._belief
            self._belief += self._config.track_forget * (self._uniform - self._belief)

    def _evidence(self, segment: np.ndarray) -> np.ndarray:
        """Log-likelihood of every rate: a tone and its second wave in noise."""
        config = self._config
        count = len(segment)
        seconds = count / config.resample_hz
        taper = np.hanning(count)
        windowed = (segment - segment.mean()) * taper
        total = float(windowed @ windowed)
        if total <= 0.0:
            return np.zeros(len(self.rates))
        time = np.arange(count) / config.resample_hz

        # Energy share of a pure tone under the same taper is 1.
        scale = 2.0 * float(taper @ taper) / (taper.sum() ** 2 * total)

        def share(rates: np.ndarray) -> np.ndarray:
            """Fraction of the energy explained by a tone at each rate."""
            waves = np.exp(-2j * np.pi * rates[:, None] / 60.0 * time)
            return np.abs(waves @ windowed) ** 2 * scale

        main = share(self.rates)
        # A second wave supports a rate only next to a stronger first one;
        # otherwise every pulse would also vouch for half its rate.
        second = np.minimum(share(2.0 * self.rates), 0.5 * main)
        explained = np.minimum(main + second, 0.98)
        bandwidth = config.band_hz[1] - config.band_hz[0]
        # Independent values in the band; each second brings one segment's share.
        return -bandwidth * config.track_trust * np.log1p(-explained) * min(seconds, 1.0)
