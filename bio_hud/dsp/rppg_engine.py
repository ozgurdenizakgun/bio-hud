"""Remote photoplethysmography: POS projection, BPM, RMSSD and stress index."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, filtfilt, find_peaks, sosfiltfilt, welch

from bio_hud.config import DspConfig, Status, StressConfig
from bio_hud.dsp.light_cancel import cancel_screen_light
from bio_hud.dsp.pulse_tracker import PulseTracker


@dataclass
class BiometricSnapshot:
    """One DSP update. `bvp` is unit-variance and ends at `bvp_end`."""

    timestamp: float
    status: Status = Status.NO_TARGET
    bpm: Optional[float] = None
    # Last reading and its age in seconds, also after `bpm` was withdrawn.
    last_bpm: Optional[float] = None
    last_age_s: float = 0.0
    rmssd: Optional[float] = None
    # 0-100 rise of pulse and fall of HRV against the personal calm baseline.
    stress: Optional[float] = None
    # Time of the last accepted estimate; older than one update means "held".
    measured_at: Optional[float] = None
    # Why the newest window gave no reading: "", "motion", "low_fps", "weak", "conflict".
    rejection: str = ""
    baseline_progress: float = 0.0
    baseline_bpm: Optional[float] = None
    baseline_rmssd: Optional[float] = None
    confidence: float = 0.0
    calibration: float = 0.0
    camera_fps: float = 0.0
    bvp: np.ndarray = field(default_factory=lambda: np.empty(0))
    bvp_end: float = 0.0
    bvp_hz: float = 30.0
    spectrum_hz: np.ndarray = field(default_factory=lambda: np.empty(0))
    spectrum: np.ndarray = field(default_factory=lambda: np.empty(0))


@dataclass
class PulseEstimate:
    bpm: float
    rmssd: Optional[float]
    confidence: float
    # Spectral peak and beat intervals agree on the rate.
    consistent: bool
    # One estimate is double the other and the spectrum cannot tell which is true.
    ambiguous: bool
    spectrum_hz: np.ndarray
    spectrum: np.ndarray


def _normalized_windows(rgb: np.ndarray, window: int) -> np.ndarray:
    """Every sliding window of (samples, 3), relative to its mean: (windows, 3, window)."""
    segments = np.lib.stride_tricks.sliding_window_view(rgb, min(window, len(rgb)), axis=0)
    return segments / np.maximum(segments.mean(axis=2, keepdims=True), 1e-9) - 1.0


def _overlap_add(pulse: np.ndarray, samples: int) -> np.ndarray:
    """Join the pulse of all windows into one signal."""
    pulse = pulse - pulse.mean(axis=1, keepdims=True)
    positions = (np.arange(len(pulse))[:, None] + np.arange(pulse.shape[1])).ravel()
    total = np.bincount(positions, weights=pulse.ravel(), minlength=samples)
    # Skin gets darker as blood volume rises, so flip the sign: systole points up.
    return -total / np.bincount(positions, minlength=samples)


def green_red_projection(rgb: np.ndarray, window: int) -> np.ndarray:
    """Green minus its best-fitting share of red; blue is not used at all.

    Movement and light change both channels together. Fitting the share of red to each
    window removes that better than the fixed skin-tone direction POS assumes.
    """
    normalized = _normalized_windows(rgb, window)
    red, green = normalized[:, 0], normalized[:, 1]
    share = (red * green).sum(axis=1) / np.maximum((red * red).sum(axis=1), 1e-12)
    return _overlap_add(green - share[:, None] * red, len(rgb))


def pos_projection(rgb: np.ndarray, window: int) -> np.ndarray:
    """Plane-Orthogonal-to-Skin pulse extraction (Wang et al., 2017).

    `rgb` is (samples, 3). Each sliding window is normalised, projected and
    alpha-tuned on its own, then overlap-added.
    """
    normalized = _normalized_windows(rgb, window)
    red, green, blue = normalized[:, 0], normalized[:, 1], normalized[:, 2]
    s1 = green - blue
    s2 = -2.0 * red + green + blue
    alpha = s1.std(axis=1, keepdims=True) / np.maximum(s2.std(axis=1, keepdims=True), 1e-12)
    return _overlap_add(s1 + alpha * s2, len(rgb))


class PulseAnalyzer:
    """Stateless BVP analysis on a uniformly sampled signal."""

    def __init__(self, config: DspConfig) -> None:
        self._config = config
        self._b, self._a = butter(
            config.filter_order, config.band_hz, btype="bandpass", fs=config.resample_hz
        )

    def extract_bvp(self, rgb: np.ndarray) -> np.ndarray:
        window = int(round(self._config.pos_window_s * self._config.resample_hz))
        bvp = np.zeros(len(rgb))
        for project in (pos_projection, green_red_projection):
            filtered = filtfilt(self._b, self._a, project(rgb, window))
            deviation = filtered.std()
            if deviation > 1e-12:
                bvp += (filtered - filtered.mean()) / deviation
        deviation = bvp.std()
        return bvp / deviation if deviation > 1e-12 else np.zeros(len(rgb))

    def estimate(self, bvp: np.ndarray) -> Optional[PulseEstimate]:
        if not np.any(bvp):
            return None
        freqs, power = self._spectrum(bvp)
        spectral_hz = self._dominant_frequency(freqs, power)
        ibis, _ = self._inter_beat_intervals(bvp)

        pulse_hz = spectral_hz
        consistent = ambiguous = False
        if len(ibis) >= 2:
            ibi_hz = 1000.0 / float(np.median(ibis))
            pulse_hz, consistent, ambiguous = self._cross_validate(
                freqs, power, spectral_hz, ibi_hz
            )

        confidence = self._confidence(freqs, power, pulse_hz)
        rmssd = None
        if consistent and confidence >= self._config.min_confidence_hrv:
            rmssd = self._rmssd(*self._inter_beat_intervals(self._isolate_beats(bvp, pulse_hz)))
        return PulseEstimate(
            bpm=pulse_hz * 60.0,
            rmssd=rmssd,
            confidence=confidence,
            consistent=consistent,
            ambiguous=ambiguous,
            spectrum_hz=freqs,
            spectrum=power / power.max(),
        )

    def _isolate_beats(self, bvp: np.ndarray, pulse_hz: float) -> np.ndarray:
        """Band-limit around the pulse rate so noise does not shift beat times."""
        low, high = (fraction * pulse_hz for fraction in self._config.beat_band)
        sos = butter(2, (low, high), btype="bandpass", fs=self._config.resample_hz, output="sos")
        return sosfiltfilt(sos, bvp)

    def _spectrum(self, bvp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        config = self._config
        segment = min(len(bvp), int(config.welch_segment_s * config.resample_hz))
        freqs, power = welch(
            bvp, fs=config.resample_hz, nperseg=segment, nfft=max(config.welch_nfft, segment)
        )
        in_band = (freqs >= config.band_hz[0]) & (freqs <= config.band_hz[1])
        return freqs[in_band], power[in_band]

    @staticmethod
    def _dominant_frequency(freqs: np.ndarray, power: np.ndarray) -> float:
        # Prefer a true local maximum; argmax alone can land on the band edge.
        peaks, _ = find_peaks(power)
        index = int(peaks[np.argmax(power[peaks])]) if len(peaks) else int(np.argmax(power))
        return float(freqs[index])

    def _inter_beat_intervals(self, bvp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return clean IBIs in ms and, per IBI, whether it follows its predecessor."""
        config = self._config
        fs = config.resample_hz
        # Motion bursts inflate the standard deviation; scaling the prominence by a
        # robust spread keeps normal beats detectable.
        spread = float(np.subtract(*np.percentile(bvp, [75, 25]))) / 1.349
        peaks, _ = find_peaks(
            bvp,
            distance=max(1, math.ceil(config.refractory_s * fs)),
            prominence=config.peak_prominence * max(spread, 1e-6),
        )
        guard = config.edge_guard_s * fs
        peaks = peaks[(peaks >= guard) & (peaks <= len(bvp) - 1 - guard)]
        if len(peaks) < 3:
            return np.empty(0), np.empty(0, dtype=bool)

        ibis = np.diff(self._refine_peaks(bvp, peaks)) * 1000.0
        shortest, longest = 1000.0 / config.band_hz[1], 1000.0 / config.band_hz[0]
        plausible = (ibis >= shortest) & (ibis <= longest)
        if not plausible.any():
            return np.empty(0), np.empty(0, dtype=bool)
        median = float(np.median(ibis[plausible]))
        keep = plausible & (np.abs(ibis - median) <= config.ectopic_tolerance * median)
        follows = np.concatenate(([False], keep[:-1]))
        return ibis[keep], follows[keep]

    def _refine_peaks(self, bvp: np.ndarray, peaks: np.ndarray) -> np.ndarray:
        """Locate peaks between samples; 33 ms steps would swamp RMSSD."""
        fs = self._config.resample_hz
        spline = CubicSpline(np.arange(len(bvp)), bvp)
        offsets = np.linspace(-1.0, 1.0, 81)
        grid = peaks[:, None] + offsets[None, :]
        best = np.argmax(spline(grid), axis=1)
        return (peaks + offsets[best]) / fs

    def _cross_validate(
        self, freqs: np.ndarray, power: np.ndarray, spectral_hz: float, ibi_hz: float
    ) -> tuple[float, bool, bool]:
        """Fuse both estimates into (rate, consistent, ambiguous)."""

        def close(a: float, b: float) -> bool:
            return abs(a - b) <= self._config.agreement_tolerance * b

        if close(ibi_hz, spectral_hz):
            rate = 0.5 * (ibi_hz + spectral_hz)
            # Strong power at half the rate: possibly a slow pulse whose second wave
            # looks like a beat to both methods.
            half = float(np.interp(rate / 2.0, freqs, power, left=0.0))
            return rate, True, half >= 0.35 * float(power.max())
        if close(ibi_hz * 2.0, spectral_hz):
            # Beats run at half the spectral peak: the peak may be the 2nd harmonic.
            fundamental = float(np.interp(ibi_hz, freqs, power))
            harmonic = float(np.interp(spectral_hz, freqs, power))
            if fundamental >= 0.35 * harmonic:
                return ibi_hz, True, False
        if close(ibi_hz, spectral_hz * 2.0):
            # Beats run at twice the spectral peak. Either every other beat is weaker
            # and the peak is a subharmonic, or a strong second wave was counted as a
            # beat. Only a weak component at the double rate settles it.
            doubled = float(np.interp(ibi_hz, freqs, power))
            peak = float(np.interp(spectral_hz, freqs, power))
            return spectral_hz, False, doubled >= 0.35 * peak
        return spectral_hz, False, False

    @staticmethod
    def _confidence(freqs: np.ndarray, power: np.ndarray, pulse_hz: float) -> float:
        near = np.abs(freqs - pulse_hz) <= 0.2
        near |= np.abs(freqs - 2.0 * pulse_hz) <= 0.2
        return float(power[near].sum() / max(power.sum(), 1e-12))

    def _rmssd(self, ibis: np.ndarray, adjacent: np.ndarray) -> Optional[float]:
        diffs = np.diff(ibis)[adjacent[1:]]
        if len(diffs) < self._config.min_ibi_diffs:
            return None
        return float(np.sqrt(np.mean(diffs**2)))


@dataclass(frozen=True)
class Baseline:
    """The user's calm pulse; `rmssd` stays None until enough clean HRV was seen."""

    bpm: float
    rmssd: Optional[float] = None


class StressModel:
    """Maps BPM elevation and RMSSD suppression to 0-100 with hysteresis.

    This is a change against the user's own calm reading, not a stress measurement.
    """

    def __init__(self, config: StressConfig, baseline: Optional[Baseline] = None) -> None:
        self._config = config
        self.status = Status.OPTIMAL
        self.baseline = baseline
        self._restart_collection()

    def _restart_collection(self) -> None:
        self._bpm_history: list[float] = []
        self._rmssd_history: list[float] = []
        self._bpm_s = 0.0
        self._rmssd_s = 0.0

    def reset_baseline(self) -> None:
        self.baseline = None
        self.status = Status.OPTIMAL
        self._restart_collection()

    @property
    def progress(self) -> float:
        return 1.0 if self.baseline else min(self._bpm_s / self._config.baseline_s, 1.0)

    def observe(self, bpm: float, rmssd: Optional[float], elapsed: float) -> None:
        """Learn from one accepted estimate until both baselines are complete."""
        config = self._config
        known = self.baseline
        if known is not None and known.rmssd is not None:
            return
        calm = known is None or bpm <= known.bpm + config.calm_margin_bpm
        if rmssd is not None and calm:
            self._rmssd_history.append(rmssd)
            self._rmssd_s += elapsed
        if known is None:
            self._bpm_history.append(bpm)
            self._bpm_s += elapsed
            if self._bpm_s < config.baseline_s:
                return
            known = Baseline(
                float(np.clip(np.median(self._bpm_history), *config.baseline_bpm_range))
            )
        rmssd_baseline = None
        if self._rmssd_s >= config.baseline_hrv_s:
            rmssd_baseline = float(
                np.clip(np.median(self._rmssd_history), *config.baseline_rmssd_range)
            )
        self.baseline = Baseline(known.bpm, rmssd_baseline)

    def score(self, bpm: float, rmssd: Optional[float]) -> Optional[float]:
        """None until the calm pulse is known."""
        config = self._config
        if self.baseline is None:
            return None
        elevation = float(np.clip((bpm - self.baseline.bpm) / config.bpm_full_scale, 0.0, 1.0))
        # Without HRV evidence the score is capped by the BPM weight, so a poor
        # signal alone can never reach OVERLOAD.
        suppression = 0.0
        if rmssd is not None and self.baseline.rmssd is not None:
            lost = 1.0 - rmssd / self.baseline.rmssd
            suppression = float(np.clip(lost / config.rmssd_full_scale, 0.0, 1.0))
        return 100.0 * (config.bpm_weight * elevation + config.rmssd_weight * suppression)

    def classify(self, stress: float) -> Status:
        config = self._config
        overload_at = config.overload_at
        elevated_at = config.elevated_at
        if self.status is Status.OVERLOAD:
            overload_at -= config.hysteresis
        if self.status in (Status.OVERLOAD, Status.ELEVATED):
            elevated_at -= config.hysteresis
        if stress >= overload_at:
            self.status = Status.OVERLOAD
        elif stress >= elevated_at:
            self.status = Status.ELEVATED
        else:
            self.status = Status.OPTIMAL
        return self.status


class RppgEngine:
    """Sliding-window front end. Not thread-safe; owned by the biometric worker."""

    def __init__(
        self, dsp: DspConfig, stress: StressConfig, baseline: Optional[Baseline] = None
    ) -> None:
        self._config = dsp
        self._analyzer = PulseAnalyzer(dsp)
        self._tracker = PulseTracker(dsp)
        self._stress = StressModel(stress, baseline)
        # (timestamp, r, g, b, valid, screen r, g, b); NaN without a screen reading
        self._samples: deque[tuple[float, ...]] = deque()
        self._last_face = float("-inf")
        self._last_process: Optional[float] = None
        self._last_accepted = float("-inf")
        # Start and rate of a reading that is not confirmed yet.
        self._candidate: Optional[tuple[float, float]] = None
        self._last_rmssd = float("-inf")
        self._bpm: Optional[float] = None
        self._last_bpm: Optional[float] = None
        self._rmssd: Optional[float] = None

    def reset_baseline(self) -> None:
        self._stress.reset_baseline()

    def add_sample(
        self,
        timestamp: float,
        mean_rgb: Optional[np.ndarray],
        motion_corrupted: bool,
        screen_rgb: Optional[np.ndarray] = None,
    ) -> None:
        """Add a frame in which a face was found, with the screen light at that time."""
        self._last_face = timestamp
        usable = mean_rgb is not None and not motion_corrupted
        face = (0.0, 0.0, 0.0) if mean_rgb is None else tuple(float(v) for v in mean_rgb)
        screen = (math.nan,) * 3 if screen_rgb is None else tuple(float(v) for v in screen_rgb)
        self._samples.append((timestamp, *face, usable, *screen))
        horizon = timestamp - self._config.window_s
        while self._samples and self._samples[0][0] < horizon:
            self._samples.popleft()

    def process(self, now: float) -> BiometricSnapshot:
        # Capped, so the time the camera was paused never counts as observation.
        elapsed = 0.0 if self._last_process is None else now - self._last_process
        elapsed = min(max(elapsed, 0.0), 1.0)
        self._last_process = now
        snapshot = BiometricSnapshot(timestamp=now, bvp_hz=self._config.resample_hz)
        if self._last_bpm is not None and now - self._last_accepted <= self._config.remember_s:
            snapshot.last_bpm = self._last_bpm
            snapshot.last_age_s = now - self._last_accepted

        if now - self._last_face > self._config.face_lost_s:
            self._samples.clear()
            if now - self._last_face > self._config.hold_s:
                # Whoever sits down next may be someone else.
                self._tracker.reset()
            self._forget_if_stale(now)
            return snapshot

        times, rgb, valid_fraction, fps = self._usable_segment()
        snapshot.camera_fps = fps
        duration = float(times[-1] - times[0]) if len(times) > 1 else 0.0
        snapshot.calibration = min(duration / self._config.warmup_s, 1.0)

        if 0.0 < fps < self._config.min_camera_fps:
            snapshot.rejection = "low_fps"
        elif duration < self._config.warmup_s or valid_fraction < self._config.min_valid_fraction:
            snapshot.rejection = "motion"
        else:
            grid, uniform = self._resample(times, rgb)
            bvp = self._analyzer.extract_bvp(self._without_screen_light(uniform))
            snapshot.bvp = bvp
            snapshot.bvp_end = float(grid[-1])
            self._tracker.update(bvp, now)
            estimate = self._analyzer.estimate(bvp)
            if estimate is not None:
                snapshot.confidence = estimate.confidence
                snapshot.spectrum_hz = estimate.spectrum_hz
                snapshot.spectrum = estimate.spectrum
                required = (
                    self._config.min_confidence
                    if estimate.consistent
                    else self._config.min_confidence_unconfirmed
                )
                if estimate.ambiguous:
                    snapshot.rejection = "conflict"
                elif estimate.confidence < required:
                    snapshot.rejection = "weak"
                elif not self._confirmed(estimate.bpm, now):
                    snapshot.rejection = "unconfirmed"
                else:
                    self._accept(estimate, now, elapsed)
                if snapshot.rejection in ("weak", "unconfirmed"):
                    rate, probability = self._tracker.estimate()
                    if probability >= self._config.track_min_probability:
                        # Too noisy for beat times, hence no HRV.
                        self._accept(replace(estimate, bpm=rate, rmssd=None), now, elapsed)
                        snapshot.rejection = ""

        if snapshot.rejection not in ("", "unconfirmed"):
            self._candidate = None
        self._forget_if_stale(now)
        if self._bpm is None:
            snapshot.status = Status.CALIBRATING
            return snapshot
        snapshot.bpm = self._bpm
        snapshot.rmssd = self._rmssd
        snapshot.measured_at = self._last_accepted
        snapshot.baseline_progress = self._stress.progress
        baseline = self._stress.baseline
        if baseline is not None:
            snapshot.baseline_bpm = baseline.bpm
            snapshot.baseline_rmssd = baseline.rmssd
        snapshot.stress = self._stress.score(self._bpm, self._rmssd)
        snapshot.status = (
            Status.CALIBRATING
            if snapshot.stress is None
            else self._stress.classify(snapshot.stress)
        )
        return snapshot

    def _usable_segment(self) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Valid samples since the last gap too long to interpolate."""
        if len(self._samples) < 2:
            return np.empty(0), np.empty((0, 6)), 0.0, 0.0
        data = np.array(self._samples, dtype=np.float64)
        steps = np.diff(data[:, 0])
        fps = 1.0 / max(float(np.median(steps)), 1e-6)

        valid = data[data[:, 4] > 0.5]
        if len(valid) < 2:
            return np.empty(0), np.empty((0, 6)), 0.0, fps
        gaps = np.flatnonzero(np.diff(valid[:, 0]) > self._config.max_gap_s)
        if len(gaps):
            valid = valid[gaps[-1] + 1 :]
        total = np.count_nonzero(data[:, 0] >= valid[0, 0])
        return valid[:, 0], valid[:, [1, 2, 3, 5, 6, 7]], len(valid) / total, fps

    @staticmethod
    def _without_screen_light(uniform: np.ndarray) -> np.ndarray:
        face, screen = uniform[:, :3], uniform[:, 3:]
        return face if np.isnan(screen).any() else cancel_screen_light(face, screen)

    def _resample(self, times: np.ndarray, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        step = 1.0 / self._config.resample_hz
        count = int((times[-1] - times[0]) / step) + 1
        grid = times[-1] - step * np.arange(count)[::-1]
        uniform = np.column_stack([np.interp(grid, times, rgb[:, c]) for c in range(rgb.shape[1])])
        return grid, uniform

    def _confirmed(self, bpm: float, now: float) -> bool:
        """True near the shown rate, or once a new rate has repeated long enough."""
        tolerance = self._config.confirm_tolerance_bpm
        if self._bpm is not None and abs(bpm - self._bpm) <= tolerance:
            self._candidate = None
            return True
        if self._candidate is None or abs(bpm - self._candidate[1]) > tolerance:
            self._candidate = (now, bpm)
        if now - self._candidate[0] < self._config.confirm_s:
            return False
        self._candidate = None
        return True

    def _accept(self, estimate: PulseEstimate, now: float, elapsed: float) -> None:
        gain = 1.0 - math.exp(-elapsed / self._config.smoothing_tau_s)
        self._bpm = (
            estimate.bpm if self._bpm is None else self._bpm + gain * (estimate.bpm - self._bpm)
        )
        if estimate.rmssd is not None:
            self._rmssd = (
                estimate.rmssd
                if self._rmssd is None
                else self._rmssd + gain * (estimate.rmssd - self._rmssd)
            )
            self._last_rmssd = now
        self._last_accepted = now
        self._last_bpm = self._bpm
        self._stress.observe(estimate.bpm, estimate.rmssd, elapsed)

    def _forget_if_stale(self, now: float) -> None:
        if now - self._last_rmssd > self._config.hold_s:
            self._rmssd = None
        if now - self._last_accepted > self._config.hold_s:
            self._bpm = None
            self._stress.status = Status.OPTIMAL
