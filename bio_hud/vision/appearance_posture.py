"""Eye fatigue, under-eye, skin, hairline and posture metrics.

Consumes the landmarks produced by `face_tracker`; it runs no model of its own.
Colour and texture are measured on a canonical face crop: roll removed and scaled
to a fixed inter-pupillary distance, so camera distance does not change the values.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from bio_hud.config import AppearanceConfig
from bio_hud.vision.face_tracker import (
    CHIN,
    FOREHEAD_TOP,
    LEFT_IRIS,
    NOSE_TIP,
    RIGHT_IRIS,
    ROI_LANDMARKS,
    FaceObservation,
    HeadPose,
)
from bio_hud.vision.lighting_guard import LightingState

# Outer corner, two upper-lid points, inner corner, two lower-lid points.
_RIGHT_EYE = (33, 160, 158, 133, 153, 144)
_LEFT_EYE = (362, 385, 387, 263, 373, 380)

# Infraorbital skin. The upper edge stays clear of lashes and eyeliner; the lower
# edge touches the cheek ROI it is compared with.
UNDEREYE_LANDMARKS: dict[str, tuple[int, ...]] = {
    "right_undereye": (228, 229, 230, 231, 232, 121, 120, 119, 118),
    "left_undereye": (448, 449, 450, 451, 452, 350, 349, 348, 347),
}
# Lid margin to cheek: the strip in which a swollen bag casts its shadow.
_PUFFINESS_LANDMARKS = (
    (110, 24, 23, 22, 26, 121, 120, 119, 118),
    (339, 254, 253, 252, 256, 350, 349, 348, 347),
)
_NOSE_BRIDGE = (168, 122, 196, 3, 51, 5, 281, 248, 419, 351)

# Canonical crop geometry in pixels.
_IPD = 120.0
_WIDTH, _HEIGHT = 340, 410
_EYE_X, _EYE_Y = _WIDTH / 2, 240.0
# Cheek L* that every crop is scaled to, so exposure does not look like redness.
_REFERENCE_CHEEK_L = 65.0

_METRIC_NAMES = (
    "undereye_darkness",
    "undereye_puffiness",
    "skin_redness",
    "skin_shine",
    "skin_texture",
    "hairline_ratio",
    "hair_density",
)


@dataclass
class AppearanceSnapshot:
    """Colour and hair values are medians of the last minute; None means unknown."""

    timestamp: float = 0.0
    face_found: bool = False
    lighting_stable: bool = False
    ambient_luma: float = 0.0

    ear: Optional[float] = None
    blink_rate: Optional[float] = None
    perclos: Optional[float] = None
    eye_fatigue_high: bool = False  # PERCLOS above its threshold
    low_blink: bool = False  # blinking too rarely: dry-eye risk
    facing_screen: bool = False  # turned little enough to judge eyes and posture

    undereye_darkness: Optional[float] = None  # cheek L* minus under-eye L*
    undereye_puffiness: Optional[float] = None  # 0-100
    undereye_delta_a: Optional[float] = None  # under-eye minus cheek
    undereye_delta_b: Optional[float] = None
    skin_redness: Optional[float] = None  # mean a*
    skin_shine: Optional[float] = None  # 0-1 share of specular T-zone pixels
    skin_texture: Optional[float] = None  # Laplacian variance of L*
    hairline_ratio: Optional[float] = None  # eye line to hairline, in IPD
    hair_density: Optional[float] = None  # 0-100

    posture_score: Optional[float] = None  # 0-100, limit breached at 60
    posture_calibration: float = 0.0
    posture_issue: str = ""
    posture_alert: bool = False
    posture_reference_ipd: Optional[float] = None

    undereye_polygons: list[np.ndarray] = field(default_factory=list)
    hair_band: Optional[np.ndarray] = None
    posture_axis: Optional[np.ndarray] = None


class EyeFatigueMonitor:
    """Blink rate and PERCLOS from the bilateral eye aspect ratio."""

    def __init__(self, config: AppearanceConfig) -> None:
        self._config = config
        # (timestamp, duration, closed)
        self._closure: deque[tuple[float, float, bool]] = deque()
        self._blinks: deque[float] = deque()
        self._open_samples: deque[tuple[float, float]] = deque()
        self._open_ear: Optional[float] = None
        self._last_timestamp: Optional[float] = None
        self._lid_down_since: Optional[float] = None

    @staticmethod
    def aspect_ratio(points: np.ndarray) -> float:
        def one_eye(indices: tuple[int, ...]) -> float:
            outer, up1, up2, inner, low2, low1 = (points[i] for i in indices)
            width = float(np.linalg.norm(outer - inner))
            lids = float(np.linalg.norm(up1 - low1) + np.linalg.norm(up2 - low2))
            return lids / max(2.0 * width, 1e-6)

        return 0.5 * (one_eye(_RIGHT_EYE) + one_eye(_LEFT_EYE))

    def update(self, ear: float, timestamp: float) -> None:
        config = self._config
        # Long gaps mean the eyes were not visible; they count as unobserved.
        step = 0.0 if self._last_timestamp is None else timestamp - self._last_timestamp
        if step > 0.5:
            step = 0.0
            self._lid_down_since = None
        self._last_timestamp = timestamp

        if not self._open_samples or timestamp - self._open_samples[-1][0] >= 0.2:
            self._open_samples.append((timestamp, ear))
            while self._open_samples[0][0] < timestamp - config.open_ear_window_s:
                self._open_samples.popleft()
            values = [value for _, value in self._open_samples]
            self._open_ear = float(np.clip(np.percentile(values, 85), *config.open_ear_range))
        open_ear = self._open_ear or config.open_ear_range[0]

        closed_ear = config.closed_ear_fraction * open_ear
        closure = (open_ear - ear) / (open_ear - closed_ear)
        self._closure.append((timestamp, step, closure >= config.closure_level))

        if self._lid_down_since is None:
            if ear < config.blink_close_fraction * open_ear:
                self._lid_down_since = timestamp
        elif ear > config.blink_open_fraction * open_ear:
            if timestamp - self._lid_down_since <= config.max_blink_s:
                self._blinks.append(timestamp)
            self._lid_down_since = None
        self.expire(timestamp)

    def expire(self, timestamp: float) -> None:
        horizon = timestamp - self._config.perclos_window_s
        while self._closure and self._closure[0][0] < horizon:
            self._closure.popleft()
        while self._blinks and self._blinks[0] < horizon:
            self._blinks.popleft()

    def summary(self) -> tuple[Optional[float], Optional[float], bool, bool]:
        """Return (blinks per minute, PERCLOS 0-1, fatigue flag, low-blink flag)."""
        config = self._config
        observed = sum(step for _, step, _ in self._closure)
        if observed < config.perclos_min_observed_s:
            return None, None, False, False
        perclos = sum(step for _, step, closed in self._closure if closed) / observed
        blink_rate = len(self._blinks) * 60.0 / observed
        # A low blink rate needs nearly a full minute to be told from chance.
        dry = observed >= 0.9 * config.perclos_window_s and blink_rate < config.low_blink_rate
        return blink_rate, perclos, perclos >= config.perclos_threshold, dry


class PostureMonitor:
    """Deviation from a reference posture.

    Height and tilt are learned in the first seconds of each session, because they
    change with the screen angle. The viewing distance may come from an earlier
    session through `reference_ipd`, so starting hunched does not become the norm.
    """

    def __init__(self, config: AppearanceConfig, reference_ipd: Optional[float] = None) -> None:
        self._config = config
        self._reference_ipd = reference_ipd
        self._samples: list[tuple[float, float, float, float]] = []
        self._observed_s = 0.0
        self._baseline: Optional[np.ndarray] = None
        self._smoothed: Optional[np.ndarray] = None
        self._last_timestamp: Optional[float] = None
        self._bad_s = 0.0
        self._good_since: Optional[float] = None
        self.score: Optional[float] = None
        self.issue = ""
        self.alert = False

    @property
    def calibration(self) -> float:
        if self._baseline is not None:
            return 1.0
        return min(self._observed_s / self._config.posture_baseline_s, 1.0)

    @property
    def neutral_pitch(self) -> Optional[float]:
        return None if self._baseline is None else float(self._baseline[2])

    @property
    def reference_ipd(self) -> Optional[float]:
        return None if self._baseline is None else float(self._baseline[0])

    def update(self, ipd: float, face_y: float, pose: HeadPose, timestamp: float) -> None:
        config = self._config
        step = 0.0 if self._last_timestamp is None else timestamp - self._last_timestamp
        self._last_timestamp = timestamp
        # Turning the head shortens the projected eye distance; undo that.
        ipd = ipd / max(math.cos(math.radians(pose.yaw)), 0.5)
        sample = np.array([ipd, face_y, pose.pitch, pose.roll])

        if self._baseline is None:
            if step <= 0.5:
                self._samples.append(tuple(sample))
                self._observed_s += step
            if self._observed_s >= config.posture_baseline_s:
                self._baseline = np.median(np.array(self._samples), axis=0)
                if self._reference_ipd is not None:
                    self._baseline[0] = self._reference_ipd
                self._samples.clear()
            return

        gain = 1.0 - math.exp(-min(step, 1.0) / 1.0)
        if self._smoothed is None:
            self._smoothed = sample
        self._smoothed = self._smoothed + gain * (sample - self._smoothed)

        base_ipd = float(self._baseline[0])
        deviation = self._smoothed - self._baseline
        # 1.0 means the limit for that fault is reached.
        faults = {
            "LEAN": deviation[0] / base_ipd / config.lean_limit,
            "SLOUCH": deviation[1] / base_ipd / config.drop_limit,
            "HEAD DOWN": deviation[2] / config.pitch_limit_deg,
            "TILT": abs(deviation[3]) / config.roll_limit_deg,
        }
        issue, worst = max(faults.items(), key=lambda item: item[1])
        self.score = float(np.clip(100.0 - 40.0 * max(worst, 0.0), 0.0, 100.0))
        self._track(worst >= 1.0, issue, timestamp, step if step <= 0.5 else 0.0)

    def _track(self, bad: bool, issue: str, timestamp: float, step: float) -> None:
        if bad:
            self._good_since = None
            self.issue = issue
            # Only time actually observed counts towards an alert.
            self._bad_s += step
            self.alert = self._bad_s > self._config.posture_alert_s
            return
        if self._good_since is None:
            self._good_since = timestamp
        # A brief correction does not restart the clock.
        if timestamp - self._good_since >= self._config.posture_recovery_s:
            self._clear()

    def pause(self, timestamp: float) -> None:
        """No usable view: hold the last verdict briefly, then drop it."""
        if (
            self._last_timestamp is not None
            and timestamp - self._last_timestamp > self._config.posture_face_lost_s
        ):
            self._clear()
            self._smoothed = None
            self.score = None

    def _clear(self) -> None:
        self._bad_s = 0.0
        self.issue = ""
        self.alert = False


class CanonicalFace:
    """Roll-free, IPD-normalised crop with its CIELAB planes."""

    def __init__(self, frame_bgr: np.ndarray, points: np.ndarray, ipd: float) -> None:
        right, left = points[RIGHT_IRIS], points[LEFT_IRIS]
        angle = math.atan2(left[1] - right[1], left[0] - right[0])
        scale = _IPD / ipd
        cos, sin = scale * math.cos(angle), scale * math.sin(angle)
        center = 0.5 * (left + right)
        rotation = np.array([[cos, sin], [-sin, cos]])
        offset = np.array([_EYE_X, _EYE_Y]) - rotation @ center
        self._matrix = np.column_stack([rotation, offset])
        self.points = points @ rotation.T + offset

        size = (_WIDTH, _HEIGHT)
        crop = cv2.warpAffine(frame_bgr, self._matrix, size, flags=cv2.INTER_LINEAR)
        self.lab = cv2.cvtColor(crop.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
        ones = np.full(frame_bgr.shape[:2], 255, dtype=np.uint8)
        self.inside = self.warp_mask(ones)

    def normalize_exposure(self, cheeks: np.ndarray) -> None:
        cheek_lightness = float(np.median(self.lab[..., 0][cheeks]))
        gain = np.clip(_REFERENCE_CHEEK_L / max(cheek_lightness, 1.0), 0.6, 2.0)
        self.lab *= np.float32(gain)

    def warp_mask(self, mask: np.ndarray) -> np.ndarray:
        warped = cv2.warpAffine(mask, self._matrix, (_WIDTH, _HEIGHT), flags=cv2.INTER_NEAREST)
        return warped > 0

    def polygon_mask(self, indices: tuple[int, ...]) -> np.ndarray:
        mask = np.zeros((_HEIGHT, _WIDTH), dtype=np.uint8)
        cv2.fillPoly(mask, [np.round(self.points[list(indices)]).astype(np.int32)], 255)
        return (mask > 0) & self.inside

    def to_frame(self, canonical_points: np.ndarray) -> np.ndarray:
        inverse = cv2.invertAffineTransform(self._matrix)
        return np.round(canonical_points @ inverse[:, :2].T + inverse[:, 2]).astype(np.int32)


def _analyze_undereye(face: CanonicalFace, cheeks: np.ndarray) -> dict[str, float]:
    columns = np.arange(_WIDTH)[None, :]
    sides = (
        ("right_undereye", cheeks & (columns < _EYE_X), _PUFFINESS_LANDMARKS[0]),
        ("left_undereye", cheeks & (columns >= _EYE_X), _PUFFINESS_LANDMARKS[1]),
    )
    smooth = cv2.GaussianBlur(face.lab[..., 0], (0, 0), 2.0)
    gradient = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    contrasts, puffiness = [], []
    for name, cheek, strip_indices in sides:
        undereye = face.polygon_mask(UNDEREYE_LANDMARKS[name])
        if np.count_nonzero(undereye) < 60 or np.count_nonzero(cheek) < 200:
            continue
        contrasts.append(face.lab[cheek].mean(axis=0) - face.lab[undereye].mean(axis=0))
        strip = face.polygon_mask(strip_indices)
        # Flat skin has neither a vertical light-dark contour nor shadow variance.
        contour = float(gradient[strip].std()) / 0.8
        shadow = float(smooth[strip].std()) / 8.0
        puffiness.append(100.0 * min(0.6 * contour + 0.4 * shadow, 2.0) / 2.0)
    if not contrasts:
        return {}
    contrast = np.mean(contrasts, axis=0)
    return {
        "undereye_darkness": float(contrast[0]),
        "undereye_delta_a": -float(contrast[1]),
        "undereye_delta_b": -float(contrast[2]),
        "undereye_puffiness": float(np.mean(puffiness)),
    }


def _analyze_skin(face: CanonicalFace, cheeks: np.ndarray) -> dict[str, float]:
    forehead = face.polygon_mask(ROI_LANDMARKS["forehead"])
    cheek_lab = np.median(face.lab[cheeks], axis=0)
    # A fringe or cap over the forehead must not be read as skin.
    if np.count_nonzero(forehead) >= 200:
        offset = float(np.linalg.norm(np.median(face.lab[forehead], axis=0) - cheek_lab))
        if offset > 22.0:
            forehead = np.zeros_like(forehead)
    skin = cheeks | forehead

    lightness = face.lab[..., 0]
    inner = cv2.erode(skin.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    metrics = {"skin_redness": float(face.lab[..., 1][skin].mean())}
    if np.count_nonzero(inner) >= 200:
        laplacian = cv2.Laplacian(cv2.GaussianBlur(lightness, (3, 3), 0), cv2.CV_32F)
        metrics["skin_texture"] = float(laplacian[inner].var())

    t_zone = face.polygon_mask(_NOSE_BRIDGE) | forehead
    if np.count_nonzero(t_zone) >= 200:
        # Specular highlights are brighter and less saturated than the skin.
        chroma = np.hypot(face.lab[..., 1], face.lab[..., 2])
        cheek_chroma = math.hypot(float(cheek_lab[1]), float(cheek_lab[2]))
        shiny = (lightness > cheek_lab[0] + 10.0) & (chroma < 0.8 * cheek_chroma)
        metrics["skin_shine"] = float(shiny[t_zone].mean())
    return metrics


def _hair_gabor_bank() -> list[np.ndarray]:
    kernels = []
    for step in range(6):
        kernel = cv2.getGaborKernel((11, 11), 2.4, step * math.pi / 6, 5.5, 0.5, 0)
        kernel -= kernel.mean()
        kernels.append((kernel / np.abs(kernel).sum()).astype(np.float32))
    return kernels


_GABOR_BANK = _hair_gabor_bank()


def _analyze_hair(
    face: CanonicalFace, cheeks: np.ndarray, config: AppearanceConfig
) -> tuple[dict[str, float], np.ndarray]:
    """Scan upwards from the forehead for the skin-to-hair transition."""
    points = face.points
    x_outer_right, x_peak_right = points[68][0] + 2, points[67][0]
    x_peak_left, x_outer_left = points[297][0], points[298][0] - 2
    brow_center = 0.5 * (points[9][1] + points[151][1])
    band_top = max(points[FOREHEAD_TOP][1] - 0.75 * _IPD, 0.0)
    band = np.array(
        [
            (x_outer_right, points[104][1]),
            (x_outer_right, band_top),
            (x_outer_left, band_top),
            (x_outer_left, points[333][1]),
            (points[FOREHEAD_TOP][0], points[151][1]),
        ]
    )

    patch = face.polygon_mask((108, 151, 337, 336, 9, 107))
    if np.count_nonzero(patch) < 100:
        return {}, band
    skin = np.median(face.lab[patch], axis=0)
    if float(np.linalg.norm(skin - np.median(face.lab[cheeks], axis=0))) > 25.0:
        return {}, band

    # Lightness counts less: forehead shading should not pass for hair.
    difference = (face.lab - skin) * np.array([0.6, 1.0, 1.0], dtype=np.float32)
    distance = cv2.GaussianBlur(np.linalg.norm(difference, axis=2).astype(np.float32), (5, 5), 0)
    top = int(band_top)
    bottom = int(min(points[104][1], points[333][1], points[151][1]))
    left, right = int(max(x_outer_right, 0)), int(min(x_outer_left, _WIDTH))
    if bottom - top < 20 or right - left < 40:
        return {}, band
    window = np.clip(distance[top:bottom, left:right] * 4.0, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(window, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    hair = distance > np.clip(otsu / 4.0, 9.0, 24.0)

    run = int(0.07 * _IPD)
    zone_height = int(0.35 * _IPD)
    sections: dict[str, list[float]] = {"right": [], "center": [], "left": []}
    zone = np.zeros_like(hair)
    scanned = 0
    for x in range(left, right):
        if x < x_peak_right:
            section, start = "right", int(points[104][1])
        elif x > x_peak_left:
            section, start = "left", int(points[333][1])
        else:
            section, start = "center", int(brow_center)
        scanned += 1
        column = hair[top : start + 1, x][::-1]
        visible = face.inside[top : start + 1, x][::-1]
        if len(column) <= run + 3 or column[:3].any():
            continue
        # First row from which hair continues for a whole run.
        lengths = np.convolve(column & visible, np.ones(run, dtype=int), mode="valid")
        hits = np.flatnonzero(lengths == run)
        if len(hits) == 0:
            continue
        row = start - int(hits[0])
        zone_top = row - zone_height
        if zone_top < 0 or not face.inside[zone_top, x]:
            continue
        sections[section].append((_EYE_Y - row) / _IPD)
        zone[zone_top:row, x] = True

    found = sum(len(values) for values in sections.values())
    if found < config.min_hair_columns * scanned or any(len(v) < 5 for v in sections.values()):
        return {}, band

    center = float(np.median(sections["center"]))
    temples = 0.5 * (float(np.median(sections["right"])) + float(np.median(sections["left"])))

    lightness = face.lab[..., 0]
    response = np.max(
        [np.abs(cv2.filter2D(lightness, cv2.CV_32F, kernel)) for kernel in _GABOR_BANK], axis=0
    )
    coverage = float(hair[zone].mean())
    # Dividing by brightness keeps the score comparable between light levels.
    strands = float(response[zone].mean()) / (float(lightness[zone].mean()) + 10.0)
    return {
        "hairline_ratio": 0.5 * center + 0.5 * temples,
        "hair_density": float(np.clip(100.0 * coverage * strands / 0.05, 0.0, 100.0)),
    }, band


class AppearancePostureAnalyzer:
    """Per-frame eye and posture tracking, plus throttled skin and hair analysis."""

    def __init__(
        self, config: AppearanceConfig, posture_reference_ipd: Optional[float] = None
    ) -> None:
        self._config = config
        self._eyes = EyeFatigueMonitor(config)
        self._posture = PostureMonitor(config, posture_reference_ipd)
        self._history: deque[tuple[float, dict[str, float]]] = deque()
        self._next_analysis = float("-inf")
        self._hair_band: Optional[np.ndarray] = None
        self._cosmetics = False

    def set_cosmetics(self, enabled: bool) -> None:
        """Skin and hair analysis is experimental and runs only on request."""
        self._cosmetics = enabled

    def recalibrate_posture(self) -> None:
        """Learn the posture of the coming seconds as the new reference."""
        self._posture = PostureMonitor(self._config)

    def process(
        self,
        frame_bgr: np.ndarray,
        observation: FaceObservation,
        lighting: LightingState,
        timestamp: float,
    ) -> AppearanceSnapshot:
        snapshot = AppearanceSnapshot(
            timestamp=timestamp,
            lighting_stable=lighting.lighting_stable,
            ambient_luma=lighting.ambient_luma,
        )
        self._eyes.expire(timestamp)
        if observation.face_found and observation.landmarks is not None:
            self._process_face(frame_bgr, observation, lighting, timestamp, snapshot)
        else:
            self._posture.pause(timestamp)
            self._hair_band = None

        (
            snapshot.blink_rate,
            snapshot.perclos,
            snapshot.eye_fatigue_high,
            snapshot.low_blink,
        ) = self._eyes.summary()
        snapshot.posture_reference_ipd = self._posture.reference_ipd
        snapshot.posture_score = self._posture.score
        snapshot.posture_calibration = self._posture.calibration
        snapshot.posture_issue = self._posture.issue
        snapshot.posture_alert = self._posture.alert
        if self._cosmetics:
            self._fill_medians(snapshot, timestamp)
        return snapshot

    def _process_face(
        self,
        frame_bgr: np.ndarray,
        observation: FaceObservation,
        lighting: LightingState,
        timestamp: float,
        snapshot: AppearanceSnapshot,
    ) -> None:
        config = self._config
        height, width = frame_bgr.shape[:2]
        points = observation.landmarks[:, :2] * (width, height)
        pose = observation.pose
        neutral = self._posture.neutral_pitch
        pitch = pose.pitch - (neutral if neutral is not None else 0.0)

        snapshot.face_found = True
        # Looking far down or sideways distorts the visible eye without closing it.
        if abs(pose.yaw) <= config.max_eye_yaw_deg and abs(pitch) <= config.max_eye_pitch_deg:
            snapshot.ear = self._eyes.aspect_ratio(points)
            self._eyes.update(snapshot.ear, timestamp)
        if abs(pose.yaw) <= config.max_posture_yaw_deg:
            snapshot.facing_screen = True
            self._posture.update(observation.ipd_px, float(points[NOSE_TIP][1]), pose, timestamp)
        else:
            self._posture.pause(timestamp)

        if self._cosmetics:
            snapshot.undereye_polygons = [
                np.round(points[list(indices)]).astype(np.int32)
                for indices in UNDEREYE_LANDMARKS.values()
            ]
        axis = points[CHIN] - points[FOREHEAD_TOP]
        snapshot.posture_axis = np.round(
            [points[FOREHEAD_TOP] - 0.25 * axis, points[CHIN] + 0.25 * axis]
        ).astype(np.int32)

        if not self._cosmetics:
            self._hair_band = None
        elif (
            lighting.lighting_stable
            and not observation.motion_corrupted
            and observation.ipd_px >= config.min_ipd_px
            and timestamp >= self._next_analysis
        ):
            self._next_analysis = timestamp + config.analysis_interval_s
            self._analyze(frame_bgr, observation, points, pitch, neutral is not None, timestamp)
        snapshot.hair_band = self._hair_band

    def _analyze(
        self,
        frame_bgr: np.ndarray,
        observation: FaceObservation,
        points: np.ndarray,
        pitch: float,
        pose_calibrated: bool,
        timestamp: float,
    ) -> None:
        limit = self._config.max_hair_angle_deg
        face = CanonicalFace(frame_bgr, points, observation.ipd_px)
        cheeks = face.warp_mask(observation.cheek_mask) & face.inside
        self._hair_band = None
        if np.count_nonzero(cheeks) < 400:
            return
        face.normalize_exposure(cheeks)
        metrics: dict[str, float] = {}
        # Strong yaw shades one cheek and foreshortens the under-eye area.
        if abs(observation.pose.yaw) <= 20.0:
            metrics.update(_analyze_undereye(face, cheeks))
            metrics.update(_analyze_skin(face, cheeks))
        if pose_calibrated and abs(observation.pose.yaw) <= limit and abs(pitch) <= limit:
            hair, band = _analyze_hair(face, cheeks, self._config)
            metrics.update(hair)
            self._hair_band = face.to_frame(band)
        self._history.append((timestamp, metrics))

    def _fill_medians(self, snapshot: AppearanceSnapshot, timestamp: float) -> None:
        horizon = timestamp - self._config.median_window_s
        while self._history and self._history[0][0] < horizon:
            self._history.popleft()
        for name in (*_METRIC_NAMES, "undereye_delta_a", "undereye_delta_b"):
            values = [metrics[name] for _, metrics in self._history if name in metrics]
            if len(values) >= 4:
                setattr(snapshot, name, float(np.median(values)))
