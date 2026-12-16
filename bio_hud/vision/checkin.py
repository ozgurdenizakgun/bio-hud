"""Daily face photo: waits for a straight, still look and crops it the same way."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from bio_hud.config import CheckInConfig
from bio_hud.vision.face_tracker import LEFT_IRIS, RIGHT_IRIS, FaceObservation
from bio_hud.vision.lighting_guard import LightingState

WIDTH, HEIGHT = 480, 600
# Distance between the pupils and their position in every stored photo.
_PUPILS = 150.0
_EYES_AT = (WIDTH / 2, 260.0)


@dataclass(frozen=True)
class CheckInState:
    hint: str
    progress: float
    # Finished photo as a BGR array; set once, in the last state.
    photo: Optional[np.ndarray] = None


def align_face(frame_bgr: np.ndarray, right: np.ndarray, left: np.ndarray) -> np.ndarray:
    """Crop with both pupils at fixed places, so photos of two days overlap."""
    angle = math.atan2(left[1] - right[1], left[0] - right[0])
    scale = _PUPILS / max(float(np.linalg.norm(left - right)), 1.0)
    cos, sin = scale * math.cos(angle), scale * math.sin(angle)
    rotation = np.array([[cos, sin], [-sin, cos]])
    offset = np.array(_EYES_AT) - rotation @ (0.5 * (left + right))
    return cv2.warpAffine(
        frame_bgr,
        np.column_stack([rotation, offset]),
        (WIDTH, HEIGHT),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


class CheckInCapture:
    """Feed every frame; keeps the sharpest photo of a steady look."""

    def __init__(self, config: CheckInConfig) -> None:
        self._config = config
        self._since: Optional[float] = None
        self._best: Optional[np.ndarray] = None
        self._best_sharpness = -1.0

    def process(
        self,
        frame_bgr: np.ndarray,
        observation: FaceObservation,
        lighting: LightingState,
        timestamp: float,
    ) -> CheckInState:
        hint = self._problem(observation, lighting)
        if hint:
            self._since, self._best, self._best_sharpness = None, None, -1.0
            return CheckInState(hint, 0.0)
        if self._since is None:
            self._since = timestamp
        height, width = frame_bgr.shape[:2]
        points = observation.landmarks[:, :2] * (width, height)
        photo = align_face(frame_bgr, points[RIGHT_IRIS], points[LEFT_IRIS])
        gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if sharpness > self._best_sharpness:
            self._best, self._best_sharpness = photo, sharpness
        progress = min((timestamp - self._since) / self._config.hold_s, 1.0)
        if progress < 1.0:
            return CheckInState("Güzel, böyle kal.", progress)
        return CheckInState("Kaydedildi.", 1.0, self._best)

    def _problem(self, observation: FaceObservation, lighting: LightingState) -> str:
        config = self._config
        if not observation.face_found or observation.landmarks is None:
            return "Yüzünü çerçeveye getir."
        if observation.ipd_px < config.min_ipd_px:
            return "Biraz yaklaş."
        pose = observation.pose
        if abs(pose.yaw) > config.max_angle_deg:
            return "Kameraya düz bak."
        if abs(pose.roll) > config.max_angle_deg:
            return "Başını dik tut."
        if abs(pose.pitch) > config.max_pitch_deg:
            return "Çeneni biraz indir veya kaldır."
        if not lighting.lighting_stable:
            return "Işığın sabitlenmesini bekliyorum."
        if observation.motion_corrupted:
            return "Kıpırdama."
        return ""
