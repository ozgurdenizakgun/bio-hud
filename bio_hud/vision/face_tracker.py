"""MediaPipe Face Mesh skin ROI extraction with head-motion gating."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from bio_hud.config import VisionConfig

# Face Mesh landmark polygons. They stay on bare skin: the forehead polygon ends
# above the brow ridge, the cheek polygons sit below the orbit and lateral to the
# nostrils and mouth. "Left"/"right" are the subject's own sides.
ROI_LANDMARKS: dict[str, tuple[int, ...]] = {
    "forehead": (103, 67, 109, 10, 338, 297, 332, 333, 299, 337, 151, 108, 69, 104),
    "left_cheek": (345, 346, 347, 348, 329, 371, 266, 426, 436, 416, 433, 376, 352),
    "right_cheek": (116, 117, 118, 119, 100, 142, 36, 206, 216, 192, 213, 147, 123),
}
# Smaller patches for the skin measurements; their history depends on this shape.
_SKIN_PATCHES = (
    (346, 347, 330, 266, 425, 411, 352),
    (117, 118, 101, 36, 205, 187, 123),
)

NOSE_TIP = 1
RIGHT_EYE_OUTER = 33
LEFT_EYE_OUTER = 263
RIGHT_IRIS = 468
LEFT_IRIS = 473
FOREHEAD_TOP = 10
CHIN = 152


@dataclass(frozen=True)
class HeadPose:
    """Degrees. Positive pitch nods down, positive yaw turns to image-right,
    positive roll tilts clockwise as seen in the image."""

    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0


@dataclass
class FaceObservation:
    face_found: bool = False
    motion_corrupted: bool = False
    motion: float = 0.0
    mean_rgb: Optional[np.ndarray] = None
    skin_pixels: int = 0
    polygons: dict[str, np.ndarray] = field(default_factory=dict)
    # (478, 3) MediaPipe coordinates: x and y in 0-1, z on the scale of x.
    landmarks: Optional[np.ndarray] = None
    ipd_px: float = 0.0
    pose: HeadPose = field(default_factory=HeadPose)
    # Frame-sized mask (0/255) of both cheek ROIs.
    cheek_mask: Optional[np.ndarray] = None


def estimate_pose(points: np.ndarray) -> HeadPose:
    """Head angles from the eye axis and the forehead-chin axis, in pixel units.

    The vertical axis has a constant offset per face shape and camera height, so
    callers compare pitch with the user's own neutral value.
    """
    across = points[LEFT_EYE_OUTER] - points[RIGHT_EYE_OUTER]
    down = points[CHIN] - points[FOREHEAD_TOP]
    return HeadPose(
        pitch=math.degrees(math.atan2(down[2], math.hypot(down[0], down[1]))),
        yaw=math.degrees(math.atan2(across[2], math.hypot(across[0], across[1]))),
        roll=math.degrees(math.atan2(across[1], across[0])),
    )


class FaceTracker:
    """Turns a BGR frame and its timestamp into a mean skin colour sample."""

    def __init__(self, config: VisionConfig) -> None:
        self._config = config
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=config.min_detection_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
        )
        self._last_nose: Optional[np.ndarray] = None
        self._last_timestamp = 0.0
        self._corrupted_until = float("-inf")
        self._active_rois = tuple(ROI_LANDMARKS)
        # Keeps the colour signal continuous when the set of ROIs changes.
        self._color_gain = np.ones(3)

    def process(self, frame_bgr: np.ndarray, timestamp: float) -> FaceObservation:
        height, width = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._mesh.process(rgb)
        if not result.multi_face_landmarks:
            self._last_nose = None
            self._color_gain = np.ones(3)
            return FaceObservation()

        landmarks = result.multi_face_landmarks[0].landmark
        normalized = np.array([(p.x, p.y, p.z) for p in landmarks], dtype=np.float64)
        points = normalized[:, :2] * (width, height)

        motion, corrupted = self._gate_motion(points, timestamp)
        polygons = {
            name: np.round(points[list(indices)]).astype(np.int32)
            for name, indices in ROI_LANDMARKS.items()
        }
        pose = estimate_pose(normalized * (width, height, width))
        mean_rgb, skin_pixels = self._pulse_color(rgb, polygons, pose.yaw)
        cheek_mask = np.zeros((height, width), dtype=np.uint8)
        for patch in _SKIN_PATCHES:
            cv2.fillPoly(cheek_mask, [np.round(points[list(patch)]).astype(np.int32)], 255)
        return FaceObservation(
            face_found=True,
            motion_corrupted=corrupted,
            motion=motion,
            mean_rgb=mean_rgb,
            skin_pixels=skin_pixels,
            polygons={name: polygons[name] for name in self._active_rois},
            landmarks=normalized,
            ipd_px=float(np.linalg.norm(points[LEFT_IRIS] - points[RIGHT_IRIS])),
            pose=pose,
            cheek_mask=cheek_mask,
        )

    def region_colors(
        self, frame_bgr: np.ndarray, observation: FaceObservation
    ) -> dict[str, np.ndarray]:
        """Mean RGB of every visible region and of the upper picture corners."""
        rgb = frame_bgr[:, :, ::-1]
        colors = {}
        for name, polygon in observation.polygons.items():
            color, _ = self._mean_skin_color(rgb, [polygon])
            if color is not None:
                colors[name] = color
        size = rgb.shape[0] // 6
        corners = np.concatenate([rgb[:size, :size], rgb[:size, -size:]])
        colors["background"] = corners.reshape(-1, 3).mean(axis=0, dtype=np.float64)
        return colors

    def _gate_motion(self, points: np.ndarray, timestamp: float) -> tuple[float, bool]:
        nose = points[NOSE_TIP]
        inter_ocular = float(np.linalg.norm(points[LEFT_EYE_OUTER] - points[RIGHT_EYE_OUTER]))
        motion = 0.0
        if self._last_nose is not None and inter_ocular > 1.0:
            elapsed = max(timestamp - self._last_timestamp, 1e-3)
            travel = float(np.linalg.norm(nose - self._last_nose)) / inter_ocular
            motion = travel / (elapsed * 30.0)
        self._last_nose = nose
        self._last_timestamp = timestamp

        if motion > self._config.motion_threshold:
            self._corrupted_until = timestamp + self._config.motion_settle_s
        return motion, timestamp <= self._corrupted_until

    def _pulse_color(
        self, rgb: np.ndarray, polygons: dict[str, np.ndarray], yaw: float
    ) -> tuple[Optional[np.ndarray], int]:
        """Mean colour of the ROIs that face the camera."""
        previous = self._active_rois
        limit = self._config.far_cheek_drop_yaw_deg
        if len(previous) < len(ROI_LANDMARKS):
            limit = self._config.far_cheek_return_yaw_deg
        # Positive yaw turns to image-right, which hides the subject's left cheek.
        hidden = "left_cheek" if yaw > limit else "right_cheek" if yaw < -limit else None
        self._active_rois = tuple(name for name in ROI_LANDMARKS if name != hidden)

        color, count = self._mean_skin_color(rgb, [polygons[n] for n in self._active_rois])
        if color is None:
            return None, count
        if self._active_rois != previous:
            before, _ = self._mean_skin_color(rgb, [polygons[n] for n in previous])
            if before is not None:
                self._color_gain = self._color_gain * before / np.maximum(color, 1.0)
        return color * self._color_gain, count

    def _mean_skin_color(
        self, rgb: np.ndarray, polygons: list[np.ndarray]
    ) -> tuple[Optional[np.ndarray], int]:
        height, width = rgb.shape[:2]
        stacked = np.vstack(polygons)
        x0, y0 = np.clip(stacked.min(axis=0), 0, (width, height))
        x1, y1 = np.clip(stacked.max(axis=0) + 1, 0, (width, height))
        if x1 <= x0 or y1 <= y0:
            return None, 0

        crop = rgb[y0:y1, x0:x1]
        mask = np.zeros(crop.shape[:2], dtype=np.uint8)
        for polygon in polygons:
            cv2.fillPoly(mask, [polygon - np.array([x0, y0], dtype=np.int32)], 255)

        brightest = crop.max(axis=2)
        usable = (
            (mask > 0)
            & (brightest >= self._config.min_pixel_level)
            & (brightest <= self._config.max_pixel_level)
        )
        count = int(np.count_nonzero(usable))
        if count < self._config.min_skin_pixels:
            return None, count
        return crop[usable].mean(axis=0, dtype=np.float64), count

    def close(self) -> None:
        self._mesh.close()
