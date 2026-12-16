"""Diagnostic window: camera feed with ROI polygons, BVP trace and spectrum."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QCloseEvent, QColor, QImage, QPainter, QPaintEvent, QPen, QPolygonF
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from bio_hud.config import HudTheme, Status
from bio_hud.dsp.rppg_engine import BiometricSnapshot
from bio_hud.vision.appearance_posture import AppearanceSnapshot
from bio_hud.vision.face_tracker import FaceObservation

_CYAN = (255, 255, 0)  # BGR
_AMBER = (61, 194, 255)
_MAGENTA = (255, 0, 255)
_YELLOW = (0, 255, 255)
_ORANGE = (0, 140, 255)


@dataclass(frozen=True)
class DebugFrame:
    image: QImage
    face_found: bool
    motion_corrupted: bool
    motion: float
    skin_pixels: int


def draw_overlay(
    frame_bgr: np.ndarray, observation: FaceObservation, appearance: AppearanceSnapshot
) -> np.ndarray:
    """Return an annotated copy: rPPG ROIs cyan (amber while motion-gated),
    under-eye magenta, hairline band yellow, posture axis orange."""
    canvas = frame_bgr.copy()
    if not observation.polygons:
        return canvas
    color = _AMBER if observation.motion_corrupted else _CYAN
    tint = canvas.copy()
    polygons = list(observation.polygons.values())
    for polygon in polygons:
        cv2.fillPoly(tint, [polygon], color)
    canvas = cv2.addWeighted(tint, 0.18, canvas, 0.82, 0.0)
    cv2.polylines(canvas, polygons, True, color, 2, cv2.LINE_AA)
    if appearance.hair_band is not None:
        cv2.polylines(canvas, [appearance.hair_band], True, _YELLOW, 1, cv2.LINE_AA)
    if appearance.posture_axis is not None:
        top, bottom = (tuple(int(v) for v in point) for point in appearance.posture_axis)
        cv2.line(canvas, top, bottom, _ORANGE, 2, cv2.LINE_AA)
    cv2.polylines(canvas, appearance.undereye_polygons, True, _MAGENTA, 1, cv2.LINE_AA)
    return canvas


class VideoView(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self._image: Optional[QImage] = None
        self.setMinimumSize(480, 360)

    def set_image(self, image: QImage) -> None:
        self._image = image
        self.update()

    def paintEvent(self, _event: Optional[QPaintEvent]) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#05090C"))
        if self._image is None:
            painter.setPen(QColor("#7FA3B0"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "WAITING FOR CAMERA")
        else:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            size = self._image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
            target = QRectF(0, 0, size.width(), size.height())
            target.moveCenter(QRectF(self.rect()).center())
            painter.drawImage(target, self._image)
        painter.end()


class PlotView(QWidget):
    """Single-series line plot with fixed y limits and labelled x limits."""

    def __init__(self, title: str, y_range: tuple[float, float]) -> None:
        super().__init__()
        self._title = title
        self._y_range = y_range
        self._x = np.empty(0)
        self._y = np.empty(0)
        self._x_labels = ("", "")
        self._marker: Optional[float] = None
        self.setMinimumSize(340, 150)

    def set_data(
        self,
        x: np.ndarray,
        y: np.ndarray,
        x_labels: tuple[str, str],
        marker: Optional[float] = None,
    ) -> None:
        self._x, self._y, self._x_labels, self._marker = x, y, x_labels, marker
        self.update()

    def paintEvent(self, _event: Optional[QPaintEvent]) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor("#08131A"))
        painter.setPen(QColor("#7FA3B0"))
        painter.drawText(QPointF(10, 18), self._title)
        area = QRectF(self.rect()).adjusted(10, 28, -10, -22)
        painter.drawText(QPointF(area.left(), self.height() - 6), self._x_labels[0])
        right = self._x_labels[1]
        advance = painter.fontMetrics().horizontalAdvance(right)
        painter.drawText(QPointF(area.right() - advance, self.height() - 6), right)
        painter.setPen(QPen(QColor("#1C3440"), 1))
        painter.drawRect(area)

        if len(self._x) >= 2:
            low, high = self._y_range
            start, stop = float(self._x[0]), float(self._x[-1])
            xs = area.left() + (self._x - start) / (stop - start) * area.width()
            ys = area.bottom() - (np.clip(self._y, low, high) - low) / (high - low) * area.height()
            if self._marker is not None:
                x = area.left() + (self._marker - start) / (stop - start) * area.width()
                painter.setPen(QPen(QColor("#FFC23D"), 1, Qt.PenStyle.DashLine))
                painter.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()))
            painter.setPen(QPen(QColor("#35D0FF"), 1.8))
            painter.drawPolyline(QPolygonF([QPointF(float(a), float(b)) for a, b in zip(xs, ys)]))
        painter.end()


class DebugWindow(QWidget):
    closed = pyqtSignal()

    def __init__(self, theme: HudTheme) -> None:
        super().__init__()
        self.setWindowTitle("BIO-HUD // DIAGNOSTICS")
        self.setStyleSheet(
            "QWidget { background: #05090C; color: #D8F6FF; font-family: "
            + ", ".join(f"'{name}'" for name in theme.font_families)
            + "; font-size: 12px; }"
        )
        self._video = VideoView()
        self._bvp = PlotView("BVP AMPLITUDE (sigma)", (-3.0, 3.0))
        self._psd = PlotView("WELCH PSD (normalized)", (0.0, 1.05))
        self._gate = QLabel("MOTION GATE: --")
        self._signal = QLabel("SIGNAL: --")
        self._vitals = QLabel("VITALS: --")
        self._eyes = QLabel("EYES: --")
        self._posture = QLabel("POSTURE: --")
        self._light = QLabel("LIGHT: --")

        side = QVBoxLayout()
        side.addWidget(self._bvp, 1)
        side.addWidget(self._psd, 1)
        for label in (
            self._gate,
            self._signal,
            self._vitals,
            self._eyes,
            self._posture,
            self._light,
        ):
            side.addWidget(label)
        layout = QHBoxLayout(self)
        layout.addWidget(self._video, 3)
        layout.addLayout(side, 2)
        self.resize(1040, 560)

    def set_frame(self, frame: DebugFrame) -> None:
        self._video.set_image(frame.image)
        if not frame.face_found:
            text, color = "NO FACE", "#8A9BA5"
        elif frame.motion_corrupted:
            text, color = f"CORRUPTED  {frame.motion:.3f}", "#FFC23D"
        else:
            text, color = f"CLEAR  {frame.motion:.3f}", "#3DFFA2"
        self._gate.setText(f"MOTION GATE: {text}   SKIN PX: {frame.skin_pixels}")
        self._gate.setStyleSheet(f"color: {color};")

    def set_appearance(self, appearance: AppearanceSnapshot) -> None:
        def shown(value: Optional[float], spec: str) -> str:
            return "--" if value is None else format(value, spec)

        self._eyes.setText(
            f"EYES: EAR {shown(appearance.ear, '.2f')}   "
            f"BLINK {shown(appearance.blink_rate, '.0f')}/MIN   "
            f"PERCLOS {shown(appearance.perclos, '.0%')}"
        )
        self._posture.setText(
            f"POSTURE: {shown(appearance.posture_score, '.0f')}   "
            f"CAL {appearance.posture_calibration:.0%}   {appearance.posture_issue}"
        )
        self._light.setText(
            f"LIGHT: {'STABLE' if appearance.lighting_stable else 'UNSTABLE'}   "
            f"L* {appearance.ambient_luma:.0f}   "
            f"HAIRLINE {shown(appearance.hairline_ratio, '.2f')}   "
            f"DARK {shown(appearance.undereye_darkness, '+.1f')}"
        )

    def set_snapshot(self, snapshot: BiometricSnapshot) -> None:
        count = len(snapshot.bvp)
        seconds = np.arange(count) / snapshot.bvp_hz
        self._bvp.set_data(seconds, snapshot.bvp, (f"-{count / snapshot.bvp_hz:.1f} s", "now"))
        marker = None
        if snapshot.bpm is not None and len(snapshot.spectrum_hz):
            hz = snapshot.bpm / 60.0
            if snapshot.spectrum_hz[0] <= hz <= snapshot.spectrum_hz[-1]:
                marker = hz
        self._psd.set_data(snapshot.spectrum_hz, snapshot.spectrum, ("45 BPM", "180 BPM"), marker)

        amplitude = f"{snapshot.bvp[-1]:+.2f}" if count else "--"
        self._signal.setText(
            f"CAM: {snapshot.camera_fps:.1f} FPS   CONF: {snapshot.confidence:.2f}   "
            f"BVP: {amplitude}"
        )

        def shown(value: Optional[float], unit: str) -> str:
            return "--" if value is None else f"{value:.0f}{unit}"

        state = snapshot.status.value
        if snapshot.status is Status.CALIBRATING:
            state += f" {snapshot.calibration * 100:.0f}%"
        self._vitals.setText(
            f"{state}   {shown(snapshot.bpm, ' BPM')}   "
            f"RMSSD {shown(snapshot.rmssd, ' ms')}   STRESS {shown(snapshot.stress, '%')}"
        )

    def closeEvent(self, event: Optional[QCloseEvent]) -> None:
        self.closed.emit()
        super().closeEvent(event)
