"""Two-minute paced breathing with a before/after pulse comparison."""

from __future__ import annotations

import math
import time
from typing import Optional

from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import QCloseEvent, QColor, QFont, QPainter, QPaintEvent, QPen
from PyQt6.QtWidgets import QPushButton, QVBoxLayout, QWidget

from bio_hud.dsp.rppg_engine import BiometricSnapshot
from bio_hud.ui.style import ACCENT, MUTED, STYLE, TEXT, make_label

INHALE_S, EXHALE_S = 4.0, 6.0
CYCLES = 12
_DURATION_S = CYCLES * (INHALE_S + EXHALE_S)


def breath_phase(elapsed: float) -> tuple[str, int, float]:
    """Return (instruction, seconds left in the phase, circle size 0-1)."""
    position = elapsed % (INHALE_S + EXHALE_S)
    if position < INHALE_S:
        progress = position / INHALE_S
        return "Nefes al", math.ceil(INHALE_S - position), 0.5 - 0.5 * math.cos(math.pi * progress)
    position -= INHALE_S
    progress = position / EXHALE_S
    return "Yavaşça ver", math.ceil(EXHALE_S - position), 0.5 + 0.5 * math.cos(math.pi * progress)


class _BreathCircle(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(300, 300)
        self._text, self._detail, self._size = "", "", 0.0

    def show_phase(self, text: str, detail: str, size: float) -> None:
        self._text, self._detail, self._size = text, detail, size
        self.update()

    def paintEvent(self, _event: Optional[QPaintEvent]) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        center = QRectF(self.rect()).center()
        radius = 78.0 + 60.0 * self._size
        fill = QColor(ACCENT)
        fill.setAlphaF(0.16)
        painter.setBrush(fill)
        painter.setPen(QPen(QColor(ACCENT), 3))
        painter.drawEllipse(center, radius, radius)
        for text, size, offset, color in (
            (self._text, 19, -26.0, TEXT),
            (self._detail, 15, 4.0, MUTED),
        ):
            font = QFont(self.font())
            font.setPixelSize(size)
            painter.setFont(font)
            painter.setPen(QColor(color))
            box = QRectF(center + QPointF(-75, offset), center + QPointF(75, offset + 26))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
        painter.end()


class BreathingWindow(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("BIO-HUD · Nefes molası")
        self.setStyleSheet(STYLE)
        self._started = 0.0
        self._bpm: Optional[float] = None
        self._first_bpm: Optional[float] = None

        self._circle = _BreathCircle()
        self._info = make_label("", MUTED)
        self._info.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Room for the two-line result, so the window does not jump at the end.
        self._info.setMinimumHeight(40)
        self._button = QPushButton()
        self._button.clicked.connect(self._on_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 18, 24, 20)
        layout.addWidget(self._circle, 1)
        layout.addWidget(self._info)
        layout.addWidget(self._button, 0, Qt.AlignmentFlag.AlignHCenter)
        self.setFixedSize(400, 430)

        self._timer = QTimer(self)
        self._timer.setInterval(33)
        self._timer.timeout.connect(self._tick)

    def present(self) -> None:
        if not self._timer.isActive():
            self._begin()
        self.show()
        self.raise_()
        self.activateWindow()

    def set_bpm(self, snapshot: BiometricSnapshot) -> None:
        self._bpm = snapshot.bpm
        if self._timer.isActive() and self._first_bpm is None:
            self._first_bpm = snapshot.bpm

    def _begin(self) -> None:
        self._started = time.monotonic()
        self._first_bpm = self._bpm
        self._button.setText("Bitir")
        self._timer.start()
        self._tick()

    def _tick(self) -> None:
        elapsed = time.monotonic() - self._started
        if elapsed >= _DURATION_S:
            self._finish()
            return
        text, seconds, size = breath_phase(elapsed)
        self._circle.show_phase(text, str(seconds), size)
        left = math.ceil(_DURATION_S - elapsed)
        self._info.setText(
            f"Kalan {left // 60}:{left % 60:02d}. Zorlanırsan kendi ritminde devam et."
        )

    def _finish(self) -> None:
        self._timer.stop()
        self._circle.show_phase("Tamamlandı", "Güzel iş", 0.4)
        self._button.setText("Tekrar")
        if self._first_bpm is None or self._bpm is None:
            self._info.setText("Nabız bu sırada ölçülemedi, ama nefes yine de işe yarar.")
            return
        before, after = round(self._first_bpm), round(self._bpm)
        if after < before:
            comment = "Biraz yavaşladın."
        else:
            comment = "Nabzın hemen düşmemesi normal."
        self._info.setText(f"Nabzın: {before} → {after} atım/dk. {comment}")

    def _on_button(self) -> None:
        if self._timer.isActive():
            self.close()
        else:
            self._begin()

    def closeEvent(self, event: Optional[QCloseEvent]) -> None:
        self._timer.stop()
        super().closeEvent(event)
