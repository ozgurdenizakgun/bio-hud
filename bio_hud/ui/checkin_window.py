"""Alignment window for the daily face photo."""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QCloseEvent, QColor, QImage, QPainter, QPainterPath, QPaintEvent, QPen
from PyQt6.QtWidgets import QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from bio_hud.ui.style import ACCENT, GOOD, MUTED, STYLE, make_label
from bio_hud.vision.checkin import CheckInState


class _Mirror(QWidget):
    """Live picture with an oval; the ring fills while the look is steady."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(480, 360)
        self._image: Optional[QImage] = None
        self._progress = 0.0

    def show_frame(self, image: Optional[QImage], progress: float) -> None:
        self._image, self._progress = image, progress
        self.update()

    def paintEvent(self, _event: Optional[QPaintEvent]) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        bounds = QRectF(self.rect())
        painter.fillRect(bounds, QColor("#0B1A22"))
        if self._image is not None:
            painter.drawImage(bounds, self._image)
        oval = QRectF(0, 0, 200, 270)
        oval.moveCenter(bounds.center())
        shade = QPainterPath()
        shade.addRect(bounds)
        hole = QPainterPath()
        hole.addEllipse(oval)
        painter.fillPath(shade.subtracted(hole), QColor(7, 16, 23, 150))
        painter.setPen(QPen(QColor(ACCENT), 2))
        painter.drawEllipse(oval)
        if self._progress > 0:
            painter.setPen(QPen(QColor(GOOD), 6))
            painter.drawArc(oval, 90 * 16, -round(360 * 16 * self._progress))
        painter.end()


class CheckInWindow(QWidget):
    closed = pyqtSignal()
    skipped = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("BIO-HUD · Günlük yüz kaydı")
        self.setStyleSheet(STYLE)
        # It may appear by itself in the morning and must not take the keyboard.
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self._mirror = _Mirror()
        self._hint = make_label("", size=15, bold=True)
        self._hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._finished = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)
        layout.addWidget(self._mirror)
        layout.addWidget(self._hint)
        row = QHBoxLayout()
        row.addWidget(
            make_label(
                "Fotoğraf yalnızca bu bilgisayarda kalır. Her gün benzer ışıkta çek.", MUTED
            ),
            1,
        )
        skip = QPushButton("Bugün geç")
        skip.clicked.connect(self._skip)
        row.addWidget(skip)
        layout.addLayout(row)

    def present(self) -> None:
        self._finished = False
        self._mirror.show_frame(None, 0.0)
        self._hint.setText("Kamera hazırlanıyor.")
        self.show()
        self.raise_()

    def update_state(self, image: QImage, state: CheckInState) -> None:
        if not self.isVisible() or self._finished:
            return
        self._mirror.show_frame(image, state.progress)
        self._hint.setText(state.hint)

    def finish(self, message: str) -> None:
        self._finished = True
        self._hint.setText(message)
        QTimer.singleShot(1800, self._close_finished)

    def _close_finished(self) -> None:
        if self._finished:
            self.close()

    def _skip(self) -> None:
        self.skipped.emit()
        self.close()

    def closeEvent(self, event: Optional[QCloseEvent]) -> None:
        self.closed.emit()
        super().closeEvent(event)
