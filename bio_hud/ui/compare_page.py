"""Before/after slider for the daily face photos."""

from __future__ import annotations

from datetime import date
from typing import Optional

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QFont,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
)
from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from bio_hud.storage.checkins import CheckInStore
from bio_hud.ui.style import ACCENT, MUTED, TEXT, WARN, make_label, restyle

# Parts of the aligned 480x600 photo: x, y, width, height.
_VIEWS = (
    ("Tüm yüz", QRectF(0, 0, 480, 600)),
    ("Göz altı", QRectF(95, 235, 290, 130)),
    ("Cilt", QRectF(90, 280, 300, 200)),
    ("Saç çizgisi ve şakak", QRectF(40, 0, 400, 240)),
)
_MAX_LIGHT_DIFFERENCE = 18.0


def brightness(image: QImage) -> float:
    """Mean grey level, 0-255."""
    small = image.scaled(
        24,
        30,
        Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    ).convertToFormat(QImage.Format.Format_Grayscale8)
    values = [small.pixelColor(x, y).red() for x in range(24) for y in range(30)]
    return sum(values) / len(values)


class CompareSlider(QWidget):
    """Drag, click or use the arrow keys to move the divider."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(260)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.SplitHCursor)
        self.setAccessibleName("Önce ve sonra karşılaştırması")
        self._before = self._after = QImage()
        self._labels = ("", "")
        self._view = _VIEWS[0][1]
        self.position = 0.5

    def set_photos(self, before: QImage, after: QImage, labels: tuple[str, str]) -> None:
        self._before, self._after, self._labels = before, after, labels
        self.update()

    def set_view(self, view: QRectF) -> None:
        self._view = view
        self.update()

    def _target(self) -> QRectF:
        scale = min(self.width() / self._view.width(), self.height() / self._view.height())
        target = QRectF(0, 0, self._view.width() * scale, self._view.height() * scale)
        target.moveCenter(QRectF(self.rect()).center())
        return target

    def _move_to(self, position: float) -> None:
        self.position = min(max(position, 0.0), 1.0)
        self.update()

    def mousePressEvent(self, event: Optional[QMouseEvent]) -> None:
        target = self._target()
        self._move_to((event.position().x() - target.left()) / target.width())

    mouseMoveEvent = mousePressEvent

    def keyPressEvent(self, event: Optional[QKeyEvent]) -> None:
        step = {Qt.Key.Key_Left: -0.05, Qt.Key.Key_Right: 0.05}.get(event.key())
        if step is None:
            super().keyPressEvent(event)
        else:
            self._move_to(self.position + step)

    def paintEvent(self, _event: Optional[QPaintEvent]) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if self._before.isNull() or self._after.isNull():
            painter.end()
            return
        target = self._target()
        divider = target.left() + target.width() * self.position
        painter.drawImage(target, self._before, self._view)
        painter.save()
        painter.setClipRect(QRectF(QPointF(divider, target.top()), target.bottomRight()))
        painter.drawImage(target, self._after, self._view)
        painter.restore()
        painter.setPen(QPen(QColor(ACCENT), 2))
        painter.drawLine(QPointF(divider, target.top()), QPointF(divider, target.bottom()))
        painter.setBrush(QColor(ACCENT))
        painter.drawEllipse(QPointF(divider, target.center().y()), 9, 9)
        self._paint_labels(painter, target)
        painter.end()

    def _paint_labels(self, painter: QPainter, target: QRectF) -> None:
        font = QFont(self.font())
        font.setPixelSize(12)
        painter.setFont(font)
        for text, left in ((self._labels[0], True), (self._labels[1], False)):
            width = painter.fontMetrics().horizontalAdvance(text) + 16
            x = target.left() + 8 if left else target.right() - width - 8
            box = QRectF(x, target.top() + 8, width, 22)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(7, 16, 23, 190))
            painter.drawRoundedRect(box, 4, 4)
            painter.setPen(QColor(TEXT))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)


class ComparePage(QWidget):
    photo_requested = pyqtSignal()

    def __init__(self, store: CheckInStore) -> None:
        super().__init__()
        self._store = store
        self._days: list[date] = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        row = QHBoxLayout()
        self._first, self._second, self._part = QComboBox(), QComboBox(), QComboBox()
        for name, view in _VIEWS:
            self._part.addItem(name, view)
        for label, box in (
            ("Önce", self._first),
            ("Sonra", self._second),
            ("Bölge", self._part),
        ):
            row.addWidget(make_label(label, MUTED))
            row.addWidget(box, 1)
            box.activated.connect(self._show)
        take = QPushButton("Bugünün fotoğrafını çek")
        take.clicked.connect(lambda: self.photo_requested.emit())
        row.addWidget(take)
        layout.addLayout(row)
        self._note = make_label("", MUTED)
        layout.addWidget(self._note)
        self.slider = CompareSlider()
        layout.addWidget(self.slider, 1)
        self.refresh()

    def refresh(self) -> None:
        """Reload the list; keeps a chosen pair, otherwise first against newest."""
        days = self._store.days()
        previous = (self._first.currentData(), self._second.currentData())
        had_newest = not self._days or previous[1] == self._days[-1]
        self._days = days
        for box in (self._first, self._second):
            box.clear()
            for day in days:
                box.addItem(day.strftime("%d.%m.%Y"), day)
        if days:
            first = days.index(previous[0]) if previous[0] in days else 0
            keep = previous[1] in days and not had_newest
            self._first.setCurrentIndex(first)
            self._second.setCurrentIndex(days.index(previous[1]) if keep else len(days) - 1)
        self._show()

    def _show(self) -> None:
        self.slider.set_view(self._part.currentData())
        if len(self._days) < 2:
            self.slider.set_photos(QImage(), QImage(), ("", ""))
            count = len(self._days)
            self._say(
                "Henüz fotoğraf yok. İlkini bugün çek; karşılaştırma ikinci günden sonra başlar."
                if count == 0
                else "İlk fotoğrafın hazır. Karşılaştırma ikinci günden sonra başlar."
            )
            return
        days = (self._first.currentData(), self._second.currentData())
        before, after = (QImage(str(self._store.path(day))) for day in days)
        self.slider.set_photos(before, after, tuple(d.strftime("%d.%m.%Y") for d in days))
        if before.isNull() or after.isNull():
            self._say("Fotoğraflardan biri açılamadı. Başka bir gün seç.", WARN)
        elif abs(brightness(before) - brightness(after)) > _MAX_LIGHT_DIFFERENCE:
            self._say("Bu iki günün ışığı farklı; koyuluk ve doku farkı yanıltıcı olabilir.", WARN)
        else:
            self._say(f"{abs((days[1] - days[0]).days)} gün arayla. Çizgiyi sürükle.")

    def _say(self, text: str, color: str = MUTED) -> None:
        self._note.setText(text)
        restyle(self._note, color)
