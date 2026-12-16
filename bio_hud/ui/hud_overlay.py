"""Frameless, click-through tactical HUD with a title strip to drag it by."""

from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np
from PyQt6.QtCore import QPoint, QPointF, QRect, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QGuiApplication,
    QHideEvent,
    QMouseEvent,
    QMoveEvent,
    QPainter,
    QPainterPath,
    QPaintEvent,
    QPen,
    QShowEvent,
)
from PyQt6.QtWidgets import QWidget

from bio_hud.config import HudTheme, Status
from bio_hud.context.window_watcher import WindowContext
from bio_hud.dsp.rppg_engine import BiometricSnapshot
from bio_hud.ui import plain_text
from bio_hud.vision.appearance_posture import AppearanceSnapshot

_PAD = 16.0


class _DragHandle(QWidget):
    """Nearly invisible strip over the title; the only part that takes the mouse."""

    HEIGHT = 38

    def __init__(self, hud: HudOverlay) -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self._hud = hud
        self._grabbed_at: Optional[QPoint] = None
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip("Sürükleyerek taşı. Çift tıklarsan köşeye döner.")
        self.setFixedSize(hud.width(), self.HEIGHT)

    def mousePressEvent(self, event: Optional[QMouseEvent]) -> None:
        if event.button() is Qt.MouseButton.LeftButton:
            self._grabbed_at = event.globalPosition().toPoint() - self._hud.pos()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)

    def mouseMoveEvent(self, event: Optional[QMouseEvent]) -> None:
        if self._grabbed_at is not None:
            self._hud.move(event.globalPosition().toPoint() - self._grabbed_at)

    def mouseReleaseEvent(self, _event: Optional[QMouseEvent]) -> None:
        if self._grabbed_at is not None:
            self._grabbed_at = None
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            self._hud.drop()

    def mouseDoubleClickEvent(self, _event: Optional[QMouseEvent]) -> None:
        self._grabbed_at = None
        self._hud.place(None)
        self._hud.placed.emit(None)

    def paintEvent(self, _event: Optional[QPaintEvent]) -> None:
        painter = QPainter(self)
        # macOS sends clicks on fully transparent pixels to the window below.
        painter.fillRect(self.rect(), QColor(0, 0, 0, 6))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255, 110))
        for index in range(5):
            painter.drawEllipse(QPointF(self.width() / 2 + (index - 2) * 7, 9), 1.4, 1.4)
        painter.end()


class HudOverlay(QWidget):
    # New position after a drag, or None for the default corner.
    placed = pyqtSignal(object)

    def __init__(self, theme: HudTheme, min_confidence: float) -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus,
        )
        self._theme = theme
        # Below this the pulse on screen is held, not live.
        self._min_confidence = min_confidence
        self._camera_paused = False
        self._snapshot = BiometricSnapshot(timestamp=0.0)
        self._context = WindowContext()
        self._appearance = AppearanceSnapshot()
        self._directive = "Initializing sensor array." if theme.tactical else "Başlatılıyor."
        self._from_llm = False
        self._alert_started = float("-inf")
        self._intervening = False
        self._flow = False

        self.setWindowTitle("BIO-HUD")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        # macOS hides Tool windows whenever another application is active.
        self.setAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow)
        self.setFixedSize(theme.width, theme.height)

        self._position: Optional[QPoint] = None
        self._handle = _DragHandle(self)
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            screen.availableGeometryChanged.connect(self._reposition)
        self._reposition()

        self._timer = QTimer(self)
        self._timer.setInterval(theme.repaint_ms)
        self._timer.timeout.connect(self.update)
        self._timer.start()

    def _reposition(self, *_: object) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        area = screen.availableGeometry()
        if self._position is not None:
            wanted = QRect(self._position, self.size())
            home = QGuiApplication.screenAt(wanted.center())
            if home is not None:
                self.move(self._inside(wanted, home.availableGeometry()))
                return
            # Its screen was unplugged: use the corner until it returns.
        margin = self._theme.margin
        self.move(area.right() + 1 - self.width() - margin, area.top() + margin)

    @staticmethod
    def _inside(wanted: QRect, area: QRect) -> QPoint:
        x = max(area.left(), min(wanted.left(), area.right() + 1 - wanted.width()))
        y = max(area.top(), min(wanted.top(), area.bottom() + 1 - wanted.height()))
        return QPoint(x, y)

    @property
    def moved_by_user(self) -> bool:
        return self._position is not None

    def place(self, position: Optional[QPoint]) -> None:
        """Move to a saved position; None means the default corner."""
        self._position = position
        self._reposition()

    def drop(self) -> None:
        """The user let go: stay here, but never outside the screen."""
        screen = QGuiApplication.screenAt(self.geometry().center()) or self.screen()
        self.place(self._inside(self.geometry(), screen.availableGeometry()))
        self.placed.emit(self._position)

    def moveEvent(self, event: Optional[QMoveEvent]) -> None:
        super().moveEvent(event)
        self._handle.move(self.pos())

    def showEvent(self, event: Optional[QShowEvent]) -> None:
        super().showEvent(event)
        self._handle.setVisible(not self._flow)
        # macOS shifts frameless windows up a little whenever they are shown.
        QTimer.singleShot(0, self._reposition)

    def hideEvent(self, event: Optional[QHideEvent]) -> None:
        super().hideEvent(event)
        self._handle.hide()

    def set_snapshot(self, snapshot: BiometricSnapshot) -> None:
        self._snapshot = snapshot

    def set_context(self, context: WindowContext) -> None:
        self._context = context

    def set_appearance(self, appearance: AppearanceSnapshot) -> None:
        self._appearance = appearance

    def set_directive(self, text: str, from_llm: bool) -> None:
        self._directive = text
        self._from_llm = from_llm

    def set_camera_paused(self, paused: bool) -> None:
        self._camera_paused = paused

    def set_intervening(self, active: bool) -> None:
        self._intervening = active

    def set_flow(self, active: bool) -> None:
        """Shrink to a three-pixel dot while the user is in flow."""
        self._flow = active
        self._handle.setVisible(self.isVisible() and not active)
        self.update()

    def trigger_alert(self) -> None:
        self._alert_started = time.perf_counter()

    # Painting ---------------------------------------------------------------

    def paintEvent(self, _event: Optional[QPaintEvent]) -> None:
        now = time.perf_counter()
        accent = QColor(self._theme.colors[self._snapshot.status])
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self._flow:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(accent)
            painter.drawEllipse(QPointF(self.width() - 6.0, 6.0), 1.5, 1.5)
            painter.end()
            return
        self._paint_frame(painter, accent, self._alert_level(now))
        self._paint_header(painter, accent)
        self._paint_readouts(painter, accent)
        self._paint_body_line(painter)
        self._paint_waveform(painter, accent, now)
        self._paint_directive(painter, accent)
        painter.end()

    def _alert_level(self, now: float) -> float:
        elapsed = now - self._alert_started
        duration = self._theme.pulse_duration_s
        if not 0.0 <= elapsed < duration:
            return 0.0
        # One slow swell per second: noticeable, and far below flicker rates.
        return 0.5 * (1.0 - math.cos(2.0 * math.pi * elapsed)) * (1.0 - elapsed / duration)

    def _font(self, size: int, bold: bool = False) -> QFont:
        font = QFont()
        font.setFamilies(list(self._theme.font_families))
        font.setPixelSize(size)
        font.setBold(bold)
        return font

    def _text(
        self,
        painter: QPainter,
        x: float,
        baseline: float,
        text: str,
        size: int,
        color: QColor,
        bold: bool = False,
    ) -> float:
        """Draw text and return the x position after it."""
        font = self._font(size, bold)
        painter.setFont(font)
        painter.setPen(color)
        painter.drawText(QPointF(x, baseline), text)
        return x + QFontMetricsF(font).horizontalAdvance(text)

    def _elided(self, text: str, size: int, width: float, bold: bool = False) -> str:
        metrics = QFontMetricsF(self._font(size, bold))
        return metrics.elidedText(text, Qt.TextElideMode.ElideRight, width)

    def _paint_frame(self, painter: QPainter, accent: QColor, alert: float) -> None:
        bounds = QRectF(self.rect()).adjusted(3, 3, -3, -3)
        cut = 14.0
        panel = QPainterPath(QPointF(bounds.left() + cut, bounds.top()))
        panel.lineTo(bounds.topRight())
        panel.lineTo(bounds.right(), bounds.bottom() - cut)
        panel.lineTo(bounds.right() - cut, bounds.bottom())
        panel.lineTo(bounds.bottomLeft())
        panel.lineTo(bounds.left(), bounds.top() + cut)
        panel.closeSubpath()

        painter.fillPath(panel, QColor(*self._theme.background))
        if alert > 0.0:
            wash = QColor(self._theme.colors[Status.OVERLOAD])
            wash.setAlphaF(0.18 * alert)
            painter.fillPath(panel, wash)
        outline = QColor(accent)
        outline.setAlphaF(0.45 + 0.55 * alert)
        painter.setPen(QPen(outline, 1.2 + 2.2 * alert))
        painter.drawPath(panel)

    def _paint_header(self, painter: QPainter, accent: QColor) -> None:
        status = self._snapshot.status
        if not self._theme.tactical:
            self._paint_plain_header(painter, accent)
            return
        state = "CAMERA OFF" if self._camera_paused else status.value
        self._text(painter, _PAD, 30, f"[BIO-HUD // {state}]", 15, accent, bold=True)

        if status is Status.CALIBRATING:
            learning = self._snapshot.baseline_progress
            detail = f"LOCK {self._snapshot.calibration * 100:.0f}%"
            if self._snapshot.bpm is not None:
                detail = f"BASELINE {learning * 100:.0f}%"
        elif self._intervening:
            detail = "AUDIO DUCK"
        else:
            detail = f"SIG {self._snapshot.confidence * 100:.0f}%"
        self._text_right(painter, 29, detail)

    def _paint_plain_header(self, painter: QPainter, accent: QColor) -> None:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(accent)
        painter.drawEllipse(QPointF(_PAD + 5, 25), 5, 5)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        name = plain_text.status_name(self._snapshot)
        self._text(
            painter,
            _PAD + 18,
            30,
            "KAMERA KAPALI" if self._camera_paused else name,
            15,
            accent,
            True,
        )
        if self._camera_paused:
            return
        detail = plain_text.signal_text(self._snapshot, self._min_confidence)
        if self._intervening:
            detail = "ses kısıldı"
        self._text_right(painter, 29, detail)

    def _text_right(self, painter: QPainter, baseline: float, text: str) -> None:
        width = QFontMetricsF(self._font(11)).horizontalAdvance(text)
        x = self.width() - _PAD - width
        self._text(painter, x, baseline, text, 11, QColor(self._theme.muted))

    def _paint_readouts(self, painter: QPainter, accent: QColor) -> None:
        snapshot = self._snapshot
        muted = QColor(self._theme.muted)
        text = QColor(self._theme.text)

        def shown(value: Optional[float]) -> str:
            return "--" if value is None else f"{value:.0f}"

        if self._theme.tactical:
            cells = (
                ("BPM", shown(snapshot.bpm), "", text),
                ("HRV RMSSD", shown(snapshot.rmssd), "ms", text),
                ("STRESS", shown(snapshot.stress), "%", accent),
            )
        else:
            cells = self._plain_cells(accent)
        column = (self.width() - 2 * _PAD) / len(cells)
        for index, (label, value, unit, color) in enumerate(cells):
            x = _PAD + index * column
            self._text(painter, x, 53, label, 11, muted)
            end = self._text(painter, x, 84, value, 30, color, bold=True)
            self._text(painter, end + 4, 84, unit, 12, muted)

        if not self._theme.tactical:
            return
        app = self._context.app or "UNKNOWN"
        tag = f"TGT {app.upper()}"
        rate = f"SWITCH {self._context.switch_rate}/MIN"
        rate_width = QFontMetricsF(self._font(11)).horizontalAdvance(rate)
        available = self.width() - 2 * _PAD - rate_width - 12
        self._text(painter, _PAD, 106, self._elided(tag, 11, available), 11, text)
        self._text(painter, self.width() - _PAD - rate_width, 106, rate, 11, muted)

    def _plain_cells(self, accent: QColor) -> tuple[tuple[str, str, str, QColor], ...]:
        """Pulse and its change; without a pulse, the last one and the live posture."""
        snapshot, posture = self._snapshot, self._appearance.posture_score
        text, muted = QColor(self._theme.text), QColor(self._theme.muted)
        if snapshot.bpm is not None:
            pulse = ("NABIZ", f"{snapshot.bpm:.0f}", "atım/dk", text)
        elif snapshot.last_bpm is not None:
            age = plain_text.ago(snapshot.last_age_s)
            pulse = ("SON NABIZ", f"{snapshot.last_bpm:.0f}", age, muted)
        else:
            pulse = ("NABIZ", "--", "henüz yok", muted)
        if snapshot.bpm is None and posture is not None:
            return pulse, ("DURUŞ", f"{posture:.0f}", "/100", text)
        word = plain_text.change_word(snapshot.status)
        change = "--" if snapshot.stress is None else f"{snapshot.stress:.0f}"
        return pulse, ("NABIZ DEĞİŞİMİ", change, f"/100 {word}".rstrip(), accent)

    def _paint_body_line(self, painter: QPainter) -> None:
        """One compact EYE / POSTURE line; colour appears only with a warning."""
        appearance = self._appearance
        muted = QColor(self._theme.muted)
        warning = QColor(self._theme.colors[Status.ELEVATED])
        if not self._theme.tactical:
            parts = (
                ("Gözler", *plain_text.eye_text(appearance)),
                ("Duruş", *plain_text.posture_text(appearance)),
            )
            for index, (name, text, level) in enumerate(parts):
                column = _PAD + index * (self.width() - 2 * _PAD) / len(parts)
                color = warning if level == plain_text.WARN else QColor(self._theme.text)
                end = self._text(painter, column, 114, f"{name}: ", 12, muted)
                self._text(painter, end, 114, text, 12, color)
            return

        if appearance.perclos is None:
            eye = "EYE --"
        elif appearance.eye_fatigue_high:
            eye = f"EYE STRAIN {appearance.perclos * 100:.0f}%"
        elif appearance.low_blink:
            eye = f"LOW BLINK {appearance.blink_rate or 0:.0f}/MIN"
        else:
            eye = f"EYE OK {appearance.perclos * 100:.0f}%"
        if appearance.posture_alert:
            posture = f"POSTURE {appearance.posture_issue}"
        elif appearance.posture_score is not None:
            posture = f"POSTURE {appearance.posture_score:.0f}"
        elif appearance.face_found and appearance.posture_calibration < 1.0:
            posture = f"POSTURE CAL {appearance.posture_calibration * 100:.0f}%"
        else:
            posture = "POSTURE --"

        eye_warning = appearance.eye_fatigue_high or appearance.low_blink
        x = self._text(painter, _PAD, 122, eye, 11, warning if eye_warning else muted)
        x = self._text(painter, x, 122, "  /  ", 11, muted)
        self._text(painter, x, 122, posture, 11, warning if appearance.posture_alert else muted)

    def _paint_waveform(self, painter: QPainter, accent: QColor, now: float) -> None:
        area = QRectF(_PAD, 132, self.width() - 2 * _PAD, 52)
        grid = QColor(accent)
        grid.setAlphaF(0.16)
        painter.setPen(QPen(grid, 1.0))
        middle = area.center().y()
        painter.drawLine(QPointF(area.left(), middle), QPointF(area.right(), middle))
        for step in range(13):
            x = area.left() + area.width() * step / 12
            painter.drawLine(QPointF(x, middle - 3), QPointF(x, middle + 3))

        bvp = self._snapshot.bvp
        if len(bvp) < 2:
            return
        span = self._theme.waveform_span_s
        right_time = now - self._theme.waveform_delay_s
        times = self._snapshot.bvp_end - np.arange(len(bvp))[::-1] / self._snapshot.bvp_hz
        visible = (times >= right_time - span) & (times <= right_time)
        if np.count_nonzero(visible) < 2:
            return
        xs = area.right() - (right_time - times[visible]) / span * area.width()
        # The BVP has unit variance; 2.4 sigma fills half the strip.
        ys = middle - np.clip(bvp[visible] / 2.4, -1.0, 1.0) * area.height() / 2

        path = QPainterPath(QPointF(float(xs[0]), float(ys[0])))
        for x, y in zip(xs[1:], ys[1:]):
            path.lineTo(float(x), float(y))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for width, alpha in ((8.0, 0.10), (4.5, 0.22), (1.8, 1.0)):
            color = QColor(accent)
            color.setAlphaF(alpha)
            painter.setPen(
                QPen(
                    color,
                    width,
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                    Qt.PenJoinStyle.RoundJoin,
                )
            )
            painter.drawPath(path)

    def _paint_directive(self, painter: QPainter, accent: QColor) -> None:
        strip = QRectF(_PAD - 6, 192, self.width() - 2 * _PAD + 12, 26)
        fill = QColor(accent)
        fill.setAlphaF(0.14)
        painter.fillRect(strip, fill)
        prompt = "AI>" if self._from_llm else ">"
        x = self._text(painter, _PAD, 210, prompt, 13, accent, bold=True) + 7
        available = strip.right() - 6 - x
        text = self._directive
        # Long directives shrink before they are cut, so the order stays readable.
        size = 13
        while size > 10 and QFontMetricsF(self._font(size)).horizontalAdvance(text) > available:
            size -= 1
        text = self._elided(text, size, available)
        self._text(painter, x, 210, text, size, QColor(self._theme.text))
