"""Diagnostics and prescriptions window backed by the longitudinal database."""

from __future__ import annotations

import logging
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QShowEvent
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from bio_hud.ai.care_advisor import COSMETIC
from bio_hud.config import AppConfig
from bio_hud.context.typing_rhythm import TypingSummary
from bio_hud.dsp.rppg_engine import BiometricSnapshot
from bio_hud.storage.checkins import CheckInStore
from bio_hud.storage.longitudinal_db import (
    ROUTINE_PRIORITY,
    LongitudinalDatabase,
    MetricSummary,
    Prescription,
)
from bio_hud.storage.settings import UserSettings
from bio_hud.ui import plain_text
from bio_hud.ui.compare_page import ComparePage
from bio_hud.ui.settings_page import SettingsPage
from bio_hud.ui.style import (
    GOOD,
    LEVEL_COLORS,
    MUTED,
    STYLE,
    TEXT,
    WARN,
    make_card,
    make_label,
    restyle,
)
from bio_hud.vision.appearance_posture import AppearanceSnapshot

log = logging.getLogger(__name__)

_HISTORY_DAYS = 30
# metric, heading, unit, decimals, multiplier
_HISTORY_COLUMNS = (
    ("bpm", "Nabız", "", 0, 1.0),
    ("rmssd", "HRV", " ms", 0, 1.0),
    ("stress", "Nabız değişimi", "/100", 0, 1.0),
    ("posture_score", "Duruş", "/100", 0, 1.0),
    ("perclos", "Göz yorgunluğu", "%", 1, 100.0),
)


def _number(value: Optional[float], decimals: int, unit: str = "", factor: float = 1.0) -> str:
    return "--" if value is None else f"{value * factor:.{decimals}f}{unit}"


def _upper_tr(text: str) -> str:
    return text.replace("i", "İ").upper()


def _delta(value: Optional[float]) -> str:
    return "--" if value is None else f"{value:+.1f}%"


class _ScrollPage(QScrollArea):
    """Scrollable column whose content is rebuilt on refresh."""

    def __init__(self) -> None:
        super().__init__()
        self.setWidgetResizable(True)
        self.column = self._new_column()

    def _new_column(self) -> QVBoxLayout:
        content = QWidget()
        column = QVBoxLayout(content)
        column.setContentsMargins(14, 14, 14, 14)
        column.setSpacing(10)
        column.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.setWidget(content)
        return column

    def clear(self) -> None:
        position = self.verticalScrollBar().value()
        self.column = self._new_column()
        self.column.activate()
        self.verticalScrollBar().setValue(position)


class _OverviewPage(QWidget):
    """Live cards in everyday language; labels are updated in place."""

    breathing_requested = pyqtSignal()
    baseline_requested = pyqtSignal()
    recalibration_requested = pyqtSignal()
    guide_requested = pyqtSignal()
    recording_requested = pyqtSignal()

    def __init__(self, min_confidence: float) -> None:
        super().__init__()
        self._min_confidence = min_confidence
        self._cards: list[tuple[QLabel, QLabel, QLabel]] = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)
        self._focus = plain_text.focus_insight(False, False, 0.0, TypingSummary(), False, None)
        initial = plain_text.insights(
            BiometricSnapshot(timestamp=0.0), AppearanceSnapshot(), min_confidence
        )
        for insight in [*initial, self._focus]:
            frame, card = make_card()
            row = QHBoxLayout()
            dot = make_label("●", MUTED, 16)
            dot.setFixedWidth(20)
            value = make_label("", TEXT, 16, True)
            title = make_label(insight.title, MUTED, 13, True)
            title.setFixedWidth(130)
            row.addWidget(dot)
            row.addWidget(title)
            row.addWidget(value, 1)
            card.addLayout(row)
            meaning = make_label("", MUTED)
            meaning.setContentsMargins(26, 0, 0, 0)
            card.addWidget(meaning)
            layout.addWidget(frame)
            self._cards.append((dot, value, meaning))
        layout.addStretch(1)

        buttons = QHBoxLayout()
        for text, signal in (
            ("Nefes molası", self.breathing_requested),
            ("Sakin nabzımı ölç", self.baseline_requested),
            ("Duruşumu ayarla", self.recalibration_requested),
            ("Yardım", self.guide_requested),
            ("Sinyal kaydı (1 dk)", self.recording_requested),
        ):
            button = QPushButton(text)
            button.clicked.connect(lambda _=False, target=signal: target.emit())
            buttons.addWidget(button)
        # The last one also shows how the recording is going.
        self._record_button = button
        layout.addLayout(buttons)
        self.update_state(BiometricSnapshot(timestamp=0.0), AppearanceSnapshot())

    def show_recording(self, text: str) -> None:
        self._record_button.setText(text)

    def set_focus(self, insight: plain_text.Insight) -> None:
        self._focus = insight

    def update_state(self, snapshot: BiometricSnapshot, appearance: AppearanceSnapshot) -> None:
        current = plain_text.insights(snapshot, appearance, self._min_confidence)
        for insight, (dot, value, meaning) in zip([*current, self._focus], self._cards):
            restyle(dot, LEVEL_COLORS[insight.level], 16)
            value.setText(insight.value)
            meaning.setText(insight.meaning)


class DiagnosticsDashboard(QWidget):
    history_deleted = pyqtSignal()

    def __init__(
        self,
        database: LongitudinalDatabase,
        config: AppConfig,
        settings: UserSettings,
        photos: CheckInStore,
    ) -> None:
        super().__init__()
        self._database = database
        self._config = config
        self._settings = settings
        self._photos = photos
        self._live = AppearanceSnapshot()
        self._vitals = BiometricSnapshot(timestamp=0.0)
        self._shown_items: Optional[list[Prescription]] = None

        self.setWindowTitle("BIO-HUD · Özet ve Öneriler")
        self.setStyleSheet(STYLE)
        self.setMinimumWidth(680)
        self.resize(820, 680)

        self.overview = _OverviewPage(config.dsp.min_confidence)
        # Text that changes several times a second cannot be read.
        self._live_timer = QTimer(self)
        self._live_timer.setInterval(1000)
        self._live_timer.timeout.connect(self._refresh_live)
        self._live_timer.start()
        self._care_page = _ScrollPage()
        self._hair_page = _ScrollPage()
        self._skin_page = _ScrollPage()
        self._live_label = make_label("Canlı ölçüm bekleniyor.", MUTED)
        self._history = self._build_history_table()

        skin_tab = QWidget()
        skin_layout = QVBoxLayout(skin_tab)
        skin_layout.setContentsMargins(0, 10, 0, 0)
        self._live_label.setContentsMargins(16, 0, 16, 0)
        skin_layout.addWidget(self._live_label)
        skin_layout.addWidget(self._skin_page, 1)

        self.settings_page = SettingsPage(settings, config.ai, self._confirm_retention)
        self.settings_page.export_requested.connect(self._export)
        self.settings_page.delete_requested.connect(self._delete_all)

        self._tabs = tabs = QTabWidget()
        tabs.setUsesScrollButtons(False)
        tabs.addTab(self.overview, "Şu An")
        tabs.addTab(self._care_page, "Öneriler")
        tabs.addTab(self._hair_page, "Saç")
        tabs.addTab(skin_tab, "Göz && Cilt")
        self.compare_page = ComparePage(photos)
        tabs.addTab(self._history, "Geçmiş")
        tabs.addTab(self.compare_page, "Karşılaştır")
        tabs.addTab(self.settings_page, "Ayarlar")
        self._cosmetic_tabs = (self._hair_page, skin_tab)
        self.apply_settings()

        layout = QVBoxLayout(self)
        layout.addWidget(tabs, 1)
        layout.addWidget(
            make_label(
                "Tıbbi cihaz değildir; değerler tahmindir, teşhis veya tedavi önerisi değildir. "
                "Şikâyetin varsa hekimine danış.",
                MUTED,
                11,
            )
        )

    def apply_settings(self) -> None:
        for page in self._cosmetic_tabs:
            self._tabs.setTabVisible(self._tabs.indexOf(page), self._settings.experimental)
        self._tabs.setTabVisible(
            self._tabs.indexOf(self.compare_page),
            self._settings.checkin or bool(self._photos.days()),
        )
        self._shown_items = None
        self.refresh()

    def _ask(self, title: str, text: str, action: str) -> bool:
        box = QMessageBox(self)
        box.setWindowTitle(title)
        box.setText(text)
        confirm = box.addButton(action, QMessageBox.ButtonRole.DestructiveRole)
        cancel = box.addButton("Vazgeç", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        box.exec()
        return box.clickedButton() is confirm

    def _confirm_retention(self, days: int) -> bool:
        try:
            first = date.today() - timedelta(days=days)
            lost = self._database.days_before(days)
            photos = sum(day < first for day in self._photos.days())
        except sqlite3.Error:
            log.exception("Could not count old days")
            return False
        return not (lost or photos) or self._ask(
            "Saklama süresi",
            f"{lost} günlük eski kayıt ve {photos} yüz fotoğrafı şimdi kalıcı olarak silinecek. Bu geri alınamaz.",
            "Sil ve uygula",
        )

    def _export(self) -> None:
        name = f"BIO-HUD-gecmis-{date.today().isoformat()}.zip"
        target, _ = QFileDialog.getSaveFileName(
            self, "Geçmişi dışa aktar", str(Path.home() / name), "ZIP (*.zip)"
        )
        if not target:
            return
        try:
            self._database.export(
                Path(target), [self._photos.path(day) for day in self._photos.days()]
            )
        except (OSError, sqlite3.Error):
            log.exception("Export failed")
            QMessageBox.warning(self, "Dışa aktarılamadı", "Dosya yazılamadı. Başka bir yer seç.")

    def _delete_all(self) -> None:
        if not self._ask(
            "Tüm geçmişi sil",
            "Bütün ölçümlerin, yüz fotoğrafların, önerilerin, öğrenilen sakin nabzın ve yazım "
            "normalin kalıcı olarak silinecek. Bu geri alınamaz.",
            "Kalıcı olarak sil",
        ):
            return
        try:
            self._database.delete_all()
            self._photos.delete_all()
        except (OSError, sqlite3.Error):
            log.exception("Could not delete the history")
            QMessageBox.warning(self, "Silinemedi", "Geçmiş silinemedi. Yeniden dene.")
            return
        self.history_deleted.emit()
        self.compare_page.refresh()
        self.refresh()

    def present(self) -> None:
        self.show()
        self.raise_()
        self.activateWindow()

    def showEvent(self, event: Optional[QShowEvent]) -> None:
        super().showEvent(event)
        self._refresh_live()
        self.refresh()

    def refresh(self) -> None:
        """Reload every tab; a hidden window reloads when it is next shown."""
        if not self.isVisible():
            return
        today = date.today()
        try:
            summary = self._database.summary(today)
            items = self._database.prescriptions(today)
            history = self._database.history(_HISTORY_DAYS, today)
        except sqlite3.Error:
            log.exception("Dashboard could not read the database")
            return
        self._fill_care(items)
        self._fill_hair(summary)
        self._fill_skin(summary)
        self._fill_history(history)

    def set_vitals(self, snapshot: BiometricSnapshot) -> None:
        self._vitals = snapshot

    def set_live(self, appearance: AppearanceSnapshot) -> None:
        self._live = appearance

    def _refresh_live(self) -> None:
        if not self.isVisible():
            return
        appearance = self._live
        self.overview.update_state(self._vitals, appearance)
        light = "sabit" if appearance.lighting_stable else "değişken, renk ölçümü duraklatıldı"
        shine = _number(appearance.skin_shine, 0, "%", 100.0)
        self._live_label.setText(
            f"Şu an   Göz kırpma: {_number(appearance.blink_rate, 0)}/dk   "
            f"Gözlerin kapalı kaldığı süre: {_number(appearance.perclos, 1, '%', 100.0)}   "
            f"Alın ve burunda parlama: {shine}   Işık: {light}"
        )

    # Tab 1 --------------------------------------------------------------------

    def _fill_care(self, items: list[Prescription]) -> None:
        if not self._settings.experimental:
            items = [item for item in items if item.category not in COSMETIC]
        # Rebuilding only on change keeps a checkbox from vanishing mid-click.
        if items == self._shown_items:
            return
        self._shown_items = items
        self._care_page.clear()
        column = self._care_page.column
        if not items:
            column.addWidget(
                make_label(
                    "Bugün için henüz kayıt yok. Kamera seni net görürken ve ışık sabitken "
                    "ilk ölçüm yaklaşık bir dakika içinde gelir.",
                    MUTED,
                )
            )
            return
        done = sum(item.completed for item in items)
        column.addWidget(make_label(f"{done}/{len(items)} tamamlandı", MUTED))
        for item in items:
            frame, layout = make_card()
            color = {1: WARN, 2: "#35D0FF"}.get(item.priority, MUTED)
            urgency = {1: "ÖNCELİKLİ", 2: "ÖNERİLEN", ROUTINE_PRIORITY: "RUTİN"}.get(
                item.priority, "TAKİP"
            )
            layout.addWidget(
                make_label(f"{_upper_tr(item.category)}  ·  {urgency}", color, 11, True)
            )
            box = QCheckBox(item.title.replace("&", "&&"))
            box.setObjectName("task")
            box.setChecked(item.completed)
            box.toggled.connect(lambda checked, pid=item.id: self._set_completed(pid, checked))
            layout.addWidget(box)
            layout.addWidget(make_label(item.details))
            column.addWidget(frame)

    def _set_completed(self, prescription_id: int, completed: bool) -> None:
        try:
            self._database.set_completed(prescription_id, completed)
        except sqlite3.Error:
            log.exception("Could not save the checkbox state")
        # Deferred: refreshing deletes the checkbox that is still emitting.
        QTimer.singleShot(0, self.refresh)

    # Tab 2 --------------------------------------------------------------------

    def _fill_hair(self, summary: dict[str, MetricSummary]) -> None:
        care = self._config.care
        ratio, density = summary["hairline_ratio"], summary["hair_density"]
        self._hair_page.clear()
        column = self._hair_page.column

        receding = ratio.delta_30d is not None and ratio.delta_30d > care.hairline_tolerance_pct
        thinning = density.delta_30d is not None and density.delta_30d < -care.hair_density_drop_pct
        if ratio.average is None and density.average is None:
            status = (
                "Bugün saç ölçümü yok. Kameraya düz bak; saç alnını kapatmasın ve saç "
                "tepesi kadrajda kalsın."
            )
            color = MUTED
        elif ratio.baseline_30d is None and density.baseline_30d is None:
            needed = self._config.storage.min_days_30d
            status, color = (
                f"Kişisel 30 günlük ortalama oluşuyor (en az {needed} günlük ölçüm gerekir).",
                MUTED,
            )
        elif receding or thinning:
            status, color = (
                "Kişisel ortalamandan sapma var. Birkaç gün aynı ışık ve saç şekliyle doğrula.",
                WARN,
            )
        else:
            status, color = "Stabil: saç çizgisi ve yoğunluk kişisel aralığında.", GOOD
        column.addWidget(make_label(status, color, 15, True))

        column.addWidget(
            self._trend_card(
                "Saç çizgisi yüksekliği",
                "Gözlerinden saç çizgine uzaklık. Haftalar içinde yükselmesi gerileme olabilir.",
                ratio,
                decimals=3,
                full_scale=2.0,
                warn=receding,
            )
        )
        column.addWidget(
            self._trend_card(
                "Saç yoğunluğu",
                "Saç çizgisindeki sıklık, 0-100. Haftalar içinde düşmesi seyrelme olabilir.",
                density,
                decimals=1,
                full_scale=100.0,
                warn=thinning,
            )
        )

    @staticmethod
    def _trend_card(
        title: str,
        note: str,
        metric: MetricSummary,
        decimals: int,
        full_scale: float,
        warn: bool,
    ) -> QFrame:
        frame, layout = make_card()
        layout.addWidget(make_label(title, bold=True))
        layout.addWidget(make_label(note, MUTED, 12))
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        rows = (
            ("Bugün", metric.average, ""),
            ("7 gün ort.", metric.baseline_7d, _delta(metric.delta_7d)),
            ("30 gün ort.", metric.baseline_30d, _delta(metric.delta_30d)),
        )
        for row, (name, value, delta) in enumerate(rows):
            bar = QProgressBar()
            bar.setTextVisible(False)
            bar.setRange(0, 1000)
            bar.setValue(0 if value is None else round(1000 * min(value / full_scale, 1.0)))
            grid.addWidget(make_label(name, MUTED), row, 0)
            grid.addWidget(bar, row, 1)
            grid.addWidget(make_label(_number(value, decimals)), row, 2)
            grid.addWidget(make_label(delta, WARN if warn else MUTED), row, 3)
        layout.addLayout(grid)
        return frame

    # Tab 3 --------------------------------------------------------------------

    def _fill_skin(self, summary: dict[str, MetricSummary]) -> None:
        care = self._config.care
        self._skin_page.clear()
        column = self._skin_page.column

        redness, texture = summary["skin_redness"], summary["skin_texture"]
        barrier = self._barrier_index(redness, texture)
        perclos = summary["perclos"]
        limit = self._config.appearance.perclos_threshold
        cards = (
            (
                "Göz altı koyuluğu: yanağından ne kadar koyu (0 ve altı: koyu değil)",
                summary["undereye_darkness"],
                1,
                "",
                1.0,
                care.undereye_tolerance_pct,
            ),
            (
                "Göz altı şişliği (0-100, düşük daha iyi)",
                summary["undereye_puffiness"],
                0,
                "",
                1.0,
                care.undereye_tolerance_pct,
            ),
            (
                "Cilt kızarıklığı (kendi ortalamanla karşılaştır)",
                redness,
                1,
                "",
                1.0,
                care.redness_tolerance_pct,
            ),
            (
                "Cilt pürüzü (kendi ortalamanla karşılaştır)",
                texture,
                3,
                "",
                1.0,
                care.texture_tolerance_pct,
            ),
        )
        for title, metric, decimals, unit, factor, tolerance in cards:
            change = metric.delta_7d if metric.delta_7d is not None else metric.delta_30d
            high = change is not None and change > tolerance
            if metric is summary["undereye_darkness"]:
                # Lighter than the cheek is not a dark circle, whatever the trend.
                high = high and metric.average is not None and metric.average > 0
            column.addWidget(self._metric_card(title, metric, decimals, unit, factor, high))

        column.addWidget(self._barrier_card(barrier))
        tired = perclos.average is not None and perclos.average >= limit
        column.addWidget(
            self._metric_card(
                f"Göz yorgunluğu: gözlerin kapalı kaldığı süre (sınır %{limit * 100:.0f})",
                perclos,
                1,
                "%",
                100.0,
                tired,
            )
        )

    def _barrier_index(self, redness: MetricSummary, texture: MetricSummary) -> Optional[float]:
        """100 at the personal baseline; falls as redness and texture rise above it."""
        care = self._config.care
        parts = [
            max(metric.delta_7d, 0.0) / tolerance
            for metric, tolerance in (
                (redness, care.redness_tolerance_pct),
                (texture, care.texture_tolerance_pct),
            )
            if metric.delta_7d is not None
        ]
        return max(100.0 - 30.0 * sum(parts) / len(parts), 0.0) if parts else None

    @staticmethod
    def _barrier_card(index: Optional[float]) -> QFrame:
        frame, layout = make_card()
        layout.addWidget(make_label("Cilt dengesi (100: son 7 günkü normalin)", bold=True))
        if index is None:
            layout.addWidget(make_label("Kişisel ortalama oluşuyor.", MUTED))
        else:
            layout.addWidget(make_label(f"{index:.0f}/100", WARN if index < 70 else GOOD, 18, True))
        return frame

    @staticmethod
    def _metric_card(
        title: str, metric: MetricSummary, decimals: int, unit: str, factor: float, warn: bool
    ) -> QFrame:
        frame, layout = make_card()
        layout.addWidget(make_label(title, bold=True))
        row = QHBoxLayout()
        row.addWidget(
            make_label(
                _number(metric.average, decimals, unit, factor), WARN if warn else TEXT, 18, True
            )
        )
        for name, delta in (("7 güne göre", metric.delta_7d), ("30 güne göre", metric.delta_30d)):
            row.addWidget(make_label(f"{name}: {_delta(delta)}", MUTED))
        layout.addLayout(row)
        return frame

    # Tab 4 --------------------------------------------------------------------

    @staticmethod
    def _build_history_table() -> QTableWidget:
        table = QTableWidget(0, len(_HISTORY_COLUMNS) + 1)
        table.setHorizontalHeaderLabels(["Tarih", *(column[1] for column in _HISTORY_COLUMNS)])
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        return table

    def _fill_history(self, history: list[tuple[date, dict[str, float]]]) -> None:
        stress_limit = self._config.care.stress_load
        self._history.setRowCount(len(history))
        for row, (day, metrics) in enumerate(history):
            self._history.setItem(row, 0, QTableWidgetItem(day.strftime("%d.%m.%Y")))
            for column, (metric, _, unit, decimals, factor) in enumerate(_HISTORY_COLUMNS, 1):
                value = metrics.get(metric)
                cell = QTableWidgetItem(_number(value, decimals, unit, factor))
                cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if metric == "stress" and value is not None and value >= stress_limit:
                    cell.setForeground(QColor(WARN))
                self._history.setItem(row, column, cell)
