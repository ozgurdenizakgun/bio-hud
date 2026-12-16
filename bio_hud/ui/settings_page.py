"""Settings tab and the AI consent dialog."""

from __future__ import annotations

import json
from typing import Callable, Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from bio_hud.ai.tactical_commander import Telemetry, live_payload
from bio_hud.config import AiConfig, AiSharing, Status
from bio_hud.storage.settings import UserSettings
from bio_hud.ui.style import ACCENT, MUTED, STYLE, WARN, make_card, make_label

_GROUPS = (
    ("vitals", "Nabız, HRV ve değişim skoru", "Anlık öneriler için gerekli."),
    ("body", "Duruş, göz ve mola uyarıları", "Yalnızca var/yok bilgisi."),
    ("app", "Kullandığın uygulamanın adı", "Ve dakikada kaç kez pencere değiştirdiğin."),
    ("title", "Pencere başlığı", "E-posta konusu, dosya veya site adı içerebilir."),
    (
        "daily",
        "Günlük ortalamaların ve öneri metinlerin",
        "Nabız, HRV, değişim skoru, göz ve duruş; 7 ve 30 güne göre değişimleriyle.",
    ),
)
_RETENTION = (("Süresiz", 0), ("1 yıl", 365), ("90 gün", 90), ("30 gün", 30))
_EXAMPLE = Telemetry(
    status=Status.OPTIMAL,
    bpm=72.0,
    rmssd=38.0,
    stress_score=12.0,
    active_app="Mail",
    window_title="Örnek: Doktor randevusu",
    switch_rate=3,
    category="OTHER",
)


_FEATURES = (
    (
        "screen_light",
        "Ekran ışığını nabızdan çıkar",
        "Video izlerken ölçümü korur. macOS 'Ekran Kaydı' izni ister; uygulama ekranı değil, "
        "yalnızca 16x16 noktalık bulanık rengini görür ve saklamaz.",
    ),
    (
        "typing",
        "Yazım ritmini izle: akış kalkanı ve yorgunluk uyarısı",
        "Kaç tuşa bastığını, aralarındaki süreyi ve silme tuşunu sayar. Ne yazdığını göremez. "
        "20 dakika akıcı çalışınca gösterge küçücük bir noktaya iner.",
    ),
    (
        "voice",
        "Önemli uyarıları sesli söyle",
        "Nabız çok yükselince, 2 dakika kötü duruşta ve yorgunlukta tek cümle.",
    ),
    ("focus_sound", "Akıştayken kısık kahverengi gürültü çal", "Menüden elle de açabilirsin."),
    (
        "checkin",
        "Her gün bir yüz fotoğrafı sakla",
        "Günün ilk kullanımında sorar. Fotoğraflar yalnızca bu bilgisayarda durur; "
        "Karşılaştır sekmesinde iki günü yan yana görürsün.",
    ),
)


class SharingForm(QWidget):
    """One checkbox per data group, with a preview of the exact message."""

    changed = pyqtSignal()

    def __init__(self, sharing: AiSharing) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self._boxes: dict[str, QCheckBox] = {}
        for name, title, note in _GROUPS:
            box = QCheckBox(title)
            box.setChecked(getattr(sharing, name))
            box.toggled.connect(self._on_toggled)
            layout.addWidget(box)
            text = make_label(note, MUTED, 12)
            text.setContentsMargins(26, 0, 0, 2)
            layout.addWidget(text)
            self._boxes[name] = box
        layout.addWidget(make_label("Örnek gönderim", MUTED, 12, True))
        self._preview = make_label("", ACCENT, 12)
        layout.addWidget(self._preview)
        self._refresh_preview()

    def sharing(self) -> AiSharing:
        return AiSharing(**{name: box.isChecked() for name, box in self._boxes.items()})

    def show_sharing(self, sharing: AiSharing) -> None:
        for name, box in self._boxes.items():
            box.blockSignals(True)
            box.setChecked(getattr(sharing, name))
            box.blockSignals(False)
        self._refresh_preview()

    def _on_toggled(self) -> None:
        self._refresh_preview()
        self.changed.emit()

    def _refresh_preview(self) -> None:
        sharing = self.sharing()
        lines = []
        if sharing.vitals:
            payload = live_payload(_EXAMPLE, sharing)
            lines.append("Anlık: " + json.dumps(payload, ensure_ascii=False))
        elif sharing.body or sharing.app or sharing.title:
            lines.append("Anlık: nabız seçilmediği için gönderilmez.")
        if sharing.daily:
            lines.append("Günde birkaç kez: öneri metinleri ve günlük ortalamalar.")
        self._preview.setText("\n".join(lines) or "Hiçbir şey gönderilmez.")


class ConsentDialog(QDialog):
    """Asked before the camera starts, once per provider address."""

    def __init__(self, ai: AiConfig) -> None:
        super().__init__()
        self.setWindowTitle("BIO-HUD · Yapay zekâ paylaşımı")
        self.setStyleSheet(STYLE)
        self.setFixedWidth(560)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(12)
        layout.addWidget(make_label("Yapay zekâya ne gönderilsin?", size=18, bold=True))
        layout.addWidget(
            make_label(
                "Bir yapay zekâ anahtarı buldum. Seçtiklerin şu adrese gider; görüntün, cilt ve "
                "saç ölçümlerin hiçbir zaman gönderilmez. Hiçbirini seçmezsen uygulama kendi "
                "önerileriyle tam çalışır."
            )
        )
        layout.addWidget(make_label(ai.base_url, ACCENT, bold=True))
        self._form = SharingForm(AiSharing())
        layout.addWidget(self._form)
        row = QHBoxLayout()
        refuse = QPushButton("Hiçbir şey gönderme")
        refuse.clicked.connect(self._refuse)
        accept = QPushButton("Seçtiklerimi onayla")
        accept.clicked.connect(self.accept)
        row.addStretch(1)
        row.addWidget(refuse)
        row.addWidget(accept)
        refuse.setDefault(True)
        layout.addLayout(row)
        self._refused = False

    def _refuse(self) -> None:
        self._refused = True
        self.accept()

    def answer(self) -> Optional[AiSharing]:
        """None when the dialog was closed without an answer."""
        self.show()
        self.raise_()
        self.activateWindow()
        if self.exec() != QDialog.DialogCode.Accepted:
            return None
        return AiSharing() if self._refused else self._form.sharing()


class SettingsPage(QScrollArea):
    """Edits `settings` in place and emits `changed` after every edit."""

    changed = pyqtSignal()
    voice_sample_requested = pyqtSignal()
    recording_requested = pyqtSignal()
    export_requested = pyqtSignal()
    delete_requested = pyqtSignal()

    def __init__(
        self, settings: UserSettings, ai: AiConfig, confirm_retention: Callable[[int], bool]
    ) -> None:
        super().__init__()
        self._settings = settings
        self._ai = ai
        self._confirm_retention = confirm_retention
        self.setWidgetResizable(True)
        content = QWidget()
        self._column = QVBoxLayout(content)
        self._column.setContentsMargins(14, 14, 14, 14)
        self._column.setSpacing(10)
        self._column.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.setWidget(content)
        self._add_alerts()
        self._add_features()
        self._add_recording()
        self._add_experimental()
        self._add_ai()
        self._add_data()

    def _section(self, title: str) -> QVBoxLayout:
        frame, card = make_card()
        card.addWidget(make_label(title, MUTED, 12, True))
        self._column.addWidget(frame)
        return card

    def _add_alerts(self) -> None:
        card = self._section("UYARILAR")
        self._volume = QCheckBox("Nabzım çok yükselince sesi kıs")
        self._volume.setChecked(self._settings.lower_volume)
        self._volume.toggled.connect(self._set_lower_volume)
        card.addWidget(self._volume)
        card.addWidget(
            make_label(
                "Ses %20'ye, sesli uyarı açıksa %40'a iner. Nabzın düşünce, kamera seni göremeyince veya en geç 5 dakika "
                "sonra geri gelir.",
                MUTED,
                12,
            )
        )
        card.addWidget(make_label("Şu uygulamalar öndeyken uyarma (virgülle ayır)"))
        apps = QLineEdit(", ".join(self._settings.excluded_apps))
        apps.editingFinished.connect(lambda: self._set_excluded(apps.text()))
        card.addWidget(apps)

    def _add_features(self) -> None:
        card = self._section("AKILLI ÖZELLİKLER")
        self.notes: dict[str, QLabel] = {}
        self._features: dict[str, QCheckBox] = {}
        for name, title, text in _FEATURES:
            box = QCheckBox(title)
            box.setChecked(getattr(self._settings, name))
            box.toggled.connect(lambda checked, field=name: self._set_feature(field, checked))
            card.addWidget(box)
            self._features[name] = box
            card.addWidget(make_label(text, MUTED, 12))
            # For a missing permission or voice.
            note = make_label("", WARN, 12)
            note.hide()
            card.addWidget(note)
            self.notes[name] = note
            if name == "voice":
                sample = QPushButton("Sesi dinle")
                sample.clicked.connect(lambda: self.voice_sample_requested.emit())
                card.addWidget(sample, 0, Qt.AlignmentFlag.AlignLeft)

    def show_feature(self, name: str, enabled: bool) -> None:
        """Follow a change made in the menu without reporting it back."""
        box = self._features[name]
        box.blockSignals(True)
        box.setChecked(enabled)
        box.blockSignals(False)

    def show_note(self, feature: str, text: str) -> None:
        self.notes[feature].setText(text)
        self.notes[feature].setVisible(bool(text))

    def _set_feature(self, name: str, enabled: bool) -> None:
        setattr(self._settings, name, enabled)
        self.changed.emit()

    def _add_recording(self) -> None:
        card = self._section("NABIZ OKUNAMIYOR MU?")
        card.addWidget(
            make_label(
                "1 dakikalık sinyal kaydı, nedenini bulmaya yarar. Görüntü değil, yalnızca "
                "bölgelerin ortalama renk sayıları kaydedilir ve bu bilgisayarda kalır. "
                "Kayıtta her zamanki gibi otur.",
                MUTED,
                12,
            )
        )
        button = QPushButton("Sinyal kaydı al (1 dk)")
        button.clicked.connect(lambda: self.recording_requested.emit())
        card.addWidget(button, 0, Qt.AlignmentFlag.AlignLeft)
        self._recording = make_label("", size=12)
        self._recording.hide()
        card.addWidget(self._recording)

    def show_recording(self, text: str) -> None:
        self._recording.setText(text)
        self._recording.show()

    def _add_experimental(self) -> None:
        card = self._section("DENEYSEL")
        box = QCheckBox("Cilt ve saç değişimini de ölç")
        box.setChecked(self._settings.experimental)
        box.toggled.connect(self._set_experimental)
        card.addWidget(box)
        card.addWidget(
            make_label(
                "Işık, makyaj, saç şekli ve kamera sonucu kolayca değiştirir. Yalnızca aynı "
                "koşullarda, haftalar içindeki eğilime bak.",
                MUTED,
                12,
            )
        )

    def _add_ai(self) -> None:
        card = self._section("YAPAY ZEKÂ PAYLAŞIMI")
        if not self._ai.api_key:
            card.addWidget(
                make_label("Kapalı: anahtar eklenmemiş. Bilgisayarından hiçbir veri çıkmaz.")
            )
            return
        card.addWidget(make_label(f"Gönderilen adres: {self._ai.base_url}", WARN))
        self._form = SharingForm(self._settings.sharing_for(self._ai.base_url))
        self._form.changed.connect(lambda: self._set_sharing(self._form.sharing()))
        card.addWidget(self._form)

    def _add_data(self) -> None:
        card = self._section("VERİLERİN")
        row = QHBoxLayout()
        row.addWidget(make_label("Geçmişi sakla"), 1)
        self._retention = QComboBox()
        for label, days in _RETENTION:
            self._retention.addItem(label, days)
        self._retention.setCurrentIndex(
            max(self._retention.findData(self._settings.retention_days), 0)
        )
        self._retention.activated.connect(self._set_retention)
        row.addWidget(self._retention)
        card.addLayout(row)
        buttons = QHBoxLayout()
        export = QPushButton("Geçmişi dışa aktar")
        export.clicked.connect(lambda: self.export_requested.emit())
        delete = QPushButton("Tüm geçmişi sil")
        delete.clicked.connect(lambda: self.delete_requested.emit())
        buttons.addWidget(export)
        buttons.addWidget(delete)
        card.addLayout(buttons)

    def show_sharing(self, sharing: AiSharing) -> None:
        self._form.show_sharing(sharing)

    def show_lower_volume(self, enabled: bool) -> None:
        """Follow a change made in the menu without reporting it back."""
        self._volume.blockSignals(True)
        self._volume.setChecked(enabled)
        self._volume.blockSignals(False)

    def _set_lower_volume(self, enabled: bool) -> None:
        self._settings.lower_volume = enabled
        self.changed.emit()

    def _set_excluded(self, text: str) -> None:
        apps = [name.strip() for name in text.split(",") if name.strip()]
        if apps != self._settings.excluded_apps:
            self._settings.excluded_apps = apps
            self.changed.emit()

    def _set_experimental(self, enabled: bool) -> None:
        self._settings.experimental = enabled
        self.changed.emit()

    def _set_sharing(self, sharing: AiSharing) -> None:
        self._settings.ai_provider = self._ai.base_url
        self._settings.ai_sharing = sharing
        self.changed.emit()

    def _set_retention(self) -> None:
        days = self._retention.currentData()
        if days == self._settings.retention_days:
            return
        if days and not self._confirm_retention(days):
            previous = self._retention.findData(self._settings.retention_days)
            self._retention.setCurrentIndex(max(previous, 0))
            return
        self._settings.retention_days = days
        self.changed.emit()
