"""First-run guide with a live checklist."""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from bio_hud.dsp.rppg_engine import BiometricSnapshot
from bio_hud.ui.style import GOOD, MUTED, STYLE, TEXT, make_card, make_label, restyle
from bio_hud.vision.appearance_posture import AppearanceSnapshot

_STEPS = (
    ("Yüzün görünüyor", "Kameranın karşısına geç."),
    ("Işık yeterli ve sabit", "Yüzüne önden ışık gelsin; arkandaki pencereyi kapat."),
    ("Ekrana bakıyorsun", "Başını ekrana çevir."),
    ("Doğru duruşun kaydedildi", "30 saniye dik ve rahat otur."),
    ("Nabzın bulundu", "Işığa göre sürebilir. Beklemene gerek yok, gerisi şimdiden çalışır."),
    ("Sakin nabzın öğrenildi", "Kısa bir süre sakin otur; kahve ve merdiven sonrası yapma."),
)


class GuideWindow(QWidget):
    closed = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("BIO-HUD · Nasıl kullanılır?")
        self.setStyleSheet(STYLE)
        self.setFixedWidth(560)
        self._rows: list[tuple[QLabel, QLabel]] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 18)
        layout.setSpacing(12)
        layout.addWidget(make_label("BIO-HUD'a hoş geldin", size=20, bold=True))
        layout.addWidget(
            make_label(
                "Kameranla nabzını, gözlerini ve duruşunu takip eder. Nabzın yükseldiğinde, "
                "gözlerin yorulduğunda veya duruşun bozulduğunda sana kısaca haber verir."
            )
        )

        frame, card = make_card()
        card.addWidget(make_label("Başlamak için", MUTED, 12, True))
        for title, hint in _STEPS:
            row = QHBoxLayout()
            mark = make_label("○", MUTED, 16, True)
            mark.setFixedWidth(22)
            text = make_label(f"{title}\n{hint}")
            row.addWidget(mark, 0, Qt.AlignmentFlag.AlignTop)
            row.addWidget(text, 1)
            card.addLayout(row)
            self._rows.append((mark, text))
        layout.addWidget(frame)

        for title, body in (
            (
                "Ekranın sağ üstündeki kutu",
                "Rengi, nabzının sakin haline göre ne kadar yükseldiğini gösterir: yeşil olağan, "
                "sarı yüksek, kırmızı çok yüksek. En alttaki satır ne yapabileceğini söyler.",
            ),
            (
                "Menü çubuğundaki nabız simgesi",
                "Özet ve ayarları açar, kamerayı duraklatır, uyarıları susturur ve uygulamayı "
                "kapatır. Kutuyu başlığından sürükleyip taşıyabilirsin; geri kalanı tıklamayı "
                "alttaki pencereye geçirir.",
            ),
            (
                "Gizliliğin",
                "Görüntün hiçbir yere gönderilmez; günlük yüz kaydını sen açmadıkça saklanmaz "
                "da. Ölçümler yalnızca bu "
                "bilgisayarda saklanır; Ayarlar'dan dışa aktarabilir veya silebilirsin. Yapay "
                "zekâya, sen tek tek onaylamadan hiçbir şey gönderilmez.",
            ),
        ):
            layout.addWidget(make_label(title, bold=True))
            layout.addWidget(make_label(body, MUTED))

        layout.addWidget(
            make_label(
                "Tıbbi cihaz değildir. Değerler tahminidir; sağlığınla ilgili kararlar için "
                "hekimine danış.",
                MUTED,
                11,
            )
        )
        button = QPushButton("Anladım")
        button.clicked.connect(self.close)
        layout.addWidget(button, 0, Qt.AlignmentFlag.AlignRight)

    def present(self) -> None:
        self.show()
        self.raise_()
        self.activateWindow()

    def update_state(self, snapshot: BiometricSnapshot, appearance: AppearanceSnapshot) -> None:
        if not self.isVisible():
            return
        states = (
            appearance.face_found,
            appearance.lighting_stable,
            appearance.facing_screen,
            appearance.posture_calibration >= 1.0,
            snapshot.bpm is not None,
            snapshot.baseline_bpm is not None,
        )
        for (title, hint), (mark, text), done in zip(_STEPS, self._rows, states):
            progress = 0.0
            if title.startswith("Doğru"):
                progress = appearance.posture_calibration
            elif title.startswith("Sakin"):
                progress = snapshot.baseline_progress
            if progress > 0 and not done:
                hint = f"{hint} %{progress * 100:.0f}"
            mark.setText("✓" if done else "○")
            restyle(mark, GOOD if done else MUTED, 16, True)
            text.setText(title if done else f"{title}\n{hint}")
            restyle(text, GOOD if done else TEXT)

    def closeEvent(self, event: Optional[QCloseEvent]) -> None:
        self.closed.emit()
        super().closeEvent(event)
