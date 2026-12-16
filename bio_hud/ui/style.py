"""Look shared by the dashboard, guide and breathing windows."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFrame, QLabel, QVBoxLayout

from bio_hud.ui import plain_text

GOOD = "#3DFFA2"
WARN = "#FFC23D"
BAD = "#FF7482"
ACCENT = "#35D0FF"
MUTED = "#8FB0BC"
TEXT = "#D8F6FF"

LEVEL_COLORS: dict[str, str] = {
    plain_text.GOOD: GOOD,
    plain_text.WARN: WARN,
    plain_text.BAD: BAD,
    plain_text.IDLE: MUTED,
}

STYLE = f"""
QWidget {{ background: #071017; color: {TEXT}; font-size: 13px; }}
QTabWidget::pane {{ border: 1px solid #1C3440; top: -1px; }}
QTabBar::tab {{ background: #0B1A22; color: {MUTED}; padding: 9px 18px;
    border: 1px solid #1C3440; }}
QTabBar::tab:selected {{ color: {ACCENT}; background: #102733; }}
QFrame#card {{ background: #0D1D26; border: 1px solid #1C3440; border-radius: 6px; }}
QFrame#card QLabel, QFrame#card QCheckBox {{ background: transparent; }}
QScrollArea {{ border: none; }}
QPushButton {{ background: #102733; color: {TEXT}; border: 1px solid #2A5666;
    border-radius: 5px; padding: 8px 14px; }}
QPushButton:hover {{ background: #163645; }}
QPushButton:focus {{ border-color: {ACCENT}; }}
QCheckBox {{ font-size: 14px; font-weight: 600; spacing: 9px; }}
QCheckBox::indicator {{ width: 16px; height: 16px; border: 1px solid {ACCENT};
    border-radius: 3px; background: #071017; }}
QCheckBox::indicator:checked {{ background: {GOOD}; border-color: {GOOD}; }}
QCheckBox#task:checked {{ color: {MUTED}; }}
QLineEdit, QComboBox {{ background: #071017; border: 1px solid #2A5666; border-radius: 4px;
    padding: 6px 8px; }}
QLineEdit:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QProgressBar {{ background: #071017; border: 1px solid #1C3440; border-radius: 3px;
    height: 12px; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 2px; }}
QTableWidget {{ background: #0B1A22; gridline-color: #1C3440; border: none; }}
QHeaderView::section {{ background: #102733; color: {MUTED}; padding: 6px; border: none; }}
"""


def restyle(label: QLabel, color: str, size: int = 13, bold: bool = False) -> None:
    weight = 600 if bold else 400
    label.setStyleSheet(f"color: {color}; font-size: {size}px; font-weight: {weight};")


def make_label(text: str, color: str = TEXT, size: int = 13, bold: bool = False) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    restyle(label, color, size, bold)
    return label


def make_card() -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(14, 12, 14, 12)
    layout.setSpacing(6)
    return frame, layout
