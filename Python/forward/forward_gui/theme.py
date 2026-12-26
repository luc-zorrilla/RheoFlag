"""Dark modern colour palette and Qt stylesheet for the live GUI."""

from PySide6.QtGui import QColor, QPalette


BG = "#0b1118"
PANEL = "#111923"
SURFACE = "#192332"
BORDER = "#283548"
TEXT = "#d8e2ee"
MUTED = "#8fa1b7"
ACCENT = "#4f8cff"
ACCENT_LIGHT = "#9dc1ff"
PLOT_BG = "#0d141d"

# Cohesive, high-contrast plot colours tuned for the dark plot background.
BLUE = "#6cb6ff"
ORANGE = "#ffb86c"
GREEN = "#7ee787"
RED = "#ff7b8a"
PURPLE = "#c4a7f5"
PINK = "#f78fb3"
CYAN = "#5ed6e6"
YELLOW = "#f7d774"

PALETTE = [
    BLUE, ORANGE, GREEN, RED,
    PURPLE, PINK, CYAN, YELLOW,
]


DARK_QSS = f"""
* {{ outline: 0; }}

QWidget {{
    background-color: {BG};
    color: {TEXT};
    font-family: "Segoe UI", "Noto Sans", "DejaVu Sans", sans-serif;
}}

QMainWindow, QDialog {{
    background-color: {BG};
}}

QWidget#appHeader {{
    background-color: #0e1722;
    border-bottom: 1px solid #1c2a3a;
}}

QLabel#appTitle {{
    color: #e6edf3;
    font-size: 15px;
    font-weight: 700;
}}

QLabel#appSubtitle {{
    color: {MUTED};
    font-size: 12px;
}}

QWidget#noticeBanner {{
    background-color: #162432;
    border: 1px solid #2b3d52;
    border-radius: 7px;
}}

QLabel#warningLabel {{
    color: {RED};
    background: transparent;
    font-size: 12px;
    padding: 1px 4px;
}}

QLabel#statusLabel {{
    color: #a3b4c9;
    background: transparent;
    font-size: 12px;
    padding: 1px 4px;
}}

QGroupBox {{
    background-color: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 10px;
    margin-top: 16px;
    padding: 12px 10px 10px 10px;
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 12px;
    top: 2px;
    padding: 0 6px;
    color: {ACCENT_LIGHT};
    font-weight: 600;
}}

QLabel {{
    background: transparent;
    color: {TEXT};
}}

QScrollArea {{
    border: none;
    background: transparent;
}}

QScrollArea > QWidget > QWidget {{
    background: transparent;
}}

QLineEdit, QSpinBox, QComboBox {{
    background-color: #0a0f16;
    color: #e6edf3;
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 4px 7px;
    min-height: 20px;
    selection-background-color: {ACCENT};
    selection-color: #ffffff;
}}

QLineEdit:hover, QSpinBox:hover, QComboBox:hover {{
    border-color: #3f5676;
}}

QLineEdit:focus, QSpinBox:focus, QComboBox:focus {{
    border: 1px solid {BLUE};
}}

QLineEdit:disabled, QSpinBox:disabled, QComboBox:disabled {{
    color: #5c6b80;
    background-color: #0e141c;
    border-color: #1d2735;
}}

QComboBox::drop-down {{
    border: none;
    width: 22px;
}}

QComboBox QAbstractItemView {{
    background-color: {PANEL};
    color: {TEXT};
    border: 1px solid {BORDER};
    selection-background-color: {ACCENT};
    selection-color: #ffffff;
    outline: 0;
}}

QPushButton {{
    background-color: {SURFACE};
    color: {TEXT};
    border: 1px solid #30405a;
    border-radius: 6px;
    padding: 6px 12px;
    min-height: 22px;
}}

QPushButton:hover {{
    background-color: #223047;
    border-color: {BLUE};
}}

QPushButton:pressed {{
    background-color: #151f2e;
}}

QPushButton:disabled {{
    color: #566579;
    background-color: #111821;
    border-color: #1e2837;
}}

QCheckBox {{
    spacing: 7px;
    background: transparent;
}}

QCheckBox::indicator {{
    width: 16px;
    height: 16px;
    border: 1px solid #3c4f6b;
    border-radius: 4px;
    background-color: #0a0f16;
}}

QCheckBox::indicator:hover {{
    border-color: {BLUE};
}}

QCheckBox::indicator:checked {{
    background-color: {ACCENT};
    border-color: {ACCENT_LIGHT};
}}

QSlider::groove:horizontal {{
    height: 6px;
    background-color: #223044;
    border-radius: 3px;
}}

QSlider::sub-page:horizontal {{
    background-color: {ACCENT};
    border-radius: 3px;
}}

QSlider::add-page:horizontal {{
    background-color: #223044;
    border-radius: 3px;
}}

QSlider::handle:horizontal {{
    background-color: #a9ccff;
    border: 1px solid {ACCENT};
    width: 16px;
    height: 16px;
    margin: -6px 0;
    border-radius: 8px;
}}

QSlider::handle:horizontal:hover {{
    background-color: #cfe3ff;
}}

QSlider::handle:horizontal:disabled {{
    background-color: #4a5568;
    border-color: #2d3748;
}}

QScrollBar:vertical {{
    background: {BG};
    width: 10px;
    margin: 0;
}}

QScrollBar::handle:vertical {{
    background: #2b3a50;
    min-height: 28px;
    border-radius: 5px;
}}

QScrollBar::handle:vertical:hover {{
    background: #415a7e;
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}

QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
}}

QScrollBar:horizontal {{
    background: {BG};
    height: 10px;
    margin: 0;
}}

QScrollBar::handle:horizontal {{
    background: #2b3a50;
    min-width: 28px;
    border-radius: 5px;
}}

QScrollBar::handle:horizontal:hover {{
    background: #415a7e;
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0;
}}

QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: transparent;
}}

QSplitter::handle {{
    background-color: #1b2a3d;
    border-left: 1px solid #2d425d;
    border-right: 1px solid #2d425d;
}}

QSplitter::handle:hover {{
    background-color: #3b82f6;
    border-left: 1px solid #6cb6ff;
    border-right: 1px solid #6cb6ff;
}}

QSplitter::handle:pressed {{
    background-color: #6cb6ff;
}}

QSplitter::handle:horizontal {{
    width: 12px;
}}

QSplitter::handle:vertical {{
    height: 12px;
}}

QStatusBar {{
    background-color: #090e14;
    color: #a3b4c9;
    border-top: 1px solid #1d2736;
}}

QStatusBar QLabel {{
    color: #a3b4c9;
}}

QToolTip {{
    background-color: {SURFACE};
    color: #e6edf3;
    border: 1px solid #405470;
    padding: 4px 6px;
}}
"""


def build_palette() -> QPalette:
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(BG))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Base, QColor("#0a0f16"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(PANEL))
    palette.setColor(QPalette.ColorRole.Text, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Button, QColor(SURFACE))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(ACCENT))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(SURFACE))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(MUTED))
    palette.setColor(QPalette.ColorGroup.Disabled,
                     QPalette.ColorRole.Text, QColor("#566579"))
    palette.setColor(QPalette.ColorGroup.Disabled,
                     QPalette.ColorRole.ButtonText, QColor("#566579"))
    return palette


def apply_app_theme(app):
    app.setStyle("Fusion")
    app.setPalette(build_palette())
    app.setStyleSheet(DARK_QSS)
