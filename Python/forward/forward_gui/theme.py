"""Dark orange/purple palette and Qt stylesheet shared by both GUIs."""

from PySide6.QtGui import QColor, QPalette


# ---- Core surfaces and typography -----------------------------------------
BG = "#14101E"
PANEL = "#1C1626"
SURFACE = "#282033"
SURFACE_HOVER = "#352945"
SURFACE_PRESSED = "#211A2C"
BORDER = "#463A5C"
BORDER_HOVER = "#6B588A"
TEXT = "#F4EEF9"
MUTED = "#B9ABC9"
DISABLED = "#756786"

# ---- Accents ---------------------------------------------------------------
# Bright orange is the primary action / focal trace colour; purple is the
# secondary/selected accent.  Both are separated in hue and luminance for
# colour-blind users.  Never rely on red/green alone to convey meaning.
ACCENT = "#FF9D5C"
ACCENT_LIGHT = "#FFC08C"
ACCENT_DARK = "#D97C3F"
SECONDARY = "#B794F6"
SECONDARY_LIGHT = "#D7C0FF"
FOCUS = "#FFD0A8"
PRIMARY_TEXT = "#1B1025"
SECONDARY_DARK = "#5A3E86"
SECONDARY_HOVER = "#6B4A9A"

# ---- Plot colours ----------------------------------------------------------
PLOT_BG = "#100C18"
AXIS_COLOR = "#8D7BA7"
PLOT_GRID = "#4A3C5E"
INITIAL_TRACE = "#8B7AA4"
DELETE_TRACE = "#8B7AA4"

# Named colours kept for compatibility with existing forward/inverse imports.
BLUE = "#6CC7FF"
ORANGE = "#FF9D5C"
GREEN = "#63D6B0"
RED = "#FF8A7A"
PURPLE = "#B794F6"
PINK = "#F29CC8"
CYAN = "#6CC7FF"
YELLOW = "#F2D06B"
LILAC = "#D6B8FF"

# Colour-blind-friendly sequence: orange/purple/blue/gold/teal/rose/lilac.
PALETTE = [
    ORANGE, PURPLE, BLUE, YELLOW,
    GREEN, PINK, LILAC, CYAN,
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
    background-color: #191222;
    border-bottom: 1px solid #302441;
}}

QLabel#appTitle {{
    color: #F8F3FC;
    font-size: 15px;
    font-weight: 700;
}}

QLabel#appSubtitle {{
    color: {MUTED};
    font-size: 12px;
}}

QWidget#noticeBanner {{
    background-color: #281C35;
    border: 1px solid #5A4279;
    border-radius: 8px;
}}

QLabel#warningLabel {{
    color: {ACCENT_LIGHT};
    background: transparent;
    font-size: 12px;
    padding: 1px 4px;
}}

QLabel#statusLabel {{
    color: #C9BCD9;
    background: transparent;
    font-size: 12px;
    padding: 1px 4px;
}}

QGroupBox {{
    background-color: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 10px;
    margin-top: 12px;
    padding: 4px 6px 5px 6px;
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 10px;
    top: 1px;
    padding: 0 5px;
    color: {SECONDARY_LIGHT};
    font-weight: 700;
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

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: #110D1A;
    color: #F8F3FC;
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 2px 6px;
    min-height: 16px;
    selection-background-color: #6B4A9A;
    selection-color: #FFFFFF;
}}

QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{
    border-color: {BORDER_HOVER};
}}

QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border: 1px solid {ACCENT};
}}

QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled,
QComboBox:disabled {{
    color: {DISABLED};
    background-color: #17111F;
    border-color: #322842;
}}

QComboBox::drop-down {{
    border: none;
    width: 20px;
}}

QComboBox QAbstractItemView {{
    background-color: {PANEL};
    color: {TEXT};
    border: 1px solid {BORDER_HOVER};
    selection-background-color: #5A3E86;
    selection-color: #FFFFFF;
    outline: 0;
}}

QPushButton {{
    background-color: {SURFACE};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 7px;
    padding: 3px 9px;
    min-height: 16px;
}}

QPushButton:hover {{
    background-color: {SURFACE_HOVER};
    border-color: {SECONDARY};
}}

QPushButton:pressed {{
    background-color: {SURFACE_PRESSED};
    border-color: {BORDER_HOVER};
}}

QPushButton:focus {{
    border: 1px solid {ACCENT_LIGHT};
}}

QPushButton:disabled {{
    color: {DISABLED};
    background-color: #18121F;
    border-color: #2D243B;
}}

QPushButton#plotSettingsButton {{
    padding: 0;
    min-width: 28px;
    max-width: 28px;
    min-height: 28px;
    max-height: 28px;
    border-radius: 7px;
    background-color: #241C31;
    border: 1px solid {BORDER};
}}

QPushButton#plotSettingsButton:hover {{
    background-color: #35264B;
    border-color: {ACCENT};
}}

QPushButton#plotSettingsButton:pressed {{
    background-color: #1D1628;
}}

/* Segmented Static | Dynamic selector, styled through object names. */
QPushButton#simModeLeft, QPushButton#simModeRight {{
    background-color: #211A2D;
    color: {MUTED};
    border: 1px solid {BORDER};
    padding: 3px 9px;
    min-height: 16px;
}}

QPushButton#simModeLeft {{
    border-right: none;
    border-top-left-radius: 7px;
    border-bottom-left-radius: 7px;
    border-top-right-radius: 0;
    border-bottom-right-radius: 0;
}}

QPushButton#simModeRight {{
    border-top-right-radius: 7px;
    border-bottom-right-radius: 7px;
    border-top-left-radius: 0;
    border-bottom-left-radius: 0;
}}

QPushButton#simModeLeft:hover, QPushButton#simModeRight:hover {{
    background-color: #302441;
    border-color: {SECONDARY};
    color: {TEXT};
}}

QPushButton#simModeLeft:checked, QPushButton#simModeRight:checked {{
    background-color: #5A3E86;
    color: #FFFFFF;
    border-color: {SECONDARY_LIGHT};
    font-weight: 700;
}}

QCheckBox {{
    spacing: 6px;
    background: transparent;
    color: {TEXT};
}}

QCheckBox::indicator {{
    width: 15px;
    height: 15px;
    border: 1px solid {BORDER_HOVER};
    border-radius: 4px;
    background-color: #110D1A;
}}

QCheckBox::indicator:hover {{
    border-color: {ACCENT};
}}

QCheckBox::indicator:checked {{
    background-color: {ACCENT};
    border-color: {ACCENT_LIGHT};
}}

QSlider::groove:horizontal {{
    height: 6px;
    background-color: #302641;
    border-radius: 3px;
}}

QSlider::sub-page:horizontal {{
    background-color: #8E6BD0;
    border-radius: 3px;
}}

QSlider::add-page:horizontal {{
    background-color: #302641;
    border-radius: 3px;
}}

QSlider::handle:horizontal {{
    background-color: {ACCENT};
    border: 1px solid {ACCENT_DARK};
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}}

QSlider::handle:horizontal:hover {{
    background-color: {ACCENT_LIGHT};
    border-color: {ACCENT};
}}

QSlider::handle:horizontal:disabled {{
    background-color: #5B4D6E;
    border-color: #3B304B;
}}

QScrollBar:vertical {{
    background: {BG};
    width: 9px;
    margin: 0;
}}

QScrollBar::handle:vertical {{
    background: #3B2E52;
    min-height: 26px;
    border-radius: 4px;
}}

QScrollBar::handle:vertical:hover {{
    background: #5B4680;
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}

QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
}}

QScrollBar:horizontal {{
    background: {BG};
    height: 9px;
    margin: 0;
}}

QScrollBar::handle:horizontal {{
    background: #3B2E52;
    min-width: 26px;
    border-radius: 4px;
}}

QScrollBar::handle:horizontal:hover {{
    background: #5B4680;
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0;
}}

QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: transparent;
}}

QSplitter::handle {{
    background-color: #241C31;
    border-left: 1px solid #322744;
    border-right: 1px solid #322744;
}}

QSplitter::handle:hover {{
    background-color: #5A3E86;
    border-left: 1px solid {SECONDARY};
    border-right: 1px solid {SECONDARY};
}}

QSplitter::handle:pressed {{
    background-color: {ACCENT};
}}

QSplitter::handle:horizontal {{
    width: 8px;
}}

QSplitter::handle:vertical {{
    height: 10px;
}}

QStatusBar {{
    background-color: #0F0B16;
    color: {MUTED};
    border-top: 1px solid #2B213A;
}}

QStatusBar QLabel {{
    color: {MUTED};
}}

QToolTip {{
    background-color: {SURFACE};
    color: {TEXT};
    border: 1px solid {BORDER_HOVER};
    padding: 4px 6px;
}}

/* Tabs and data views used by the inverse GUI. */
QTabWidget::pane {{
    border: 1px solid {BORDER};
    border-radius: 8px;
    background-color: {PANEL};
    top: -1px;
}}

QTabBar::tab {{
    background-color: #211A2D;
    color: {MUTED};
    border: 1px solid {BORDER};
    border-bottom: none;
    padding: 5px 12px;
    margin-right: 2px;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
}}

QTabBar::tab:hover {{
    background-color: #302441;
    color: {TEXT};
}}

QTabBar::tab:selected {{
    background-color: #5A3E86;
    color: #FFFFFF;
    border-color: {SECONDARY};
    font-weight: 700;
}}

QTableWidget, QTextEdit, QPlainTextEdit, QListWidget {{
    background-color: #110D1A;
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 6px;
    gridline-color: #2E2540;
    selection-background-color: #5A3E86;
    selection-color: #FFFFFF;
}}

QHeaderView::section {{
    background-color: #241C31;
    color: {TEXT};
    border: 1px solid {BORDER};
    padding: 3px 6px;
}}

QDialog#plotSettingsDialog {{
    background-color: {PANEL};
}}

QDialog#plotSettingsDialog QLabel {{
    color: {TEXT};
}}

QLabel#plotSettingsError {{
    color: {ACCENT_LIGHT};
    font-size: 12px;
}}

QLabel#plotSettingsHint {{
    color: {MUTED};
    font-size: 12px;
}}
"""


PRIMARY_ACTION_STYLE = f"""
QPushButton {{
    font-size: 14pt;
    font-weight: 700;
    background-color: {ACCENT};
    color: {PRIMARY_TEXT};
    border: 1px solid {ACCENT_LIGHT};
    border-radius: 8px;
    padding: 5px 10px;
    min-height: 30px;
}}
QPushButton:hover {{
    background-color: {ACCENT_LIGHT};
    border-color: {FOCUS};
}}
QPushButton:pressed {{ background-color: {ACCENT_DARK}; }}
QPushButton:disabled {{
    background-color: #35283F;
    color: {DISABLED};
    border-color: #4A3A58;
}}
"""

STOP_ACTION_STYLE = f"""
QPushButton {{
    font-size: 14pt;
    font-weight: 700;
    background-color: {SECONDARY_DARK};
    color: #FFFFFF;
    border: 1px solid {SECONDARY_LIGHT};
    border-radius: 8px;
    padding: 5px 10px;
    min-height: 30px;
}}
QPushButton:hover {{
    background-color: {SECONDARY_HOVER};
    border-color: {FOCUS};
}}
QPushButton:pressed {{ background-color: #432C63; }}
QPushButton:disabled {{
    background-color: #2A2035;
    color: {DISABLED};
    border-color: #403050;
}}
"""

SECONDARY_ACTION_STYLE = f"""
QPushButton {{
    background-color: {SURFACE};
    color: {TEXT};
    border: 1px solid {BORDER_HOVER};
    border-radius: 8px;
    padding: 4px 9px;
}}
QPushButton:hover {{
    background-color: {SURFACE_HOVER};
    border-color: {SECONDARY};
}}
QPushButton:pressed {{ background-color: {SURFACE_PRESSED}; }}
QPushButton:disabled {{
    background-color: #1A1422;
    color: {DISABLED};
    border-color: #30253E;
}}
"""


def build_palette() -> QPalette:
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(BG))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Base, QColor("#110D1A"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(PANEL))
    palette.setColor(QPalette.ColorRole.Text, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Button, QColor(SURFACE))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#6B4A9A"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(SURFACE))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(MUTED))
    palette.setColor(QPalette.ColorGroup.Disabled,
                     QPalette.ColorRole.Text, QColor(DISABLED))
    palette.setColor(QPalette.ColorGroup.Disabled,
                     QPalette.ColorRole.ButtonText, QColor(DISABLED))
    return palette


def apply_app_theme(app):
    app.setStyle("Fusion")
    app.setPalette(build_palette())
    app.setStyleSheet(DARK_QSS)
