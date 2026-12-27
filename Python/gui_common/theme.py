"""Neutral graphite chrome and electric plot palette shared by both GUIs."""

from PySide6.QtGui import QColor, QPalette


# ---- Core surfaces and typography -----------------------------------------
BG = "#0D0E11"
PANEL = "#14161A"
SURFACE = "#1B1E24"
SURFACE_HOVER = "#252932"
SURFACE_PRESSED = "#16191E"
INPUT_BG = "#0A0B0D"
BORDER = "#2B3038"
BORDER_HOVER = "#464D59"
SELECTION = "#E8EBEF"
TEXT = "#F2F4F7"
MUTED = "#A2A9B4"
DISABLED = "#626975"

# ---- Neutral UI accents ----------------------------------------------------
# Chrome, selections, focus rings and primary actions stay black/white/graphite.
ACCENT = SELECTION
ACCENT_LIGHT = "#FFFFFF"
ACCENT_DARK = "#C7CDD6"
SECONDARY = "#C7CDD6"
SECONDARY_LIGHT = "#E8EBEF"
FOCUS = SELECTION
PRIMARY_TEXT = "#0D0E11"
SECONDARY_DARK = "#1B1E24"
SECONDARY_HOVER = "#252932"

# ---- Plot colours ----------------------------------------------------------
# Saturated, colour-blind-separable data colours are reserved for the plots.
PLOT_BG = "#07080A"
AXIS_COLOR = "#B4BCC8"
PLOT_GRID = "#2B3038"
INITIAL_TRACE = "#FFFFFF"
DELETE_TRACE = "#8A93A0"

ORANGE = "#FF7A1A"
PURPLE = "#A65CFF"
BLUE = "#26B8FF"
GREEN = "#19E3A8"
PINK = "#FF4FBD"
YELLOW = "#FFD447"
LILAC = "#C7A6FF"
CYAN = BLUE
RED = "#FF6B6B"
TEAL = "#20D6C7"
AMBER = "#FFB347"
SKY = "#6BCBFF"
LIME = "#A8E63A"
MAGENTA = "#FF79D8"
MINT = "#7AF0C4"
CORAL = "#FF8C69"
GOLD = "#F5C451"
STEEL = "#89A7C7"

# Loss curves keep purple for the first pass and cycle per pass thereafter.
# Loss colours are reserved exclusively for loss traces and must remain
# disjoint from every colour in PARAMETER_PALETTE.
LOSS_COLOR = PURPLE
LOSS_COBALT = "#4D7CFF"
LOSS_VIOLET = "#D65CFF"
LOSS_ROSE = "#FF5C8A"
LOSS_AZURE = "#00A6FF"
LOSS_SEAFOAM = "#7CFFCB"
LOSS_TANGERINE = "#FF8F3D"
LOSS_PERIWINKLE = "#B3A1FF"
LOSS_PALETTE = [
    PURPLE, LOSS_COBALT, LOSS_VIOLET, LOSS_ROSE,
    LOSS_AZURE, LOSS_SEAFOAM, LOSS_TANGERINE, LOSS_PERIWINKLE,
]

# Loss-vs-parameter pass traces start with orange so they stand apart from the
# purple scan curve.
SCAN_PASS_PALETTE = [
    ORANGE, BLUE, GREEN, PINK, YELLOW, LILAC, CYAN, RED,
]

# Plot series cycle: orange/purple/blue/gold/teal/pink/lilac/cyan.
PALETTE = [
    ORANGE, PURPLE, BLUE, YELLOW,
    GREEN, PINK, LILAC, CYAN,
]

# Parameter curve colours: orange anchors the primary parameter, with a long
# theme-compatible cycle (purple reserved for loss) so new parameters never
# run short.
PARAMETER_PALETTE = [
    ORANGE, BLUE, GREEN, PINK,
    YELLOW, LILAC, TEAL, RED,
    AMBER, SKY, LIME, MAGENTA,
    MINT, CORAL, GOLD, STEEL,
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
    background-color: #111317;
    border-bottom: 1px solid {BORDER};
}}

QLabel#appTitle {{
    color: {TEXT};
    font-size: 15px;
    font-weight: 700;
}}

QLabel#appSubtitle {{
    color: {MUTED};
    font-size: 12px;
}}

QWidget#noticeBanner {{
    background-color: {SURFACE};
    border: 1px solid {BORDER_HOVER};
    border-radius: 8px;
}}

QLabel#warningLabel {{
    color: {TEXT};
    background: transparent;
    font-size: 12px;
    font-weight: 600;
    padding: 1px 4px;
}}

QLabel#statusLabel {{
    color: {MUTED};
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
    color: {TEXT};
    font-weight: 700;
}}

/* Foldable group boxes keep the title inside a full-width header button. */
QGroupBox#collapsibleGroupBox {{
    margin-top: 0;
    padding: 1px;
}}

QToolButton#collapsibleGroupHeader {{
    background-color: transparent;
    color: {TEXT};
    border: 1px solid transparent;
    border-radius: 5px;
    padding: 2px 4px;
    text-align: left;
    font-weight: 700;
}}

QToolButton#collapsibleGroupHeader:hover {{
    background-color: {SURFACE};
    border-color: {BORDER_HOVER};
}}

QToolButton#collapsibleGroupHeader:pressed {{
    background-color: {SURFACE_PRESSED};
}}

QToolButton#collapsibleGroupHeader:focus {{
    border-color: {ACCENT};
}}

QWidget#collapsibleGroupContent {{
    background: transparent;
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
    background-color: {INPUT_BG};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 2px 6px;
    min-height: 16px;
    selection-background-color: {SELECTION};
    selection-color: {PRIMARY_TEXT};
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
    background-color: {SURFACE_PRESSED};
    border-color: {BORDER};
}}

QComboBox::drop-down {{
    border: none;
    width: 20px;
}}

QComboBox QAbstractItemView {{
    background-color: {PANEL};
    color: {TEXT};
    border: 1px solid {BORDER_HOVER};
    selection-background-color: {SELECTION};
    selection-color: {PRIMARY_TEXT};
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
    border-color: {BORDER_HOVER};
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
    background-color: {SURFACE_PRESSED};
    border-color: {BORDER};
}}

QPushButton#plotSettingsButton {{
    padding: 0;
    min-width: 28px;
    max-width: 28px;
    min-height: 28px;
    max-height: 28px;
    border-radius: 7px;
    background-color: {SURFACE};
    border: 1px solid {BORDER};
}}

QPushButton#plotSettingsButton:hover {{
    background-color: {SURFACE_HOVER};
    border-color: {ACCENT};
}}

QPushButton#plotSettingsButton:pressed {{
    background-color: {SURFACE_PRESSED};
}}

/* Segmented Static | Dynamic selector, styled through object names. */
QPushButton#simModeLeft, QPushButton#simModeRight {{
    background-color: {SURFACE_PRESSED};
    color: {MUTED};
    border: 1px solid {BORDER};
    padding: 4px 12px;
    min-height: 20px;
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
    background-color: {SURFACE_HOVER};
    border-color: {BORDER_HOVER};
    color: {TEXT};
}}

QPushButton#simModeLeft:checked, QPushButton#simModeRight:checked {{
    background-color: {SELECTION};
    color: {PRIMARY_TEXT};
    border-color: {ACCENT_LIGHT};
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
    background-color: {INPUT_BG};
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
    background-color: {SURFACE};
    border-radius: 3px;
}}

QSlider::sub-page:horizontal {{
    background-color: {BORDER_HOVER};
    border-radius: 3px;
}}

QSlider::add-page:horizontal {{
    background-color: {SURFACE};
    border-radius: 3px;
}}

QSlider::handle:horizontal {{
    background-color: {ACCENT};
    border: 1px solid {BORDER_HOVER};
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
    background-color: {BORDER};
    border-color: {SURFACE_PRESSED};
}}

QScrollBar:vertical {{
    background: {BG};
    width: 9px;
    margin: 0;
}}

QScrollBar::handle:vertical {{
    background: {BORDER};
    min-height: 26px;
    border-radius: 4px;
}}

QScrollBar::handle:vertical:hover {{
    background: {BORDER_HOVER};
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
    background: {BORDER};
    min-width: 26px;
    border-radius: 4px;
}}

QScrollBar::handle:horizontal:hover {{
    background: {BORDER_HOVER};
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0;
}}

QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: transparent;
}}

QSplitter::handle {{
    background-color: {PANEL};
    border-left: 1px solid {BORDER};
    border-right: 1px solid {BORDER};
}}

QSplitter::handle:hover {{
    background-color: {BORDER_HOVER};
    border-left: 1px solid {BORDER_HOVER};
    border-right: 1px solid {BORDER_HOVER};
}}

QSplitter::handle:pressed {{
    background-color: {MUTED};
}}

QSplitter::handle:horizontal {{
    width: 8px;
}}

QSplitter::handle:vertical {{
    height: 10px;
}}

QStatusBar {{
    background-color: {INPUT_BG};
    color: {MUTED};
    border-top: 1px solid {BORDER};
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
    background-color: {SURFACE_PRESSED};
    color: {MUTED};
    border: 1px solid {BORDER};
    border-bottom: none;
    padding: 5px 12px;
    margin-right: 2px;
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
}}

QTabBar::tab:hover {{
    background-color: {SURFACE_HOVER};
    color: {TEXT};
}}

QTabBar::tab:selected {{
    background-color: {SELECTION};
    color: {PRIMARY_TEXT};
    border-color: {ACCENT_LIGHT};
    font-weight: 700;
}}

QTableWidget, QTextEdit, QPlainTextEdit, QListWidget {{
    background-color: {INPUT_BG};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 6px;
    gridline-color: {BORDER};
    selection-background-color: {SELECTION};
    selection-color: {PRIMARY_TEXT};
}}

QHeaderView::section {{
    background-color: {SURFACE};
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

/* Bottom Inspector, collapsible rails, parameter header and detail card. */
QWidget#inspectorHost,
QWidget#parameterHost {{
    background-color: transparent;
}}

QWidget#inspectorPanel {{
    background-color: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 8px;
}}

QWidget#inspectorRail,
QWidget#parameterRail {{
    background-color: {PANEL};
    border: 1px solid {BORDER};
    border-radius: 8px;
}}

QLabel#inspectorTitle,
QLabel#parameterTitle {{
    color: {TEXT};
    background: transparent;
    font-size: 13px;
    font-weight: 700;
}}

QPushButton#inspectorToggleButton,
QPushButton#parameterToggleButton {{
    background-color: {SURFACE};
    color: {MUTED};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 0;
    min-width: 24px;
    max-width: 24px;
    min-height: 24px;
    max-height: 24px;
    font-size: 14px;
    font-weight: 700;
}}

QPushButton#inspectorToggleButton:hover,
QPushButton#parameterToggleButton:hover {{
    background-color: {SURFACE_HOVER};
    color: {TEXT};
    border-color: {BORDER_HOVER};
}}

QPushButton#inspectorToggleButton:pressed,
QPushButton#parameterToggleButton:pressed {{
    background-color: {SURFACE_PRESSED};
}}

QPushButton#inspectorRailButton,
QPushButton#parameterRailButton {{
    background-color: transparent;
    color: {MUTED};
    border: none;
    border-radius: 6px;
    padding: 4px 6px;
    font-size: 11px;
    font-weight: 700;
}}

QPushButton#inspectorRailButton:hover,
QPushButton#parameterRailButton:hover {{
    background-color: {SURFACE_HOVER};
    color: {TEXT};
}}

QLabel#inspectorRailBadge {{
    color: {AMBER};
    background-color: {SURFACE};
    border: 1px solid {AMBER};
    border-radius: 9px;
    font-size: 10px;
    font-weight: 700;
}}

QTabBar#inspectorHeaderTabs::tab {{
    background-color: {SURFACE};
    color: {MUTED};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 2px 9px;
    margin-left: 2px;
    font-size: 11px;
    font-weight: 600;
}}

QTabBar#inspectorHeaderTabs::tab:hover {{
    background-color: {SURFACE_HOVER};
    color: {TEXT};
    border-color: {BORDER_HOVER};
}}

QTabBar#inspectorHeaderTabs::tab:selected {{
    background-color: {SELECTION};
    color: {PRIMARY_TEXT};
    border-color: {ACCENT_LIGHT};
    font-weight: 700;
}}

QTabWidget#inspectorTabs::pane {{
    border: 1px solid {BORDER};
    border-radius: 8px;
    background-color: {PANEL};
    top: -1px;
}}

QWidget#inspectorResultsPage {{
    background: transparent;
}}

QWidget#inspectorDetailCard {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 8px;
}}

QLabel#inspectorDetailName {{
    background: transparent;
    color: {TEXT};
    font-size: 14px;
    font-weight: 700;
}}

QLabel#inspectorDetailPass {{
    background: transparent;
    color: {MUTED};
    font-size: 11px;
}}

QLabel#inspectorDetailKey {{
    background: transparent;
    color: {MUTED};
    font-size: 11px;
}}

QLabel#inspectorDetailValue {{
    background: transparent;
    color: {TEXT};
    font-size: 12px;
    font-weight: 600;
}}

QTreeWidget#inspectorResultsTree {{
    background-color: {INPUT_BG};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 6px;
    selection-background-color: {SELECTION};
    selection-color: {PRIMARY_TEXT};
    alternate-background-color: {PANEL};
    outline: 0;
}}

QTreeWidget#inspectorResultsTree::item {{
    padding: 2px 3px;
}}

QTreeWidget#inspectorResultsTree::item:hover {{
    background-color: {SURFACE_HOVER};
}}

QTextEdit#inspectorLogEdit {{
    background-color: {INPUT_BG};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 6px;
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
    border-color: {ACCENT_LIGHT};
}}
QPushButton:pressed {{ background-color: {ACCENT_DARK}; }}
QPushButton:disabled {{
    background-color: {SURFACE};
    color: {DISABLED};
    border-color: {BORDER};
}}
"""

STOP_ACTION_STYLE = f"""
QPushButton {{
    font-size: 14pt;
    font-weight: 700;
    background-color: {SURFACE};
    color: {TEXT};
    border: 1px solid {ACCENT};
    border-radius: 8px;
    padding: 5px 10px;
    min-height: 30px;
}}
QPushButton:hover {{
    background-color: {SURFACE_HOVER};
    border-color: {ACCENT_LIGHT};
}}
QPushButton:pressed {{ background-color: {SURFACE_PRESSED}; }}
QPushButton:disabled {{
    background-color: {SURFACE_PRESSED};
    color: {DISABLED};
    border-color: {BORDER};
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
    border-color: {ACCENT};
}}
QPushButton:pressed {{ background-color: {SURFACE_PRESSED}; }}
QPushButton:disabled {{
    background-color: {SURFACE_PRESSED};
    color: {DISABLED};
    border-color: {BORDER};
}}
"""


def build_palette() -> QPalette:
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(BG))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Base, QColor(INPUT_BG))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(PANEL))
    palette.setColor(QPalette.ColorRole.Text, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Button, QColor(SURFACE))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(TEXT))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(SELECTION))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(PRIMARY_TEXT))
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
