"""Main window for the live viscoelastic filament visualisation."""

import json
import math
import time
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QIcon,
    QKeySequence,
    QPainter,
    QPixmap,
    QPolygonF,
    QShortcut,
)
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .analysis import fit_pca, pca_mode_shape, spatial_fourier, tip_data
from .custom_script import (
    default_script_path,
    run_compression_isolated,
)
from .initial_position import (
    nodes_to_x0,
    validate_x0,
    x0_to_nodes,
)
from .markdown_math import math_html, md_latex
from .simulator import MAX_SIMULATION_SAMPLES
from .trace_io import load_trace, save_trace
from .theme import (
    BG,
    BLUE,
    BORDER,
    CYAN,
    DARK_QSS,
    GREEN,
    MUTED,
    ORANGE,
    PALETTE,
    PLOT_BG,
    PURPLE,
    RED,
    TEXT,
    YELLOW,
)
from .widgets.direction_dial import FlowDirectionDial
from .widgets.initial_position import InitialPositionControl
from .widgets.parameter_panel import ParameterPanel
from .workers import SimulationController


VIEW_MODES = [
    "Full filament",
    "Tip trajectory",
    "Tip response",
    "PCA",
    "Spatial Fourier",
    "Custom script",
]

_SIM_IDLE_STYLE = (
    "QPushButton {"
    "  font-size: 14pt; font-weight: 700;"
    "  background-color: #3b82f6; color: #ffffff;"
    "  border: 1px solid #6cb6ff; border-radius: 8px; padding: 8px;"
    "  min-height: 34px;"
    "}"
    "QPushButton:hover { background-color: #4f8cff; border-color: #9dc1ff; }"
    "QPushButton:pressed { background-color: #2563eb; }"
    "QPushButton:disabled {"
    "  background-color: #1b314e; color: #7f97b5; border-color: #263f63;"
    "}"
)

_SIM_RUNNING_STYLE = (
    "QPushButton {"
    "  font-size: 14pt; font-weight: 700;"
    "  background-color: #dc2626; color: #ffffff;"
    "  border: 1px solid #ff7b8a; border-radius: 8px; padding: 8px;"
    "  min-height: 34px;"
    "}"
    "QPushButton:hover { background-color: #ef4444; border-color: #ffb3ba; }"
    "QPushButton:pressed { background-color: #b91c1c; }"
    "QPushButton:disabled {"
    "  background-color: #4a1d22; color: #c98b93; border-color: #6e2f36;"
    "}"
)


def _rich_label(markdown_text: str, font_px: int = 14, color: str = TEXT) -> QLabel:
    label = QLabel()
    label.setTextFormat(Qt.TextFormat.RichText)
    label.setText(md_latex(markdown_text, color=color, font_px=font_px))
    return label


def _play_icon() -> QIcon:
    """Green play triangle icon for the icon-only playback button."""
    size = 32

    def draw(color: str) -> QPixmap:
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color))
        s = float(size)
        painter.drawPolygon(QPolygonF([
            QPointF(0.31 * s, 0.21 * s),
            QPointF(0.81 * s, 0.50 * s),
            QPointF(0.31 * s, 0.79 * s),
        ]))
        painter.end()
        return pixmap

    icon = QIcon()
    icon.addPixmap(draw(GREEN), QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(draw("#566579"), QIcon.Mode.Disabled, QIcon.State.Off)
    return icon


def _pause_icon() -> QIcon:
    """Yellow pause bars icon for the icon-only playback button."""
    size = 32

    def draw(color: str) -> QPixmap:
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color))
        s = float(size)
        bar_w = 0.20 * s
        bar_h = 0.58 * s
        top = 0.21 * s
        painter.drawRoundedRect(
            QRectF(0.27 * s, top, bar_w, bar_h), 1.5, 1.5
        )
        painter.drawRoundedRect(
            QRectF(0.53 * s, top, bar_w, bar_h), 1.5, 1.5
        )
        painter.end()
        return pixmap

    icon = QIcon()
    icon.addPixmap(draw(YELLOW), QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(draw("#566579"), QIcon.Mode.Disabled, QIcon.State.Off)
    return icon


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("RheoFlag")
        self.resize(1600, 1000)
        self.setMinimumSize(720, 520)
        self.setStyleSheet(DARK_QSS)

        self.trace = None
        self.tip = None
        self.pca = None
        self._pca_error = None
        self.fourier = None
        self.custom_result = None
        self.custom_error = None
        self.frame = 0
        self.frame_max = 0
        self.playing = True
        self._need_autorange = False
        self._auto_fit_active = False
        self._layout_mode = None
        self._play_speed = 1.0
        self._play_accumulator = 0.0
        self._last_play_time = None
        self._normal_geometry = None
        self._trace_panel_flow = None
        self._paused_by_hide = False
        self._trace_dense = False
        self._displayed_initial_x0 = None
        self._simulate_verbose_text = ""
        self._title_cache = {}
        self._axis_label_cache = {}
        self._t_html = math_html("t", color=TEXT, font_px=14)

        self.anim_timer = QTimer(self)
        self.anim_timer.setInterval(33)
        self.anim_timer.timeout.connect(self._advance)

        self.controller = SimulationController(self)
        self.controller.started.connect(self._on_started)
        self.controller.finished.connect(self._on_finished)
        self.controller.failed.connect(self._on_failed)
        self.controller.cancelled.connect(self._on_cancelled)

        self._build_ui()
        self._connect_controls()
        self._setup_shortcuts()
        self._last_N = int(round(float(self.panel.value("N"))))
        self.initial_control.set_N(self._last_N, emit=False)
        self._sync_view_modes()
        self._refresh_initial_curve()
        self._update_static_controls()
        self._sync_pca_controls()
        self._sync_fullscreen_button()
        self._update_export_actions()
        self._sync_play_button()
        self._set_simulate_idle()
        self._apply_view_layout("Full filament", force=True)
        self._show_status(
            "Set parameters and press **Simulate** to run a simulation.", 8000
        )

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        pg.setConfigOptions(antialias=True, background=PLOT_BG, foreground=TEXT)

        # Left control panel
        left = QWidget()
        left.setMinimumWidth(280)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(8, 8, 8, 8)
        left_layout.setSpacing(8)

        # Full-width central Simulate / Stop Simulation button.
        self.simulate_button = QPushButton("Simulate")
        self.simulate_button.setMinimumHeight(52)
        self.simulate_button.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.simulate_button.setStyleSheet(_SIM_IDLE_STYLE)
        self.simulate_button.setToolTip(md_latex(
            "Run the simulation with the **current parameters**", font_px=13
        ))
        left_layout.addWidget(self.simulate_button)

        self.panel = ParameterPanel()
        self.dynamic_check = QCheckBox("Dynamic ODE")
        self.dynamic_check.setChecked(False)
        self.dynamic_check.setToolTip(
            "When checked, integrate the time-dependent ODE over T_min..T_max "
            "with N_T samples. When unchecked, solve for the static equilibrium "
            "and ignore the disabled time/frequency controls."
        )
        self.panel.insert_group_widget(
            "Simulation", self.dynamic_check, index=0
        )

        self.initial_control = InitialPositionControl()
        self.initial_combo = self.initial_control.combo
        self.panel.insert_group_widget(
            "Internal", self.initial_control, after_key="N"
        )

        self.panel_scroll = QScrollArea()
        self.panel_scroll.setWidgetResizable(True)
        self.panel_scroll.setWidget(self.panel)
        self.panel_scroll.setMinimumWidth(280)
        left_layout.addWidget(self.panel_scroll, 1)

        # Bottom-left actions: Reset, Save, Load on one row, then the
        # frame-as-initial-position action on its own row.
        bottom_actions = QHBoxLayout()
        bottom_actions.setSpacing(6)
        self.reset_button = QPushButton("Reset")
        self.save_preset_button = QPushButton("Save")
        self.load_preset_button = QPushButton("Load")
        self.reset_button.setMinimumHeight(28)
        self.save_preset_button.setMinimumHeight(28)
        self.load_preset_button.setMinimumHeight(28)
        self.reset_button.setToolTip(
            "Reset parameter values, Dynamic ODE and initial-position controls "
            "to defaults without changing the current trace, view or zoom"
        )
        self.save_preset_button.setToolTip(
            "Save parameter values, simulation mode and the full initial "
            "position vector to JSON"
        )
        self.load_preset_button.setToolTip(
            "Load parameter values, simulation mode and the full initial "
            "position vector from JSON"
        )
        bottom_actions.addWidget(self.reset_button, 1)
        bottom_actions.addWidget(self.save_preset_button, 1)
        bottom_actions.addWidget(self.load_preset_button, 1)
        left_layout.addLayout(bottom_actions)

        self.use_frame_button = QPushButton(
            "Use current frame as initial position"
        )
        self.use_frame_button.setMinimumHeight(28)
        self.use_frame_button.setToolTip(
            "Copy the current trace frame's canonical state vector into the "
            "pending initial position (the plotted initial shape updates after "
            "the next simulation or trace import)"
        )
        left_layout.addWidget(self.use_frame_button)

        # Right plot area
        right = QWidget()
        right.setMinimumWidth(280)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(8, 8, 8, 8)
        right_layout.setSpacing(6)

        control_bar = QHBoxLayout()
        control_bar.setSpacing(6)
        control_bar.addWidget(_rich_label("**View:**", font_px=13))
        self.view_mode = QComboBox()
        self.view_mode.addItems(
            [mode for mode in VIEW_MODES if mode != "PCA"]
        )
        self.view_mode.setCurrentText("Full filament")
        self.view_mode.setToolTip(
            "Choose what is drawn in the single main plot. Full filament is "
            "the default; all other views replace it in the same plot. PCA "
            "is available only when Dynamic ODE is enabled."
        )
        control_bar.addWidget(self.view_mode)

        self.pca_controls = QWidget()
        pca_controls_layout = QHBoxLayout(self.pca_controls)
        pca_controls_layout.setContentsMargins(0, 0, 0, 0)
        pca_controls_layout.setSpacing(6)
        pca_controls_layout.addWidget(_rich_label("**PCA modes:**", font_px=13))
        self.pca_modes = QSpinBox()
        self.pca_modes.setRange(1, 1)
        self.pca_modes.setValue(1)
        self.pca_modes.setEnabled(False)
        self.pca_modes.setToolTip(
            "Mode 1 shows the mean shape. Mode 2+ shows a single pure PCA "
            "component (mean excluded), e.g. mode 2 = PC1 only."
        )
        pca_controls_layout.addWidget(self.pca_modes)
        self.pca_controls.setVisible(False)
        control_bar.addWidget(self.pca_controls)

        control_bar.addStretch(1)
        self.fullscreen_button = QPushButton("Full screen")
        self.fullscreen_button.setToolTip(
            "Toggle full screen (F11). Press again or F11 to return."
        )
        control_bar.addWidget(self.fullscreen_button)
        right_layout.addLayout(control_bar)

        # Playback row: icon-only play/pause on the left, time slider, time
        # label, then speed label/input on the right.
        playback_bar = QHBoxLayout()
        playback_bar.setSpacing(6)
        self.play_button = QPushButton("")
        self.play_button.setFixedSize(36, 30)
        self.play_button.setIconSize(QSize(20, 20))
        self.play_button.setIcon(_play_icon())
        self.play_button.setToolTip("Play/pause playback")
        playback_bar.addWidget(self.play_button)

        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 0)
        playback_bar.addWidget(self.frame_slider, 1)

        self.time_label = QLabel()
        self.time_label.setTextFormat(Qt.TextFormat.RichText)
        self.time_label.setText(f"{self._t_html} = -")
        self.time_label.setMinimumWidth(140)
        playback_bar.addWidget(self.time_label)

        playback_bar.addWidget(_rich_label("**Speed:**", font_px=13))
        self.speed_edit = QLineEdit("1x")
        self.speed_edit.setFixedWidth(72)
        self.speed_edit.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.speed_edit.setToolTip(
            "Playback speed multiplier (any positive number, e.g. 0.1x, 7x, 250x)"
        )
        self.speed_edit.setPlaceholderText("1x")
        playback_bar.addWidget(self.speed_edit)
        right_layout.addLayout(playback_bar)

        # Custom compression / transformation script selector
        self.custom_controls = QWidget()
        custom_layout = QHBoxLayout(self.custom_controls)
        custom_layout.setContentsMargins(0, 0, 0, 0)
        custom_layout.setSpacing(6)
        custom_layout.addWidget(_rich_label(
            "**Compression / transformation script:**", font_px=13
        ))
        self.custom_path_edit = QLineEdit(default_script_path())
        self.custom_path_edit.setToolTip(md_latex(
            "Python file defining `compress(trace)`. The function may also "
            "compute a **transformation** (Fourier, autocorrelation, ...) and "
            "return it as series. The default example selects the filament tip.",
            font_px=13,
        ))
        custom_layout.addWidget(self.custom_path_edit, 1)
        self.custom_browse_button = QPushButton("Browse...")
        self.custom_browse_button.setToolTip("Choose a compression/transformation script")
        custom_layout.addWidget(self.custom_browse_button)
        self.reload_script_button = QPushButton("Reload")
        self.reload_script_button.setToolTip(
            "Re-run the custom compression/transformation script"
        )
        custom_layout.addWidget(self.reload_script_button)
        self.custom_controls.setEnabled(False)
        right_layout.addWidget(self.custom_controls)

        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setMinimumHeight(180)

        self.ax_main = self.graphics.addPlot(row=0, col=0, title="")
        self.ax_main.setLabel("bottom", md_latex("$x$", font_px=14))
        self.ax_main.setLabel("left", md_latex("$y$", font_px=14))
        self.ax_main.setTitle(md_latex("**Filament shape**", font_px=15))
        self.ax_main.showGrid(x=True, y=True, alpha=0.14)

        self.main_legend = self.ax_main.addLegend(
            offset=(8, 8),
            brush=pg.mkBrush(17, 25, 35, 230),
            pen=pg.mkPen(BORDER),
            labelTextColor=TEXT,
        )
        self.detail_legend = self.main_legend

        # Single-plot items. Only the active view's curves are made visible.
        self.initial_curve = self.ax_main.plot(
            pen=pg.mkPen((140, 155, 175), width=1.5, style=Qt.PenStyle.DashLine)
        )
        self.tip_trail = self.ax_main.plot(
            pen=pg.mkPen(RED, width=2.5)
        )
        self.filament_curve = self.ax_main.plot(
            pen=pg.mkPen(BLUE, width=4),
            symbol="o",
            symbolSize=6,
            symbolBrush=BLUE,
        )
        self.tip_marker = pg.ScatterPlotItem(
            size=15,
            brush=pg.mkBrush(RED),
            pen=pg.mkPen("#7f1d1d", width=1),
        )
        self.ax_main.addItem(self.tip_marker)

        self.tip_x_curve = self.ax_main.plot(
            pen=pg.mkPen(BLUE, width=3),
            symbol="o",
            symbolSize=4,
            symbolBrush=BLUE,
            symbolPen=BLUE,
        )
        self.tip_y_curve = self.ax_main.plot(
            pen=pg.mkPen(ORANGE, width=3),
            symbol="o",
            symbolSize=4,
            symbolBrush=ORANGE,
            symbolPen=ORANGE,
        )
        self.fourier_curve = self.ax_main.plot(
            pen=pg.mkPen(CYAN, width=2.5),
            symbol="o",
            symbolSize=5,
            symbolBrush=CYAN,
            symbolPen=CYAN,
        )
        self.custom_curves = [
            self.ax_main.plot(pen=pg.mkPen(color, width=2))
            for color in PALETTE
        ]
        self.cursor_line = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=pg.mkPen("#8fa1b7", style=Qt.PenStyle.DashLine),
        )
        self.ax_main.addItem(self.cursor_line)
        self.cursor_line.setVisible(False)

        # Our own _downsample_xy keeps data sizes bounded.  PyQtGraph's
        # clipToView/autoDownsample assume monotonically increasing x values,
        # which is false for 2D filament shapes and pure PCA components (and
        # can overflow for nearly zero-amplitude shapes).
        for curve in (
            self.initial_curve,
            self.filament_curve,
            self.tip_trail,
            self.tip_x_curve,
            self.tip_y_curve,
            self.fourier_curve,
            *self.custom_curves,
        ):
            curve.setClipToView(False)
            curve.setDownsampling(auto=False)
        right_layout.addWidget(self.graphics, 1)

        # Trace I/O actions sit directly below the plot.
        plot_actions = QHBoxLayout()
        plot_actions.setSpacing(6)
        self.import_trace_button = QPushButton("Import")
        self.export_trace_button = QPushButton("Export")
        self.export_plot_button = QPushButton("Save PNG")
        self.import_trace_button.setToolTip(
            "Load a previously exported trace (JSON or NPZ) for playback and analysis"
        )
        self.export_trace_button.setToolTip(
            "Export the current trace as JSON or compressed NPZ"
        )
        self.export_plot_button.setToolTip(
            "Save the current plot area as a PNG image"
        )
        for button in (
            self.import_trace_button,
            self.export_trace_button,
            self.export_plot_button,
        ):
            button.setMinimumHeight(28)
            plot_actions.addWidget(button, 1)
        right_layout.addLayout(plot_actions)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setObjectName("mainSplitter")
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(12)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([460, 1140])
        self.splitter = splitter

        # Compact banner for persistent warnings and transient status text.
        # It lives inline in the fixed-height header row so showing/hiding
        # status text never resizes the plot viewport.
        self.banner_widget = QWidget()
        self.banner_widget.setObjectName("noticeBanner")
        banner_layout = QHBoxLayout(self.banner_widget)
        banner_layout.setContentsMargins(8, 2, 8, 2)
        banner_layout.setSpacing(8)
        self.warning_label = QLabel()
        self.warning_label.setObjectName("warningLabel")
        self.warning_label.setTextFormat(Qt.TextFormat.RichText)
        self.warning_label.setWordWrap(False)
        self.warning_label.setMinimumWidth(0)
        self.warning_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.warning_label.setVisible(False)
        self.status_label = QLabel()
        self.status_label.setObjectName("statusLabel")
        self.status_label.setTextFormat(Qt.TextFormat.RichText)
        self.status_label.setWordWrap(False)
        self.status_label.setMinimumWidth(0)
        self.status_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.status_label.setVisible(False)
        banner_layout.addWidget(self.warning_label, 1)
        banner_layout.addWidget(self.status_label, 1)
        self.banner_widget.setVisible(False)
        self._status_timer = QTimer(self)
        self._status_timer.setSingleShot(True)
        self._status_timer.timeout.connect(self._clear_status)

        # Compact in-app header row (native OS title bar stays).
        header = QWidget()
        header.setObjectName("appHeader")
        header.setFixedHeight(38)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(12, 0, 12, 0)
        header_layout.setSpacing(8)
        title_label = QLabel("RheoFlag")
        title_label.setObjectName("appTitle")
        subtitle_label = QLabel("Live viscoelastic filament simulator")
        subtitle_label.setObjectName("appSubtitle")
        header_layout.addWidget(title_label)
        header_layout.addWidget(subtitle_label)
        header_layout.addWidget(self.banner_widget, 1)

        central = QWidget()
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        root_layout.addWidget(header)
        root_layout.addWidget(splitter, 1)
        self.setCentralWidget(central)

        # Auto-fit tracking: manual pan/zoom disables auto-fit; resizing the
        # viewport re-centers only while auto-fit remains active.
        try:
            self.ax_main.vb.sigRangeChangedManually.connect(
                self._on_user_range_changed
            )
            self.ax_main.vb.sigResized.connect(self._on_viewbox_resized)
        except Exception:
            pass

    def _connect_controls(self):
        self.panel.valueChanged.connect(self._on_params_changed)
        self.dynamic_check.toggled.connect(self._on_params_changed)
        self.initial_control.changed.connect(self._on_initial_changed)
        self.simulate_button.clicked.connect(self._on_simulate_clicked)
        self.reset_button.clicked.connect(self._reset_all)
        self.use_frame_button.clicked.connect(self._use_current_frame_as_initial)
        self.play_button.clicked.connect(self._toggle_play)
        self.frame_slider.valueChanged.connect(self._on_scrub)
        self.view_mode.currentTextChanged.connect(self._on_view_changed)
        self.pca_modes.valueChanged.connect(self._on_pca_modes_changed)
        self.speed_edit.editingFinished.connect(self._apply_speed_input)
        self.speed_edit.returnPressed.connect(self._apply_speed_input)
        self.fullscreen_button.clicked.connect(self._toggle_fullscreen)
        self.custom_path_edit.editingFinished.connect(self._on_custom_path_changed)
        self.custom_browse_button.clicked.connect(self._browse_script)
        self.reload_script_button.clicked.connect(self._reload_script)
        self.save_preset_button.clicked.connect(self._save_preset)
        self.load_preset_button.clicked.connect(self._load_preset)
        self.import_trace_button.clicked.connect(self._import_trace)
        self.export_trace_button.clicked.connect(self._export_trace)
        self.export_plot_button.clicked.connect(self._export_plot)

    def _setup_shortcuts(self):
        self._shortcut_simulate = QShortcut(QKeySequence("Ctrl+Return"), self)
        self._shortcut_simulate.activated.connect(self._on_simulate_clicked)
        self._shortcut_play = QShortcut(QKeySequence("Ctrl+P"), self)
        self._shortcut_play.activated.connect(self._toggle_play)
        self._shortcut_cancel = QShortcut(QKeySequence("Esc"), self)
        self._shortcut_cancel.activated.connect(self._cancel_simulation)
        self._shortcut_fullscreen = QShortcut(QKeySequence("F11"), self)
        self._shortcut_fullscreen.activated.connect(self._toggle_fullscreen)

    def _update_static_controls(self, *_args):
        dynamic = self.dynamic_check.isChecked()
        self.panel.set_keys_enabled(
            ("w0", "T_min", "T_max", "N_T", "dT"), dynamic
        )

    def _available_view_modes(self):
        return [
            mode
            for mode in VIEW_MODES
            if mode != "PCA" or self.dynamic_check.isChecked()
        ]

    def _sync_view_modes(self):
        """Keep the view selector in sync with Dynamic-ODE-gated PCA.

        Returns the fallback mode if the current selection had to be removed.
        """
        desired = self._available_view_modes()
        current = self.view_mode.currentText()
        existing = [
            self.view_mode.itemText(idx)
            for idx in range(self.view_mode.count())
        ]
        if existing == desired:
            return None
        fallback = None
        self.view_mode.blockSignals(True)
        try:
            self.view_mode.clear()
            self.view_mode.addItems(desired)
            if current in desired:
                self.view_mode.setCurrentText(current)
            else:
                self.view_mode.setCurrentText("Full filament")
                fallback = "Full filament"
        finally:
            self.view_mode.blockSignals(False)
        return fallback

    def _update_export_actions(self):
        has_trace = self.trace is not None
        for button in (
            self.export_trace_button,
            self.export_plot_button,
            self.reload_script_button,
            self.use_frame_button,
        ):
            button.setEnabled(has_trace)

    # ------------------------------------------------------------ helpers
    def _update_banner_visibility(self):
        show_banner = bool(self.warning_label.text()) or bool(
            self.status_label.text()
        )
        self.banner_widget.setVisible(show_banner)

    def _show_status(self, markdown_text: str, timeout_ms: int = 0):
        self._status_timer.stop()
        if markdown_text:
            self.status_label.setText(
                md_latex(markdown_text, color=MUTED, font_px=13)
            )
            self.status_label.setVisible(True)
            if timeout_ms > 0:
                self._status_timer.start(int(timeout_ms))
        else:
            self._clear_status()
            return
        self._update_banner_visibility()

    def _clear_status(self):
        self.status_label.setText("")
        self.status_label.setVisible(False)
        self._update_banner_visibility()

    def _set_warning(self, warning):
        if warning:
            self.warning_label.setText(md_latex(
                "**Warning:** " + str(warning).replace("`", "'"),
                color=RED,
                font_px=12,
            ))
            self.warning_label.setVisible(True)
        else:
            self.warning_label.setText("")
            self.warning_label.setVisible(False)
        self._update_banner_visibility()

    def _set_plot_title(self, plot, markdown_text: str, font_px: int = 15):
        key = id(plot)
        state = (markdown_text, font_px)
        if self._title_cache.get(key) == state:
            return
        self._title_cache[key] = state
        if markdown_text:
            plot.setTitle(md_latex(markdown_text, color=TEXT, font_px=font_px))
        else:
            plot.setTitle("")

    def _set_axis_label(self, plot, axis: str, markdown_text: str,
                        font_px: int = 14):
        key = (id(plot), axis)
        state = (markdown_text, font_px)
        if self._axis_label_cache.get(key) == state:
            return
        self._axis_label_cache[key] = state
        if markdown_text:
            plot.setLabel(
                axis, md_latex(markdown_text, color=TEXT, font_px=font_px)
            )
        else:
            plot.setLabel(axis, "")

    def _legend_label(self, text: str) -> str:
        return md_latex(text, color=TEXT, font_px=13)

    @staticmethod
    def _downsample_xy(x, y, max_points: int = 20000):
        """Return finite, optionally decimated 1D series for display."""
        try:
            x_arr = np.asarray(x, dtype=float).ravel()
            y_arr = np.asarray(y, dtype=float).ravel()
        except (TypeError, ValueError):
            return np.array([], dtype=float), np.array([], dtype=float)
        n = min(x_arr.size, y_arr.size)
        if n == 0:
            return x_arr[:0], y_arr[:0]
        x_arr = x_arr[:n]
        y_arr = y_arr[:n]
        finite = np.isfinite(x_arr) & np.isfinite(y_arr)
        if not finite.all():
            x_arr = x_arr[finite]
            y_arr = y_arr[finite]
            n = x_arr.size
        if n > max_points:
            indices = np.linspace(0, n - 1, max_points).round().astype(int)
            x_arr = x_arr[indices]
            y_arr = y_arr[indices]
        return x_arr, y_arr

    def _set_curve_data(self, curve, x, y, *, color=None, symbol=None,
                        symbol_size: int = 4):
        x_arr, y_arr = self._downsample_xy(x, y)
        if x_arr.size == 0:
            curve.setData([], [])
            return
        kwargs = {"connect": "finite", "symbol": symbol}
        if symbol is not None:
            kwargs.update(
                symbolSize=symbol_size,
                symbolBrush=color,
                symbolPen=color,
            )
        curve.setData(x_arr, y_arr, **kwargs)

    # ------------------------------------------------------- button helpers
    def _set_simulate_idle(self):
        self.simulate_button.setStyleSheet(_SIM_IDLE_STYLE)
        self.simulate_button.setText(
            self._simulate_verbose_text or "Simulate"
        )
        self.simulate_button.setEnabled(True)
        if self._simulate_verbose_text:
            self.simulate_button.setToolTip(self._simulate_verbose_text)
        else:
            self.simulate_button.setToolTip(md_latex(
                "Run the simulation with the **current parameters**",
                font_px=13,
            ))

    def _set_simulate_running(self):
        self.simulate_button.setStyleSheet(_SIM_RUNNING_STYLE)
        self.simulate_button.setText("Stop Simulation")
        self.simulate_button.setEnabled(True)
        self.simulate_button.setToolTip("Cancel the running simulation")

    def _clear_verbose_idle(self):
        self._simulate_verbose_text = ""
        if not self.controller.is_busy:
            self._set_simulate_idle()

    def _sync_play_button(self):
        static = self.trace is not None and self.trace.static
        if self.trace is None:
            self.play_button.setEnabled(False)
            self.play_button.setIcon(_play_icon())
            self.play_button.setToolTip("Play/pause playback (no trace loaded)")
            return
        if static:
            self.play_button.setEnabled(False)
            self.play_button.setIcon(_play_icon())
            self.play_button.setToolTip("Static trace has a single frame")
            return
        self.play_button.setEnabled(True)
        if self.playing:
            self.play_button.setIcon(_pause_icon())
            self.play_button.setToolTip("Pause playback")
        else:
            self.play_button.setIcon(_play_icon())
            self.play_button.setToolTip("Play playback")

    def _initial_x0_from_trace(self, trace):
        N = int(trace.nodes.shape[1] - 1)
        raw = dict(getattr(trace, "params", {}) or {}).get("X_0")
        if raw is not None:
            try:
                return validate_x0(raw, N)
            except Exception:
                pass
        try:
            return nodes_to_x0(trace.nodes[0], N)
        except Exception:
            return None

    # -------------------------------------------------------------- actions
    def _reset_all(self):
        """Reset parameter/dynamic/initial controls only (keep trace/view/zoom)."""
        self.dynamic_check.blockSignals(True)
        self.dynamic_check.setChecked(False)
        self.dynamic_check.blockSignals(False)
        self.panel.blockSignals(True)
        try:
            self.panel.reset()
        finally:
            self.panel.blockSignals(False)
        self._last_N = int(round(float(self.panel.value("N"))))
        self.initial_control.set_N(self._last_N, emit=False)
        self.initial_control.reset(emit=False)
        self._update_static_controls()
        self._clear_verbose_idle()
        fallback = self._sync_view_modes()
        if fallback:
            self._on_view_changed(fallback)
        else:
            self._sync_pca_controls()
            self._update_flow_dial()
        self._show_status("Parameters reset to defaults.", 4000)

    def _on_params_changed(self, *_args):
        self._clear_verbose_idle()
        self._update_static_controls()
        fallback = self._sync_view_modes()
        if fallback:
            self._on_view_changed(fallback)
        try:
            current_N = int(round(float(self.panel.value("N"))))
        except (TypeError, ValueError):
            current_N = self._last_N
        if current_N != self._last_N:
            self._last_N = current_N
            self.initial_control.set_N(current_N, emit=False)
            # Displayed initial shape is deferred until the next simulation
            # finishes or a trace is imported.
        if self.trace is not None:
            self._update_flow_dial()
        if self.controller.is_busy:
            self._show_status(
                "Parameters changed — simulation still running "
                "(press **Stop Simulation** to cancel, then **Simulate** "
                "to run the new setup)."
            )
        else:
            self._show_status(
                "Parameters changed — press **Simulate** to run.", 5000
            )

    def _on_initial_changed(self):
        self._clear_verbose_idle()
        if self.initial_control.error:
            error_text = str(self.initial_control.error).replace("`", "'")
            self._show_status(
                f"Initial-position script error: {error_text[:300]}", 8000
            )
        elif self.initial_control.notice:
            self._show_status(self.initial_control.notice, 6000)
        else:
            self._show_status("Initial position updated.", 4000)
        # Pending initial position changed only; the plotted initial shape is
        # refreshed when the next simulation finishes or a trace is imported.

    def _refresh_initial_curve(self):
        if self.trace is not None and self._displayed_initial_x0 is not None:
            N = int(self.trace.nodes.shape[1] - 1)
            try:
                nodes = x0_to_nodes(self._displayed_initial_x0, N)
            except Exception:
                self.initial_curve.setData([], [])
                return
            self.initial_curve.setData(nodes[:, 0], nodes[:, 1])
        else:
            self.initial_curve.setData([], [])

    def _use_current_frame_as_initial(self):
        """Copy the current trace frame's canonical state into pending X_0."""
        if self.trace is None:
            self._show_status(
                "No trace is loaded to take a frame from.", 5000
            )
            return
        trace = self.trace
        N_trace = int(trace.nodes.shape[1] - 1)
        frame = min(
            max(int(self.frame), 0),
            max(0, trace.nodes.shape[0] - 1),
        )
        try:
            states = np.asarray(trace.states, dtype=float)
            if states.ndim != 2 or states.shape[0] != N_trace + 2:
                raise ValueError(
                    f"trace states have shape {states.shape}, expected "
                    f"({N_trace + 2}, n_t)"
                )
            if states.shape[1] <= 0:
                raise ValueError("trace has no state vectors")
            state_idx = min(frame, states.shape[1] - 1)
            x0 = validate_x0(states[:, state_idx], N_trace)
        except Exception as exc:
            error_text = str(exc).replace("`", "'")
            self._show_status(
                f"Could not use frame {frame} as initial position: "
                f"{error_text[:300]}",
                8000,
            )
            return

        try:
            old_N = int(round(float(self.panel.value("N"))))
        except (TypeError, ValueError):
            old_N = self._last_N
        if old_N != N_trace:
            self.panel.set_values({"N": N_trace}, emit=False)
            self._last_N = N_trace
            self.initial_control.set_N(N_trace, emit=False)
            notice = (
                f"Panel N changed from {old_N} to {N_trace} to match the "
                f"trace. Pending initial position now uses frame {frame}; "
                "the plotted initial shape updates after the next simulation "
                "or trace import."
            )
        else:
            notice = (
                f"Pending initial position now uses frame {frame}; the "
                "plotted initial shape updates after the next simulation or "
                "trace import."
            )
        ok = self.initial_control.load_preset_vector(
            x0, N=N_trace, notice=notice
        )
        if not ok:
            error_text = str(
                self.initial_control.error or "invalid initial-position vector"
            ).replace("`", "'")
            self._show_status(
                f"Could not use frame {frame} as initial position: "
                f"{error_text[:300]}",
                8000,
            )
            return
        self._clear_verbose_idle()
        self._show_status(notice, 7000)

    # ---------------------------------------------------- presets & I/O
    def _save_preset(self):
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Save preset",
            "rheoflag_preset.json",
            "JSON preset (*.json);;All files (*)",
        )
        if not filename:
            return
        path = Path(filename)
        if path.suffix.lower() != ".json":
            path = path.with_suffix(".json")
        x0 = self.initial_control.vector()
        payload = {
            "format": "rheoflag.preset.v2",
            "params": self.panel.values(),
            "dynamic": bool(self.dynamic_check.isChecked()),
            "initial_position": (
                [float(v) for v in np.asarray(x0).ravel()]
                if x0 is not None else None
            ),
        }
        try:
            with open(path, "w") as f:
                json.dump(payload, f, indent=2)
        except Exception as exc:
            QMessageBox.critical(self, "Save preset error", str(exc))
            return
        self._show_status(f"Preset saved to `{path.name}`.", 5000)

    def _load_preset(self):
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Load preset",
            "",
            "JSON preset (*.json);;All files (*)",
        )
        if not filename:
            return
        try:
            with open(filename) as f:
                payload = json.load(f)
            if not isinstance(payload, dict):
                raise ValueError("Preset JSON must contain an object.")
            params = payload.get("params")
            if not isinstance(params, dict):
                raise ValueError("Preset JSON must contain a 'params' object.")
        except Exception as exc:
            QMessageBox.critical(self, "Load preset error", str(exc))
            return

        self.dynamic_check.blockSignals(True)
        self.dynamic_check.setChecked(bool(payload.get("dynamic", False)))
        self.dynamic_check.blockSignals(False)
        self.panel.set_values(params, emit=False)
        N = int(round(float(self.panel.value("N"))))
        self._last_N = N
        x0 = payload.get("initial_position")
        if x0 is None:
            x0 = payload.get("X_0")
        if x0 is not None:
            self.initial_control.load_preset_vector(x0, N=N)
        else:
            # Backward compatibility with v1 presets that only stored a name.
            self.initial_control.load_preset_vector(
                None, N=N,
                initial_kind=str(payload.get("initial_kind", "Straight")),
            )
        self._update_static_controls()
        self._on_params_changed()
        msg = f"Preset loaded from `{Path(filename).name}`."
        if self.initial_control.error:
            error_text = str(self.initial_control.error).replace("`", "'")
            msg += f" **Initial-position error:** {error_text[:250]}"
            timeout = 8000
        elif self.initial_control.notice:
            msg += " " + self.initial_control.notice
            timeout = 6000
        else:
            timeout = 5000
        self._show_status(msg, timeout)

    def _import_trace(self):
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Import trace",
            "",
            "Trace files (*.json *.npz);;JSON trace (*.json);;NPZ trace (*.npz);;All files (*)",
        )
        if not filename:
            return
        try:
            trace = load_trace(filename)
        except Exception as exc:
            QMessageBox.critical(self, "Import trace error", str(exc))
            self._show_status(f"Trace import failed: {type(exc).__name__}", 5000)
            return
        self._set_trace(trace)
        msg = (
            f"Imported trace from `{Path(filename).name}` "
            f"({trace.time.shape[0]} point(s))."
        )
        if trace.warning:
            msg += " **Warning:** " + str(trace.warning)
            self._show_status(msg, 6000)
        else:
            self._show_status(msg, 5000)

    def _export_trace(self):
        if self.trace is None:
            return
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Export trace",
            "filament_trace.json",
            "JSON trace (*.json);;Compressed NPZ (*.npz);;All files (*)",
        )
        if not filename:
            return
        path = Path(filename)
        if path.suffix.lower() not in (".json", ".npz"):
            path = path.with_suffix(".json")
        try:
            save_trace(self.trace, path)
        except Exception as exc:
            QMessageBox.critical(self, "Export trace error", str(exc))
            return
        self._show_status(f"Trace exported to `{path.name}`.", 5000)

    def _export_plot(self):
        filename, _ = QFileDialog.getSaveFileName(
            self,
            "Export plot PNG",
            "filament_plot.png",
            "PNG image (*.png);;All files (*)",
        )
        if not filename:
            return
        path = Path(filename)
        if path.suffix.lower() != ".png":
            path = path.with_suffix(".png")
        try:
            pixmap = self.graphics.grab()
            ok = pixmap.save(str(path))
            if not ok:
                raise RuntimeError("Could not write PNG image.")
        except Exception as exc:
            QMessageBox.critical(self, "Export plot error", str(exc))
            return
        self._show_status(f"Plot exported to `{path.name}`.", 5000)

    def _request_simulation(self, *_args):
        params = self.panel.values()
        dynamic = bool(self.dynamic_check.isChecked())
        params["dynamic"] = dynamic
        N = int(round(float(params.get("N", 10))))
        if dynamic:
            try:
                n_t = int(round(float(params.get("N_T", 0))))
            except (TypeError, ValueError):
                n_t = 0
            if n_t > MAX_SIMULATION_SAMPLES:
                self._show_status(
                    f"**Simulation not started:** N_T = {n_t:,} exceeds the "
                    f"safe limit of {MAX_SIMULATION_SAMPLES:,} samples for the "
                    "dynamic solver. Reduce N_T or run a static simulation.",
                    0,
                )
                return
        x0 = self.initial_control.vector()
        if (
            x0 is None
            or not self.initial_control.is_valid()
            or x0.shape != (N + 2,)
            or not np.isfinite(x0).all()
        ):
            error_text = str(
                self.initial_control.error
                or "The initial position vector is unavailable or does not match N."
            ).replace("`", "'")
            self._show_status(
                f"**Simulation not started:** initial-position error: "
                f"{error_text[:300]}",
                8000,
            )
            return
        self.controller.request(params, self.initial_control.mode, x0)

    def _on_simulate_clicked(self, *_args):
        if self.controller.is_busy:
            self._cancel_simulation()
        else:
            self._request_simulation()

    def _cancel_simulation(self):
        if not self.controller.is_busy:
            return
        self._show_status("Cancelling simulation...")
        self.controller.cancel()

    def _on_started(self, seq):
        self._set_simulate_running()
        self._show_status(
            f"Simulating request #{seq}...  (previous result kept on screen)"
        )

    def _on_cancelled(self, seq):
        self._set_simulate_idle()
        self._show_status(
            f"Simulation #{seq} **cancelled** — previous result kept on screen.",
            5000,
        )

    def _on_failed(self, seq, message):
        self._set_simulate_idle()
        last_line = message.strip().splitlines()[-1] if message.strip() else "unknown error"
        safe_line = last_line.replace("`", "'")
        self._show_status(
            f"Simulation #{seq} **failed:** `{safe_line}`", 8000
        )

    def _on_finished(self, seq, trace):
        self._set_trace(trace)
        self._simulate_verbose_text = str(
            getattr(trace, "verbose", "") or ""
        ).strip()
        self._set_simulate_idle()
        msg = (
            f"Simulation #{seq} finished in {trace.elapsed_s:.3f} s "
            f"({trace.time.shape[0]} point(s))"
        )
        if trace.warning:
            msg += " — **Warning:** " + str(trace.warning)
            self._show_status(msg, 6000)
        else:
            self._show_status(msg, 5000)

    # ------------------------------------------------------- trace handling
    def _set_trace(self, trace):
        """Install a trace (simulation result or imported file) and reset views."""
        self.trace = trace
        self.tip = tip_data(trace)
        self.pca = None
        self._pca_error = None
        self.fourier = spatial_fourier(trace.nodes)
        self._displayed_initial_x0 = self._initial_x0_from_trace(trace)
        self.frame = 0
        self.frame_max = max(0, trace.nodes.shape[0] - 1)
        self._need_autorange = True
        self._auto_fit_active = True
        self._play_accumulator = 0.0
        self._last_play_time = None
        self._trace_dense = trace.time.shape[0] > 300
        self._trace_panel_flow = {}
        for key in ("A", "w0", "psi", "T_min"):
            try:
                value = float(self.panel.value(key))
            except (TypeError, ValueError):
                value = 0.0
            self._trace_panel_flow[key] = value if math.isfinite(value) else 0.0
        self.anim_timer.stop()
        self.playing = not trace.static
        self._set_warning(getattr(trace, "warning", None))
        self._simulate_verbose_text = str(
            getattr(trace, "verbose", "") or ""
        ).strip()
        if not self.controller.is_busy:
            self._set_simulate_idle()

        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, self.frame_max)
        self.frame_slider.setValue(0)
        self.frame_slider.blockSignals(False)
        self.frame_slider.setEnabled(not trace.static)

        self._sync_play_button()
        if not trace.static and self.playing:
            self.anim_timer.start()

        self._refresh_initial_curve()
        self._refresh_tip_curves()
        self._refresh_custom_compression(announce=False)
        mode = self.view_mode.currentText()
        if mode == "PCA":
            self._ensure_pca()
        else:
            self.pca_modes.blockSignals(True)
            self.pca_modes.setRange(1, 1)
            self.pca_modes.setValue(1)
            self.pca_modes.blockSignals(False)
            self._sync_pca_controls()
        self._apply_view_layout(mode, force=True)
        self._update_export_actions()
        self._render()

    def _refresh_tip_curves(self):
        if self.trace is None or self.tip is None:
            self.tip_x_curve.setData([], [])
            self.tip_y_curve.setData([], [])
            return
        symbol = None if self._trace_dense else "o"
        self._set_curve_data(
            self.tip_x_curve, self.trace.time, self.tip["tip_xy"][:, 0],
            color=BLUE, symbol=symbol, symbol_size=4,
        )
        self._set_curve_data(
            self.tip_y_curve, self.trace.time, self.tip["tip_xy"][:, 1],
            color=ORANGE, symbol=symbol, symbol_size=4,
        )

    def _ensure_pca(self):
        """Fit PCA lazily with all available modes when the PCA view needs it."""
        if (
            self.trace is None
            or self.trace.static
            or not self.dynamic_check.isChecked()
        ):
            self.pca = None
            self._pca_error = None
            self.pca_modes.blockSignals(True)
            self.pca_modes.setRange(1, 1)
            self.pca_modes.setValue(1)
            self.pca_modes.blockSignals(False)
            self._sync_pca_controls()
            return None
        if self.pca is None:
            try:
                self.pca = fit_pca(self.trace.nodes)
                self._pca_error = None
            except Exception as exc:
                self.pca = None
                self._pca_error = f"{type(exc).__name__}: {exc}"
        if self.pca is not None:
            available = int(self.pca["n_modes_available"]) + 1
            self.pca_modes.blockSignals(True)
            self.pca_modes.setRange(1, max(1, available))
            if (
                self.pca_modes.value() < 1
                or self.pca_modes.value() > available
            ):
                self.pca_modes.setValue(1)
            self.pca_modes.blockSignals(False)
        else:
            self.pca_modes.blockSignals(True)
            self.pca_modes.setRange(1, 1)
            self.pca_modes.setValue(1)
            self.pca_modes.blockSignals(False)
        self._sync_pca_controls()
        return self.pca

    def _sync_pca_controls(self):
        is_pca = (
            self.view_mode.currentText() == "PCA"
            and self.dynamic_check.isChecked()
        )
        self.pca_controls.setVisible(is_pca)
        self.pca_modes.setEnabled(
            is_pca
            and self.trace is not None
            and not self.trace.static
            and self.pca is not None
        )

    # ------------------------------------------------------- custom script
    def _refresh_custom_compression(self, announce: bool = False):
        self.custom_result = None
        self.custom_error = None
        for curve in self.custom_curves:
            curve.setData([], [])

        if self.trace is None:
            return
        path_text = self.custom_path_edit.text().strip()
        if not path_text:
            self.custom_error = "No compression script selected."
            if announce:
                self._show_status("Custom script error: no script selected.", 5000)
            return
        try:
            result = run_compression_isolated(path_text, self.trace)
        except Exception as exc:
            self.custom_error = f"{type(exc).__name__}: {exc}"
            if announce:
                error_text = str(self.custom_error).replace("`", "'")
                self._show_status(
                    f"Custom script error: {error_text[:300]}", 5000
                )
            return

        self.custom_result = result
        for idx, series in enumerate(result["series"][: len(self.custom_curves)]):
            curve = self.custom_curves[idx]
            color = series.get("color", PALETTE[idx % len(PALETTE)])
            curve.setPen(pg.mkPen(color, width=2))
            x_arr, y_arr = self._downsample_xy(series["x"], series["y"])
            curve.setData(x_arr, y_arr, connect="finite")
        if announce:
            self._show_status(
                f"Custom script loaded ({len(result['series'])} series).",
                5000,
            )

    def _on_custom_path_changed(self, *_args):
        self._refresh_custom_compression(announce=False)
        in_custom_view = self.view_mode.currentText() == "Custom script"
        if self.trace is not None and in_custom_view:
            self._apply_view_layout("Custom script", force=True)
            self._need_autorange = True
            self._auto_fit_active = True
            self._render()
        elif self.trace is not None:
            if self.custom_error:
                error_text = str(self.custom_error).replace("`", "'")
                self._show_status(
                    f"Custom script error: {error_text[:300]}", 5000
                )
            else:
                self._show_status(
                    "Compression script updated — select **Custom script** to view it."
                )
        elif self.custom_error:
            error_text = str(self.custom_error).replace("`", "'")
            self._show_status(f"Custom script error: {error_text[:300]}", 5000)

    def _reload_script(self):
        self._refresh_custom_compression(announce=True)
        if self.trace is not None and self.view_mode.currentText() == "Custom script":
            self._apply_view_layout("Custom script", force=True)
            self._need_autorange = True
            self._auto_fit_active = True
            self._render()

    def _browse_script(self):
        current = self.custom_path_edit.text().strip()
        start_dir = str(Path(current).expanduser().parent) if current else ""
        if not Path(start_dir).is_dir():
            start_dir = str(Path(default_script_path()).parent)
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Select compression script",
            start_dir,
            "Python files (*.py);;All files (*)",
        )
        if filename:
            self.custom_path_edit.setText(filename)
            self._on_custom_path_changed()

    # -------------------------------------------------------------- playback
    def _toggle_play(self):
        if self.trace is None or self.trace.static:
            return
        self.playing = not self.playing
        self._last_play_time = None
        self._play_accumulator = 0.0
        if self.playing:
            self.anim_timer.start()
        else:
            self.anim_timer.stop()
        self._sync_play_button()
        self._update_flow_dial()

    @staticmethod
    def _format_speed(value: float) -> str:
        return f"{value:.12g}x"

    def _apply_speed_input(self, *_args):
        raw = self.speed_edit.text().strip()
        cleaned = raw[:-1].strip() if raw.lower().endswith("x") else raw
        try:
            speed = float(cleaned)
            if not math.isfinite(speed) or speed <= 0.0:
                raise ValueError
        except (TypeError, ValueError):
            self.speed_edit.setText(self._format_speed(self._play_speed))
            self._show_status(
                "Playback speed must be a positive number "
                "(e.g. 0.5x, 2x, 100x).",
                5000,
            )
            return
        self._play_speed = float(speed)
        self.speed_edit.setText(self._format_speed(self._play_speed))

    def _update_speed(self, text: str):
        self.speed_edit.setText(str(text))
        self._apply_speed_input()

    def _advance(self):
        if self.trace is None or self.trace.static or self.frame_max <= 0:
            return
        now = time.monotonic()
        if self._last_play_time is None:
            self._last_play_time = now
            return
        elapsed = min(max(now - self._last_play_time, 0.0), 0.25)
        self._last_play_time = now
        advance = elapsed * self._play_speed * 30.0
        if not math.isfinite(advance):
            advance = float(self.frame_max + 1)
        self._play_accumulator += advance
        if self._play_accumulator > 1e18:
            self._play_accumulator = 1e18
        steps = int(self._play_accumulator)
        if steps <= 0:
            return
        self._play_accumulator -= steps
        n_frames = self.frame_max + 1
        nxt = (self.frame + steps) % n_frames
        self.frame_slider.setValue(nxt)

    def _on_scrub(self, value: int):
        self.frame = int(value)
        self._render()

    def _on_view_changed(self, text: str):
        if text == "PCA" and not self.dynamic_check.isChecked():
            fallback = self._sync_view_modes()
            if fallback:
                text = fallback
        self.custom_controls.setEnabled(text == "Custom script")
        if text == "PCA":
            self._ensure_pca()
        else:
            self._sync_pca_controls()
        self._apply_view_layout(text, force=True)
        self._need_autorange = True
        self._auto_fit_active = True
        self._render()

    def _on_pca_modes_changed(self, *_args):
        if self.view_mode.currentText() == "PCA":
            self._apply_view_layout("PCA", force=True)
        self._need_autorange = True
        self._auto_fit_active = True
        self._render()

    # ------------------------------------------------------- fullscreen/window
    def _sync_fullscreen_button(self):
        try:
            full = bool(self.isFullScreen())
        except Exception:
            full = False
        self.fullscreen_button.setText(
            "Exit full screen" if full else "Full screen"
        )

    def _toggle_fullscreen(self, *_args):
        try:
            if self.isFullScreen():
                self.showNormal()
                if self._normal_geometry is not None:
                    rect = self._normal_geometry
                    if rect.width() > 200 and rect.height() > 200:
                        self.setGeometry(rect)
                self._normal_geometry = None
            else:
                self._normal_geometry = self.geometry()
                self.showFullScreen()
        except Exception as exc:
            self._show_status(
                f"Full screen error: {type(exc).__name__}: {exc}", 5000
            )
        self._sync_fullscreen_button()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange:
            self._sync_fullscreen_button()

    # -------------------------------------------------------------- views
    def _apply_view_layout(self, mode: str, force: bool = False):
        """Show only the active view in the single main plot."""
        available = self._available_view_modes()
        if mode not in available:
            mode = "Full filament"
        if self.view_mode.currentText() != mode:
            self.view_mode.blockSignals(True)
            self.view_mode.setCurrentText(mode)
            self.view_mode.blockSignals(False)
        self.custom_controls.setEnabled(mode == "Custom script")
        if not force and self._layout_mode == mode:
            self._sync_pca_controls()
            return
        self._layout_mode = mode

        show_filament = mode in ("Full filament", "PCA")
        show_initial = mode == "Full filament"
        show_trail = mode == "Tip trajectory"
        show_response = mode == "Tip response"
        show_fourier = mode == "Spatial Fourier"
        show_custom = mode == "Custom script"

        self.initial_curve.setVisible(show_initial)
        self.filament_curve.setVisible(show_filament)
        self.tip_trail.setVisible(show_trail)
        # The red tip marker belongs to the trajectory/PCA views only; the
        # full-filament view uses the same blue node circle for every node.
        self.tip_marker.setVisible(mode in ("Tip trajectory", "PCA"))
        self.tip_x_curve.setVisible(show_response)
        self.tip_y_curve.setVisible(show_response)
        self.fourier_curve.setVisible(show_fourier)

        n_custom = 0
        if self.custom_result is not None:
            n_custom = min(
                len(self.custom_result.get("series", [])),
                len(self.custom_curves),
            )
        for idx, curve in enumerate(self.custom_curves):
            curve.setVisible(show_custom and idx < n_custom)

        self.cursor_line.setVisible(False)

        # Equal-aspect geometry views; other views are ordinary x/y plots.
        geometry = mode in ("Full filament", "Tip trajectory", "PCA")
        self.ax_main.setAspectLocked(geometry, ratio=1)

        if mode == "Full filament":
            self._set_axis_label(self.ax_main, "bottom", r"$x$")
            self._set_axis_label(self.ax_main, "left", r"$y$")
        elif mode == "Tip trajectory":
            self._set_axis_label(self.ax_main, "bottom", r"$x$")
            self._set_axis_label(self.ax_main, "left", r"$y$")
        elif mode == "Tip response":
            self._set_axis_label(self.ax_main, "bottom", r"$t$")
            self._set_axis_label(self.ax_main, "left", r"tip $x$ / $y$")
        elif mode == "PCA":
            self._set_axis_label(self.ax_main, "bottom", r"$x$")
            self._set_axis_label(self.ax_main, "left", r"$y$")
        elif mode == "Spatial Fourier":
            self._set_axis_label(self.ax_main, "bottom", r"mode $k$")
            self._set_axis_label(self.ax_main, "left", r"$|\hat{z}_k|$")
        else:  # Custom script: labels are supplied by the script in _render.
            self._set_axis_label(self.ax_main, "bottom", "")
            self._set_axis_label(self.ax_main, "left", "")

        # Rebuild the legend for the active view only.
        self.main_legend.clear()
        entries = []
        if mode == "Full filament":
            entries = [
                (self.initial_curve, self._legend_label("Initial shape")),
                (self.filament_curve, self._legend_label("Filament")),
            ]
        elif mode == "Tip trajectory":
            entries = [
                (self.tip_trail, self._legend_label("Tip path")),
                (self.tip_marker, self._legend_label("Current tip")),
            ]
        elif mode == "Tip response":
            entries = [
                (self.tip_x_curve, self._legend_label(r"tip $x$")),
                (self.tip_y_curve, self._legend_label(r"tip $y$")),
            ]
        elif mode == "PCA":
            label = "Equilibrium shape"
            if (
                self.trace is not None
                and not self.trace.static
                and self.pca is not None
            ):
                mode_number = max(1, int(self.pca_modes.value()))
                if mode_number == 1:
                    label = "Mean shape"
                else:
                    label = f"Pure PC{mode_number - 1}"
            entries = [
                (self.filament_curve, self._legend_label(label)),
            ]
        elif mode == "Spatial Fourier":
            entries = [
                (self.fourier_curve, self._legend_label(r"$|\hat{z}_k|$")),
            ]
        elif mode == "Custom script" and self.custom_result is not None:
            for idx, series in enumerate(
                self.custom_result.get("series", [])[: len(self.custom_curves)]
            ):
                entries.append((
                    self.custom_curves[idx],
                    self._legend_label(str(series.get("label", ""))),
                ))
        for item, name in entries:
            try:
                self.main_legend.addItem(item, name)
            except Exception:
                pass
        self.main_legend.setVisible(bool(entries))

    def _on_user_range_changed(self, *_args):
        """Manual pan/zoom takes over; stop automatic re-centering."""
        self._auto_fit_active = False
        self._need_autorange = False

    def _on_viewbox_resized(self, *_args):
        """Keep auto-fit centered when the viewport size changes.

        Only runs while auto-fit is still active; a user pan/zoom or reset
        that leaves the view untouched must not be overridden by a resize.
        """
        if not self._auto_fit_active or self.trace is None:
            return
        if not self.ax_main.isVisible():
            return
        try:
            self._fit_view()
        except Exception:
            pass

    def _active_view_items(self, mode: str):
        if mode == "Full filament":
            return [self.initial_curve, self.filament_curve]
        if mode == "Tip trajectory":
            return [self.tip_trail, self.tip_marker]
        if mode == "Tip response":
            return [self.tip_x_curve, self.tip_y_curve]
        if mode == "PCA":
            return [self.filament_curve, self.tip_marker]
        if mode == "Spatial Fourier":
            return [self.fourier_curve]
        if mode == "Custom script":
            return [
                curve for curve in self.custom_curves if curve.isVisible()
            ]
        return [self.filament_curve]

    def _fit_view(self):
        """Fit the visible active view around its data with equal aspect."""
        try:
            mode = self.view_mode.currentText()
            xs = []
            ys = []
            for item in self._active_view_items(mode):
                if not item.isVisible():
                    continue
                try:
                    x_data, y_data = item.getData()
                except Exception:
                    continue
                if x_data is None or y_data is None:
                    continue
                x_arr = np.asarray(x_data, dtype=float).ravel()
                y_arr = np.asarray(y_data, dtype=float).ravel()
                n = min(x_arr.size, y_arr.size)
                if n == 0:
                    continue
                x_arr = x_arr[:n]
                y_arr = y_arr[:n]
                mask = np.isfinite(x_arr) & np.isfinite(y_arr)
                if not mask.any():
                    continue
                xs.append(x_arr[mask])
                ys.append(y_arr[mask])
            if xs:
                x_all = np.concatenate(xs)
                y_all = np.concatenate(ys)
                x_lo, x_hi = float(x_all.min()), float(x_all.max())
                y_lo, y_hi = float(y_all.min()), float(y_all.max())
            else:
                x_lo, x_hi, y_lo, y_hi = -1.0, 1.0, -1.0, 1.0

            def _padded(lo: float, hi: float):
                center = 0.5 * (lo + hi)
                span = hi - lo
                if span <= 1e-12:
                    pad = max(0.5, abs(center) * 0.05)
                else:
                    pad = max(span * 0.12, abs(center) * 1e-9)
                return center - span * 0.5 - pad, center + span * 0.5 + pad

            x0, x1 = _padded(x_lo, x_hi)
            y0, y1 = _padded(y_lo, y_hi)
            vb = self.ax_main.vb
            geometry = mode in ("Full filament", "Tip trajectory", "PCA")
            if geometry:
                vw = float(vb.width())
                vh = float(vb.height())
                if vw > 1.0 and vh > 1.0:
                    px_aspect = vw / vh
                    x_span = x1 - x0
                    y_span = y1 - y0
                    if y_span <= 0.0:
                        y_span = 1.0
                    data_aspect = x_span / y_span
                    cx = 0.5 * (x0 + x1)
                    cy = 0.5 * (y0 + y1)
                    if data_aspect < px_aspect:
                        x_span = y_span * px_aspect
                    elif data_aspect > px_aspect:
                        y_span = x_span / px_aspect
                    x0, x1 = cx - 0.5 * x_span, cx + 0.5 * x_span
                    y0, y1 = cy - 0.5 * y_span, cy + 0.5 * y_span
            try:
                vb.disableAutoRange()
            except Exception:
                pass
            vb.setRange(
                xRange=(x0, x1),
                yRange=(y0, y1),
                padding=0.0,
                update=True,
                disableAutoRange=True,
            )
        finally:
            self._need_autorange = False

    def _update_flow_dial(self):
        """Update the dial's instantaneous external-flow arrow and opacity."""
        try:
            dial = self.panel.slider("psi")
        except Exception:
            dial = None
        if not isinstance(dial, FlowDirectionDial):
            return
        if self.trace is None:
            dial.set_live_flow(None, False)
            return

        trace = self.trace
        trace_params = dict(getattr(trace, "params", {}) or {})
        current_panel = {}
        for key in ("A", "w0", "psi", "T_min"):
            raw = self.panel.value(key)
            try:
                val = float(raw)
            except (TypeError, ValueError):
                val = 0.0
            current_panel[key] = val if math.isfinite(val) else 0.0
        snapshot = getattr(self, "_trace_panel_flow", None)
        panel_edited = snapshot is None or any(
            abs(current_panel[key] - snapshot.get(key, 0.0)) > 1e-15
            for key in current_panel
        )

        def _param(key, default=0.0):
            if panel_edited:
                return current_panel.get(key, float(default))
            raw = trace_params.get(key)
            if raw is None:
                return current_panel.get(key, float(default))
            try:
                val = float(raw)
            except (TypeError, ValueError):
                return current_panel.get(key, float(default))
            return val if math.isfinite(val) else current_panel.get(
                key, float(default)
            )

        frame = min(max(self.frame, 0), max(0, trace.nodes.shape[0] - 1))
        time_value = float(trace.time[frame]) if trace.time.size else 0.0
        amplitude = _param("A", 0.0)
        psi = _param("psi", 0.0)
        w0 = _param("w0", 0.0)

        if trace.static or w0 <= 0.0:
            flow_component = amplitude
        else:
            flow_component = amplitude * math.sin(w0 * time_value)

        live_angle = None
        live_scale = 0.0
        if math.isfinite(flow_component) and abs(flow_component) > 1e-15:
            live_angle = psi if flow_component > 0.0 else psi + math.pi
            live_angle = (
                (live_angle + math.pi) % (2.0 * math.pi)
            ) - math.pi
            if math.isfinite(amplitude) and abs(amplitude) > 0.0:
                live_scale = min(
                    1.0, abs(flow_component) / abs(amplitude)
                )

        t_min = _param("T_min", 0.0)
        dimmed = bool(self.playing) or (time_value > t_min + 1e-12)
        dial.set_live_flow(live_angle, dimmed, scale=live_scale)

    # ------------------------------------------------------------ rendering
    def _render(self):
        mode = self.view_mode.currentText()
        if self.trace is None:
            return

        self._apply_view_layout(mode)
        mode = self.view_mode.currentText()
        trace = self.trace
        frame = min(max(self.frame, 0), self.frame_max)
        time_value = float(trace.time[frame])

        if mode == "Full filament":
            nodes = trace.nodes[frame]
            self.filament_curve.setPen(pg.mkPen(BLUE, width=4))
            self.filament_curve.setData(nodes[:, 0], nodes[:, 1])
            self.tip_marker.setData([], [])
            self._set_plot_title(
                self.ax_main,
                "**Equilibrium shape**" if trace.static else "**Filament shape**",
            )
        elif mode == "Tip trajectory":
            path = self.tip["tip_xy"]
            if trace.static:
                self.tip_trail.setData([], [])
            else:
                self._set_curve_data(
                    self.tip_trail, path[:, 0], path[:, 1],
                    color=RED, symbol="o" if not self._trace_dense else None,
                )
            self.tip_marker.setData(
                [self.tip["tip_xy"][frame, 0]],
                [self.tip["tip_xy"][frame, 1]],
            )
            suffix = " (static point)" if trace.static else ""
            self._set_plot_title(
                self.ax_main,
                "**Tip trajectory**" + suffix,
            )
        elif mode == "Tip response":
            if trace.static:
                title = "**Tip response** (static run)"
            else:
                title = "**Tip response** (blue: $x$, orange: $y$)"
            self._set_plot_title(self.ax_main, title)
        elif mode == "PCA":
            if self.pca is not None and not trace.static:
                available = int(self.pca["n_modes_available"])
                mode_number = int(self.pca_modes.value())
                mode_number = min(max(1, mode_number), available + 1)
                try:
                    nodes = pca_mode_shape(self.pca, frame, mode_number)
                    self.filament_curve.setPen(pg.mkPen(PURPLE, width=4))
                    self._set_curve_data(
                        self.filament_curve, nodes[:, 0], nodes[:, 1],
                        color=PURPLE, symbol="o",
                    )
                    self.tip_marker.setData(
                        [nodes[-1, 0]], [nodes[-1, 1]]
                    )
                    if mode_number == 1:
                        title = "**PCA mode 1: mean shape**"
                    else:
                        pc_index = mode_number - 1
                        variance = 100.0 * float(
                            self.pca["ratios"][pc_index - 1]
                        )
                        title = (
                            f"**PCA mode {mode_number}: pure "
                            f"PC{pc_index}** (mean excluded, "
                            f"{variance:.1f}% variance)"
                        )
                except Exception as exc:
                    nodes = trace.nodes[frame]
                    self.filament_curve.setPen(pg.mkPen(BLUE, width=4))
                    self.filament_curve.setData(nodes[:, 0], nodes[:, 1])
                    self.tip_marker.setData([nodes[-1, 0]], [nodes[-1, 1]])
                    error_text = str(exc).replace("`", "'")
                    title = f"**PCA error:** {error_text}"
                self._set_plot_title(self.ax_main, title, 15)
            else:
                nodes = trace.nodes[frame]
                self.filament_curve.setPen(pg.mkPen(BLUE, width=4))
                self.filament_curve.setData(nodes[:, 0], nodes[:, 1])
                self.tip_marker.setData([nodes[-1, 0]], [nodes[-1, 1]])
                if self._pca_error and not trace.static:
                    error_text = str(self._pca_error).replace("`", "'")
                    title = f"**PCA unavailable:** {error_text}"
                elif trace.static:
                    title = (
                        "**PCA unavailable** — static run "
                        "(enable **Dynamic ODE**)"
                    )
                else:
                    title = "**PCA unavailable**"
                self._set_plot_title(self.ax_main, title, 15)
        elif mode == "Spatial Fourier":
            if self.fourier is not None:
                n_frames = self.fourier["amplitudes"].shape[0]
                f_idx = min(max(frame, 0), n_frames - 1)
                self.fourier_curve.setData(
                    self.fourier["modes"],
                    self.fourier["amplitudes"][f_idx],
                )
            else:
                self.fourier_curve.setData([], [])
            if trace.static:
                title = (
                    "**Spatial Fourier transform** of "
                    r"$z(s) = x(s) + i y(s)$ (static snapshot)"
                )
            else:
                title = (
                    "**Spatial Fourier transform** of "
                    r"$z(s) = x(s) + i y(s)$"
                    f" at $t$ = {time_value:.3g}"
                )
            self._set_plot_title(self.ax_main, title, 15)
        else:  # Custom script
            if self.custom_error:
                self._set_axis_label(self.ax_main, "bottom", r"$t$")
                self._set_axis_label(self.ax_main, "left", "value")
                error_text = str(self.custom_error).replace("`", "'")
                self._set_plot_title(
                    self.ax_main,
                    f"**Custom script error:** `{error_text}`",
                    14,
                )
            elif self.custom_result is not None:
                result = self.custom_result
                self._set_axis_label(
                    self.ax_main, "bottom", str(result.get("xlabel", ""))
                )
                self._set_axis_label(
                    self.ax_main, "left", str(result.get("ylabel", ""))
                )
                self._set_plot_title(
                    self.ax_main, str(result.get("title", "")), 14
                )
            else:
                self._set_axis_label(self.ax_main, "bottom", r"$t$")
                self._set_axis_label(self.ax_main, "left", "value")
                self._set_plot_title(
                    self.ax_main,
                    "**Custom script output** — press **Simulate** to run",
                    14,
                )

        if self._need_autorange:
            self._fit_view()

        if trace.static:
            self.cursor_line.setVisible(False)
            self.time_label.setText(f"{self._t_html} = {time_value:.3g}")
        else:
            cursor_visible = mode == "Tip response"
            self.cursor_line.setVisible(cursor_visible)
            if cursor_visible:
                self.cursor_line.setValue(time_value)
            self.time_label.setText(
                f"{self._t_html} = {time_value:.3g} / "
                f"{float(trace.time[-1]):.3g}"
            )
            if not self.frame_slider.isSliderDown():
                self.frame_slider.blockSignals(True)
                self.frame_slider.setValue(frame)
                self.frame_slider.blockSignals(False)

        self._update_flow_dial()

    # ------------------------------------------------------------ lifecycle
    def hideEvent(self, event):
        self._paused_by_hide = bool(
            self.anim_timer.isActive()
            and self.trace is not None
            and not self.trace.static
        )
        if self._paused_by_hide:
            self.anim_timer.stop()
            self._last_play_time = None
        super().hideEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        if (
            getattr(self, "_paused_by_hide", False)
            and self.trace is not None
            and not self.trace.static
            and self.playing
        ):
            self._last_play_time = None
            self._play_accumulator = 0.0
            self.anim_timer.start()
        self._paused_by_hide = False
        self._update_flow_dial()

    def closeEvent(self, event):
        self.anim_timer.stop()
        self.controller.shutdown()
        super().closeEvent(event)
