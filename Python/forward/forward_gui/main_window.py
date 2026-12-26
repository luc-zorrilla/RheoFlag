"""Main window for the live viscoelastic filament visualisation."""

import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from pyqtgraph.graphicsItems.LegendItem import ItemSample, drawSymbol
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, QTimer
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
    run_compression_isolated_with_metadata,
)
from .initial_position import (
    nodes_to_x0,
    validate_x0,
    x0_to_nodes,
)
from .markdown_math import math_html, md_latex
from .schema import (
    DEFAULT_DYNAMIC_SOLVER,
    DEFAULT_STATIC_SOLVER,
    DYNAMIC_SOLVER_METHODS,
    DYNAMIC_SOLVER_OPTION_KEYS,
    FORWARD_PARAM_SPECS,
    STATIC_SOLVER_METHODS,
    STATIC_SOLVER_OPTION_KEYS,
)
from .script_registry import (
    copy_script_to_project,
    destination_for_script,
    discover_saved_scripts,
    read_static_metadata,
    resolve_saved_script,
)
from .simulator import MAX_SIMULATION_SAMPLES
from .trace_io import load_trace, save_trace
from .theme import (
    AXIS_COLOR,
    BORDER,
    DARK_QSS,
    DISABLED,
    INITIAL_TRACE,
    MUTED,
    ORANGE,
    PALETTE,
    PLOT_BG,
    PRIMARY_ACTION_STYLE,
    PURPLE,
    RED,
    STOP_ACTION_STYLE,
    SURFACE,
    TEXT,
)
from gui_common.plot_settings import (
    PlotSettingsController,
    data_bounds as shared_data_bounds,
    fallback_plot_range,
    make_plot_settings_button,
    padded_range as shared_padded_range,
    prune_all_nan_scatters,
    series_bounds as shared_series_bounds,
    to_plot_range,
    trace_line_width,
    visible_range,
)
from .widgets.direction_dial import FlowDirectionDial
from .widgets.initial_position import InitialPositionControl
from .widgets.mode_switch import SimulationModeControl
from .widgets.parameter_panel import ParameterPanel
from .workers import SimulationController


VIEW_MODES = [
    "Full filament",
    "Filament Tip",
    "PCA",
    "Spatial Fourier",
]

_SIM_IDLE_STYLE = PRIMARY_ACTION_STYLE
_SIM_RUNNING_STYLE = STOP_ACTION_STYLE


class _TraceLegendSample(ItemSample):
    """Legend swatch drawn from the same style options as the actual trace.

    PyQtGraph's default :class:`ItemSample` reads symbol style from the child
    ``scatter.opts``.  Before a curve has received data, that child still holds
    its default purple brush even though the ``PlotDataItem`` itself is already
    configured with the real trace colour.  Reading the item's own options here
    keeps the legend representation identical to the rendered trace.
    """

    def paint(self, painter, *args):
        item = self.item
        opts = getattr(item, "opts", {}) or {}
        if opts.get("antialias"):
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not item.isVisible():
            super().paint(painter, *args)
            return

        if not isinstance(item, pg.ScatterPlotItem):
            pen = opts.get("pen")
            if pen is not None:
                painter.setPen(pg.mkPen(pen))
                painter.drawLine(0, 11, 20, 11)
            if (
                opts.get("fillLevel", None) is not None
                and opts.get("fillBrush", None) is not None
            ):
                painter.setBrush(pg.mkBrush(opts["fillBrush"]))
                painter.setPen(pg.mkPen(opts["pen"]))
                painter.drawPolygon(QPolygonF([
                    QPointF(2, 18), QPointF(18, 2), QPointF(18, 18),
                ]))
            symbol = opts.get("symbol")
            if symbol is not None:
                size = opts.get("symbolSize", 10)
                symbol_pen = opts.get("symbolPen", opts.get("pen"))
                symbol_brush = opts.get("symbolBrush", opts.get("pen"))
                painter.save()
                try:
                    painter.translate(10, 10)
                    drawSymbol(
                        painter,
                        symbol,
                        size,
                        pg.mkPen(symbol_pen),
                        pg.mkBrush(symbol_brush),
                    )
                finally:
                    painter.restore()
            return

        symbol = opts.get("symbol", "o")
        if symbol is not None:
            painter.save()
            try:
                painter.translate(10, 10)
                drawSymbol(
                    painter,
                    symbol,
                    opts.get("size", 10),
                    pg.mkPen(opts.get("pen")),
                    pg.mkBrush(opts.get("brush")),
                )
            finally:
                painter.restore()


def _rich_label(markdown_text: str, font_px: int = 14, color: str = TEXT) -> QLabel:
    label = QLabel()
    label.setTextFormat(Qt.TextFormat.RichText)
    label.setText(md_latex(markdown_text, color=color, font_px=font_px))
    return label


def _play_icon() -> QIcon:
    """Neutral play triangle icon for the icon-only playback button."""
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
    icon.addPixmap(draw(TEXT), QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(draw(DISABLED), QIcon.Mode.Disabled, QIcon.State.Off)
    return icon


def _pause_icon() -> QIcon:
    """Neutral pause bars icon for the icon-only playback button."""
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
    icon.addPixmap(draw(TEXT), QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(draw(DISABLED), QIcon.Mode.Disabled, QIcon.State.Off)
    return icon


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("RheoFlag")
        self.resize(1440, 900)
        self.setMinimumSize(720, 520)
        self.setStyleSheet(DARK_QSS)

        self.trace = None
        self.tip = None
        self.pca = None
        self._pca_error = None
        self.fourier = None
        self.custom_result = None
        self.custom_error = None
        self._custom_curves_key = None
        self._transform_entries = {}
        self._transform_results = {}
        self._transform_session_counter = 0
        self._solver_methods = {
            "static": DEFAULT_STATIC_SOLVER,
            "dynamic": DEFAULT_DYNAMIC_SOLVER,
        }
        self.frame = 0
        self.frame_max = 0
        self.playing = True
        self._need_autorange = False
        self._auto_fit_active = False
        self._layout_mode = None
        self._play_speed = 1.0
        self._play_accumulator = 0.0
        self._last_play_time = None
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

        self._discover_transform_scripts()
        self._build_ui()
        self._connect_controls()
        self._setup_shortcuts()
        self._last_N = int(round(float(self.panel.value("N"))))
        self.initial_control.set_N(self._last_N, emit=False)
        self._apply_solver_choices()
        self._sync_view_modes()
        self._refresh_initial_curve()
        self._update_static_controls()
        self._sync_pca_controls()
        self._update_export_actions()
        self._sync_play_button()
        self._set_simulate_idle()
        self._apply_view_layout("Full filament", force=True)
        self._prepare_plot_settings_for_view("Full filament")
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
        left_layout.setContentsMargins(4, 4, 4, 4)
        left_layout.setSpacing(5)

        # Full-width central Simulate / Stop Simulation button.
        self.simulate_button = QPushButton("Simulate")
        self.simulate_button.setMinimumHeight(42)
        self.simulate_button.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.simulate_button.setStyleSheet(_SIM_IDLE_STYLE)
        self.simulate_button.setToolTip(md_latex(
            "Run the simulation with the **current parameters**", font_px=13
        ))
        left_layout.addWidget(self.simulate_button)

        self.panel = ParameterPanel(FORWARD_PARAM_SPECS)
        self.mode_control = SimulationModeControl()
        self.panel.insert_group_widget(
            "Simulation", self.mode_control, index=0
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

        # Bottom-left actions: Reset, Save and Load on one row.
        bottom_actions = QHBoxLayout()
        bottom_actions.setSpacing(4)
        self.reset_button = QPushButton("Reset")
        self.save_preset_button = QPushButton("Save")
        self.load_preset_button = QPushButton("Load")
        self.reset_button.setMinimumHeight(24)
        self.save_preset_button.setMinimumHeight(24)
        self.load_preset_button.setMinimumHeight(24)
        self.reset_button.setToolTip(md_latex(
            "Reset parameter values, **Static | Dynamic** mode, both solver "
            "method defaults and initial-position controls without changing "
            "the current trace, view or zoom",
            font_px=13,
        ))
        self.save_preset_button.setToolTip(md_latex(
            "Save parameter values, simulation mode, solver selections and "
            "the full initial position vector to JSON",
            font_px=13,
        ))
        self.load_preset_button.setToolTip(md_latex(
            "Load parameter values, simulation mode, solver selections, the "
            "initial position vector and persistent script references from "
            "JSON",
            font_px=13,
        ))
        bottom_actions.addWidget(self.reset_button, 1)
        bottom_actions.addWidget(self.save_preset_button, 1)
        bottom_actions.addWidget(self.load_preset_button, 1)
        left_layout.addLayout(bottom_actions)

        # Right plot area
        right = QWidget()
        right.setMinimumWidth(280)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(6, 6, 6, 6)
        right_layout.setSpacing(4)

        control_bar = QHBoxLayout()
        control_bar.setSpacing(4)
        control_bar.addWidget(_rich_label(
            "**Output Transformation:**", font_px=13
        ))
        self.view_mode = QComboBox()
        self.view_mode.setCurrentText("Full filament")
        self.view_mode.setToolTip(md_latex(
            "Choose what is drawn in the plot area. **Full filament** is the "
            "default; **Filament Tip** combines the 2D tip trajectory with "
            "$x(t)$ and $y(t)$; **Spatial Fourier** shows modulus and phase; "
            "**PCA** is available only for a loaded non-static trace. Loaded "
            "transformation scripts also appear here.",
            font_px=13,
        ))
        control_bar.addWidget(self.view_mode)

        self.pca_controls = QWidget()
        pca_controls_layout = QHBoxLayout(self.pca_controls)
        pca_controls_layout.setContentsMargins(0, 0, 0, 0)
        pca_controls_layout.setSpacing(6)
        pca_controls_layout.addWidget(_rich_label("**PCA modes:**", font_px=13))
        self.pca_modes = QSpinBox()
        self.pca_modes.setRange(0, 0)
        self.pca_modes.setValue(0)
        self.pca_modes.setEnabled(False)
        self.pca_modes.setToolTip(md_latex(
            "Mode 0 shows the mean shape. Mode 1 shows pure **PC1**, mode "
            "2 pure **PC2**, and so on (mean excluded).",
            font_px=13,
        ))
        pca_controls_layout.addWidget(self.pca_modes)
        self.pca_controls.setVisible(False)
        control_bar.addWidget(self.pca_controls)

        control_bar.addStretch(1)
        self.plot_settings_button = make_plot_settings_button(
            self, color=TEXT
        )
        self.plot_settings_button.clicked.connect(
            self._open_plot_settings
        )
        control_bar.addWidget(self.plot_settings_button)
        self.output_load_button = QPushButton("Load")
        self.output_load_button.setToolTip(md_latex(
            "Load and immediately apply a transformation/compression script "
            "for the current trace. Scripts with `SCRIPT_NAME` and "
            "`SCRIPT_SAVE = True` are copied into the project for future "
            "sessions.",
            font_px=13,
        ))
        control_bar.addWidget(self.output_load_button)
        right_layout.addLayout(control_bar)

        # Playback row: icon-only play/pause on the left, time slider, time
        # label, then speed label/input on the right.
        playback_bar = QHBoxLayout()
        playback_bar.setSpacing(4)
        self.play_button = QPushButton("")
        self.play_button.setFixedSize(32, 26)
        self.play_button.setIconSize(QSize(18, 18))
        self.play_button.setIcon(_play_icon())
        self.play_button.setToolTip(md_latex("Play/pause playback", font_px=13))
        playback_bar.addWidget(self.play_button)

        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 0)
        playback_bar.addWidget(self.frame_slider, 1)

        self.time_label = QLabel()
        self.time_label.setTextFormat(Qt.TextFormat.RichText)
        self.time_label.setText(f"{self._t_html} = -")
        self.time_label.setMinimumWidth(125)
        playback_bar.addWidget(self.time_label)

        playback_bar.addWidget(_rich_label("**Speed:**", font_px=13))
        self.speed_edit = QLineEdit("1x")
        self.speed_edit.setFixedWidth(56)
        self.speed_edit.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.speed_edit.setToolTip(md_latex(
            "Playback speed multiplier (any positive number, e.g. 0.5x, 7x, "
            "250x)",
            font_px=13,
        ))
        self.speed_edit.setPlaceholderText("1x")
        playback_bar.addWidget(self.speed_edit)
        right_layout.addLayout(playback_bar)

        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setMinimumHeight(180)

        self.ax_main = self.graphics.addPlot(row=0, col=0, title="")
        self.ax_main.setLabel("bottom", md_latex("$x$", font_px=14))
        self.ax_main.setLabel("left", md_latex("$y$", font_px=14))
        self.ax_main.setTitle(md_latex("**Filament shape**", font_px=15))

        self.ax_secondary = self.graphics.addPlot(row=1, col=0, title="")
        self.ax_secondary.setVisible(False)

        self.main_legend = self.ax_main.addLegend(
            offset=(8, 8),
            brush=pg.mkBrush(SURFACE),
            pen=pg.mkPen(BORDER),
            labelTextColor=TEXT,
        )
        self.detail_legend = self.main_legend
        self.secondary_legend = self.ax_secondary.addLegend(
            offset=(8, 8),
            brush=pg.mkBrush(SURFACE),
            pen=pg.mkPen(BORDER),
            labelTextColor=TEXT,
        )

        # Primary-plot items. Only the active view's curves are visible.
        self.initial_curve = self.ax_main.plot(
            pen=pg.mkPen(
                INITIAL_TRACE, width=1.5, style=Qt.PenStyle.DashLine
            )
        )
        self.tip_trail = self.ax_main.plot(
            pen=pg.mkPen(PURPLE, width=2.5)
        )
        self.filament_curve = self.ax_main.plot(
            pen=pg.mkPen(ORANGE, width=4.5),
            symbol="o",
            symbolSize=6,
            symbolBrush=ORANGE,
            symbolPen=ORANGE,
        )
        self.tip_marker = pg.ScatterPlotItem(
            size=15,
            brush=pg.mkBrush(ORANGE),
            pen=pg.mkPen(ORANGE, width=1.5),
        )
        self.ax_main.addItem(self.tip_marker)

        self.fourier_curve = self.ax_main.plot(
            pen=pg.mkPen(ORANGE, width=2.5),
            symbol="o",
            symbolSize=5,
            symbolBrush=ORANGE,
            symbolPen=ORANGE,
        )
        self.custom_curves = [
            self.ax_main.plot(pen=pg.mkPen(color, width=2))
            for color in PALETTE
        ]
        self.initial_curve._trace_role = "reference"
        self.filament_curve._trace_role = "primary"
        self.tip_trail._trace_role = "standard"
        self.fourier_curve._trace_role = "standard"
        for curve in self.custom_curves:
            curve._trace_role = "standard"

        # Secondary-plot items (used by Filament Tip and Spatial Fourier).
        self.tip_x_curve = self.ax_secondary.plot(
            pen=pg.mkPen(PURPLE, width=3),
            symbol="o",
            symbolSize=4,
            symbolBrush=PURPLE,
            symbolPen=PURPLE,
        )
        self.tip_y_curve = self.ax_secondary.plot(
            pen=pg.mkPen(ORANGE, width=3),
            symbol="o",
            symbolSize=4,
            symbolBrush=ORANGE,
            symbolPen=ORANGE,
        )
        self.fourier_phase_curve = self.ax_secondary.plot(
            pen=pg.mkPen(PURPLE, width=2.5),
            symbol="o",
            symbolSize=5,
            symbolBrush=PURPLE,
            symbolPen=PURPLE,
        )
        self.tip_x_curve._trace_role = "standard"
        self.tip_y_curve._trace_role = "standard"
        self.fourier_phase_curve._trace_role = "standard"
        self.cursor_line = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=pg.mkPen(MUTED, style=Qt.PenStyle.DashLine),
        )
        self.ax_secondary.addItem(self.cursor_line)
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
            self.fourier_phase_curve,
            *self.custom_curves,
        ):
            curve.setClipToView(False)
            curve.setDownsampling(auto=False)
        self.plot_settings = PlotSettingsController(
            self,
            axis_color=AXIS_COLOR,
            range_handler=self._apply_forward_plot_settings,
            dialog_title="Plot settings",
        )
        self.plot_settings.changed.connect(
            self._on_plot_settings_changed
        )
        right_layout.addWidget(self.graphics, 1)

        # Trace I/O actions sit directly below the plot.
        plot_actions = QHBoxLayout()
        plot_actions.setSpacing(4)
        self.import_trace_button = QPushButton("Import")
        self.export_trace_button = QPushButton("Export")
        self.export_plot_button = QPushButton("Save PNG")
        self.import_trace_button.setToolTip(md_latex(
            "Load a previously exported trace (JSON or NPZ) for playback and "
            "analysis",
            font_px=13,
        ))
        self.export_trace_button.setToolTip(md_latex(
            "Export the current trace as JSON or compressed NPZ", font_px=13
        ))
        self.export_plot_button.setToolTip(md_latex(
            "Save the current plot area as a PNG image", font_px=13
        ))
        for button in (
            self.import_trace_button,
            self.export_trace_button,
            self.export_plot_button,
        ):
            button.setMinimumHeight(24)
            plot_actions.addWidget(button, 1)
        right_layout.addLayout(plot_actions)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setObjectName("mainSplitter")
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(8)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([400, 1200])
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
        header.setFixedHeight(32)
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(10, 0, 10, 0)
        header_layout.setSpacing(6)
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
            for plot in (self.ax_main, self.ax_secondary):
                plot.vb.sigRangeChangedManually.connect(
                    lambda *args, p=plot: self._on_user_range_changed(
                        p, *args
                    )
                )
                plot.vb.sigResized.connect(self._on_viewbox_resized)
                # The plot's "A" button performs the application's full-trace
                # (log-aware) autofit instead of PyQtGraph's generic autoRange
                # which also emits sigRangeChangedManually and locks the view.
                plot.autoBtn.clicked.disconnect(plot.autoBtnClicked)
                plot.autoBtn.clicked.connect(
                    lambda *args, p=plot: self._autofit_plot_from_button(p)
                )
        except Exception:
            pass

    def _connect_controls(self):
        self.panel.valueChanged.connect(self._on_params_changed)
        self.mode_control.changed.connect(self._on_simulation_mode_changed)
        self.initial_control.changed.connect(self._on_initial_changed)
        self.initial_control.current_frame_requested.connect(
            self._use_current_frame_as_initial
        )
        self.simulate_button.clicked.connect(self._on_simulate_clicked)
        self.reset_button.clicked.connect(self._reset_all)
        self.play_button.clicked.connect(self._toggle_play)
        self.frame_slider.valueChanged.connect(self._on_scrub)
        self.view_mode.currentIndexChanged.connect(self._on_view_changed)
        self.output_load_button.clicked.connect(
            self._load_transformation_script
        )
        self.pca_modes.valueChanged.connect(self._on_pca_modes_changed)
        self.speed_edit.editingFinished.connect(self._apply_speed_input)
        self.speed_edit.returnPressed.connect(self._apply_speed_input)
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

    def _update_static_controls(self, *_args):
        dynamic = self.mode_control.is_dynamic()
        time_keys = ("T_min", "T_max", "N_T", "dT")
        self.panel.set_keys_visible(time_keys, dynamic)
        self.panel.set_keys_enabled(time_keys, dynamic)
        # w0 remains visible for context but is ignored by static equilibria.
        self.panel.set_row_enabled("w0", dynamic)
        self.panel.set_keys_visible(STATIC_SOLVER_OPTION_KEYS, not dynamic)
        self.panel.set_keys_enabled(STATIC_SOLVER_OPTION_KEYS, not dynamic)
        self.panel.set_keys_visible(DYNAMIC_SOLVER_OPTION_KEYS, dynamic)
        self.panel.set_keys_enabled(DYNAMIC_SOLVER_OPTION_KEYS, dynamic)

    def _solver_mode_key(self) -> str:
        return "dynamic" if self.mode_control.is_dynamic() else "static"

    def _apply_solver_choices(self, emit: bool = False):
        mode_key = self._solver_mode_key()
        if mode_key == "dynamic":
            choices = DYNAMIC_SOLVER_METHODS
            default = DEFAULT_DYNAMIC_SOLVER
            method_name = r"$\mathrm{solve\_ivp}$"
            mode_label = "dynamic ODE"
        else:
            choices = STATIC_SOLVER_METHODS
            default = DEFAULT_STATIC_SOLVER
            method_name = r"$\mathrm{optimize.root}$"
            mode_label = "static equilibrium"
        value = self._solver_methods.get(mode_key, default)
        if value not in choices:
            value = default
        self._solver_methods[mode_key] = value
        try:
            self.panel.set_choices(
                "solver_method", choices, value=value, emit=emit
            )
            options = ", ".join(f"`{choice}`" for choice in choices)
            self.panel.set_choice_tooltip(
                "solver_method",
                f"Numerical method passed to SciPy's {method_name} for "
                f"{mode_label}. Options: {options}.",
            )
        except KeyError:
            pass

    def _on_simulation_mode_changed(self, dynamic: bool):
        mode_key = "dynamic" if dynamic else "static"
        previous_key = "static" if dynamic else "dynamic"
        previous = self.panel.value("solver_method")
        previous_choices = (
            STATIC_SOLVER_METHODS
            if previous_key == "static"
            else DYNAMIC_SOLVER_METHODS
        )
        if previous in previous_choices:
            self._solver_methods[previous_key] = previous
        self._apply_solver_choices()
        self._on_params_changed()

    def _available_view_specs(self):
        specs = [
            ("Full filament", "Full filament"),
            ("Filament Tip", "Filament Tip"),
        ]
        if self.trace is not None and not self.trace.static:
            specs.append(("PCA", "PCA"))
        specs.append(("Spatial Fourier", "Spatial Fourier"))
        for key, entry in self._transform_entries.items():
            specs.append((key, entry["label"]))
        return specs

    def _available_view_modes(self):
        return [key for key, _label in self._available_view_specs()]

    def _current_view_key(self) -> str:
        data = self.view_mode.currentData()
        if isinstance(data, str) and data:
            return data
        text = self.view_mode.currentText()
        if text in VIEW_MODES:
            return text
        for key, entry in self._transform_entries.items():
            if entry["label"] == text:
                return key
        return text

    def _set_view_key(self, key: str) -> bool:
        idx = self.view_mode.findData(key)
        if idx < 0:
            idx = self.view_mode.findText(key)
        if idx < 0:
            return False
        self.view_mode.blockSignals(True)
        try:
            self.view_mode.setCurrentIndex(idx)
        finally:
            self.view_mode.blockSignals(False)
        return True

    def _sync_view_modes(self):
        """Keep the output-view selector in sync with trace/PCA and scripts.

        Returns the fallback mode if the current selection had to be removed.
        """
        specs = self._available_view_specs()
        desired_keys = [key for key, _label in specs]
        desired_items = [(label, key) for key, label in specs]
        existing_items = [
            (self.view_mode.itemText(idx), self.view_mode.itemData(idx))
            for idx in range(self.view_mode.count())
        ]
        if existing_items == desired_items:
            return None
        current = self._current_view_key()
        fallback = None
        self.view_mode.blockSignals(True)
        try:
            self.view_mode.clear()
            for label, key in desired_items:
                self.view_mode.addItem(label, key)
            if current in desired_keys:
                self.view_mode.setCurrentIndex(desired_keys.index(current))
            else:
                self.view_mode.setCurrentIndex(
                    desired_keys.index("Full filament")
                )
                if current:
                    fallback = "Full filament"
        finally:
            self.view_mode.blockSignals(False)
        return fallback

    def _update_export_actions(self):
        has_trace = self.trace is not None
        for button in (
            self.export_trace_button,
            self.export_plot_button,
        ):
            button.setEnabled(has_trace)
        self.initial_control.set_current_frame_enabled(has_trace)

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

    @staticmethod
    def _clear_curve(curve):
        """Clear a PlotDataItem and any stale scatter data it kept hidden."""
        try:
            curve.setData([], [])
        except Exception:
            pass
        scatter = getattr(curve, "scatter", None)
        if scatter is not None:
            try:
                scatter.setData([], [])
            except Exception:
                pass

    def _set_curve_data(self, curve, x, y, *, color=None, symbol=None):
        x_arr, y_arr = self._downsample_xy(x, y)
        # PlotDataItem maps values to log10 internally; zeros and negative
        # values become NaN.  Drop them here so scatter items never receive
        # an all-NaN dataset (which makes PyQtGraph warn in dataBounds) and
        # so the displayed points match the log-aware autozoom bounds.
        try:
            log_mode = curve.opts.get("logMode", [False, False])
            x_log, y_log = bool(log_mode[0]), bool(log_mode[1])
        except Exception:
            x_log = y_log = False
        if x_log or y_log:
            mask = np.ones(x_arr.shape, dtype=bool)
            if x_log:
                mask &= x_arr > 0.0
            if y_log:
                mask &= y_arr > 0.0
            x_arr = x_arr[mask]
            y_arr = y_arr[mask]
        if x_arr.size == 0:
            self._clear_curve(curve)
            return
        kwargs = {"connect": "finite", "symbol": symbol}
        if symbol is not None:
            kwargs.update(
                symbolBrush=color,
                symbolPen=color,
            )
        curve.setData(x_arr, y_arr, **kwargs)

    # --------------------------------------------------- plot settings
    def _active_plot_target_specs(self, mode: str):
        """Return ``(target_key, label)`` pairs for plots in *mode*."""
        mode = str(mode or "Full filament")
        if mode == "Full filament":
            return [(f"{mode}::main", "Filament shape")]
        if mode == "Filament Tip":
            return [
                (f"{mode}::main", "Tip trajectory"),
                (f"{mode}::secondary", "Tip coordinates"),
            ]
        if mode == "PCA":
            return [(f"{mode}::main", "PCA shape")]
        if mode == "Spatial Fourier":
            return [
                (f"{mode}::main", "Magnitude"),
                (f"{mode}::secondary", "Phase"),
            ]
        if mode in self._transform_entries:
            return [(f"{mode}::main", "Script output")]
        return [(f"{mode}::main", "Plot")]

    @staticmethod
    def _split_target_key(key: str):
        mode, sep, role = str(key).rpartition("::")
        if not sep:
            return str(key), "main"
        return mode, role or "main"

    def _mode_target_keys(self, mode: str):
        return [key for key, _label in self._active_plot_target_specs(mode)]

    def _prepare_plot_settings_for_view(self, mode: str) -> bool:
        """Register plot targets for *mode* and restore customised state."""
        specs = self._active_plot_target_specs(mode)
        for key, label in specs:
            _mode, role = self._split_target_key(key)
            plot = self.ax_main if role == "main" else self.ax_secondary
            self.plot_settings.register_target(
                key, label, plot, group=mode
            )
        for key, _label in specs:
            self.plot_settings.prepare(key)
        return self._view_is_customized(mode)

    def _view_is_customized(self, mode: str) -> bool:
        for key in self._mode_target_keys(mode):
            if self.plot_settings.state(key).customized:
                return True
        return False

    def _capture_target_range(self, key: str):
        target = self.plot_settings.target(key)
        if target is None:
            return
        state = self.plot_settings.state(key)
        try:
            xr, yr = visible_range(target.plot, state)
        except Exception:
            return
        if all(math.isfinite(v) for v in (*xr, *yr)):
            state.saved_x_range = (float(xr[0]), float(xr[1]))
            state.saved_y_range = (float(yr[0]), float(yr[1]))

    def _capture_view_ranges(self, mode: str):
        if not mode:
            return
        for key in self._mode_target_keys(mode):
            if self.plot_settings.target(key) is not None:
                self._capture_target_range(key)

    @staticmethod
    def _valid_plot_range(rng, is_log: bool):
        if rng is None:
            return None
        try:
            lo, hi = float(rng[0]), float(rng[1])
        except (TypeError, ValueError, IndexError):
            return None
        if not (math.isfinite(lo) and math.isfinite(hi)) or not lo < hi:
            return None
        if is_log and (lo <= 0.0 or hi <= 0.0):
            return None
        return to_plot_range(lo, hi, is_log)

    def _restore_forward_ranges(self, plot, state):
        """Restore saved/manual ranges without invoking a fit or autozoom."""
        vb = plot.vb
        xr = self._valid_plot_range(state.saved_x_range, state.x_log)
        yr = self._valid_plot_range(state.saved_y_range, state.y_log)
        if xr is not None and yr is not None:
            try:
                vb.disableAutoRange()
                vb.setRange(
                    xRange=xr, yRange=yr, padding=0.0,
                    update=True, disableAutoRange=True,
                )
            except Exception:
                pass
            return
        x_manual = None
        y_manual = None
        if not state.x_auto and state.x_min is not None and state.x_max is not None:
            x_manual = self._valid_plot_range(
                (state.x_min, state.x_max), state.x_log
            )
        if not state.y_auto and state.y_min is not None and state.y_max is not None:
            y_manual = self._valid_plot_range(
                (state.y_min, state.y_max), state.y_log
            )
        try:
            if x_manual is not None and y_manual is not None:
                vb.setRange(
                    xRange=x_manual, yRange=y_manual, padding=0.0,
                    update=True, disableAutoRange=True,
                )
            elif x_manual is not None:
                vb.enableAutoRange(x=False)
                vb.setRange(
                    xRange=x_manual, padding=0.0,
                    disableAutoRange=False,
                )
            elif y_manual is not None:
                vb.enableAutoRange(y=False)
                vb.setRange(
                    yRange=y_manual, padding=0.0,
                    disableAutoRange=False,
                )
        except Exception:
            pass

    def _sync_geometry_aspect(self, key: str, state):
        """Keep geometric aspect locking active only on linear shape views."""
        target = self.plot_settings.target(key)
        if target is None:
            return
        mode, role = self._split_target_key(key)
        try:
            if role != "main":
                target.plot.setAspectLocked(False)
                return
            geometry = mode in ("Full filament", "Filament Tip", "PCA")
            lock = bool(geometry) and not state.x_log and not state.y_log
            target.plot.setAspectLocked(lock, ratio=1)
        except Exception:
            pass

    def _refresh_log_sensitive_curves(self):
        """Re-apply current data after log axes drop/restore invalid points."""
        if self.trace is None:
            return
        self._refresh_tip_curves()
        self._render()

    def _apply_forward_plot_settings(
        self, key, old_state, new_state, changed_fields, reason
    ):
        target = self.plot_settings.target(key)
        if target is None:
            return
        self._sync_geometry_aspect(key, new_state)
        if reason == "prepare":
            # Tip-coordinate curves are not re-rendered by _render().
            self._refresh_tip_curves()
            if new_state.customized:
                self._restore_forward_ranges(target.plot, new_state)
            return
        if reason == "restore":
            self._restore_forward_ranges(target.plot, new_state)
            return
        if reason == "reset":
            self._fit_plot_target(key, new_state)
            if old_state.x_log != new_state.x_log or old_state.y_log != new_state.y_log:
                self._refresh_log_sensitive_curves()
            return
        x_fields = {"x_log", "x_auto", "x_min", "x_max", "y_log"}
        y_fields = {"y_log", "y_auto", "y_min", "y_max", "x_log"}
        update_x = bool(set(changed_fields) & x_fields)
        update_y = bool(set(changed_fields) & y_fields)
        if not update_x and not update_y:
            # Style-only change: keep the current trace range intact.
            return
        # Refit both axes together so log toggles and equal-aspect geometry
        # views never mix a new log range with a stale linear partner.
        self._fit_plot_target(
            key, new_state, update_x=True, update_y=True
        )
        if old_state.x_log != new_state.x_log or old_state.y_log != new_state.y_log:
            self._refresh_log_sensitive_curves()

    def _on_plot_settings_changed(
        self, key, old_state, new_state, changed_fields
    ):
        mode, _role = self._split_target_key(key)
        if mode != self._layout_mode:
            return
        customized = self._view_is_customized(mode)
        self._auto_fit_active = not customized
        self._need_autorange = False
        if customized:
            self._capture_view_ranges(mode)
        else:
            for target_key in self._mode_target_keys(mode):
                state = self.plot_settings.state(target_key)
                state.saved_x_range = None
                state.saved_y_range = None
        self._refresh_legend_samples()

    def _open_plot_settings(self, *_args):
        mode = self._current_view_key()
        keys = self._mode_target_keys(mode)
        dialog = self.plot_settings.open_dialog(self, keys)
        if dialog is not None:
            dialog.refresh()
        return dialog

    def _autofit_plot_from_button(self, plot):
        """A-button handler: full-trace log-aware fit without manual locking."""
        mode = self._layout_mode or self._current_view_key()
        role = "secondary" if plot is self.ax_secondary else "main"
        key = f"{mode}::{role}"
        target = self.plot_settings.target(key)
        if target is None or target.plot is not plot:
            return False
        state = self.plot_settings.state(key)
        old_state = replace(state)
        state.x_auto = True
        state.y_auto = True
        state.x_min = state.x_max = None
        state.y_min = state.y_max = None
        state.customized = False
        state.saved_x_range = None
        state.saved_y_range = None
        fitted = self._fit_plot_target(key, state)
        changed_fields = frozenset({
            "x_auto", "y_auto", "x_min", "x_max", "y_min", "y_max",
            "customized", "saved_x_range", "saved_y_range",
        })
        new_state = replace(state)
        self._auto_fit_active = not self._view_is_customized(mode)
        self._need_autorange = False
        self.plot_settings.changed.emit(
            key, old_state, new_state, changed_fields
        )
        dialog = self.plot_settings.dialog
        if dialog is not None and dialog.isVisible():
            dialog.refresh()
        try:
            plot.autoBtn.hide()
        except Exception:
            pass
        return fitted

    # ------------------------------------------------------- button helpers
    def _set_simulate_idle(self):
        self.simulate_button.setStyleSheet(_SIM_IDLE_STYLE)
        self.simulate_button.setText("Simulate")
        self.simulate_button.setEnabled(True)
        if self._simulate_verbose_text:
            self.simulate_button.setToolTip(md_latex(
                self._simulate_verbose_text, color=TEXT, font_px=13
            ))
        else:
            self.simulate_button.setToolTip(md_latex(
                "Run the simulation with the **current parameters**",
                font_px=13,
            ))

    def _set_simulate_running(self):
        self.simulate_button.setStyleSheet(_SIM_RUNNING_STYLE)
        self.simulate_button.setText("Stop Simulation")
        self.simulate_button.setEnabled(True)
        self.simulate_button.setToolTip(md_latex(
            "Cancel the running simulation", font_px=13
        ))

    def _clear_verbose_idle(self):
        self._simulate_verbose_text = ""
        if not self.controller.is_busy:
            self._set_simulate_idle()

    def _sync_play_button(self):
        static = self.trace is not None and self.trace.static
        if self.trace is None:
            self.play_button.setEnabled(False)
            self.play_button.setIcon(_play_icon())
            self.play_button.setToolTip(md_latex(
                "Play/pause playback (no trace loaded)", font_px=13
            ))
            return
        if static:
            self.play_button.setEnabled(False)
            self.play_button.setIcon(_play_icon())
            self.play_button.setToolTip(md_latex(
                "Static trace has a single frame", font_px=13
            ))
            return
        self.play_button.setEnabled(True)
        if self.playing:
            self.play_button.setIcon(_pause_icon())
            self.play_button.setToolTip(md_latex(
                "Pause playback", font_px=13
            ))
        else:
            self.play_button.setIcon(_play_icon())
            self.play_button.setToolTip(md_latex(
                "Play playback", font_px=13
            ))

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
        """Reset parameters/mode/solver/initial controls (keep trace/view/zoom)."""
        self.mode_control.set_dynamic(False, emit=False)
        self._solver_methods = {
            "static": DEFAULT_STATIC_SOLVER,
            "dynamic": DEFAULT_DYNAMIC_SOLVER,
        }
        self._apply_solver_choices()
        self.panel.blockSignals(True)
        try:
            self.panel.reset()
        finally:
            self.panel.blockSignals(False)
        self._apply_solver_choices()
        self._last_N = int(round(float(self.panel.value("N"))))
        self.initial_control.set_N(self._last_N, emit=False)
        self.initial_control.reset(emit=False)
        self._update_static_controls()
        self._clear_verbose_idle()
        fallback = self._sync_view_modes()
        if fallback:
            self._set_view_key(fallback)
            self._on_view_changed()
        else:
            self._sync_pca_controls()
        self._show_status("Parameters reset to defaults.", 4000)

    def _on_params_changed(self, *_args):
        mode_key = self._solver_mode_key()
        method = self.panel.value("solver_method")
        choices = (
            DYNAMIC_SOLVER_METHODS
            if mode_key == "dynamic"
            else STATIC_SOLVER_METHODS
        )
        if method in choices:
            self._solver_methods[mode_key] = method
        self._clear_verbose_idle()
        self._update_static_controls()
        fallback = self._sync_view_modes()
        if fallback:
            self._set_view_key(fallback)
            self._on_view_changed()
        try:
            current_N = int(round(float(self.panel.value("N"))))
        except (TypeError, ValueError):
            current_N = self._last_N
        if current_N != self._last_N:
            self._last_N = current_N
            self.initial_control.set_N(current_N, emit=False)
            # Displayed initial shape is deferred until the next simulation
            # finishes or a trace is imported.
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
    def _active_transform_entry(self):
        key = self._current_view_key()
        if key in self._transform_entries:
            return self._transform_entries[key]
        return None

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
        mode_key = self._solver_mode_key()
        current_method = self.panel.value("solver_method")
        solver_methods = dict(self._solver_methods)
        if current_method:
            solver_methods[mode_key] = current_method
        payload = {
            "format": "rheoflag.preset.v2",
            "params": self.panel.values(),
            "dynamic": bool(self.mode_control.is_dynamic()),
            "solver_methods": solver_methods,
            "initial_position": (
                [float(v) for v in np.asarray(x0).ravel()]
                if x0 is not None else None
            ),
        }
        initial_ref = self.initial_control.selected_persistent_script_reference()
        if initial_ref:
            payload["initial_script"] = initial_ref
        transform_entry = self._active_transform_entry()
        if transform_entry is not None and transform_entry.get("persistent"):
            payload["transformation_script"] = transform_entry["label"]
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

        params = dict(params)
        dynamic = bool(payload.get("dynamic", False))
        self.mode_control.set_dynamic(dynamic, emit=False)
        solver_methods = {
            "static": DEFAULT_STATIC_SOLVER,
            "dynamic": DEFAULT_DYNAMIC_SOLVER,
        }
        saved_methods = payload.get("solver_methods")
        if isinstance(saved_methods, dict):
            for key, choices in (
                ("static", STATIC_SOLVER_METHODS),
                ("dynamic", DYNAMIC_SOLVER_METHODS),
            ):
                value = saved_methods.get(key)
                if value in choices:
                    solver_methods[key] = value
        saved_current = params.pop("solver_method", None)
        mode_key = "dynamic" if dynamic else "static"
        choices = (
            DYNAMIC_SOLVER_METHODS
            if dynamic
            else STATIC_SOLVER_METHODS
        )
        if saved_current in choices:
            solver_methods[mode_key] = saved_current
        self._solver_methods = solver_methods

        self.panel.set_values(params, emit=False)
        self._apply_solver_choices()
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
        initial_ref = payload.get("initial_script")
        if initial_ref:
            self.initial_control.load_saved_script(initial_ref)
        transform_key = None
        transform_ref = payload.get("transformation_script")
        if transform_ref:
            transform_key = self._ensure_transform_entry_for_reference(
                transform_ref
            )
        self._update_static_controls()
        self._on_params_changed()
        if transform_key is not None:
            self._sync_view_modes()
            self._set_view_key(transform_key)
            self._on_view_changed()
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
        dynamic = bool(self.mode_control.is_dynamic())
        params["dynamic"] = dynamic
        mode_key = "dynamic" if dynamic else "static"
        method = params.get("solver_method") or self._solver_methods.get(mode_key)
        params["solver_method"] = method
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
        self._simulate_verbose_text = ""
        self._set_simulate_running()
        self._show_status(
            f"Simulating request #{seq}...  (previous result kept on screen)"
        )

    def _on_cancelled(self, seq):
        self._simulate_verbose_text = ""
        self._set_simulate_idle()
        self._show_status(
            f"Simulation #{seq} **cancelled** — previous result kept on screen.",
            5000,
        )

    def _on_failed(self, seq, message):
        self._simulate_verbose_text = ""
        self._set_simulate_idle()
        last_line = message.strip().splitlines()[-1] if message.strip() else "unknown error"
        safe_line = last_line.replace("`", "'")
        self._show_status(
            f"Simulation #{seq} **failed:** `{safe_line}`", 0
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
        old_mode = self._layout_mode
        if old_mode:
            self._capture_view_ranges(old_mode)
        self.trace = trace
        self.tip = tip_data(trace)
        self.pca = None
        self._pca_error = None
        self.fourier = spatial_fourier(trace.nodes)
        self._displayed_initial_x0 = self._initial_x0_from_trace(trace)
        self.frame = 0
        self.frame_max = max(0, trace.nodes.shape[0] - 1)
        self._need_autorange = False
        self._auto_fit_active = False
        self._play_accumulator = 0.0
        self._last_play_time = None
        self._trace_dense = trace.time.shape[0] > 300
        self._transform_results.clear()
        self.custom_result = None
        self.custom_error = None
        self._custom_curves_key = None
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
        fallback = self._sync_view_modes()
        if fallback:
            self._set_view_key(fallback)
        mode = self._current_view_key()
        if mode == "PCA":
            self._ensure_pca()
        else:
            self.pca_modes.blockSignals(True)
            self.pca_modes.setRange(0, 0)
            self.pca_modes.setValue(0)
            self.pca_modes.blockSignals(False)
            self._sync_pca_controls()
        self._apply_view_layout(mode, force=True)
        customized = self._prepare_plot_settings_for_view(mode)
        self._need_autorange = not customized
        self._auto_fit_active = not customized
        self._update_export_actions()
        self._render()

    def _refresh_tip_curves(self):
        if self.trace is None or self.tip is None:
            self._clear_curve(self.tip_x_curve)
            self._clear_curve(self.tip_y_curve)
            return
        symbol = None if self._trace_dense else "o"
        self._set_curve_data(
            self.tip_x_curve, self.trace.time, self.tip["tip_xy"][:, 0],
            color=PURPLE, symbol=symbol,
        )
        self._set_curve_data(
            self.tip_y_curve, self.trace.time, self.tip["tip_xy"][:, 1],
            color=ORANGE, symbol=symbol,
        )

    def _ensure_pca(self):
        """Fit PCA lazily with all available modes when the PCA view needs it."""
        if self.trace is None or self.trace.static:
            self.pca = None
            self._pca_error = None
            self.pca_modes.blockSignals(True)
            self.pca_modes.setRange(0, 0)
            self.pca_modes.setValue(0)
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
            available = int(self.pca["n_modes_available"])
            self.pca_modes.blockSignals(True)
            self.pca_modes.setRange(0, max(0, available))
            if (
                self.pca_modes.value() < 0
                or self.pca_modes.value() > available
            ):
                self.pca_modes.setValue(0)
            self.pca_modes.blockSignals(False)
        else:
            self.pca_modes.blockSignals(True)
            self.pca_modes.setRange(0, 0)
            self.pca_modes.setValue(0)
            self.pca_modes.blockSignals(False)
        self._sync_pca_controls()
        return self.pca

    def _sync_pca_controls(self):
        is_pca = (
            self._current_view_key() == "PCA"
            and self.trace is not None
            and not self.trace.static
        )
        self.pca_controls.setVisible(is_pca)
        self.pca_modes.setEnabled(is_pca and self.pca is not None)

    # ---------------------------------------------------- loaded scripts
    def _discover_transform_scripts(self):
        for item in discover_saved_scripts("transformations"):
            path_text = str(Path(item["path"]).expanduser().resolve())
            key = f"saved:{path_text}"
            if key not in self._transform_entries:
                self._transform_entries[key] = {
                    "key": key,
                    "label": item["name"],
                    "path": path_text,
                    "persistent": True,
                    "warning": None,
                }

    def _register_transform_entry(
        self, path, label, persistent: bool, warning=None
    ):
        path_text = str(Path(path).expanduser().resolve())
        for key, entry in self._transform_entries.items():
            try:
                same_path = (
                    str(Path(entry["path"]).expanduser().resolve()) == path_text
                )
            except OSError:
                same_path = entry["path"] == path_text
            if same_path:
                entry["label"] = str(label)
                entry["path"] = path_text
                entry["persistent"] = bool(
                    persistent or entry.get("persistent")
                )
                entry["warning"] = warning
                return key
        if persistent:
            key = f"saved:{path_text}"
        else:
            self._transform_session_counter += 1
            key = f"session:{self._transform_session_counter}"
        self._transform_entries[key] = {
            "key": key,
            "label": str(label),
            "path": path_text,
            "persistent": bool(persistent),
            "warning": warning,
        }
        return key

    def _ensure_transform_entry_for_reference(self, reference):
        resolved = resolve_saved_script("transformations", reference)
        if resolved is None:
            return None
        path_text = str(Path(resolved).expanduser().resolve())
        for key, entry in self._transform_entries.items():
            try:
                if str(Path(entry["path"]).expanduser().resolve()) == path_text:
                    return key
            except OSError:
                continue
        meta = read_static_metadata(path_text)
        label = meta.get("name") or "Local Script"
        return self._register_transform_entry(
            path_text, label, persistent=True, warning=None
        )

    def _store_transform_script(self, source_path: str, metadata: dict):
        """Return ``(target_path, label, persistent, warning)`` for a load."""
        source = Path(source_path).expanduser().resolve()
        raw_name = metadata.get("name")
        name = raw_name.strip() if isinstance(raw_name, str) else ""
        save = metadata.get("save") is True
        label = name if name else "Local Script"
        warning = None

        if not save:
            return str(source), label, False, None

        if not name:
            warning = (
                "`SCRIPT_SAVE = True` requires a non-empty `SCRIPT_NAME`; "
                "loaded as **Local Script** for this session only."
            )
            return str(source), "Local Script", False, warning

        destination = destination_for_script("transformations", name)
        try:
            same_path = (
                destination.exists()
                and destination.resolve() == source
            )
        except OSError:
            same_path = False
        if same_path:
            return str(destination), label, True, None

        overwrite = False
        if destination.exists():
            try:
                same_content = (
                    destination.read_bytes() == source.read_bytes()
                )
            except OSError:
                same_content = False
            if same_content:
                return str(destination), label, True, None
            answer = QMessageBox.question(
                self,
                "Replace saved transformation script",
                (
                    f"A saved transformation script named '{name}' already "
                    f"exists at:\n{destination}\n\nReplace it?"
                ),
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                warning = (
                    f"Existing saved script `{name}` was kept; this copy was "
                    "loaded for the session only."
                )
                return str(source), label, False, warning
            overwrite = True

        try:
            target = copy_script_to_project(
                source, "transformations", name, overwrite=overwrite
            )
        except Exception as exc:
            raise RuntimeError(
                f"Could not save script into the project: {exc}"
            ) from exc
        return str(target), label, True, None

    def _load_transformation_script(self):
        start_dir = str(Path(default_script_path()).parent)
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Select transformation script",
            start_dir,
            "Python files (*.py);;All files (*)",
        )
        if filename:
            self._load_transformation_file(filename)

    def _load_transformation_file(self, filename: str):
        try:
            result, metadata = run_compression_isolated_with_metadata(
                filename, self.trace
            )
        except Exception as exc:
            error_text = f"{type(exc).__name__}: {exc}".replace("`", "'")
            self._show_status(
                f"Transformation script error: {error_text[:300]}", 8000
            )
            return None

        try:
            target, label, persistent, warning = self._store_transform_script(
                filename, metadata
            )
        except Exception as exc:
            error_text = f"{type(exc).__name__}: {exc}".replace("`", "'")
            self._show_status(
                f"Transformation script error: {error_text[:300]}", 8000
            )
            return None

        key = self._register_transform_entry(
            target, label, persistent=persistent, warning=warning
        )
        if self.trace is not None:
            self._transform_results[key] = {
                "trace_id": id(self.trace),
                "result": result,
                "error": None,
            }
        self._sync_view_modes()
        self._set_view_key(key)
        self._on_view_changed()
        if warning:
            self._show_status(
                f"Transformation script loaded: **{label}**. **Warning:** "
                f"{warning}",
                8000,
            )
        elif result is not None:
            self._show_status(
                f"Transformation script loaded: **{label}** "
                f"({len(result['series'])} series).",
                5000,
            )
        else:
            self._show_status(
                f"Transformation script loaded: **{label}** "
                "(no trace loaded yet).",
                5000,
            )
        return key

    def _evaluate_transform_entry(self, key: str, announce: bool = False):
        entry = self._transform_entries.get(key)
        if entry is None:
            return None
        if self.trace is None:
            payload = {"trace_id": None, "result": None, "error": None}
            self._transform_results[key] = payload
            return payload
        cached = self._transform_results.get(key)
        if cached is not None and cached.get("trace_id") == id(self.trace):
            return cached
        try:
            result = run_compression_isolated(entry["path"], self.trace)
            payload = {
                "trace_id": id(self.trace),
                "result": result,
                "error": None,
            }
        except Exception as exc:
            payload = {
                "trace_id": id(self.trace),
                "result": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
        self._transform_results[key] = payload
        if announce and payload["error"]:
            error_text = str(payload["error"]).replace("`", "'")
            self._show_status(
                f"Transformation script error: {error_text[:300]}", 6000
            )
        return payload

    def _populate_custom_curves(self, result, mode: str):
        cache_key = (mode, id(result) if result is not None else None)
        if cache_key == self._custom_curves_key:
            return
        self._custom_curves_key = cache_key
        for curve in self.custom_curves:
            curve.setData([], [])
        if result is None:
            return
        for idx, series in enumerate(result["series"][: len(self.custom_curves)]):
            curve = self.custom_curves[idx]
            color = series.get("color", PALETTE[idx % len(PALETTE)])
            state = self.plot_settings.state(f"{mode}::main")
            curve.setPen(pg.mkPen(
                color, width=trace_line_width(state, "standard")
            ))
            x_arr, y_arr = self._downsample_xy(series["x"], series["y"])
            curve.setData(x_arr, y_arr, connect="finite")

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

    def _on_view_changed(self, *_args):
        old_mode = self._layout_mode
        mode = self._current_view_key()
        if mode == "PCA" and (
            self.trace is None
            or self.trace.static
            or "PCA" not in self._available_view_modes()
        ):
            fallback = self._sync_view_modes()
            if fallback:
                self._set_view_key(fallback)
        mode = self._current_view_key()
        if old_mode and old_mode != mode:
            self._capture_view_ranges(old_mode)
        if mode == "PCA":
            self._ensure_pca()
        else:
            self._sync_pca_controls()
        self._apply_view_layout(mode, force=True)
        customized = self._prepare_plot_settings_for_view(mode)
        self._need_autorange = not customized
        self._auto_fit_active = not customized
        self._render()

    def _on_pca_modes_changed(self, *_args):
        if self._current_view_key() == "PCA":
            self._apply_view_layout("PCA", force=True)
        mode = self._current_view_key()
        customized = self._prepare_plot_settings_for_view(mode)
        self._need_autorange = not customized
        self._auto_fit_active = not customized
        self._render()

    # -------------------------------------------------------------- views
    def _set_secondary_plot_visible(self, visible: bool):
        self.ax_secondary.setVisible(bool(visible))
        layout = self.graphics.ci.layout
        try:
            if visible:
                layout.setRowMaximumHeight(1, 16777215)
                layout.setRowStretchFactor(0, 1)
                layout.setRowStretchFactor(1, 1)
            else:
                layout.setRowMaximumHeight(1, 0)
                layout.setRowStretchFactor(0, 1)
                layout.setRowStretchFactor(1, 0)
        except Exception:
            pass

    def _set_phase_ticks(self, active: bool):
        axis = self.ax_secondary.getAxis("left")
        if not active:
            axis.setTicks(None)
            return
        pi = math.pi
        axis.setTicks([
            [
                (-pi, "-π"),
                (-pi / 2.0, "-π/2"),
                (0.0, "0"),
                (pi / 2.0, "π/2"),
                (pi, "π"),
            ]
        ])

    def _apply_view_layout(self, mode: str, force: bool = False):
        """Show only the active output view; secondary plots where needed."""
        available = self._available_view_modes()
        if mode not in available:
            mode = "Full filament"
        if self._current_view_key() != mode:
            self._set_view_key(mode)
        if not force and self._layout_mode == mode:
            self._sync_pca_controls()
            return
        self._layout_mode = mode

        is_script = mode in self._transform_entries
        self.custom_result = None
        self.custom_error = None
        if is_script:
            payload = self._evaluate_transform_entry(mode)
            if payload is not None:
                self.custom_result = payload.get("result")
                self.custom_error = payload.get("error")
            self._populate_custom_curves(self.custom_result, mode)
        else:
            self._custom_curves_key = None
            for curve in self.custom_curves:
                curve.setData([], [])

        show_filament = mode in ("Full filament", "PCA")
        show_initial = mode == "Full filament"
        show_tip = mode == "Filament Tip"
        show_fourier = mode == "Spatial Fourier"
        show_secondary = show_tip or show_fourier

        self._set_secondary_plot_visible(show_secondary)
        self._set_phase_ticks(show_fourier)

        self.initial_curve.setVisible(show_initial)
        self.filament_curve.setVisible(show_filament)
        self.tip_trail.setVisible(show_tip)
        # The red tip marker belongs to the tip-trajectory and PCA views;
        # the full-filament view uses the same blue node circle for every node.
        self.tip_marker.setVisible(mode in ("Filament Tip", "PCA"))
        self.tip_x_curve.setVisible(show_tip)
        self.tip_y_curve.setVisible(show_tip)
        self.fourier_curve.setVisible(show_fourier)
        self.fourier_phase_curve.setVisible(show_fourier)

        n_custom = 0
        if self.custom_result is not None:
            n_custom = min(
                len(self.custom_result.get("series", [])),
                len(self.custom_curves),
            )
        for idx, curve in enumerate(self.custom_curves):
            curve.setVisible(is_script and idx < n_custom)

        self.cursor_line.setVisible(False)

        # Equal-aspect geometry views; other views are ordinary x/y plots.
        geometry = mode in ("Full filament", "Filament Tip", "PCA")
        self.ax_main.setAspectLocked(geometry, ratio=1)
        self.ax_secondary.setAspectLocked(False)

        self._set_plot_title(self.ax_secondary, "")
        self._set_axis_label(self.ax_secondary, "bottom", "")
        self._set_axis_label(self.ax_secondary, "left", "")

        if mode == "Full filament":
            self._set_axis_label(self.ax_main, "bottom", r"$x$")
            self._set_axis_label(self.ax_main, "left", r"$y$")
        elif mode == "Filament Tip":
            self._set_axis_label(self.ax_main, "bottom", r"$x$")
            self._set_axis_label(self.ax_main, "left", r"$y$")
            self._set_axis_label(self.ax_secondary, "bottom", r"$t$")
            self._set_axis_label(self.ax_secondary, "left", "tip $x$, $y$")
            self._set_plot_title(self.ax_secondary, "**Tip coordinates**", 14)
        elif mode == "PCA":
            self._set_axis_label(self.ax_main, "bottom", r"$x$")
            self._set_axis_label(self.ax_main, "left", r"$y$")
        elif mode == "Spatial Fourier":
            self._set_axis_label(self.ax_main, "bottom", "mode $k$")
            self._set_axis_label(self.ax_main, "left", r"$|\hat{z}_k|$")
            self._set_axis_label(self.ax_secondary, "bottom", "mode $k$")
            self._set_axis_label(
                self.ax_secondary, "left", r"$\arg(\hat{z}_k)$"
            )
            self._set_plot_title(
                self.ax_secondary, r"**Phase** $\arg(\hat{z}_k)$", 14
            )
        else:  # Loaded transformation script: labels supplied in _render.
            self._set_axis_label(self.ax_main, "bottom", "")
            self._set_axis_label(self.ax_main, "left", "")

        # Rebuild both legends for the active view only.
        self.main_legend.clear()
        self.secondary_legend.clear()
        main_entries = []
        secondary_entries = []
        if mode == "Full filament":
            main_entries = [
                (self.initial_curve, self._legend_label("Initial shape")),
                (self.filament_curve, self._legend_label("Filament")),
            ]
        elif mode == "Filament Tip":
            main_entries = [
                (self.tip_trail, self._legend_label("Tip path")),
                (self.tip_marker, self._legend_label("Current tip")),
            ]
            secondary_entries = [
                (self.tip_x_curve, self._legend_label(r"tip $x(t)$")),
                (self.tip_y_curve, self._legend_label(r"tip $y(t)$")),
            ]
        elif mode == "PCA":
            label = "Equilibrium shape"
            if (
                self.trace is not None
                and not self.trace.static
                and self.pca is not None
            ):
                mode_number = int(self.pca_modes.value())
                if mode_number <= 0:
                    label = "Mean shape"
                else:
                    label = f"Pure PC{mode_number}"
            main_entries = [
                (self.filament_curve, self._legend_label(label)),
            ]
        elif mode == "Spatial Fourier":
            main_entries = [
                (self.fourier_curve, self._legend_label(r"$|\hat{z}_k|$")),
            ]
            secondary_entries = [
                (
                    self.fourier_phase_curve,
                    self._legend_label(r"$\arg(\hat{z}_k)$"),
                ),
            ]
        elif is_script and self.custom_result is not None:
            for idx, series in enumerate(
                self.custom_result.get("series", [])[: len(self.custom_curves)]
            ):
                main_entries.append((
                    self.custom_curves[idx],
                    self._legend_label(str(series.get("label", ""))),
                ))
        for item, name in main_entries:
            try:
                self.main_legend.addItem(_TraceLegendSample(item), name)
            except Exception:
                pass
        for item, name in secondary_entries:
            try:
                self.secondary_legend.addItem(_TraceLegendSample(item), name)
            except Exception:
                pass
        self.main_legend.setVisible(bool(main_entries))
        self.secondary_legend.setVisible(bool(secondary_entries))
        self._refresh_legend_samples()

        self._sync_pca_controls()

    def _on_user_range_changed(self, plot=None, *_args):
        """Manual pan/zoom locks the view and disables autozoom for it."""
        mode = self._layout_mode or self._current_view_key()
        role = None
        if plot is self.ax_main:
            role = "main"
        elif plot is self.ax_secondary:
            role = "secondary"
        if role is None:
            # Backwards-compatible fallback for direct calls.
            role = "main"
            plot = self.ax_main
        key = f"{mode}::{role}"
        target = self.plot_settings.target(key)
        if target is None:
            self._auto_fit_active = False
            self._need_autorange = False
            return
        state = self.plot_settings.state(key)
        try:
            xr, yr = visible_range(target.plot, state)
        except Exception:
            xr = yr = None
        if xr is not None and yr is not None:
            state.x_auto = False
            state.y_auto = False
            state.x_min, state.x_max = float(xr[0]), float(xr[1])
            state.y_min, state.y_max = float(yr[0]), float(yr[1])
            state.saved_x_range = (float(xr[0]), float(xr[1]))
            state.saved_y_range = (float(yr[0]), float(yr[1]))
            state.customized = True
        self._capture_view_ranges(mode)
        self._auto_fit_active = False
        self._need_autorange = False
        dialog = self.plot_settings.dialog
        if dialog is not None and dialog.isVisible():
            dialog.refresh()

    def _on_viewbox_resized(self, *_args):
        """Keep auto-fit centered when the viewport size changes.

        Only runs while auto-fit is still active; a user pan/zoom, changed
        plot settings or customised view must not be overridden by a resize.
        """
        if not self._auto_fit_active or self.trace is None:
            return
        if self._view_is_customized(self._current_view_key()):
            return
        if not self.ax_main.isVisible():
            return
        try:
            self._fit_view()
        except Exception:
            pass

    @staticmethod
    def _bounds_from_series(series, log_x: bool = False,
                            log_y: bool = False):
        """Return (x_lo, x_hi, y_lo, y_hi) for finite raw xy arrays."""
        return shared_series_bounds(
            series, log_x=log_x, log_y=log_y
        )

    @classmethod
    def _data_bounds(cls, items, log_x: bool = False,
                     log_y: bool = False):
        return shared_data_bounds(items, log_x=log_x, log_y=log_y)

    def _full_view_bounds(self, mode: str, log_x: bool = False,
                          log_y: bool = False):
        """Bounds for every visible plot from the whole trace, not one frame."""
        trace = self.trace
        if trace is None:
            return None, None
        nodes = np.asarray(trace.nodes, dtype=float)
        b = lambda series: self._bounds_from_series(
            series, log_x=log_x, log_y=log_y
        )
        if mode == "Full filament":
            points = nodes.reshape(-1, 2)
            series = [(points[:, 0], points[:, 1])]
            if self._displayed_initial_x0 is not None:
                try:
                    n_nodes = int(nodes.shape[1] - 1)
                    init_nodes = x0_to_nodes(self._displayed_initial_x0, n_nodes)
                    series.append((init_nodes[:, 0], init_nodes[:, 1]))
                except Exception:
                    pass
            return b(series), None

        if mode == "Filament Tip":
            if self.tip is None:
                return None, None
            tip_xy = np.asarray(self.tip["tip_xy"], dtype=float)
            if tip_xy.ndim != 2 or tip_xy.shape[0] == 0:
                return None, None
            main = b([(tip_xy[:, 0], tip_xy[:, 1])])
            time_arr = np.asarray(trace.time, dtype=float).ravel()
            secondary = b([
                (time_arr, tip_xy[:, 0]),
                (time_arr, tip_xy[:, 1]),
            ])
            return main, secondary

        if mode == "PCA":
            main = None
            if self.pca is not None and not trace.static:
                available = int(self.pca.get("n_modes_available", 0))
                mode_number = int(self.pca_modes.value())
                mode_number = min(max(0, mode_number), available)
                if mode_number == 0:
                    shape = np.asarray(self.pca["mean"], dtype=float)
                    if shape.ndim == 2 and shape.shape[0] > 0:
                        main = b([(shape[:, 0], shape[:, 1])])
                else:
                    j = mode_number - 1
                    modes = np.asarray(self.pca["modes"], dtype=float)
                    scores = np.asarray(self.pca["scores"], dtype=float)
                    if (
                        modes.ndim == 3
                        and 0 <= j < modes.shape[0]
                        and scores.ndim == 2
                        and j < scores.shape[1]
                    ):
                        score_col = scores[:, j]
                        finite = score_col[np.isfinite(score_col)]
                        if finite.size:
                            s_lo = float(finite.min())
                            s_hi = float(finite.max())
                            shape = modes[j]
                            # The mode shape is linear in its score, so the
                            # bounding box over all frames occurs at the two
                            # score extrema.
                            endpoints = np.stack(
                                [s_lo * shape, s_hi * shape], axis=0
                            )
                            points = endpoints.reshape(-1, 2)
                            main = b([(points[:, 0], points[:, 1])])
            if main is None:
                points = nodes.reshape(-1, 2)
                main = b([(points[:, 0], points[:, 1])])
            return main, None

        if mode == "Spatial Fourier":
            if self.fourier is None:
                return None, None
            modes = np.asarray(self.fourier["modes"], dtype=float).ravel()
            amplitudes = np.asarray(
                self.fourier["amplitudes"], dtype=float
            )
            phases = np.asarray(self.fourier["phases"], dtype=float)
            if modes.size == 0:
                return None, None
            frames = max(1, int(amplitudes.shape[0])) if amplitudes.ndim >= 2 else 1
            mode_grid = np.tile(modes, frames)
            amp_flat = amplitudes.ravel()
            main = b([(mode_grid, amp_flat)])
            phase_frames = max(1, int(phases.shape[0])) if phases.ndim >= 2 else 1
            phase_grid = np.tile(modes, phase_frames)
            secondary = b([(phase_grid, phases.ravel())])
            return main, secondary

        if mode in self._transform_entries:
            items = [
                curve for curve in self.custom_curves
                if curve.isVisible()
            ]
            return self._data_bounds(
                items, log_x=log_x, log_y=log_y
            ), None
        return None, None

    @staticmethod
    def _padded_range(lo: float, hi: float, is_log: bool = False):
        """Pad raw data bounds; logarithmic padding stays in log space."""
        return shared_padded_range(lo, hi, is_log=is_log)

    def _fit_plot_target(self, key: str, state,
                         update_x: bool = True,
                         update_y: bool = True) -> bool:
        """Fit one plot target, respecting manual limits and log scales."""
        target = self.plot_settings.target(key)
        if target is None:
            return False
        mode, role = self._split_target_key(key)
        plot = target.plot
        vb = plot.vb
        self._sync_geometry_aspect(key, state)
        # Equal-aspect expansion is only meaningful in linear data units.
        # Log axes use different coordinate scales, so enforcing pixel
        # aspect there would stretch one axis over many decades.
        geometry = (
            role == "main"
            and mode in ("Full filament", "Filament Tip", "PCA")
            and not state.x_log
            and not state.y_log
        )
        fixed_y = None
        if (
            mode == "Spatial Fourier"
            and role == "secondary"
            and not state.y_log
        ):
            fixed_y = (-math.pi, math.pi)

        main_bounds, secondary_bounds = self._full_view_bounds(
            mode, log_x=bool(state.x_log), log_y=bool(state.y_log)
        )
        bounds = main_bounds if role == "main" else secondary_bounds
        fallback_unit = role == "main" or mode == "Spatial Fourier"

        has_bounds = bounds is not None
        if has_bounds:
            x_lo, x_hi, y_lo, y_hi = bounds
        elif fallback_unit:
            x_lo = x_hi = y_lo = y_hi = 0.0
        else:
            # No data for this secondary plot; keep whatever is visible.
            update_x = update_y = False
            x_lo = x_hi = y_lo = y_hi = 0.0
        if not update_x and not update_y:
            return False

        try:
            current = vb.viewRange()
            cur_x = (float(current[0][0]), float(current[0][1]))
            cur_y = (float(current[1][0]), float(current[1][1]))
        except Exception:
            cur_x = cur_y = (0.0, 1.0)

        # X range in plot coordinates.
        xr = cur_x
        if update_x:
            if not state.x_auto and state.x_min is not None and state.x_max is not None:
                xr = to_plot_range(
                    float(state.x_min), float(state.x_max), bool(state.x_log)
                )
            elif has_bounds:
                xr = self._padded_range(
                    x_lo, x_hi, is_log=bool(state.x_log)
                )
            elif fallback_unit:
                xr = fallback_plot_range()

        # Y range in plot coordinates.
        yr = cur_y
        if update_y:
            if not state.y_auto and state.y_min is not None and state.y_max is not None:
                yr = to_plot_range(
                    float(state.y_min), float(state.y_max), bool(state.y_log)
                )
            elif has_bounds and fixed_y is not None:
                yr = (float(fixed_y[0]), float(fixed_y[1]))
            elif has_bounds:
                yr = self._padded_range(
                    y_lo, y_hi, is_log=bool(state.y_log)
                )
            elif fallback_unit:
                yr = fallback_plot_range()

        # Equal-aspect geometry views: expand the shorter dimension so the
        # shape is not distorted.  Only adjust free/automatic dimensions.
        if geometry and update_x and update_y:
            x_locked = (
                not state.x_auto and state.x_min is not None
                and state.x_max is not None
            )
            y_locked = (
                not state.y_auto and state.y_min is not None
                and state.y_max is not None
            )
            try:
                vw = float(vb.width())
                vh = float(vb.height())
            except Exception:
                vw = vh = 0.0
            x_span = xr[1] - xr[0]
            y_span = yr[1] - yr[0]
            if vw > 1.0 and vh > 1.0 and x_span > 0.0 and y_span > 0.0:
                px_aspect = vw / vh
                cx = 0.5 * (xr[0] + xr[1])
                cy = 0.5 * (yr[0] + yr[1])
                if x_span / y_span < px_aspect:
                    new_x = y_span * px_aspect
                    if not x_locked:
                        xr = (cx - 0.5 * new_x, cx + 0.5 * new_x)
                    elif not y_locked:
                        new_y = x_span / px_aspect
                        yr = (cy - 0.5 * new_y, cy + 0.5 * new_y)
                elif x_span / y_span > px_aspect:
                    new_y = x_span / px_aspect
                    if not y_locked:
                        yr = (cy - 0.5 * new_y, cy + 0.5 * new_y)
                    elif not x_locked:
                        new_x = y_span * px_aspect
                        xr = (cx - 0.5 * new_x, cx + 0.5 * new_x)

        if not (all(math.isfinite(v) for v in (*xr, *yr))
                and xr[0] < xr[1] and yr[0] < yr[1]):
            return False
        try:
            vb.disableAutoRange()
            vb.setRange(
                xRange=xr,
                yRange=yr,
                padding=0.0,
                update=True,
                disableAutoRange=True,
            )
        except Exception:
            return False
        # View-range changes make PlotDataItems re-map their data; under log
        # mode non-positive values can briefly become an all-NaN scatter
        # dataset before the curves are refreshed below.
        prune_all_nan_scatters(plot)

        # Remember the actually visible data-unit ranges (after any equal-
        # aspect expansion) only for customised views.  Automatic/reset fits
        # must not masquerade as saved custom ranges (for example when a
        # resize or A-button refit immediately follows the click).
        if state.customized:
            try:
                actual_xr, actual_yr = visible_range(plot, state)
                if all(math.isfinite(v) for v in (*actual_xr, *actual_yr)):
                    state.saved_x_range = (
                        float(actual_xr[0]), float(actual_xr[1])
                    )
                    state.saved_y_range = (
                        float(actual_yr[0]), float(actual_yr[1])
                    )
            except Exception:
                try:
                    state.saved_x_range = (
                        (10.0 ** xr[0], 10.0 ** xr[1])
                        if state.x_log else (float(xr[0]), float(xr[1]))
                    )
                    state.saved_y_range = (
                        (10.0 ** yr[0], 10.0 ** yr[1])
                        if state.y_log else (float(yr[0]), float(yr[1]))
                    )
                except Exception:
                    pass
        else:
            state.saved_x_range = None
            state.saved_y_range = None
        return True

    def _fit_bounds_to_viewbox(
        self, vb, bounds, *, geometry: bool = False, fixed_y=None,
        fallback_unit: bool = False,
    ) -> bool:
        """Legacy linear-range fit helper kept for callers/tests."""
        if bounds is None:
            if not fallback_unit:
                return False
            x_lo, x_hi, y_lo, y_hi = -1.0, 1.0, -1.0, 1.0
        else:
            x_lo, x_hi, y_lo, y_hi = bounds
        xr = self._padded_range(x_lo, x_hi)
        if fixed_y is None:
            yr = self._padded_range(y_lo, y_hi)
        else:
            yr = (float(fixed_y[0]), float(fixed_y[1]))
        if geometry:
            vw = float(vb.width())
            vh = float(vb.height())
            if vw > 1.0 and vh > 1.0:
                px_aspect = vw / vh
                x_span = xr[1] - xr[0]
                y_span = yr[1] - yr[0]
                if y_span <= 0.0:
                    y_span = 1.0
                cx = 0.5 * (xr[0] + xr[1])
                cy = 0.5 * (yr[0] + yr[1])
                if x_span / y_span < px_aspect:
                    x_span = y_span * px_aspect
                elif x_span / y_span > px_aspect:
                    y_span = x_span / px_aspect
                xr = (cx - 0.5 * x_span, cx + 0.5 * x_span)
                yr = (cy - 0.5 * y_span, cy + 0.5 * y_span)
        try:
            vb.disableAutoRange()
            vb.setRange(
                xRange=xr,
                yRange=yr,
                padding=0.0,
                update=True,
                disableAutoRange=True,
            )
        except Exception:
            return False
        return True

    def _fit_items_to_viewbox(
        self, vb, items, *, geometry: bool = False, fixed_y=None,
        fallback_unit: bool = False,
    ) -> bool:
        return self._fit_bounds_to_viewbox(
            vb,
            self._data_bounds(items),
            geometry=geometry,
            fixed_y=fixed_y,
            fallback_unit=fallback_unit,
        )

    def _fit_view(self):
        """Fit every visible plot to the whole trace (or full script output)."""
        try:
            mode = self._current_view_key()
            for key, _label in self._active_plot_target_specs(mode):
                target = self.plot_settings.target(key)
                if target is None:
                    continue
                state = self.plot_settings.state(key)
                if state.customized:
                    # Customised views never autozoom.  Explicit reset calls
                    # _fit_plot_target directly after clearing customized.
                    continue
                if key.endswith("::secondary") and not self.ax_secondary.isVisible():
                    continue
                self._fit_plot_target(key, state)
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

        def _param(key, default=0.0):
            raw = trace_params.get(key)
            try:
                val = float(raw)
            except (TypeError, ValueError):
                return float(default)
            return val if math.isfinite(val) else float(default)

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

    def _refresh_legend_samples(self):
        """Repaint legend swatches after trace data or styling changes."""
        for legend in (self.main_legend, self.secondary_legend):
            for sample, _label in getattr(legend, "items", []):
                try:
                    sample.update()
                except Exception:
                    pass

    # ------------------------------------------------------------ rendering
    def _render(self):
        mode = self._current_view_key()
        self._apply_view_layout(mode)
        mode = self._current_view_key()

        if self.trace is None:
            if mode in self._transform_entries:
                entry = self._transform_entries[mode]
                if self.custom_error:
                    self._set_axis_label(self.ax_main, "bottom", r"$t$")
                    self._set_axis_label(self.ax_main, "left", "value")
                    error_text = str(self.custom_error).replace("`", "'")
                    self._set_plot_title(
                        self.ax_main,
                        f"**{entry['label']} error:** `{error_text}`",
                        14,
                    )
                else:
                    self._set_axis_label(self.ax_main, "bottom", r"$t$")
                    self._set_axis_label(self.ax_main, "left", "value")
                    self._set_plot_title(
                        self.ax_main,
                        f"**{entry['label']}** — run a simulation or import "
                        "a trace first",
                        14,
                    )
            return

        trace = self.trace
        frame = min(max(self.frame, 0), self.frame_max)
        time_value = float(trace.time[frame])

        if mode == "Full filament":
            nodes = trace.nodes[frame]
            self._set_curve_data(
                self.filament_curve, nodes[:, 0], nodes[:, 1],
                color=ORANGE, symbol="o",
            )
            self.tip_marker.setData([], [])
            self._set_plot_title(
                self.ax_main,
                "**Equilibrium shape**" if trace.static else "**Filament shape**",
            )
        elif mode == "Filament Tip":
            path = self.tip["tip_xy"]
            if trace.static:
                self.tip_trail.setData([], [])
            else:
                self._set_curve_data(
                    self.tip_trail, path[:, 0], path[:, 1],
                    color=PURPLE,
                    symbol="o" if not self._trace_dense else None,
                )
            self.tip_marker.setData(
                [path[frame, 0]],
                [path[frame, 1]],
            )
            suffix = " (static run)" if trace.static else ""
            self._set_plot_title(
                self.ax_main,
                "**Filament Tip**" + suffix,
            )
        elif mode == "PCA":
            if self.pca is not None and not trace.static:
                available = int(self.pca["n_modes_available"])
                mode_number = int(self.pca_modes.value())
                mode_number = min(max(0, mode_number), available)
                try:
                    nodes = pca_mode_shape(self.pca, frame, mode_number)
                    self._set_curve_data(
                        self.filament_curve, nodes[:, 0], nodes[:, 1],
                        color=ORANGE, symbol="o",
                    )
                    self.tip_marker.setData(
                        [nodes[-1, 0]], [nodes[-1, 1]]
                    )
                    if mode_number == 0:
                        title = "**PCA mode 0: mean shape**"
                    else:
                        variance = 100.0 * float(
                            self.pca["ratios"][mode_number - 1]
                        )
                        title = (
                            f"**PCA mode {mode_number}: pure "
                            f"PC{mode_number}** (mean excluded, "
                            f"{variance:.1f}% variance)"
                        )
                except Exception as exc:
                    nodes = trace.nodes[frame]
                    self._set_curve_data(
                        self.filament_curve, nodes[:, 0], nodes[:, 1],
                        color=ORANGE, symbol="o",
                    )
                    self.tip_marker.setData([nodes[-1, 0]], [nodes[-1, 1]])
                    error_text = str(exc).replace("`", "'")
                    title = f"**PCA error:** {error_text}"
                self._set_plot_title(self.ax_main, title, 15)
            else:
                nodes = trace.nodes[frame]
                self._set_curve_data(
                    self.filament_curve, nodes[:, 0], nodes[:, 1],
                    color=ORANGE, symbol="o",
                )
                self.tip_marker.setData([nodes[-1, 0]], [nodes[-1, 1]])
                if self._pca_error and not trace.static:
                    error_text = str(self._pca_error).replace("`", "'")
                    title = f"**PCA unavailable:** {error_text}"
                elif trace.static:
                    title = "**PCA unavailable** — static trace"
                else:
                    title = "**PCA unavailable**"
                self._set_plot_title(self.ax_main, title, 15)
        elif mode == "Spatial Fourier":
            if self.fourier is not None:
                n_frames = self.fourier["amplitudes"].shape[0]
                f_idx = min(max(frame, 0), n_frames - 1)
                modes = self.fourier["modes"]
                self._set_curve_data(
                    self.fourier_curve,
                    modes,
                    self.fourier["amplitudes"][f_idx],
                    color=ORANGE,
                    symbol="o",
                )
                self._set_curve_data(
                    self.fourier_phase_curve,
                    modes,
                    self.fourier["phases"][f_idx],
                    color=PURPLE,
                    symbol="o",
                )
            else:
                self.fourier_curve.setData([], [])
                self.fourier_phase_curve.setData([], [])
            if trace.static:
                title = (
                    "**Spatial Fourier** — $|\\hat{z}_k|$ "
                    "of $z(s) = x(s) + i y(s)$ (static snapshot)"
                )
            else:
                title = (
                    "**Spatial Fourier** — $|\\hat{z}_k|$ "
                    "of $z(s) = x(s) + i y(s)$"
                    f" at $t$ = {time_value:.3g}"
                )
            self._set_plot_title(self.ax_main, title, 15)
        else:  # Loaded transformation script view
            entry = self._transform_entries.get(mode)
            if self.custom_error:
                self._set_axis_label(self.ax_main, "bottom", r"$t$")
                self._set_axis_label(self.ax_main, "left", "value")
                error_text = str(self.custom_error).replace("`", "'")
                self._set_plot_title(
                    self.ax_main,
                    f"**Transformation script error:** `{error_text}`",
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
                label = entry["label"] if entry else "Script"
                self._set_plot_title(
                    self.ax_main,
                    f"**{label}** — no output available",
                    14,
                )

        if self._need_autorange:
            self._fit_view()

        if trace.static:
            self.cursor_line.setVisible(False)
            self.time_label.setText(f"{self._t_html} = {time_value:.3g}")
        else:
            cursor_visible = mode == "Filament Tip"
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
        self._refresh_legend_samples()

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
