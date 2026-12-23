"""Main window for the live viscoelastic filament visualisation."""

from pathlib import Path

import pyqtgraph as pg
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from .analysis import fit_pca, reconstruct_pca_frame, spatial_fourier, tip_data
from .custom_script import (
    default_script_path,
    load_compress_function,
    run_compression,
)
from .markdown_math import math_html, md_latex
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
)
from .widgets.parameter_panel import ParameterPanel
from .workers import SimulationController


def _rich_label(markdown_text: str, font_px: int = 14, color: str = TEXT) -> QLabel:
    label = QLabel()
    label.setTextFormat(Qt.TextFormat.RichText)
    label.setText(md_latex(markdown_text, color=color, font_px=font_px))
    return label


def _square_icon(size: int = 24) -> QIcon:
    """Create a geometrically centered rounded-square icon for Cancel."""
    def make_pixmap(color: str) -> QPixmap:
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color))
        side = int(round(size * 0.58))
        offset = (size - side) / 2.0
        painter.drawRoundedRect(offset, offset, side, side, 2.5, 2.5)
        painter.end()
        return pixmap

    icon = QIcon()
    icon.addPixmap(make_pixmap(RED), QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(make_pixmap("#5a6678"), QIcon.Mode.Disabled, QIcon.State.Off)
    return icon


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Live Viscoelastic Filament Simulator")
        self.resize(1600, 1000)
        self.setMinimumSize(1200, 760)
        self.setStyleSheet(DARK_QSS)

        self.trace = None
        self.tip = None
        self.pca = None
        self.fourier = None
        self.custom_result = None
        self.custom_error = None
        self.frame = 0
        self.frame_max = 0
        self.playing = True
        self._need_autorange = False
        self._t_html = math_html("t", color=TEXT, font_px=14)

        self.controller = SimulationController(self)
        self.controller.started.connect(self._on_started)
        self.controller.finished.connect(self._on_finished)
        self.controller.failed.connect(self._on_failed)
        self.controller.cancelled.connect(self._on_cancelled)

        self._build_ui()
        self._connect_controls()
        self._apply_view_layout("Full filament")
        self._show_status(
            "Set parameters and press **Simulate** to run a simulation."
        )

        self.anim_timer = QTimer(self)
        self.anim_timer.setInterval(33)
        self.anim_timer.timeout.connect(self._advance)
        self.anim_timer.start()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        pg.setConfigOptions(antialias=True, background=PLOT_BG, foreground=TEXT)

        # Left control panel
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(8, 8, 8, 8)
        left_layout.setSpacing(8)

        options_box = QWidget()
        options_layout = QHBoxLayout(options_box)
        options_layout.setContentsMargins(0, 0, 0, 0)
        self.dynamic_check = QCheckBox("Dynamic ODE")
        self.dynamic_check.setChecked(False)
        self.initial_combo = QComboBox()
        self.initial_combo.addItems(["Straight", "Proximal bend"])
        self.initial_combo.setCurrentText("Straight")
        options_layout.addWidget(self.dynamic_check)
        options_layout.addWidget(_rich_label("**Initial:**", font_px=13))
        options_layout.addWidget(self.initial_combo, 1)
        left_layout.addWidget(options_box)

        # Large central Simulate button with a square Cancel button beside it.
        simulate_row = QHBoxLayout()
        simulate_row.setSpacing(6)
        self.simulate_button = QPushButton("Simulate")
        self.simulate_button.setMinimumHeight(52)
        self.simulate_button.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.simulate_button.setStyleSheet(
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
        self.simulate_button.setToolTip(md_latex(
            "Run the simulation with the **current parameters**", font_px=13
        ))
        simulate_row.addWidget(self.simulate_button, 1)

        self.cancel_button = QPushButton()
        self.cancel_button.setIcon(_square_icon(24))
        self.cancel_button.setIconSize(QSize(24, 24))
        self.cancel_button.setFixedSize(52, 52)
        self.cancel_button.setEnabled(False)
        self.cancel_button.setToolTip("Cancel the running simulation")
        self.cancel_button.setStyleSheet(
            "QPushButton {"
            "  padding: 0px;"
            "  min-width: 50px; max-width: 50px;"
            "  min-height: 50px; max-height: 50px;"
            "  border: 1px solid #5a2c2c;"
            "  border-radius: 8px; background-color: #1d1519;"
            "}"
            "QPushButton:hover { background-color: #321a1a; border-color: #ff7b8a; }"
            "QPushButton:disabled {"
            "  background-color: #11161d; border-color: #242e3b;"
            "}"
        )
        simulate_row.addWidget(self.cancel_button)
        left_layout.addLayout(simulate_row)

        self.panel = ParameterPanel()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.panel)
        scroll.setMinimumWidth(490)
        left_layout.addWidget(scroll, 1)

        button_row = QHBoxLayout()
        self.reset_button = QPushButton("Reset parameters")
        button_row.addWidget(self.reset_button)
        left_layout.addLayout(button_row)

        # Right plot area
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(8, 8, 8, 8)
        right_layout.setSpacing(6)

        control_bar = QHBoxLayout()
        control_bar.addWidget(_rich_label("**View:**", font_px=13))
        self.view_mode = QComboBox()
        self.view_mode.addItems([
            "Full filament", "Tip", "PCA", "Spatial Fourier", "Custom script"
        ])
        control_bar.addWidget(self.view_mode)

        control_bar.addWidget(_rich_label("**PCA modes:**", font_px=13))
        self.pca_modes = QSpinBox()
        self.pca_modes.setRange(1, 3)
        self.pca_modes.setValue(3)
        self.pca_modes.setEnabled(False)
        control_bar.addWidget(self.pca_modes)

        self.play_button = QPushButton("Pause")
        self.play_button.setMinimumWidth(80)
        control_bar.addWidget(self.play_button)

        self.frame_slider = QSlider(Qt.Orientation.Horizontal)
        self.frame_slider.setRange(0, 0)
        control_bar.addWidget(self.frame_slider, 1)

        self.time_label = QLabel()
        self.time_label.setTextFormat(Qt.TextFormat.RichText)
        self.time_label.setText(f"{self._t_html} = -")
        self.time_label.setMinimumWidth(165)
        control_bar.addWidget(self.time_label)

        control_bar.addWidget(_rich_label("**Speed:**", font_px=13))
        self.speed_combo = QComboBox()
        self.speed_combo.addItems(["0.25x", "0.5x", "1x", "2x", "4x"])
        self.speed_combo.setCurrentText("1x")
        control_bar.addWidget(self.speed_combo)
        right_layout.addLayout(control_bar)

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
        self.custom_controls.setEnabled(False)
        right_layout.addWidget(self.custom_controls)

        self.graphics = pg.GraphicsLayoutWidget()
        self.graphics.setMinimumHeight(600)

        self.ax_main = self.graphics.addPlot(row=0, col=0, colspan=2, title="")
        self.ax_main.setLabel("bottom", md_latex("$x$", font_px=14))
        self.ax_main.setLabel("left", md_latex("$y$", font_px=14))
        self.ax_main.setTitle(md_latex("**Filament shape**", font_px=15))
        self.ax_main.setAspectLocked(True)
        self.ax_main.showGrid(x=True, y=True, alpha=0.14)

        # One shared detail plot, used only by the non-full views.
        self.ax_detail = self.graphics.addPlot(
            row=1, col=0, colspan=2, title=""
        )
        self.ax_detail.setLabel("bottom", md_latex("$t$", font_px=14))
        self.ax_detail.setLabel("left", "")
        self.ax_detail.showGrid(x=True, y=True, alpha=0.14)
        self.detail_legend = self.ax_detail.addLegend(
            offset=(8, 8),
            brush=pg.mkBrush(17, 25, 35, 230),
            pen=pg.mkPen(BORDER),
            labelTextColor=TEXT,
        )

        # Main filament view items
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

        # Detail view items: tip response, PCA scores and custom output share
        # the plot, but only the active view's curves are made visible.
        self.tip_x_curve = self.ax_detail.plot(
            pen=pg.mkPen(BLUE, width=3),
            symbol="o",
            symbolSize=4,
            symbolBrush=BLUE,
            symbolPen=BLUE,
        )
        self.tip_y_curve = self.ax_detail.plot(
            pen=pg.mkPen(ORANGE, width=3),
            symbol="o",
            symbolSize=4,
            symbolBrush=ORANGE,
            symbolPen=ORANGE,
        )
        colors = [BLUE, ORANGE, GREEN]
        self.pca_curves = [
            self.ax_detail.plot(
                pen=pg.mkPen(color, width=2),
                symbol="o",
                symbolSize=2,
                symbolBrush=color,
                symbolPen=color,
            )
            for color in colors
        ]
        self.custom_curves = [
            self.ax_detail.plot(pen=pg.mkPen(color, width=2))
            for color in PALETTE
        ]
        self.fourier_curve = self.ax_detail.plot(
            pen=pg.mkPen(CYAN, width=2.5),
            symbol="o",
            symbolSize=5,
            symbolBrush=CYAN,
            symbolPen=CYAN,
        )
        self.detail_cursor = pg.InfiniteLine(
            angle=90,
            movable=False,
            pen=pg.mkPen("#8fa1b7", style=Qt.PenStyle.DashLine),
        )
        self.ax_detail.addItem(self.detail_cursor)

        right_layout.addWidget(self.graphics, 1)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([505, 1095])
        self.setCentralWidget(splitter)
        self.setStatusBar(QStatusBar(self))
        self.status_label = QLabel()
        self.status_label.setTextFormat(Qt.TextFormat.RichText)
        self.status_label.setStyleSheet(
            f"color: {MUTED}; background: transparent;"
        )
        self.statusBar().addWidget(self.status_label, 1)
        self._status_timer = QTimer(self)
        self._status_timer.setSingleShot(True)
        self._status_timer.timeout.connect(lambda: self.status_label.setText(""))

    def _connect_controls(self):
        self.panel.valueChanged.connect(self._on_params_changed)
        self.dynamic_check.toggled.connect(self._on_params_changed)
        self.initial_combo.currentTextChanged.connect(self._on_params_changed)
        self.simulate_button.clicked.connect(self._request_simulation)
        self.cancel_button.clicked.connect(self._cancel_simulation)
        self.reset_button.clicked.connect(self._reset_all)
        self.play_button.clicked.connect(self._toggle_play)
        self.frame_slider.valueChanged.connect(self._on_scrub)
        self.view_mode.currentTextChanged.connect(self._on_view_changed)
        self.pca_modes.valueChanged.connect(lambda _: self._render())
        self.speed_combo.currentTextChanged.connect(self._update_speed)
        self.custom_path_edit.editingFinished.connect(self._on_custom_path_changed)
        self.custom_browse_button.clicked.connect(self._browse_script)

    # ------------------------------------------------------------ helpers
    def _show_status(self, markdown_text: str, timeout_ms: int = 0):
        self._status_timer.stop()
        self.status_label.setText(
            md_latex(markdown_text, color=MUTED, font_px=13)
        )
        if timeout_ms > 0:
            self._status_timer.start(int(timeout_ms))

    def _set_plot_title(self, plot, markdown_text: str, font_px: int = 15):
        if markdown_text:
            plot.setTitle(md_latex(markdown_text, color=TEXT, font_px=font_px))
        else:
            plot.setTitle("")

    def _set_axis_label(self, plot, axis: str, markdown_text: str,
                        font_px: int = 14):
        if markdown_text:
            plot.setLabel(
                axis, md_latex(markdown_text, color=TEXT, font_px=font_px)
            )
        else:
            plot.setLabel(axis, "")

    def _legend_label(self, text: str) -> str:
        return md_latex(text, color=TEXT, font_px=13)

    # -------------------------------------------------------------- actions
    def _reset_all(self):
        self.dynamic_check.blockSignals(True)
        self.dynamic_check.setChecked(False)
        self.dynamic_check.blockSignals(False)
        self.initial_combo.blockSignals(True)
        self.initial_combo.setCurrentText("Straight")
        self.initial_combo.blockSignals(False)
        self.view_mode.blockSignals(True)
        self.view_mode.setCurrentText("Full filament")
        self.view_mode.blockSignals(False)
        self.pca_modes.blockSignals(True)
        self.pca_modes.setValue(3)
        self.pca_modes.blockSignals(False)
        self.speed_combo.blockSignals(True)
        self.speed_combo.setCurrentText("1x")
        self.speed_combo.blockSignals(False)
        self._update_speed("1x")
        self.custom_path_edit.setText(default_script_path())
        self._refresh_custom_compression()
        self.pca_modes.setEnabled(False)
        self.custom_controls.setEnabled(False)
        self._apply_view_layout("Full filament")
        self.panel.reset()

    def _on_params_changed(self, *_args):
        if self.controller.is_busy:
            self._show_status(
                "Parameters changed — simulation still running "
                "(press the red square cancel button, then **Simulate** "
                "to run the new setup)."
            )
        else:
            self._show_status(
                "Parameters changed — press **Simulate** to run."
            )

    def _request_simulation(self, *_args):
        params = self.panel.values()
        params["dynamic"] = self.dynamic_check.isChecked()
        self.controller.request(params, self.initial_combo.currentText())

    def _cancel_simulation(self):
        if not self.controller.is_busy:
            return
        self.cancel_button.setEnabled(False)
        self._show_status("Cancelling simulation...")
        self.controller.cancel()

    def _on_started(self, seq):
        self.simulate_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self._show_status(
            f"Simulating request #{seq}...  (previous result kept on screen)"
        )

    def _on_cancelled(self, seq):
        self.simulate_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self._show_status(
            f"Simulation #{seq} **cancelled** — previous result kept on screen.",
            5000,
        )

    def _on_failed(self, seq, message):
        self.simulate_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        last_line = message.strip().splitlines()[-1] if message.strip() else "unknown error"
        safe_line = last_line.replace("`", "'")
        self._show_status(
            f"Simulation #{seq} **failed:** `{safe_line}`", 8000
        )

    def _on_finished(self, seq, trace):
        self.simulate_button.setEnabled(True)
        self.cancel_button.setEnabled(False)

        self.trace = trace
        self.tip = tip_data(trace)
        self.pca = fit_pca(trace.nodes, n_modes=3)
        self.fourier = spatial_fourier(trace.nodes)
        self.frame = 0
        self.frame_max = max(0, trace.nodes.shape[0] - 1)
        self._need_autorange = True

        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, self.frame_max)
        self.frame_slider.setValue(0)
        self.frame_slider.blockSignals(False)
        self.frame_slider.setEnabled(not trace.static)

        if trace.static:
            self.anim_timer.stop()
            self.play_button.setEnabled(False)
            self.play_button.setText("Static")
        else:
            self.play_button.setEnabled(True)
            if self.playing:
                self.anim_timer.start()
                self.play_button.setText("Pause")
            else:
                self.play_button.setText("Play")

        self.initial_curve.setData(
            trace.nodes[0, :, 0], trace.nodes[0, :, 1]
        )
        self.tip_x_curve.setData(trace.time, self.tip["tip_xy"][:, 0])
        self.tip_y_curve.setData(trace.time, self.tip["tip_xy"][:, 1])

        if self.pca is not None and not trace.static:
            for idx, curve in enumerate(self.pca_curves):
                if idx < self.pca["scores"].shape[1]:
                    curve.setData(
                        trace.time,
                        self.pca["scores"][:, idx],
                        connect="finite",
                    )
                else:
                    curve.setData([], [])
        else:
            for curve in self.pca_curves:
                curve.setData([], [])

        self._refresh_custom_compression()
        self._render()
        self._show_status(
            f"Simulation #{seq} finished in {trace.elapsed_s:.3f} s "
            f"({trace.time.shape[0]} point(s))",
            5000,
        )

    # ------------------------------------------------------- custom script
    def _refresh_custom_compression(self):
        self.custom_result = None
        self.custom_error = None
        for curve in self.custom_curves:
            curve.setData([], [])

        if self.trace is None:
            return
        path_text = self.custom_path_edit.text().strip()
        if not path_text:
            self.custom_error = "No compression script selected."
            return
        try:
            fn = load_compress_function(path_text)
            result = run_compression(fn, self.trace)
        except Exception as exc:
            self.custom_error = f"{type(exc).__name__}: {exc}"
            return

        self.custom_result = result
        for idx, series in enumerate(result["series"][: len(self.custom_curves)]):
            curve = self.custom_curves[idx]
            color = series.get("color", PALETTE[idx % len(PALETTE)])
            curve.setPen(pg.mkPen(color, width=2))
            curve.setData(series["x"], series["y"], connect="finite")

    def _on_custom_path_changed(self, *_args):
        self._refresh_custom_compression()
        if self.trace is not None and self.view_mode.currentText() == "Custom script":
            self._need_autorange = True
            self._render()
        elif self.trace is not None:
            self._show_status(
                "Compression script updated — select **Custom script** to view it."
            )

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
        if self.playing:
            self.anim_timer.start()
            self.play_button.setText("Pause")
        else:
            self.anim_timer.stop()
            self.play_button.setText("Play")

    def _update_speed(self, text: str):
        try:
            speed = float(text.rstrip("x"))
        except ValueError:
            speed = 1.0
        self.anim_timer.setInterval(max(5, int(round(33.0 / max(speed, 0.01)))))

    def _advance(self):
        if self.trace is None or self.trace.static or self.frame_max <= 0:
            return
        nxt = self.frame + 1
        if nxt > self.frame_max:
            nxt = 0
        self.frame_slider.setValue(nxt)

    def _on_scrub(self, value: int):
        self.frame = int(value)
        self._render()

    def _on_view_changed(self, text: str):
        self.pca_modes.setEnabled(text == "PCA")
        self.custom_controls.setEnabled(text == "Custom script")
        self._apply_view_layout(text)
        self._need_autorange = True
        self._render()

    # -------------------------------------------------------------- views
    def _apply_view_layout(self, mode: str):
        """Show only the plots that belong to the selected output mode."""
        detail_visible = False
        if self.trace is not None:
            if mode == "Tip":
                detail_visible = True
            elif mode == "PCA":
                detail_visible = not (self.trace.static or self.pca is None)
            elif mode == "Spatial Fourier":
                detail_visible = self.fourier is not None
            elif mode == "Custom script":
                detail_visible = True

        is_custom = mode == "Custom script"
        main_visible = (not is_custom) or self.trace is None

        self.ax_main.setVisible(main_visible)
        self.ax_main.setMaximumHeight(16777215 if main_visible else 0)
        self.ax_detail.setVisible(detail_visible)
        self.ax_detail.setMaximumHeight(16777215 if detail_visible else 0)

        layout = self.graphics.ci.layout
        if not main_visible:
            layout.setRowStretchFactor(0, 0)
            layout.setRowStretchFactor(1, 1)
        elif detail_visible:
            layout.setRowStretchFactor(0, 4)
            layout.setRowStretchFactor(1, 1)
        else:
            layout.setRowStretchFactor(0, 1)
            layout.setRowStretchFactor(1, 0)
        layout.activate()

        # Shared detail curves: only the active view's curves are visible.
        show_tip = mode == "Tip"
        show_pca = mode == "PCA" and detail_visible
        show_fourier = mode == "Spatial Fourier" and detail_visible
        show_custom = mode == "Custom script" and detail_visible
        for curve in (self.tip_x_curve, self.tip_y_curve):
            curve.setVisible(show_tip)
        for curve in self.pca_curves:
            curve.setVisible(show_pca)
        for curve in self.custom_curves:
            curve.setVisible(show_custom)
        self.fourier_curve.setVisible(show_fourier)

        # Rebuild the detail legend for the active mode only.
        self.detail_legend.clear()
        legend_entries = []
        if show_tip:
            legend_entries = [
                (self.tip_x_curve, self._legend_label(r"tip $x$")),
                (self.tip_y_curve, self._legend_label(r"tip $y$")),
            ]
        elif show_pca:
            legend_entries = [
                (curve, self._legend_label(f"PC {idx + 1}"))
                for idx, curve in enumerate(self.pca_curves)
            ]
        elif show_fourier:
            legend_entries = [
                (self.fourier_curve, self._legend_label(r"$|\hat{z}_k|$")),
            ]
        elif show_custom and self.custom_result is not None:
            for idx, series in enumerate(
                self.custom_result["series"][: len(self.custom_curves)]
            ):
                legend_entries.append((
                    self.custom_curves[idx],
                    self._legend_label(str(series["label"])),
                ))
        for item, name in legend_entries:
            self.detail_legend.addItem(item, name)
        self.detail_legend.setVisible(bool(legend_entries))

        # Main plot items
        self.tip_trail.setVisible(mode == "Tip")

        if mode == "Full filament":
            self.initial_curve.setVisible(True)
            self.filament_curve.setPen(pg.mkPen(BLUE, width=4))
            self._set_axis_label(self.ax_detail, "bottom", "")
            self._set_axis_label(self.ax_detail, "left", "")
            self._set_plot_title(self.ax_detail, "")
        elif mode == "Tip":
            self.initial_curve.setVisible(False)
            self._set_axis_label(self.ax_detail, "bottom", r"$t$")
            self._set_axis_label(self.ax_detail, "left", r"tip $x$ / $y$")
        elif mode == "PCA":
            self.initial_curve.setVisible(True)
            self.filament_curve.setPen(pg.mkPen(PURPLE, width=4))
            self._set_axis_label(self.ax_detail, "bottom", r"$t$")
            self._set_axis_label(self.ax_detail, "left", r"PCA score")
            self._set_plot_title(
                self.ax_detail,
                r"**PCA scores** (blue: $\mathrm{PC}_1$, orange: "
                r"$\mathrm{PC}_2$, green: $\mathrm{PC}_3$)",
                14,
            )
        elif mode == "Spatial Fourier":
            self.initial_curve.setVisible(False)
            self.filament_curve.setPen(pg.mkPen(CYAN, width=4))
            self._set_axis_label(self.ax_detail, "bottom", r"mode $k$")
            self._set_axis_label(self.ax_detail, "left", r"$|\hat{z}_k|$")
        elif mode == "Custom script":
            self.initial_curve.setVisible(False)
            self._set_axis_label(self.ax_detail, "bottom", r"$t$")
            self._set_axis_label(self.ax_detail, "left", "value")
            self._set_plot_title(self.ax_detail, "")

    # -------------------------------------------------------------- rendering
    def _render(self):
        mode = self.view_mode.currentText()
        if self.trace is None:
            return

        self._apply_view_layout(mode)

        trace = self.trace
        frame = min(max(self.frame, 0), self.frame_max)
        time_value = float(trace.time[frame])

        if mode == "Full filament":
            nodes = trace.nodes[frame]
            self.filament_curve.setPen(pg.mkPen(BLUE, width=4))
            self.filament_curve.setData(nodes[:, 0], nodes[:, 1])
            self.tip_marker.setData([nodes[-1, 0]], [nodes[-1, 1]])
            self._set_plot_title(
                self.ax_main,
                "**Equilibrium shape**" if trace.static else "**Filament shape**",
            )
        elif mode == "Tip":
            nodes = trace.nodes[frame]
            self.filament_curve.setPen(
                pg.mkPen(QColor(108, 182, 255, 100), width=2)
            )
            self.filament_curve.setData(nodes[:, 0], nodes[:, 1])
            self.tip_marker.setData(
                [self.tip["tip_xy"][frame, 0]],
                [self.tip["tip_xy"][frame, 1]],
            )
            if trace.static:
                self.tip_trail.setData([], [])
                self._set_plot_title(
                    self.ax_detail,
                    r"**Tip response** (static run; $t = T_{\mathrm{max}}$)",
                    14,
                )
            else:
                trail = self.tip["tip_xy"][: frame + 1]
                self.tip_trail.setData(trail[:, 0], trail[:, 1])
                self._set_plot_title(
                    self.ax_detail,
                    r"**Tip response** (blue: $x$, orange: $y$)",
                    14,
                )
            self._set_plot_title(self.ax_main, "**Tip trajectory**")
        elif mode == "PCA":
            if self.pca is not None and not trace.static:
                k = min(self.pca_modes.value(), self.pca["n_modes_available"])
                nodes = reconstruct_pca_frame(self.pca, frame, k)
                variance = 100.0 * float(self.pca["ratios"][:k].sum())
                self.filament_curve.setPen(pg.mkPen(PURPLE, width=4))
                self.filament_curve.setData(nodes[:, 0], nodes[:, 1])
                self.tip_marker.setData([nodes[-1, 0]], [nodes[-1, 1]])
                self._set_plot_title(
                    self.ax_main,
                    f"**PCA reconstruction** ($k = {k}$, "
                    f"{variance:.1f}% variance)",
                )
            else:
                nodes = trace.nodes[frame]
                self.filament_curve.setPen(pg.mkPen(BLUE, width=4))
                self.filament_curve.setData(nodes[:, 0], nodes[:, 1])
                self.tip_marker.setData([nodes[-1, 0]], [nodes[-1, 1]])
                self._set_plot_title(
                    self.ax_main,
                    "**PCA** unavailable for static run "
                    "(enable **Dynamic ODE**)",
                )
        elif mode == "Spatial Fourier":
            nodes = trace.nodes[frame]
            self.filament_curve.setPen(pg.mkPen(CYAN, width=4))
            self.filament_curve.setData(nodes[:, 0], nodes[:, 1])
            self.tip_marker.setData([nodes[-1, 0]], [nodes[-1, 1]])
            self._set_plot_title(
                self.ax_main,
                "**Equilibrium shape**" if trace.static else "**Filament shape**",
            )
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
                self._set_plot_title(
                    self.ax_detail,
                    r"**Spatial Fourier transform** of "
                    r"$z(s) = x(s) + i y(s)$ (static snapshot)",
                    14,
                )
            else:
                self._set_plot_title(
                    self.ax_detail,
                    r"**Spatial Fourier transform** of "
                    r"$z(s) = x(s) + i y(s)$"
                    f" at $t$ = {time_value:.3g}",
                    14,
                )
        else:  # Custom script
            if self.custom_error:
                self._set_axis_label(self.ax_detail, "bottom", r"$t$")
                self._set_axis_label(self.ax_detail, "left", "value")
                error_text = str(self.custom_error).replace("`", "'")
                self._set_plot_title(
                    self.ax_detail,
                    f"**Custom compression error:** `{error_text}`",
                    14,
                )
            elif self.custom_result is not None:
                result = self.custom_result
                self._set_axis_label(
                    self.ax_detail, "bottom", str(result["xlabel"])
                )
                self._set_axis_label(
                    self.ax_detail, "left", str(result["ylabel"])
                )
                self._set_plot_title(
                    self.ax_detail, str(result["title"]), 14
                )
            else:
                self._set_axis_label(self.ax_detail, "bottom", r"$t$")
                self._set_axis_label(self.ax_detail, "left", "value")
                self._set_plot_title(
                    self.ax_detail,
                    "**Custom compressed output** — press **Simulate** to run",
                    14,
                )

        if self._need_autorange:
            if self.ax_main.isVisible():
                self.ax_main.enableAutoRange()
                self.ax_main.autoRange(padding=0.15)
            if self.ax_detail.isVisible():
                self.ax_detail.enableAutoRange()
                self.ax_detail.autoRange(padding=0.1)
            self._need_autorange = False

        if trace.static:
            self.detail_cursor.setVisible(False)
            self.time_label.setText(f"{self._t_html} = {time_value:.3g}")
        else:
            cursor_visible = (
                self.ax_detail.isVisible() and mode in ("Tip", "PCA")
            )
            self.detail_cursor.setVisible(cursor_visible)
            self.detail_cursor.setValue(time_value)
            self.time_label.setText(
                f"{self._t_html} = {time_value:.3g} / "
                f"{float(trace.time[-1]):.3g}"
            )
            if not self.frame_slider.isSliderDown():
                self.frame_slider.blockSignals(True)
                self.frame_slider.setValue(frame)
                self.frame_slider.blockSignals(False)

    def closeEvent(self, event):
        self.anim_timer.stop()
        self.controller.shutdown()
        super().closeEvent(event)
