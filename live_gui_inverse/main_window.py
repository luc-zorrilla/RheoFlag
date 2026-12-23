"""Main window for the inverse-problem GUI."""

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSlider,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .markdown_math import md_latex, math_html
from .schema import InferenceConfig, default_values
from .theme import (
    BG, PANEL, SURFACE, BORDER, TEXT, MUTED, ACCENT, ACCENT_LIGHT,
    PLOT_BG, BLUE, ORANGE, GREEN, RED, PALETTE, DARK_QSS,
)
from .workers import InferenceController

# Reuse forward parameter panel via import
from live_gui.widgets.parameter_panel import ParameterPanel as FwdParameterPanel


def _rich_label(text, font_px=13, color=TEXT):
    label = QLabel()
    label.setTextFormat(Qt.TextFormat.RichText)
    label.setText(md_latex(text, color=color, font_px=font_px))
    return label


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Inverse Viscoelastic Filament (Parameter Inference)")
        self.resize(1600, 1000)
        self.setMinimumSize(1200, 760)
        self.setStyleSheet(DARK_QSS)

        self.config = InferenceConfig()
        self.result = None
        self.controller = InferenceController(self)
        self.controller.started.connect(self._on_started)
        self.controller.finished.connect(self._on_finished)
        self.controller.failed.connect(self._on_failed)
        self.controller.cancelled.connect(self._on_cancelled)
        self.controller.progress.connect(self._on_progress)

        self._build_ui()
        self._connect_controls()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        pg.setConfigOptions(antialias=True, background=PLOT_BG, foreground=TEXT)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(8, 8, 8, 8)
        left_layout.setSpacing(8)

        # Ground truth section
        gt_box = QGroupBox("Ground truth")
        gt_layout = QVBoxLayout(gt_box)
        self.gt_mode_combo = QComboBox()
        self.gt_mode_combo.addItems(["Synthetic", "Load file"])
        gt_layout.addWidget(_rich_label("**Source:**", font_px=13))
        gt_layout.addWidget(self.gt_mode_combo)
        self.gt_file_edit = QLineEdit("")
        self.gt_browse_btn = QPushButton("Browse...")
        fr = QHBoxLayout()
        fr.addWidget(self.gt_file_edit, 1)
        fr.addWidget(self.gt_browse_btn)
        gt_layout.addLayout(fr)

        self.true_panel = FwdParameterPanel()
        scroll_tp = QScrollArea()
        scroll_tp.setWidgetResizable(True)
        scroll_tp.setWidget(self.true_panel)
        scroll_tp.setMinimumWidth(460)
        gt_layout.addWidget(scroll_tp, 1)
        left_layout.addWidget(gt_box, 2)

        # Inference setup section
        inf_box = QGroupBox("Inference setup")
        inf_layout = QVBoxLayout(inf_box)

        inf_layout.addWidget(_rich_label("**Parameters to infer (elastic):**", font_px=13))
        self.elastic_edit = QLineEdit("Sp4")
        inf_layout.addWidget(self.elastic_edit)

        inf_layout.addWidget(_rich_label("**Parameters to infer (viscous):**", font_px=13))
        self.viscous_edit = QLineEdit("tau_b")
        inf_layout.addWidget(self.viscous_edit)

        inf_layout.addWidget(_rich_label("**Mode:**", font_px=13))
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["single_inference", "cumulative_inference"])
        inf_layout.addWidget(self.mode_combo)

        inf_layout.addWidget(_rich_label("**Optimizer:**", font_px=13))
        self.opt_combo = QComboBox()
        self.opt_combo.addItems([
            "basinhopping_optimizer", "dual_annealing_optimizer",
            "dual_annealing_optimizer_three_pass", "identity_optimizer",
        ])
        inf_layout.addWidget(self.opt_combo)

        inf_layout.addWidget(_rich_label("**Internal param ranges (JSON-ish):**", font_px=13))
        self.int_ranges_edit = QLineEdit('{"Sp4": [1.0]}')
        inf_layout.addWidget(self.int_ranges_edit)

        inf_layout.addWidget(_rich_label("**External param ranges:**", font_px=13))
        self.ext_ranges_edit = QLineEdit('{"A": [1e-6], "w0": [0.0, 1.0]}')
        inf_layout.addWidget(self.ext_ranges_edit)

        inf_layout.addWidget(_rich_label("**Checkpoint dir:**", font_px=13))
        self.ckpt_edit = QLineEdit("./checkpoints_inverse")
        inf_layout.addWidget(self.ckpt_edit)

        left_layout.addWidget(inf_box, 1)

        # Run button row
        run_row = QHBoxLayout()
        run_row.setSpacing(6)
        self.run_button = QPushButton("Run inference")
        self.run_button.setMinimumHeight(52)
        self.run_button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.run_button.setStyleSheet(
            "QPushButton { font-size: 14pt; font-weight: 700; "
            "background-color: #3b82f6; color: #ffffff; "
            "border: 1px solid #6cb6ff; border-radius: 8px; padding: 8px; }"
            "QPushButton:hover { background-color: #4f8cff; }"
            "QPushButton:pressed { background-color: #2563eb; }"
            "QPushButton:disabled { background-color: #1b314e; color: #7f97b5; }"
        )
        run_row.addWidget(self.run_button, 1)

        self.cancel_button = QPushButton()
        self.cancel_button.setFixedSize(52, 52)
        self.cancel_button.setEnabled(False)
        self.cancel_button.setStyleSheet(
            "QPushButton { padding: 0px; min-width: 50px; max-width: 50px; "
            "min-height: 50px; max-height: 50px; border: 1px solid #5a2c2c; "
            "border-radius: 8px; background-color: #1d1519; }"
            "QPushButton:hover { background-color: #321a1a; border-color: #ff7b8a; }"
            "QPushButton:disabled { background-color: #11161d; border-color: #242e3b; }"
        )
        run_row.addWidget(self.cancel_button)
        left_layout.addLayout(run_row)

        # Right panel
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(8, 8, 8, 8)
        right_layout.setSpacing(6)

        self.tabs = QTabWidget()
        # Results table tab
        self.results_table = QTableWidget()
        self.tabs.addTab(self.results_table, "Results")
        # Plot tab
        self.plot_widget = pg.GraphicsLayoutWidget()
        self.plot_widget.setMinimumHeight(400)
        self.ax = self.plot_widget.addPlot(title="Inference results")
        self.ax.showGrid(x=True, y=True, alpha=0.14)
        self.tabs.addTab(self.plot_widget, "Plot")
        # Trajectory / Hessian tab
        traj_widget = QWidget()
        traj_layout = QVBoxLayout(traj_widget)
        self.traj_plot = pg.GraphicsLayoutWidget()
        self.traj_plot.setMinimumHeight(260)
        self.traj_ax = self.traj_plot.addPlot(title="Loss vs global step")
        self.traj_ax.showGrid(x=True, y=True, alpha=0.14)
        traj_layout.addWidget(self.traj_plot)
        step_row = QHBoxLayout()
        step_row.addWidget(_rich_label("**Step:**", font_px=13))
        self.step_slider = QSlider(Qt.Orientation.Horizontal)
        self.step_slider.setRange(0, 0)
        step_row.addWidget(self.step_slider, 1)
        self.step_label = QLabel("0")
        step_row.addWidget(self.step_label)
        traj_layout.addLayout(step_row)
        self.hess_text = QTextEdit()
        self.hess_text.setReadOnly(True)
        self.hess_text.setMaximumHeight(200)
        traj_layout.addWidget(self.hess_text)
        hess_btn_row = QHBoxLayout()
        self.hess_final_btn = QPushButton("Recompute Hessian (final)")
        self.hess_step_btn = QPushButton("Compute Hessian (selected step)")
        hess_btn_row.addWidget(self.hess_final_btn)
        hess_btn_row.addWidget(self.hess_step_btn)
        traj_layout.addLayout(hess_btn_row)
        self.tabs.addTab(traj_widget, "Trajectory/Hessian")
        # Log tab
        self.log_edit = QTextEdit()
        self.log_edit.setReadOnly(True)
        self.tabs.addTab(self.log_edit, "Log")

        right_layout.addWidget(self.tabs, 1)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([520, 1080])
        self.setCentralWidget(splitter)
        self.setStatusBar(QStatusBar(self))
        self.status_label = QLabel()
        self.status_label.setTextFormat(Qt.TextFormat.RichText)
        self.statusBar().addWidget(self.status_label, 1)

    def _connect_controls(self):
        self.run_button.clicked.connect(self._request_run)
        self.cancel_button.clicked.connect(self._cancel)
        self.gt_browse_btn.clicked.connect(self._browse_gt)
        self.step_slider.valueChanged.connect(self._on_step_changed)
        self.hess_final_btn.clicked.connect(self._recompute_hessian_final)
        self.hess_step_btn.clicked.connect(self._compute_hessian_step)

    def _browse_gt(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Load ground truth", "", "Pickle (*.pkl);;All (*)")
        if fn:
            self.gt_file_edit.setText(fn)

    def _build_config(self) -> dict:
        import json
        true_vals = self.true_panel.values()
        elastic = [x.strip() for x in self.elastic_edit.text().split(",") if x.strip()]
        viscous = [x.strip() for x in self.viscous_edit.text().split(",") if x.strip()]
        int_ranges = json.loads(self.int_ranges_edit.text())
        ext_ranges = json.loads(self.ext_ranges_edit.text())
        return {
            "ground_truth_mode": self.gt_mode_combo.currentText().lower(),
            "ground_truth_file": self.gt_file_edit.text().strip(),
            "true_params": true_vals,
            "initial_kind": "Straight",
            "elastic_params": elastic,
            "viscous_params": viscous,
            "inference_mode": self.mode_combo.currentText(),
            "int_param_ranges": int_ranges,
            "ext_param_ranges": ext_ranges,
            "optimizer": self.opt_combo.currentText(),
            "n_jobs_simulation": 1,
            "n_jobs_inference": 1,
            "n_jobs_per_pass": -1,
            "checkpoint_str": self.ckpt_edit.text().strip() or "./checkpoints_inverse",
            "t_sim_max": 300.0,
        }

    def _request_run(self):
        config = self._build_config()
        self.controller.request(config)

    def _cancel(self):
        if not self.controller.is_busy:
            return
        self.cancel_button.setEnabled(False)
        self._show_status("Cancelling inference...")
        self.controller.cancel()

    def _show_status(self, text):
        self.status_label.setText(md_latex(text, color=MUTED, font_px=13))

    def _on_started(self, seq):
        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self._show_status(f"Inference #{seq} running...")
        self.log_edit.clear()

    def _on_cancelled(self, seq):
        self.run_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self._show_status(f"Inference #{seq} cancelled.", )
        self.log_edit.append(md_latex(f"**Cancelled** request #{seq}", color=MUTED, font_px=13))

    def _on_failed(self, seq, message):
        self.run_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        last = message.strip().splitlines()[-1] if message.strip() else "unknown error"
        self._show_status(f"Inference #{seq} failed: {last}")
        self.log_edit.append(f"ERROR: {message}")

    def _on_progress(self, text):
        self.log_edit.append(text)

    def _on_finished(self, seq, result):
        self.run_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.result = result
        self._populate_results(result)
        self._show_status(f"Inference #{seq} finished. Passed: {result.get('passed',0)}, Failed: {result.get('failed',0)}")

    def _populate_results(self, result):
        rs = result.get("results_summary", [])
        # Determine param keys
        param_keys = []
        if rs:
            for k in rs[0].keys():
                if k.endswith("_true"):
                    param_keys.append(k[:-5])
        # Table
        cols = ["int_idx", "status", "converged"] + [f"{p} true" for p in param_keys] + [f"{p} inferred" for p in param_keys] + [f"{p} err%" for p in param_keys]
        self.results_table.setColumnCount(len(cols))
        self.results_table.setHorizontalHeaderLabels(cols)
        self.results_table.setRowCount(len(rs))
        for i, r in enumerate(rs):
            self.results_table.setItem(i, 0, QTableWidgetItem(str(r.get("int_idx"))))
            self.results_table.setItem(i, 1, QTableWidgetItem(str(r.get("status"))))
            self.results_table.setItem(i, 2, QTableWidgetItem(str(r.get("converged"))))
            off = 3
            for p in param_keys:
                self.results_table.setItem(i, off, QTableWidgetItem(f"{r.get(p+'_true')}"))
                off += 1
            for p in param_keys:
                self.results_table.setItem(i, off, QTableWidgetItem(f"{r.get(p+'_inferred')}"))
                off += 1
            for p in param_keys:
                e = r.get(p + "_rel_error")
                self.results_table.setItem(i, off, QTableWidgetItem(f"{(e*100 if e is not None else float('nan')):.2f}%"))
                off += 1

        # Simple plot: rel error vs index
        self.ax.clear()
        for pk in param_keys:
            xs = [r.get("int_idx") for r in rs]
            ys = [r.get(pk + "_rel_error") for r in rs]
            self.ax.plot(xs, ys, pen=BLUE, symbol="o", name=pk)
        self.ax.setLabel("bottom", "int idx")
        self.ax.setLabel("left", "rel error")

        # Trajectory plot
        self.traj_ax.clear()
        if rs:
            r = rs[0]
            traj = r.get("trajectory")
            if traj and "F_global" in traj:
                F = traj["F_global"]
                self.traj_ax.plot(list(range(len(F))), F, pen=BLUE, symbol="o")
                self.step_slider.setRange(0, max(0, len(F) - 1))
            else:
                self.step_slider.setRange(0, 0)

    def _on_step_changed(self, value):
        self.step_label.setText(str(value))
        self._show_step(value)

    def _show_step(self, step):
        if self.result is None:
            return
        rs = self.result.get("results_summary", [])
        if not rs:
            return
        r = rs[0]
        traj = r.get("trajectory")
        if not traj or "F_global" not in traj:
            self.hess_text.setPlainText("No trajectory available for this run.")
            return
        F = traj["F_global"]
        X = traj.get("X_global", [])
        step = min(max(step, 0), len(F) - 1)
        lines = [f"Step {step}: loss = {F[step]:.6e}"]
        if step < len(X):
            x = X[step]
            lines.append(f"x = {list(np.asarray(x).ravel())}")
            # Show hessian only if optimizer provided one (quasi-Newton)
            opt = r.get("optimizer_result")
            hess = getattr(opt, "hess", None) or getattr(opt, "hess_inv", None)
            if hess is not None:
                lines.append(f"Optimizer-provided Hessian/inverse available (shape {np.asarray(hess).shape}).")
            else:
                lines.append("No optimizer Hessian. Use 'Compute Hessian (selected step)' for on-demand estimate.")
        self.hess_text.setPlainText("\\n".join(lines))

    def _recompute_hessian_final(self):
        if self.result is None:
            return
        rs = self.result.get("results_summary", [])
        if not rs:
            return
        r = rs[0]
        opt = r.get("optimizer_result")
        if opt is None or not hasattr(opt, "x"):
            self.hess_text.setPlainText("No optimizer result.")
            return
        self.hess_text.setPlainText("Computing Hessian at final optimum...")
        # We don't have the Inference instance here; just report optimizer hess if present
        hess = getattr(opt, "hess", None)
        hess_inv = getattr(opt, "hess_inv", None)
        msg = "Final optimizer result:\\n"
        msg += f"x = {list(np.asarray(opt.x).ravel())}\\n"
        msg += f"fun = {opt.fun:.6e}\\n"
        if hess_inv is not None:
            msg += f"hess_inv (quasi-Newton) =\\n{np.asarray(hess_inv)}\\n"
        elif hess is not None:
            msg += f"hess =\\n{np.asarray(hess)}\\n"
        else:
            msg += "No optimizer Hessian. Run with compute_hessian enabled for numerical Hessian."
        self.hess_text.setPlainText(msg)

    def _compute_hessian_step(self):
        self.hess_text.setPlainText(
            "On-demand Hessian at selected step is computed in the inference process; "
            "enable compute_hessian in config for numerical Hessians, or use optimizer-provided "
            "inverse Hessian (quasi-Newton) shown above."
        )

    def closeEvent(self, event):
        self.controller.shutdown()
        super().closeEvent(event)
