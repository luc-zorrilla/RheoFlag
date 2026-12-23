"""Main window for the inverse-problem GUI."""

import json
import pickle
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
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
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
from .schema import InferenceConfig, PARAM_SPECS
from .theme import (
    BG, PANEL, SURFACE, BORDER, TEXT, MUTED, ACCENT, ACCENT_LIGHT,
    PLOT_BG, BLUE, ORANGE, GREEN, RED, PALETTE, DARK_QSS,
)
from .workers import InferenceController

# Reuse forward parameter panel via import
from forward.forward_gui.widgets.parameter_panel import ParameterPanel as FwdParameterPanel


def _rich_label(text, font_px=13, color=TEXT):
    label = QLabel()
    label.setTextFormat(Qt.TextFormat.RichText)
    label.setText(md_latex(text, color=color, font_px=font_px))
    return label


# ---------------------------------------------------------------------------
# Ground-truth file parsing
# ---------------------------------------------------------------------------
def _parse_gt_file(path: str) -> dict:
    """Parse a ground-truth file (.pkl / .npz / .json) into a dict of param values."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {path}")
    suffix = p.suffix.lower()
    raw = None
    if suffix == ".json":
        with open(p) as f:
            raw = json.load(f)
    elif suffix == ".npz":
        with np.load(p, allow_pickle=True) as data:
            raw = {k: data[k] for k in data.files}
    elif suffix == ".pkl":
        with open(p, "rb") as f:
            raw = pickle.load(f)
    else:
        raise ValueError(f"Unsupported ground-truth file type: {suffix}")

    out = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            arr = np.asarray(v).ravel()
            if arr.size == 1:
                out[k] = float(arr[0])
            else:
                out[k] = arr.tolist()
    else:
        raise ValueError("Ground-truth file must contain a dict of parameters.")
    return out


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Inverse Viscoelastic Filament (Parameter Inference)")
        self.resize(1600, 1000)
        self.setMinimumSize(1200, 760)
        self.setStyleSheet(DARK_QSS)

        self.config = InferenceConfig()
        self.result = None
        self.file_true_params = None  # parsed from a loaded ground-truth file
        self.controller = InferenceController(self)
        self.controller.started.connect(self._on_started)
        self.controller.finished.connect(self._on_finished)
        self.controller.failed.connect(self._on_failed)
        self.controller.cancelled.connect(self._on_cancelled)
        self.controller.progress.connect(self._on_progress)

        self._build_ui()
        self._connect_controls()
        # Initialise the passes table with the two-pass default
        self._set_two_pass()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        pg.setConfigOptions(antialias=True, background=PLOT_BG, foreground=TEXT)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(8, 8, 8, 8)
        left_layout.setSpacing(8)

        # ---------- Ground truth ----------
        gt_box = QGroupBox("Ground truth")
        gt_layout = QVBoxLayout(gt_box)
        self.gt_mode_combo = QComboBox()
        self.gt_mode_combo.addItems(["Synthetic", "Load file"])
        gt_layout.addWidget(_rich_label("**Source:**", font_px=13))
        gt_layout.addWidget(self.gt_mode_combo)

        # file row
        self.gt_file_edit = QLineEdit("")
        self.gt_browse_btn = QPushButton("Browse...")
        self.gt_parse_btn = QPushButton("Parse true params")
        self.gt_parse_btn.setEnabled(False)
        fr = QHBoxLayout()
        fr.addWidget(self.gt_file_edit, 1)
        fr.addWidget(self.gt_browse_btn)
        fr.addWidget(self.gt_parse_btn)
        gt_layout.addLayout(fr)

        self.true_panel = FwdParameterPanel()
        scroll_tp = QScrollArea()
        scroll_tp.setWidgetResizable(True)
        scroll_tp.setWidget(self.true_panel)
        scroll_tp.setMinimumWidth(460)
        gt_layout.addWidget(scroll_tp, 1)

        self.gt_hint = QLabel("")
        self.gt_hint.setStyleSheet(f"color: {MUTED}; font-size: 10pt;")
        self.gt_hint.setWordWrap(True)
        gt_layout.addWidget(self.gt_hint)
        left_layout.addWidget(gt_box, 2)

        # ---------- Numerical settings (collapsible-ish, compact) ----------
        num_box = QGroupBox("Numerical settings")
        num_layout = QVBoxLayout(num_box)
        self.init_kind_combo = QComboBox()
        self.init_kind_combo.addItems(["Straight", "Curved", "Random"])
        num_layout.addWidget(_rich_label("**Initial condition:**", font_px=12))
        num_layout.addWidget(self.init_kind_combo)
        self.dynamic_cb = QCheckBox("Dynamic simulation")
        self.dynamic_cb.setChecked(self.config.dynamic)
        num_layout.addWidget(self.dynamic_cb)
        self.tmax_edit = QLineEdit(str(self.config.t_sim_max))
        num_layout.addWidget(_rich_label("**T_sim_max:**", font_px=12))
        num_layout.addWidget(self.tmax_edit)
        left_layout.addWidget(num_box, 0)

        # ---------- Passes ----------
        pass_box = QGroupBox("Inference passes")
        pass_layout = QVBoxLayout(pass_box)

        preset_row = QHBoxLayout()
        self.btn_two_pass = QPushButton("Two-pass (elastic + viscous)")
        self.btn_single_pass = QPushButton("Single pass")
        self.btn_clear_pass = QPushButton("Clear / custom")
        for b in (self.btn_two_pass, self.btn_single_pass, self.btn_clear_pass):
            b.setMinimumHeight(30)
        preset_row.addWidget(self.btn_two_pass)
        preset_row.addWidget(self.btn_single_pass)
        preset_row.addWidget(self.btn_clear_pass)
        pass_layout.addLayout(preset_row)

        self.passes_table = QTableWidget(0, 4)
        self.passes_table.setHorizontalHeaderLabels(
            ["Pass name", "Params to infer", "Data subset", "Fixed params"]
        )
        self.passes_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.passes_table.setMinimumHeight(170)
        pass_layout.addWidget(self.passes_table)

        mod_row = QHBoxLayout()
        self.btn_add_pass = QPushButton("+ Add pass")
        self.btn_rem_pass = QPushButton("– Remove selected")
        self.btn_add_pass.setMinimumHeight(28)
        self.btn_rem_pass.setMinimumHeight(28)
        mod_row.addWidget(self.btn_add_pass)
        mod_row.addWidget(self.btn_rem_pass)
        mod_row.addStretch(1)
        pass_layout.addLayout(mod_row)

        left_layout.addWidget(pass_box, 1)

        # ---------- Optimizer ----------
        opt_box = QGroupBox("Optimizer")
        opt_layout = QVBoxLayout(opt_box)
        self.opt_combo = QComboBox()
        self.opt_combo.addItems([
            "basinhopping_optimizer", "dual_annealing_optimizer",
            "dual_annealing_optimizer_three_pass", "identity_optimizer",
        ])
        opt_layout.addWidget(_rich_label("**Optimizer:**", font_px=13))
        opt_layout.addWidget(self.opt_combo)

        self.compute_hess_cb = QCheckBox("Compute numerical Hessian (uncertainties)")
        self.compute_hess_cb.setChecked(self.config.compute_hessian)
        self.compute_hess_cb.setToolTip(
            "When off, only the optimizer-provided inverse Hessian is shown "
            "(quasi-Newton). When on, a numerical Hessian is computed at the "
            "final optimum."
        )
        opt_layout.addWidget(self.compute_hess_cb)

        self.ckpt_edit = QLineEdit(self.config.checkpoint_str)
        opt_layout.addWidget(_rich_label("**Checkpoint dir:**", font_px=12))
        opt_layout.addWidget(self.ckpt_edit)
        left_layout.addWidget(opt_box, 0)

        # ---------- Config save / load ----------
        cfg_row = QHBoxLayout()
        self.btn_save_cfg = QPushButton("Save config JSON…")
        self.btn_load_cfg = QPushButton("Load config JSON…")
        for b in (self.btn_save_cfg, self.btn_load_cfg):
            b.setMinimumHeight(30)
        cfg_row.addWidget(self.btn_save_cfg)
        cfg_row.addWidget(self.btn_load_cfg)
        left_layout.addLayout(cfg_row)

        # ---------- Run ----------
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

        # ---------- Right panel ----------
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
        self.hess_text.setMaximumHeight(210)
        traj_layout.addWidget(self.hess_text)
        hess_btn_row = QHBoxLayout()
        self.hess_final_btn = QPushButton("Recompute Hessian (final)")
        self.hess_step_btn = QPushButton("Compute Hessian (selected step)")
        for b in (self.hess_final_btn, self.hess_step_btn):
            b.setMinimumHeight(30)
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
        self.gt_mode_combo.currentIndexChanged.connect(self._on_gt_mode_changed)
        self.gt_parse_btn.clicked.connect(self._parse_gt)
        self.btn_two_pass.clicked.connect(self._set_two_pass)
        self.btn_single_pass.clicked.connect(self._set_single_pass)
        self.btn_clear_pass.clicked.connect(self._clear_passes)
        self.btn_add_pass.clicked.connect(self._add_pass_row)
        self.btn_rem_pass.clicked.connect(self._remove_pass_row)
        self.step_slider.valueChanged.connect(self._on_step_changed)
        self.hess_final_btn.clicked.connect(self._recompute_hessian_final)
        self.hess_step_btn.clicked.connect(self._compute_hessian_step)
        self.btn_save_cfg.clicked.connect(self._save_config)
        self.btn_load_cfg.clicked.connect(self._load_config)
        self.gt_file_edit.textChanged.connect(self._on_gt_file_changed)

    def _on_gt_file_changed(self):
        is_file = self.gt_mode_combo.currentText() == "Load file"
        self.gt_parse_btn.setEnabled(is_file and bool(self.gt_file_edit.text().strip()))

    # ------------------------------------------------------------------ passes table
    def _clear_table(self):
        self.passes_table.setRowCount(0)

    def _add_row(self, name, params, data_subset, fixed):
        r = self.passes_table.rowCount()
        self.passes_table.insertRow(r)
        w_name = QLineEdit(name)
        w_params = QLineEdit(params)
        w_subset = QComboBox()
        w_subset.addItems(["w0 = 0 (elastic)", "w0 > 0 (viscous)", "all data"])
        w_subset.setCurrentText(data_subset)
        w_fixed = QLineEdit(fixed)
        self.passes_table.setCellWidget(r, 0, w_name)
        self.passes_table.setCellWidget(r, 1, w_params)
        self.passes_table.setCellWidget(r, 2, w_subset)
        self.passes_table.setCellWidget(r, 3, w_fixed)

    def _subset_to_filter(self, text):
        if text.startswith("w0 = 0"):
            return "w0_eq_0"
        if text.startswith("w0 > 0"):
            return "w0_gt_0"
        return "all"

    def _filter_to_subset(self, f):
        if f == "w0_eq_0":
            return "w0 = 0 (elastic)"
        if f == "w0_gt_0":
            return "w0 > 0 (viscous)"
        return "all data"

    def _fixed_to_text(self, d):
        if not d:
            return "—"
        return ", ".join(f"{k}={v}" for k, v in d.items())

    def _text_to_fixed(self, text):
        text = text.strip()
        if not text or text == "—":
            return {}
        out = {}
        for part in text.split(","):
            part = part.strip()
            if "=" not in part:
                continue
            k, v = part.split("=", 1)
            try:
                out[k.strip()] = float(v.strip())
            except ValueError:
                out[k.strip()] = v.strip()
        return out

    def _set_two_pass(self):
        self._clear_table()
        self._add_row(
            "Elastic", "Sp4", "w0 = 0 (elastic)",
            self._fixed_to_text({"tau_b": 0.0, "tau_s": 0.0}),
        )
        self._add_row(
            "Viscous", "tau_b", "w0 > 0 (viscous)", "—",
        )

    def _set_single_pass(self):
        self._clear_table()
        self._add_row("Single", "Sp4, tau_b", "all data", "—")

    def _clear_passes(self):
        self._clear_table()

    def _add_pass_row(self):
        self._add_row("New pass", "", "all data", "—")

    def _remove_pass_row(self):
        row = self.passes_table.currentRow()
        if row >= 0:
            self.passes_table.removeRow(row)

    def _table_to_passes(self):
        passes = []
        for r in range(self.passes_table.rowCount()):
            name = self.passes_table.cellWidget(r, 0).text().strip() or f"Pass {r+1}"
            params = [x.strip() for x in self.passes_table.cellWidget(r, 1).text().split(",") if x.strip()]
            subset = self.passes_table.cellWidget(r, 2).currentText()
            fixed = self._text_to_fixed(self.passes_table.cellWidget(r, 3).text())
            passes.append({
                "name": name,
                "params": params,
                "data_filter": self._subset_to_filter(subset),
                "fixed_params": fixed,
            })
        return passes

    # ------------------------------------------------------------------ ground truth
    def _on_gt_mode_changed(self):
        is_file = self.gt_mode_combo.currentText() == "Load file"
        self.gt_file_edit.setEnabled(is_file)
        self.gt_browse_btn.setEnabled(is_file)
        self.gt_parse_btn.setEnabled(is_file and bool(self.gt_file_edit.text().strip()))

    def _browse_gt(self):
        fn, _ = QFileDialog.getOpenFileName(
            self, "Load ground truth", "",
            "Ground truth (*.pkl *.npz *.json);;All (*)"
        )
        if fn:
            self.gt_file_edit.setText(fn)
            self.gt_parse_btn.setEnabled(True)

    def _parse_gt(self):
        try:
            params = _parse_gt_file(self.gt_file_edit.text())
        except Exception as exc:
            QMessageBox.critical(self, "Parse error", f"Could not parse ground-truth file:\n{exc}")
            return
        self.file_true_params = params
        # Populate the true-parameter panel where names match
        try:
            panel_vals = {}
            for spec in PARAM_SPECS:
                if spec.key in params:
                    panel_vals[spec.key] = params[spec.key]
            self.true_panel.set_values(panel_vals)
        except Exception:
            pass
        self.gt_hint.setText(
            f"Loaded {len(params)} true parameter(s) from {Path(self.gt_file_edit.text()).name}"
        )
        self.gt_hint.setStyleSheet(f"color: {GREEN}; font-size: 10pt;")

    # ------------------------------------------------------------------ config
    def _build_config(self) -> dict:
        true_vals = self.true_panel.values()
        # If a file was parsed, those true values take precedence for comparison
        if self.file_true_params:
            true_vals = dict(self.file_true_params)
        return {
            "ground_truth_mode": self.gt_mode_combo.currentText().lower(),
            "ground_truth_file": self.gt_file_edit.text().strip(),
            "true_params": true_vals,
            "initial_kind": self.init_kind_combo.currentText(),
            "dynamic": self.dynamic_cb.isChecked(),
            "passes": self._table_to_passes(),
            "compute_hessian": self.compute_hess_cb.isChecked(),
            "int_param_ranges": self.config.int_param_ranges,
            "ext_param_ranges": self.config.ext_param_ranges,
            "optimizer": self.opt_combo.currentText(),
            "n_jobs_simulation": 1,
            "n_jobs_inference": 1,
            "n_jobs_per_pass": -1,
            "checkpoint_str": self.ckpt_edit.text().strip() or "./checkpoints_inverse",
            "t_sim_max": float(self.tmax_edit.text() or self.config.t_sim_max),
        }

    def _save_config(self):
        fn, _ = QFileDialog.getSaveFileName(self, "Save config", "inference_config.json", "JSON (*.json)")
        if fn:
            try:
                self.config = InferenceConfig.from_dict(self._build_config())
                self.config.save(fn)
                self._show_status(f"Config saved to {fn}")
            except Exception as exc:
                QMessageBox.critical(self, "Save error", str(exc))

    def _load_config(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Load config", "", "JSON (*.json)")
        if not fn:
            return
        try:
            cfg = InferenceConfig.load(fn)
            self.config = cfg
            self._apply_config_to_ui(cfg)
            self._show_status(f"Config loaded from {fn}")
        except Exception as exc:
            QMessageBox.critical(self, "Load error", str(exc))

    def _apply_config_to_ui(self, cfg):
        idx = 0 if cfg.ground_truth_mode == "synthetic" else 1
        self.gt_mode_combo.setCurrentIndex(idx)
        self.gt_file_edit.setText(cfg.ground_truth_file or "")
        self.true_panel.set_values(dict(cfg.true_params))
        self.init_kind_combo.setCurrentText(cfg.initial_kind)
        self.dynamic_cb.setChecked(cfg.dynamic)
        self.tmax_edit.setText(str(cfg.t_sim_max))
        self.opt_combo.setCurrentText(cfg.optimizer)
        self.compute_hess_cb.setChecked(cfg.compute_hessian)
        self.ckpt_edit.setText(cfg.checkpoint_str or "./checkpoints_inverse")
        self._clear_table()
        for p in cfg.passes:
            self._add_row(
                p.get("name", "Pass"),
                ", ".join(p.get("params", [])),
                self._filter_to_subset(p.get("data_filter", "all")),
                self._fixed_to_text(p.get("fixed_params", {})),
            )

    # ------------------------------------------------------------------ run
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
        self._show_status(f"Inference #{seq} cancelled.")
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
        self._show_status(
            f"Inference #{seq} finished. Passed: {result.get('passed', 0)}, "
            f"Failed: {result.get('failed', 0)}"
        )

    # ------------------------------------------------------------------ results
    def _populate_results(self, result):
        rs = result.get("results_summary", [])
        # Determine param keys from the *_true columns
        param_keys = []
        if rs:
            for k in rs[0].keys():
                if k.endswith("_true") and not k.startswith("_"):
                    param_keys.append(k[:-5])
        # Table
        cols = ["int_idx", "status", "converged"] \
            + [f"{p} true" for p in param_keys] \
            + [f"{p} inferred" for p in param_keys] \
            + [f"{p} err%" for p in param_keys] \
            + [f"{p} σ" for p in param_keys]
        self.results_table.setColumnCount(len(cols))
        self.results_table.setHorizontalHeaderLabels(cols)
        self.results_table.setRowCount(len(rs))
        for i, r in enumerate(rs):
            self.results_table.setItem(i, 0, QTableWidgetItem(str(r.get("int_idx"))))
            self.results_table.setItem(i, 1, QTableWidgetItem(str(r.get("status"))))
            self.results_table.setItem(i, 2, QTableWidgetItem(str(r.get("converged"))))
            off = 3
            for p in param_keys:
                self.results_table.setItem(i, off, QTableWidgetItem(
                    f"{r.get(p+'_true')}" if r.get(p+'_true') is not None else "—"))
                off += 1
            for p in param_keys:
                self.results_table.setItem(i, off, QTableWidgetItem(
                    f"{r.get(p+'_inferred')}" if r.get(p+'_inferred') is not None else "—"))
                off += 1
            for p in param_keys:
                e = r.get(p + "_rel_error")
                self.results_table.setItem(i, off, QTableWidgetItem(
                    f"{(e*100 if e is not None else float('nan')):.2f}%" if e is not None else "—"))
                off += 1
            for p in param_keys:
                s = r.get(p + "_sigma")
                self.results_table.setItem(i, off, QTableWidgetItem(
                    f"{s:.3e}" if s is not None else "—"))
                off += 1

        # Plot: rel error vs index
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
                self._show_step(0)
            else:
                self.step_slider.setRange(0, 0)
                self.hess_text.setPlainText("No trajectory available for this run.")

    # ------------------------------------------------------------------ hessian tab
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
        lines = []
        if traj and "F_global" in traj:
            F = traj["F_global"]
            X = traj.get("X_global", [])
            step = min(max(step, 0), len(F) - 1)
            lines.append(f"Step {step}: loss = {F[step]:.6e}")
            if step < len(X):
                lines.append(f"x = {[float(v) for v in np.asarray(X[step]).ravel()]}")
        else:
            lines.append("No trajectory available for this run.")

        # Hessian info per requirement 7.1
        opt = r.get("optimizer_result")
        hess_inv = r.get("hess_inv")
        hessian = r.get("hessian")
        covariance = r.get("covariance")

        lines.append("")
        lines.append("--- Hessian ---")
        if hess_inv is not None:
            # Quasi-Newton: show the optimizer-provided inverse Hessian estimate
            lines.append("Source: optimizer inverse Hessian (quasi-Newton estimate)")
            lines.append(f"hess_inv =\n{np.asarray(hess_inv)}")
        elif hessian is not None:
            lines.append("Source: numerical Hessian (final step)")
            lines.append(f"hessian =\n{np.asarray(hessian)}")
            if covariance is not None:
                lines.append(f"covariance =\n{np.asarray(covariance)}")
        else:
            lines.append("No Hessian available. Enable 'Compute numerical Hessian' or "
                         "use a quasi-Newton optimizer.")

        self.hess_text.setPlainText("\n".join(lines))

    def _recompute_hessian_final(self):
        """Display the numerical Hessian at the final optimum (default step)."""
        if self.result is None:
            return
        rs = self.result.get("results_summary", [])
        if not rs:
            return
        r = rs[0]
        hessian = r.get("hessian")
        covariance = r.get("covariance")
        opt = r.get("optimizer_result")
        hess_inv = r.get("hess_inv")
        lines = ["Numerical Hessian at final optimum:"]
        if hess_inv is not None:
            lines.append("(Quasi-Newton hess_inv shown instead:)")
            lines.append(f"hess_inv =\n{np.asarray(hess_inv)}")
        if hessian is not None:
            lines.append(f"hessian =\n{np.asarray(hessian)}")
            if covariance is not None:
                lines.append(f"covariance =\n{np.asarray(covariance)}")
            se = np.sqrt(np.abs(np.diag(covariance))) if covariance is not None else None
            if se is not None:
                lines.append(f"std_errors = {se}")
        if hessian is None and hess_inv is None:
            lines.append("No Hessian computed (compute_hessian off or not quasi-Newton).")
        self.hess_text.setPlainText("\n".join(lines))

    def _compute_hessian_step(self):
        """On-demand numerical Hessian, defaulting to the final step."""
        if self.result is None:
            return
        rs = self.result.get("results_summary", [])
        if not rs:
            return
        r = rs[0]
        step = self.step_slider.value()
        traj = r.get("trajectory")
        opt = r.get("optimizer_result")
        hess_inv = r.get("hess_inv")

        lines = []
        if hess_inv is not None:
            lines.append("Quasi-Newton optimizer: showing optimizer inverse Hessian (hess_inv).")
            lines.append(f"hess_inv =\n{np.asarray(hess_inv)}")
        else:
            # On-demand numerical Hessian defaults to final step
            hessian = r.get("hessian")
            covariance = r.get("covariance")
            lines.append("On-demand numerical Hessian (defaulting to final step):")
            if hessian is not None:
                lines.append(f"hessian =\n{np.asarray(hessian)}")
                if covariance is not None:
                    lines.append(f"covariance =\n{np.asarray(covariance)}")
                    se = np.sqrt(np.abs(np.diag(covariance)))
                    lines.append(f"std_errors = {se}")
            else:
                lines.append("No numerical Hessian available. Re-run with "
                             "'Compute numerical Hessian' enabled.")
        if traj and "X_global" in traj:
            X = traj["X_global"]
            step = min(max(step, 0), len(X) - 1)
            lines.append(f"Selected step {step}: x = {[float(v) for v in np.asarray(X[step]).ravel()]}")
        self.hess_text.setPlainText("\n".join(lines))

    def closeEvent(self, event):
        self.controller.shutdown()
        super().closeEvent(event)
