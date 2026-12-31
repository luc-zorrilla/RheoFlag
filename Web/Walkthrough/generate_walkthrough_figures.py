#!/usr/bin/env python3
"""Generate theme-matched figures for the RheoFlag walkthrough.

The figures are simplified, dark-theme adaptations of the publication figures.
They are rebuilt from the saved simulation and inference artifacts in
``Paper/Results`` using the plotting logic from ``Python/figures/figures.py``.

Outputs (written to ``Web/Walkthrough/Figures/``):

  counterbend.webp
  tip-relaxation.webp
  harmonic-response.webp
  two-pass-inversion.webp
  inference-windows.webp

Requires NumPy, SciPy, Matplotlib and Pillow.  Run from anywhere:

    python3 Web/Walkthrough/generate_walkthrough_figures.py
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np

RHEO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_CORE = RHEO_ROOT / "Python"
RESULTS_DIR = RHEO_ROOT / "Paper" / "Results"
OUT_DIR = RHEO_ROOT / "Web" / "Walkthrough" / "Figures"

if str(PYTHON_CORE) not in sys.path:
    sys.path.insert(0, str(PYTHON_CORE))

import dill
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image
from scipy import stats
from scipy.optimize import curve_fit
from scipy.signal import find_peaks
from scipy.sparse.linalg import _interface as sparse_interface

# ---------------------------------------------------------------------------
# Legacy pickle compatibility
# ---------------------------------------------------------------------------
# The saved artifacts predate the package refactor.  Map their module names to
# the current modules, and tolerate old SciPy ``LinearOperator`` pickles that
# do not carry the newer ``_xp`` state entry.
def _patch_legacy_scipy_sparse() -> None:
    original_setstate = sparse_interface.LinearOperator.__setstate__

    def _setstate(self, state):
        if "_xp" not in state:
            self._xp = np
            self.__dict__.update(state)
        else:
            original_setstate(self, state)

    sparse_interface.LinearOperator.__setstate__ = _setstate


def _install_legacy_module_aliases() -> None:
    import inference.engine as inference_engine
    import models.core as models_core
    import models.filament as models_filament

    for alias, module in (
        ("ViscoElasticFilament_Models", models_filament),
        ("Inferences", inference_engine),
    ):
        alias_module = types.ModuleType(alias)
        for name in dir(module):
            if not name.startswith("__"):
                setattr(alias_module, name, getattr(module, name))
        sys.modules[alias] = alias_module

    models_alias = types.ModuleType("Models")
    for name in dir(models_core):
        if not name.startswith("__"):
            setattr(models_alias, name, getattr(models_core, name))
    for name in dir(models_filament):
        if not name.startswith("__") and not hasattr(models_alias, name):
            setattr(models_alias, name, getattr(models_filament, name))
    sys.modules["Models"] = models_alias


_patch_legacy_scipy_sparse()
_install_legacy_module_aliases()

from models.filament import X3N  # noqa: E402


# ---------------------------------------------------------------------------
# Theme (matches the portfolio walkthrough palette)
# ---------------------------------------------------------------------------
BG = "#0c1422"
PANEL = "#111827"
BORDER = "#ffffff22"
GRID = "#ffffff12"
TEXT = "#f3f7f5"
SOFT = "#c8d3d0"
MUTED = "#9ca3af"
GREEN = "#05df72"
ORANGE = "#ff9d3c"
PURPLE = "#8b5cf6"
BLUE = "#60a5fa"

PARAM_CMAP = LinearSegmentedColormap.from_list(
    "rheoflag_param", [PURPLE, BLUE, GREEN, ORANGE]
)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": False,
        "savefig.facecolor": BG,
        "figure.facecolor": BG,
        "text.color": SOFT,
        "axes.labelcolor": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": BORDER,
    }
)


def _load_model_list(result_name: str, index: int):
    path = (
        RESULTS_DIR
        / result_name
        / "artifacts"
        / "models"
        / f"int_{index}_pair_all.pkl"
    )
    with open(path, "rb") as handle:
        return dill.load(handle)


def _model_indices(result_name: str) -> list[int]:
    folder = RESULTS_DIR / result_name / "artifacts" / "models"
    indices = []
    for path in folder.glob("int_*_pair_all.pkl"):
        try:
            indices.append(int(path.name.split("_")[1]))
        except (IndexError, ValueError):
            continue
    return sorted(indices)


def _load_inference_result(result_name: str, index: int):
    path = (
        RESULTS_DIR
        / result_name
        / f"{result_name}_single_inference"
        / "artifacts"
        / "inference"
        / f"int_000_ext_{index:03d}.pkl"
    )
    with open(path, "rb") as handle:
        return dill.load(handle)[0]


def _sigma_map(result) -> dict[str, float]:
    std_errors = np.atleast_1d(np.asarray(result.std_errors, dtype=float))
    keys = list(result.params.keys())
    return {key: float(std_errors[i]) for i, key in enumerate(keys)}


def _style_axis(
    ax,
    xlabel: str,
    ylabel: str,
    *,
    xlog: bool = False,
    ylog: bool = False,
) -> None:
    ax.set_facecolor(PANEL)
    ax.set_xscale("log" if xlog else "linear")
    ax.set_yscale("log" if ylog else "linear")
    ax.set_xlabel(xlabel, color=SOFT, fontsize=12, labelpad=7)
    ax.set_ylabel(ylabel, color=TEXT, fontsize=12, labelpad=7)
    ax.tick_params(colors=MUTED, labelsize=10, length=4, width=0)
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    if xlog or ylog:
        ax.grid(True, which="minor", color="#ffffff08", linewidth=0.5)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
        spine.set_linewidth(0.8)
    ax.set_axisbelow(True)


def _style_legend(legend) -> None:
    legend.get_frame().set_facecolor(PANEL)
    legend.get_frame().set_edgecolor(BORDER)
    legend.get_frame().set_linewidth(0.8)
    for text in legend.get_texts():
        text.set_color(SOFT)


def _style_colorbar(colorbar, label: str, ticks: list[float]) -> None:
    colorbar.set_label(label, color=SOFT, fontsize=12, labelpad=8)
    colorbar.set_ticks(ticks)
    colorbar.ax.tick_params(colors=MUTED, labelsize=10, length=3, width=0)
    colorbar.outline.set_edgecolor(BORDER)
    colorbar.outline.set_linewidth(0.8)


def _save_figure(fig, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUT_DIR / f"{name}.png"
    webp_path = OUT_DIR / f"{name}.webp"
    fig.savefig(png_path, dpi=160, facecolor=BG, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    with Image.open(png_path) as image:
        image.convert("RGB").save(webp_path, "WEBP", quality=92, method=6)
    png_path.unlink()


# ---------------------------------------------------------------------------
# Figure 1 — counterbend
# ---------------------------------------------------------------------------
def make_counterbend() -> None:
    records = []
    for index in _model_indices("counterbend_simulations_only"):
        model_list = _load_model_list("counterbend_simulations_only", index)
        model = model_list.models[0]
        if model.sim_output is None:
            continue
        output = model.sim_output
        if isinstance(output, dict) and "value" in output:
            output = output["value"]
        values = np.atleast_1d(np.asarray(output))
        X_3N = X3N(values)
        N = X_3N.shape[0] // 3
        x = X_3N[:N, 0] / N
        y = X_3N[N : 2 * N, 0] / N
        beta = float(model.int_params["Beta"])
        records.append((beta, x, y * beta))

    records.sort(key=lambda item: item[0])
    betas = np.array([record[0] for record in records])
    norm = LogNorm(vmin=betas.min(), vmax=betas.max())

    sample_indices = np.linspace(0, len(records) - 1, 13, dtype=int)
    selected = [records[i] for i in sample_indices]

    fig, ax = plt.subplots(figsize=(9.4, 5.5), constrained_layout=True)
    for beta, x, y_scaled in selected:
        ax.plot(
            x,
            y_scaled * 1e6,
            color=PARAM_CMAP(norm(beta)),
            linewidth=2.1,
            solid_capstyle="round",
            alpha=0.96,
        )

    ax.axvline(0.5, color="#ffffff26", linewidth=1.0, linestyle=(0, (3, 4)), zorder=1)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-2.0, 106.0)
    ax.set_xticks(np.linspace(0.0, 1.0, 6))
    _style_axis(
        ax,
        r"$x / L$",
        r"$y / L \times \beta\quad [10^{-6}]$",
    )

    scalar_map = plt.cm.ScalarMappable(norm=norm, cmap=PARAM_CMAP)
    scalar_map.set_array([])
    colorbar = fig.colorbar(
        scalar_map,
        ax=ax,
        pad=0.02,
        fraction=0.042,
        ticks=[0.1, 0.3, 1.0, 3.0, 10.0],
    )
    _style_colorbar(
        colorbar,
        r"$\beta$",
        [0.1, 0.3, 1.0, 3.0, 10.0],
    )
    colorbar.ax.set_yticklabels(["0.1", "0.3", "1", "3", "10"])

    _save_figure(fig, "counterbend")


# ---------------------------------------------------------------------------
# Figure 2 — tip relaxation and recovered dominant timescale
# ---------------------------------------------------------------------------
def make_tip_relaxation() -> None:
    records = []
    for index in _model_indices("bending_relaxation_simulations_only"):
        model_list = _load_model_list("bending_relaxation_simulations_only", index)
        model = model_list.models[0]
        if model.sim_output is None:
            continue
        output = model.sim_output
        if isinstance(output, dict) and "value" in output:
            output = output["value"]
        values = np.atleast_1d(np.asarray(output))
        if values.ndim != 2 or values.shape[1] < 2:
            continue

        X_3N = np.transpose(
            np.array([X3N(values[:, t]) for t in range(values.shape[1])]).squeeze()
        )
        N = X_3N.shape[0] // 3
        tau_b = float(model.int_params["tau_b"])
        T_eval = np.asarray(model.sim_params["T_eval"], dtype=float)
        y_tip = X_3N[2 * N - 1, :] / X_3N[2 * N - 1, 0]
        y_plot = y_tip / np.max(y_tip)

        slope, *_ = stats.linregress(T_eval, np.log(y_tip))
        tau_fit = -1.0 / slope
        records.append((tau_b, T_eval, y_plot, tau_fit))

    records.sort(key=lambda item: item[0])
    tau_values = np.array([record[0] for record in records])
    tau_fitted = np.array([record[3] for record in records])
    norm = LogNorm(vmin=tau_values.min(), vmax=tau_values.max())
    tau_eh = tau_fitted[0]

    fig, (ax_left, ax_right) = plt.subplots(
        1,
        2,
        figsize=(10.8, 4.8),
        gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.34},
        constrained_layout=True,
    )

    for tau_b, T_eval, y_plot, _ in records:
        ax_left.plot(
            T_eval,
            y_plot,
            color=PARAM_CMAP(norm(tau_b)),
            linewidth=2.1,
            solid_capstyle="round",
            alpha=0.96,
        )
    ax_left.set_ylim(5e-4, 1.3)
    _style_axis(
        ax_left,
        r"$t$",
        r"$y / y_{\max}$",
        ylog=True,
    )
    ax_left.ticklabel_format(axis="x", style="plain")
    ax_left.set_xticks([1000, 4000, 7000, 10000])
    ax_left.set_xticklabels(["1k", "4k", "7k", "10k"])

    scalar_map = plt.cm.ScalarMappable(norm=norm, cmap=PARAM_CMAP)
    scalar_map.set_array([])
    colorbar = fig.colorbar(
        scalar_map,
        ax=ax_left,
        pad=0.025,
        fraction=0.05,
        ticks=[1e-3, 1e1, 1e3, 1e5],
    )
    _style_colorbar(colorbar, r"$\tau_b$", [1e-3, 1e1, 1e3, 1e5])

    tau_grid = np.logspace(-3, 9, 400)
    ax_right.plot(
        tau_grid,
        np.full_like(tau_grid, tau_eh),
        color=BLUE,
        linewidth=1.8,
        linestyle=(0, (5, 3)),
        label=r"$\tau_{EH}$",
    )
    ax_right.plot(
        tau_grid,
        tau_grid,
        color=PURPLE,
        linewidth=1.8,
        linestyle=(0, (1.5, 3)),
        label=r"$\tau_b$",
    )
    ax_right.plot(
        tau_grid,
        tau_grid + tau_eh,
        color=ORANGE,
        linewidth=2.2,
        label=r"$\tau_{EH} + \tau_b$",
    )
    ax_right.scatter(
        tau_values,
        tau_fitted,
        s=42,
        color=GREEN,
        edgecolor=BG,
        linewidth=1.4,
        zorder=5,
        label="fitted",
    )
    ax_right.set_xlim(1e-3, 1e6)
    ax_right.set_ylim(1e-3, 2e6)
    _style_axis(
        ax_right,
        r"$\tau_b^{\mathrm{sim}}$",
        r"$\tau_b^{\mathrm{fit}}$",
        xlog=True,
        ylog=True,
    )
    legend = ax_right.legend(
        loc="lower right",
        fontsize=9.5,
        frameon=True,
        framealpha=0.92,
        borderpad=0.6,
        labelspacing=0.4,
        handlelength=2.0,
    )
    _style_legend(legend)

    _save_figure(fig, "tip-relaxation")


# ---------------------------------------------------------------------------
# Figure 3 — harmonic tip response and spring–dashpot fit
# ---------------------------------------------------------------------------
def make_harmonic_response() -> None:
    records = []
    for index in _model_indices("harmonic_response_tip_amplitude_simulations_only"):
        model_list = _load_model_list(
            "harmonic_response_tip_amplitude_simulations_only", index
        )
        if not model_list.models:
            continue
        tau_b = float(model_list.models[0].int_params["tau_b"])
        w0_values = []
        peaks = []
        for model in model_list.models:
            if model.sim_output is None:
                continue
            output = model.sim_output
            if isinstance(output, dict) and "value" in output:
                output = output["value"]
            values = np.atleast_1d(np.asarray(output))
            if values.size <= 1:
                continue
            X_3N = np.transpose(
                np.array([X3N(values[:, t]) for t in range(values.shape[1])]).squeeze()
            )
            N = X_3N.shape[0] // 3
            y_tip = np.abs(X_3N[2 * N - 1, :] / N)
            peak_indices, _ = find_peaks(y_tip)
            if peak_indices.size == 0:
                peak_vals = np.array([np.max(y_tip)])
            else:
                top = peak_indices[np.argsort(y_tip[peak_indices])[-20:]]
                peak_vals = y_tip[top]
            w0_values.append(float(model.ext_params["w0"]))
            peaks.append(np.nanmean(peak_vals))
        records.append(
            (tau_b, np.asarray(w0_values, dtype=float), np.asarray(peaks, dtype=float))
        )

    records.sort(key=lambda item: item[0])
    global_max = max(np.nanmax(record[2]) for record in records)
    tau_values = np.array([record[0] for record in records])
    norm = LogNorm(vmin=tau_values.min(), vmax=tau_values.max())

    def harmonic_fit(frequency, tau):
        return 1.0 / np.sqrt(1.0 + (tau * frequency) ** 2)

    fig, ax = plt.subplots(figsize=(9.2, 5.6), constrained_layout=True)
    for tau_b, w0, peaks in records:
        y_norm = peaks / global_max
        mask = np.isfinite(y_norm) & np.isfinite(w0) & (w0 > 0)
        if not np.any(mask):
            continue
        color = PARAM_CMAP(norm(tau_b))
        ax.scatter(
            w0[mask],
            y_norm[mask],
            s=15,
            color=color,
            alpha=0.86,
            edgecolors="none",
            zorder=3,
        )
        popt, _ = curve_fit(
            harmonic_fit,
            w0[mask],
            y_norm[mask],
            p0=[1.0 / np.sqrt(w0[mask].min() * w0[mask].max())],
            bounds=(0, np.inf),
        )
        x_fit = np.logspace(
            np.log10(w0[mask].min()), np.log10(w0[mask].max()), 500
        )
        ax.plot(
            x_fit,
            harmonic_fit(x_fit, popt[0]),
            color=color,
            linewidth=2.2,
            zorder=4,
        )

    _style_axis(
        ax,
        r"$\omega_0$",
        r"normalized tip amplitude",
        xlog=True,
        ylog=True,
    )

    scalar_map = plt.cm.ScalarMappable(norm=norm, cmap=PARAM_CMAP)
    scalar_map.set_array([])
    colorbar = fig.colorbar(
        scalar_map,
        ax=ax,
        pad=0.02,
        fraction=0.042,
        ticks=[1e0, 1e2, 1e4, 1e6],
    )
    _style_colorbar(colorbar, r"$\tau_b$", [1e0, 1e2, 1e4, 1e6])

    _save_figure(fig, "harmonic-response")


# ---------------------------------------------------------------------------
# Figure 4 — two-pass inversion schematic
# ---------------------------------------------------------------------------
def _rounded_box(ax, x, y, width, height, *, face, edge, linewidth=1.1, radius=0.02):
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0.0,rounding_size={radius}",
        mutation_aspect=0.48,
        facecolor=face,
        edgecolor=edge,
        linewidth=linewidth,
        zorder=2,
    )
    ax.add_patch(patch)
    return patch


def make_two_pass_inversion() -> None:
    fig = plt.figure(figsize=(10.8, 4.5), facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    cards = [
        {
            "x": 0.03,
            "accent": GREEN,
            "pass": "PASS 1  ·  ELASTIC",
            "title": "Static or slow flow",
            "subtitle": "Infer the elastic parameters",
            "chips": [
                (r"$S_p^4$", "bending stiffness"),
                (r"$\beta$", "shear / bending stiffness"),
            ],
            "kind": "static",
        },
        {
            "x": 0.56,
            "accent": PURPLE,
            "pass": "PASS 2  ·  VISCOUS",
            "title": "Time-varying flow",
            "subtitle": "Infer viscous timescales · elastic fixed",
            "chips": [
                (r"$\tau_b$", "bending viscosity"),
                (r"$\tau_s$", "shear viscosity"),
            ],
            "kind": "dynamic",
        },
    ]

    card_y = 0.2
    card_w = 0.41
    card_h = 0.72

    for card in cards:
        x = card["x"]
        accent = card["accent"]
        _rounded_box(
            ax,
            x,
            card_y,
            card_w,
            card_h,
            face=PANEL,
            edge=BORDER,
            radius=0.025,
        )

        ax.text(
            x + 0.032,
            card_y + card_h - 0.075,
            card["pass"],
            color=accent,
            fontsize=9.5,
            fontweight="bold",
            fontfamily="DejaVu Sans Mono",
            va="center",
            zorder=4,
        )
        ax.text(
            x + 0.032,
            card_y + card_h - 0.155,
            card["title"],
            color=TEXT,
            fontsize=17.5,
            fontweight="bold",
            va="center",
            zorder=4,
        )
        ax.text(
            x + 0.032,
            card_y + card_h - 0.235,
            card["subtitle"],
            color=MUTED,
            fontsize=10.3,
            va="center",
            zorder=4,
        )

        # Small schematic glyph.
        gx0 = x + 0.055
        gx1 = x + card_w - 0.055
        gy = card_y + 0.335
        if card["kind"] == "static":
            t = np.linspace(0, 1, 160)
            curve_y = gy + 0.09 * t**2.1
            ax.plot(
                np.linspace(gx0, gx1, 160),
                np.full_like(t, gy),
                color="#ffffff18",
                linewidth=1.0,
                zorder=3,
            )
            ax.plot(
                np.linspace(gx0, gx1, 160),
                curve_y,
                color=accent,
                linewidth=3.0,
                solid_capstyle="round",
                zorder=4,
            )
            ax.scatter(
                [gx0],
                [gy],
                s=34,
                color=BG,
                edgecolor=accent,
                linewidth=2.0,
                zorder=5,
            )
            ax.scatter(
                [gx1],
                [curve_y[-1]],
                s=36,
                color=accent,
                zorder=5,
            )
        else:
            t = np.linspace(0, 1, 160)
            wave = gy + 0.05 * np.sin(2.0 * np.pi * 2.35 * t)
            ax.plot(
                np.linspace(gx0, gx1, 160),
                np.full_like(t, gy),
                color="#ffffff18",
                linewidth=1.0,
                zorder=3,
            )
            ax.plot(
                np.linspace(gx0, gx1, 160),
                wave,
                color=accent,
                linewidth=3.0,
                solid_capstyle="round",
                zorder=4,
            )
            envelope_x = np.linspace(gx0, gx1, 160)
            envelope = np.abs(np.sin(2.0 * np.pi * 2.35 * (envelope_x - gx0) / (gx1 - gx0)))
            envelope_y = gy + 0.05 * envelope
            ax.plot(
                envelope_x,
                envelope_y,
                color=accent,
                linewidth=0.9,
                alpha=0.32,
                linestyle=(0, (2, 3)),
                zorder=3,
            )

        chip_y = card_y + 0.065
        chip_h = 0.115
        chip_w = (card_w - 0.064 - 0.02) / 2
        for chip_index, (symbol, description) in enumerate(card["chips"]):
            chip_x = x + 0.032 + chip_index * (chip_w + 0.02)
            _rounded_box(
                ax,
                chip_x,
                chip_y,
                chip_w,
                chip_h,
                face="#0d182b",
                edge=f"{accent}66",
                linewidth=0.9,
                radius=0.016,
            )
            ax.text(
                chip_x + 0.018,
                chip_y + chip_h - 0.041,
                symbol,
                color=TEXT,
                fontsize=14.0,
                va="center",
                zorder=4,
            )
            ax.text(
                chip_x + 0.018,
                chip_y + 0.031,
                description,
                color=MUTED,
                fontsize=8.3,
                va="center",
                zorder=4,
            )

    arrow = FancyArrowPatch(
        (0.447, 0.57),
        (0.553, 0.57),
        arrowstyle="-|>",
        mutation_scale=18,
        linewidth=1.8,
        color=SOFT,
        zorder=5,
    )
    ax.add_patch(arrow)
    ax.text(
        0.5,
        0.665,
        r"fix $S_p^4,\ \beta$",
        color=SOFT,
        fontsize=10.0,
        ha="center",
        va="center",
        zorder=5,
    )

    ax.text(
        0.5,
        0.09,
        r"each pass fits the same forward model: minimise the mismatch between observations $D$ and prediction $M(\mathbf{p})$",
        color=MUTED,
        fontsize=10.0,
        ha="center",
        va="center",
    )

    _save_figure(fig, "two-pass-inversion")


# ---------------------------------------------------------------------------
# Figure 5 — elastic and viscous inference windows
# ---------------------------------------------------------------------------
def make_inference_windows() -> None:
    # Elastic sweep: A = 10**linspace(-6, -1, 6), increasing with file index.
    elastic_A = 10 ** np.linspace(-6, -1, 6)
    elastic_bending = []
    elastic_shear = []
    elastic_combined = []
    for index in range(6):
        bending = _sigma_map(
            _load_inference_result("BendingElasticity", index)
        )["Sp4"]
        shear = _sigma_map(_load_inference_result("ShearElasticity", index))[
            "Beta"
        ]
        combined_sigmas = _sigma_map(
            _load_inference_result("BendingShearElasticity", index)
        )
        elastic_bending.append(bending)
        elastic_shear.append(shear)
        elastic_combined.append(
            np.hypot(combined_sigmas["Sp4"], combined_sigmas["Beta"])
        )

    # Viscous sweep: w0 = 10**(-linspace(-6, 6, 13)) = 1e6 ... 1e-6.
    # Sort ascending by frequency for plotting.
    viscous_w0 = 10 ** np.linspace(-6, 6, 13)
    viscous_bending = []
    viscous_shear = []
    viscous_combined = []
    for w0 in viscous_w0:
        index = int(round(6 - np.log10(w0)))
        bending = _sigma_map(
            _load_inference_result("BendingViscosity", index)
        )["tau_b"]
        shear = _sigma_map(
            _load_inference_result("ShearViscosity", index)
        )["tau_s"]
        combined_sigmas = _sigma_map(
            _load_inference_result("BendingShearViscosity", index)
        )
        viscous_bending.append(bending)
        viscous_shear.append(shear)
        viscous_combined.append(
            np.hypot(combined_sigmas["tau_b"], combined_sigmas["tau_s"])
        )

    fig, (ax_elastic, ax_viscous) = plt.subplots(
        1,
        2,
        figsize=(10.8, 4.8),
        gridspec_kw={"wspace": 0.3},
        constrained_layout=True,
    )

    def plot_series(ax, x, series, labels):
        styles = [
            (GREEN, "o", "-", labels[0]),
            (ORANGE, "s", "-", labels[1]),
            (PURPLE, "D", (0, (4, 2.5)), labels[2]),
        ]
        for (color, marker, linestyle, label), y in zip(styles, series):
            y_array = np.asarray(y, dtype=float)
            mask = np.isfinite(y_array) & (y_array > 0)
            ax.plot(
                x[mask],
                y_array[mask],
                color=color,
                marker=marker,
                markersize=6.2,
                markerfacecolor=color,
                markeredgecolor=BG,
                markeredgewidth=0.8,
                linewidth=2.0,
                linestyle=linestyle,
                label=label,
                zorder=3,
            )

    plot_series(
        ax_elastic,
        elastic_A,
        [elastic_bending, elastic_shear, elastic_combined],
        [r"$S_p^4$", r"$\beta$", r"$(S_p^4,\ \beta)$"],
    )
    plot_series(
        ax_viscous,
        viscous_w0,
        [viscous_bending, viscous_shear, viscous_combined],
        [r"$\tau_b$", r"$\tau_s$", r"$(\tau_b,\ \tau_s)$"],
    )

    _style_axis(
        ax_elastic,
        r"flow amplitude $A$",
        r"normalized uncertainty $\sigma(p)/p_{\mathrm{true}}$",
        xlog=True,
        ylog=True,
    )
    ax_elastic.set_ylim(0.55, 12.0)
    ax_elastic.set_xticks([1e-6, 1e-4, 1e-2, 1e-1])
    ax_elastic.legend(
        loc="upper left",
        fontsize=9.2,
        frameon=True,
        framealpha=0.92,
        borderpad=0.55,
        labelspacing=0.35,
        handlelength=1.8,
        ncol=1,
    )
    _style_legend(ax_elastic.get_legend())

    _style_axis(
        ax_viscous,
        r"flow frequency $\omega_0$",
        r"normalized uncertainty $\sigma(\tau)/\tau_{\mathrm{true}}$",
        xlog=True,
        ylog=True,
    )
    ax_viscous.set_ylim(0.6, 3e6)
    ax_viscous.set_xticks([1e-6, 1e-4, 1e-2, 1e0, 1e2, 1e4, 1e6])
    ax_viscous.legend(
        loc="upper right",
        fontsize=9.2,
        frameon=True,
        framealpha=0.92,
        borderpad=0.55,
        labelspacing=0.35,
        handlelength=1.8,
    )
    _style_legend(ax_viscous.get_legend())

    _save_figure(fig, "inference-windows")


def main() -> None:
    make_counterbend()
    make_tip_relaxation()
    make_harmonic_response()
    make_two_pass_inversion()
    make_inference_windows()
    print(f"Wrote walkthrough figures to {OUT_DIR}")
    for path in sorted(OUT_DIR.glob("*.webp")):
        with Image.open(path) as image:
            print(f"  {path.name:24s} {image.size[0]}x{image.size[1]}")


if __name__ == "__main__":
    main()
