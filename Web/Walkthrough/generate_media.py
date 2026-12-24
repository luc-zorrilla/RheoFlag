#!/usr/bin/env python3
"""Generate RheoFlag walkthrough media from the actual Python solver.

Outputs (written to ``RheoFlag/Web/public/walkthrough/``):
  relaxation.mp4       + relaxation.webp
  steady-bend.webp
  oscillatory-flow.mp4 + oscillatory-flow.webp
  viscous-filament.mp4 + viscous-filament.webp
  inverse-recovery.webp

The three dynamic clips use the same four preset configurations as the web
lab's ``PRESETS`` table.  The inverse figure runs a fresh reduced inference
(one parameter, ``Sp4``) against a steady-bend equilibrium and evaluates the
cost landscape on a log-spaced grid.

Requires NumPy, SciPy, Matplotlib, Pillow, ffmpeg, and the Python physics core
in ``../../Python``.  Run from anywhere:

    python3 Web/Walkthrough/generate_media.py
"""

from __future__ import annotations

import copy
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

RHEO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_CORE = RHEO_ROOT / "Python"
OUT_DIR = RHEO_ROOT / "Web" / "public" / "walkthrough"
if str(PYTHON_CORE) not in sys.path:
    sys.path.insert(0, str(PYTHON_CORE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from PIL import Image
from scipy.optimize import minimize

from forward.forward_gui.simulator import run_simulation, states_to_geometry
from inference.engine import InferenceEngine
from inference.workflow import _default_loss_fn
from models.filament import StraightLine, ViscoElasticFilament_FlowParams_ScalarBending

# ---------------------------------------------------------------------------
# Theme (matches assets/css/theme.css in the portfolio)
# ---------------------------------------------------------------------------
BG = "#0c1422"
PANEL = "#111827"
GRID = "#ffffff14"
TEXT = "#f3f7f5"
SOFT = "#c8d3d0"
MUTED = "#9ca3af"
GREEN = "#05df72"
LIME = "#a3e635"
ORANGE = "#ff9d3c"
PURPLE = "#8b5cf6"
BLUE = "#60a5fa"

FILAMENT_CMAP = LinearSegmentedColormap.from_list("filament", [GREEN, LIME, ORANGE])

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "axes.unicode_minus": False,
        "savefig.facecolor": BG,
        "figure.facecolor": BG,
    }
)

# ---------------------------------------------------------------------------
# Shared simulation setup (matches Web/src/main.ts PRESETS)
# ---------------------------------------------------------------------------
N_SEGMENTS = 10
FIXED = {
    "N": N_SEGMENTS,
    "k0": 1e12,
    "gamma": 2.0,
    "T_min": 0.0,
    "T_sim_max": 60.0,
}

PRESETS = {
    "Relaxation": {
        "dynamic": True,
        "initial_kind": "Proximal bend",
        "A": 0.0,
        "w0": 0.0,
        "psi": np.pi / 2,
        "Sp4": 1.0,
        "Beta": 0.0,
        "tau_b": 0.0,
        "tau_s": 0.0,
        "T_max": 10.0,
        "N_T": 200,
    },
    "Steady bend": {
        "dynamic": False,
        "initial_kind": "Straight",
        "A": 0.1,
        "w0": 0.0,
        "psi": np.pi / 2,
        "Sp4": 1.0,
        "Beta": 0.0,
        "tau_b": 0.0,
        "tau_s": 0.0,
        "T_max": 10.0,
    },
    "Oscillatory flow": {
        "dynamic": True,
        "initial_kind": "Proximal bend",
        "A": 0.1,
        "w0": 1.0,
        "psi": np.pi / 2,
        "Sp4": 1.0,
        "Beta": 0.0,
        "tau_b": 0.0,
        "tau_s": 0.0,
        "T_max": 10.0,
        "N_T": 200,
    },
    "Viscous filament": {
        "dynamic": True,
        "initial_kind": "Proximal bend",
        "A": 0.1,
        "w0": 1.0,
        "psi": np.pi / 2,
        "Sp4": 1.0,
        "Beta": 0.0,
        "tau_b": 1.0,
        "tau_s": 1.0,
        "T_max": 10.0,
        "N_T": 200,
    },
}

FPS = 30
DURATION_S = 5.0
FIG_SIZE = (10.0, 5.2)
DPI = 100


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _figure_array(fig: plt.Figure) -> np.ndarray:
    """Draw a Matplotlib figure and return its RGB buffer (H, W, 3)."""
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return np.ascontiguousarray(rgba[:, :, :3])


def _save_webp(rgb: np.ndarray, path: Path, quality: int = 90) -> None:
    Image.fromarray(rgb).save(path, format="WEBP", quality=quality, method=6)


def _style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED, labelsize=11, length=3, width=0.8)
    ax.grid(True, color=GRID, linewidth=0.6)
    for spine in ax.spines.values():
        spine.set_color(GRID)


def _preset_params(name: str) -> dict:
    return {**FIXED, **copy.deepcopy(PRESETS[name])}


def _flow_arrows(ax: plt.Axes, *, steady: bool = False):
    """Background arrows visualising the imposed transverse flow."""
    xs = np.linspace(0.7, 7.1, 5)
    ys = np.linspace(0.7, 7.1, 5)
    X, Y = np.meshgrid(xs, ys)
    if steady:
        X, Y = np.meshgrid(np.linspace(0.45, 2.75, 4), np.linspace(0.9, 8.5, 6))
        U = np.zeros_like(X)
        V = np.full_like(X, 0.9)
        alpha = 0.42
    else:
        U = np.zeros_like(X)
        V = np.zeros_like(X)
        alpha = 0.35
    quiver = ax.quiver(
        X,
        Y,
        U,
        V,
        angles="xy",
        scale_units="xy",
        scale=1.0,
        color=BLUE,
        alpha=alpha,
        width=0.0046,
        headwidth=3.4,
        headlength=4.2,
        headaxislength=3.7,
        zorder=0,
    )
    return quiver, X, Y


def _update_flow(quiver, X, Y, params: dict, t: float) -> None:
    A = float(params["A"])
    if A <= 0:
        quiver.set_UVC(np.zeros_like(X), np.zeros_like(X))
        return
    w0 = float(params["w0"])
    psi = float(params["psi"])
    amp = A * (np.sin(w0 * t) if w0 > 0 else 1.0)
    # Stretch the tiny physical flow amplitude so the direction/phase is visible.
    scale = 6.5
    U = np.full_like(X, scale * amp * np.cos(psi))
    V = np.full_like(X, scale * amp * np.sin(psi))
    quiver.set_UVC(U, V)


def _plot_preset_snapshot(ax: plt.Axes, tr, params: dict, *, frame: int = 0) -> None:
    """Static steady-bend figure: shape, reference line and flow arrows."""
    nodes = tr.nodes[frame]
    n = nodes.shape[0] - 1
    ax.set_xlim(-0.55, 3.25)
    ax.set_ylim(-0.55, 9.45)
    ax.set_aspect("equal")
    _style_axes(ax)

    ax.plot(nodes[:, 0], nodes[:, 1], color=GRID, lw=0.8, zorder=1)
    if float(params["A"]) > 0:
        quiver, X, Y = _flow_arrows(ax, steady=True)
        _update_flow(quiver, X, Y, params, 0.0)

    segs = np.stack([nodes[:-1], nodes[1:]], axis=1)
    lc = LineCollection(
        segs,
        cmap=FILAMENT_CMAP,
        norm=Normalize(0, 1),
        linewidths=5.4,
        capstyle="round",
        zorder=3,
    )
    lc.set_array(np.linspace(0, 1, n))
    ax.add_collection(lc)
    ax.scatter(nodes[:, 0], nodes[:, 1], s=22, color=TEXT, zorder=4)
    ax.scatter(nodes[0, 0], nodes[0, 1], s=72, color=GREEN, zorder=5, edgecolors=BG, linewidths=1)
    ax.scatter(nodes[-1, 0], nodes[-1, 1], s=78, color=ORANGE, zorder=6, edgecolors=BG, linewidths=1)
    ax.set_title("Equilibrium shape", color=TEXT, loc="left", fontsize=16, fontweight="bold", pad=9)


# ---------------------------------------------------------------------------
# Forward preset clips
# ---------------------------------------------------------------------------
def render_forward_clip(name: str, slug: str) -> None:
    params = _preset_params(name)
    tr = run_simulation(params, params["initial_kind"])
    times = tr.time
    nodes_all = tr.nodes
    tip_all = nodes_all[:, -1, :]
    n_t, n_nodes = tip_all.shape[0], nodes_all.shape[1]
    n_seg = n_nodes - 1

    fig = plt.figure(figsize=FIG_SIZE, dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0.05, 0.075, 0.44, 0.825], facecolor=PANEL)
    ax.set_xlim(-0.45, 7.55)
    ax.set_ylim(-0.45, 7.55)
    ax.set_aspect("equal")
    _style_axes(ax)

    # Reference straight initial configuration (45 degrees for proximal bend).
    ax.plot([0, n_seg / np.sqrt(2)], [0, n_seg / np.sqrt(2)], color="#ffffff26", lw=1.2, ls=(0, (4, 4)), zorder=1)

    quiver = None
    if float(params["A"]) > 0:
        quiver, X_flow, Y_flow = _flow_arrows(ax, steady=False)

    segs = np.stack([nodes_all[0, :-1], nodes_all[0, 1:]], axis=1)
    lc = LineCollection(
        segs,
        cmap=FILAMENT_CMAP,
        norm=Normalize(0, 1),
        linewidths=5.4,
        capstyle="round",
        zorder=3,
    )
    lc.set_array(np.linspace(0, 1, n_seg))
    ax.add_collection(lc)
    node_scatter = ax.scatter(nodes_all[0, :, 0], nodes_all[0, :, 1], s=21, color=TEXT, zorder=4)
    base_scatter = ax.scatter(
        [nodes_all[0, 0, 0]], [nodes_all[0, 0, 1]], s=75, color=GREEN, zorder=5, edgecolors=BG, linewidths=1
    )
    tip_scatter = ax.scatter(
        [nodes_all[0, -1, 0]], [nodes_all[0, -1, 1]], s=82, color=ORANGE, zorder=6, edgecolors=BG, linewidths=1
    )
    trail, = ax.plot([], [], color=ORANGE, lw=1.7, alpha=0.62, zorder=2)
    ax.text(
        0.045,
        0.955,
        name,
        transform=ax.transAxes,
        color=TEXT,
        fontsize=25,
        fontweight="bold",
        va="top",
        ha="left",
        zorder=10,
    )

    # Right panel: tip coordinates over time.
    ax2 = fig.add_axes([0.55, 0.15, 0.41, 0.72], facecolor=PANEL)
    _style_axes(ax2)
    t_plot = times[1:]
    x_plot = tip_all[1:, 0]
    y_plot = tip_all[1:, 1]
    ax2.plot(t_plot, x_plot, color=GREEN, lw=2.1, label="tip x")
    ax2.plot(t_plot, y_plot, color=ORANGE, lw=2.1, label="tip y")
    vline = ax2.axvline(times[1], color="#93c5fd", lw=1.0, alpha=0.7)
    dot_x, = ax2.plot([times[1]], [x_plot[0]], "o", color=GREEN, ms=5.6, zorder=5, markeredgecolor=BG, markeredgewidth=0.8)
    dot_y, = ax2.plot([times[1]], [y_plot[0]], "o", color=ORANGE, ms=5.6, zorder=5, markeredgecolor=BG, markeredgewidth=0.8)
    ax2.set_xlim(0, times[-1])
    ax2.set_ylim(6.54, 7.12)
    ax2.set_xlabel("time", color=MUTED, fontsize=12.5, labelpad=4)
    ax2.set_title("Tip coordinates", color=TEXT, loc="left", fontsize=15.5, fontweight="bold", pad=8)
    ax2.legend(
        facecolor=PANEL,
        edgecolor=GRID,
        labelcolor=TEXT,
        fontsize=11,
        loc="upper right",
        framealpha=0.85,
        handlelength=1.5,
        borderpad=0.45,
    )

    n_frames = int(round(FPS * DURATION_S))
    poster_frame = int(round(0.45 * (n_frames - 1)))
    output_mp4 = OUT_DIR / f"{slug}.mp4"
    output_webp = OUT_DIR / f"{slug}.webp"

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to encode the walkthrough clips.")
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{int(FIG_SIZE[0] * DPI)}x{int(FIG_SIZE[1] * DPI)}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame in range(n_frames):
            progress = frame / (n_frames - 1)
            # Start at the first integrated sample (t > 0) and end at T_max.
            s = 1.0 + progress * (n_t - 2.0)
            i0 = int(np.floor(s))
            i1 = min(i0 + 1, n_t - 1)
            a = s - i0
            nodes = nodes_all[i0] * (1.0 - a) + nodes_all[i1] * a
            tip = tip_all[i0] * (1.0 - a) + tip_all[i1] * a
            t_now = times[i0] * (1.0 - a) + times[i1] * a

            lc.set_segments(np.stack([nodes[:-1], nodes[1:]], axis=1))
            node_scatter.set_offsets(nodes)
            base_scatter.set_offsets(nodes[:1])
            tip_scatter.set_offsets(tip[None, :])

            trail_pts = tip_all[1 : i0 + 1]
            if trail_pts.size:
                chain = np.vstack([trail_pts, tip[None, :]])
            else:
                chain = tip[None, :]
            trail.set_data(chain[:, 0], chain[:, 1])

            if quiver is not None:
                _update_flow(quiver, X_flow, Y_flow, params, t_now)

            vline.set_xdata([t_now, t_now])
            dot_x.set_data([t_now], [tip[0]])
            dot_y.set_data([t_now], [tip[1]])

            rgb = _figure_array(fig)
            if frame == poster_frame:
                _save_webp(rgb, output_webp)
            proc.stdin.write(rgb.tobytes())
    finally:
        proc.stdin.close()
        ret = proc.wait()
        plt.close(fig)
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed while encoding {output_mp4} (exit {ret})")


def render_steady_bend() -> None:
    params = _preset_params("Steady bend")
    tr = run_simulation(params, params["initial_kind"])

    fig = plt.figure(figsize=FIG_SIZE, dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0.055, 0.075, 0.36, 0.845], facecolor=PANEL)
    _plot_preset_snapshot(ax, tr, params)

    ax2 = fig.add_axes([0.49, 0.075, 0.47, 0.845], facecolor=BG)
    ax2.axis("off")
    ax2.text(
        0.02,
        0.945,
        "STEADY TRANSVERSE FLOW",
        color=GREEN,
        fontsize=11.5,
        fontfamily="DejaVu Sans Mono",
        fontweight="bold",
        va="top",
    )
    ax2.text(0.02, 0.85, "Steady bend", color=TEXT, fontsize=27, fontweight="bold", va="top")
    ax2.text(
        0.02,
        0.68,
        r"$A = 0.1,\quad \omega_0 = 0,\quad \psi = \pi/2$",
        color=SOFT,
        fontsize=17,
        va="top",
    )
    ax2.text(
        0.02,
        0.57,
        r"$Sp^4 = 1,\quad \tau_b = \tau_s = 0,\quad N = 10$",
        color=SOFT,
        fontsize=17,
        va="top",
    )
    ax2.text(
        0.02,
        0.42,
        f"Tip position  ({tr.nodes[-1, -1, 0]:.2f}, {tr.nodes[-1, -1, 1]:.2f})",
        color=ORANGE,
        fontsize=17,
        fontweight="bold",
        va="top",
    )
    ax2.text(
        0.02,
        0.29,
        "Equilibrium root solve\nwith stability check",
        color=MUTED,
        fontsize=13,
        va="top",
        linespacing=1.5,
    )
    rgb = _figure_array(fig)
    _save_webp(rgb, OUT_DIR / "steady-bend.webp")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Inverse problem figure
# ---------------------------------------------------------------------------
def _static_state(sp4: float, true_int: dict, ext: dict, sim: dict) -> np.ndarray:
    int_p = dict(true_int)
    int_p["Sp4"] = float(sp4)
    int_p["X_0"] = np.array(true_int["X_0"], dtype=float, copy=True)
    model = ViscoElasticFilament_FlowParams_ScalarBending(int_p, copy.deepcopy(ext), copy.deepcopy(sim))
    vals = np.asarray(model.simulate_single()["value"], dtype=float).ravel()
    if not np.isfinite(vals).all():
        raise RuntimeError(f"Static solve failed at Sp4={sp4}")
    return vals


def render_inverse_figure() -> None:
    N = N_SEGMENTS
    true_int = {
        "N": N,
        "Sp4": 1.0,
        "k0": 1e12,
        "bool_EI": True,
        "Beta": 0.0,
        "tau_b": 0.0,
        "tau_s": 0.0,
        "gamma": 2.0,
        "n_L": [0.0, 0.0],
        "m_L": 0.0,
        "X_0": StraightLine(N),
    }
    ext = {"Lambdas": None, "Zetas": None, "A": 0.1, "w0": 0.0, "psi": np.pi / 2}
    sim = {"T_span": (10.0, 10.0), "T_eval": np.array([10.0]), "method": "hybr", "T_sim_max": 60.0}

    gt = _static_state(1.0, true_int, ext, sim)
    start_sp4 = 0.25
    start_state = _static_state(start_sp4, true_int, ext, sim)
    start_loss = float(_default_loss_fn(start_state, gt))

    engine = InferenceEngine(
        model_class=ViscoElasticFilament_FlowParams_ScalarBending,
        ground_truths=[gt],
        ext_params_list=[ext],
        sim_params_list=[sim],
        loss_fn=_default_loss_fn,
        optimizer=minimize,
        optimizer_kwargs={},
        compute_hessian=False,
    )
    result = engine.run(
        initial_guess={"Sp4": start_sp4},
        ground_truth_int_params=true_int,
        param_keys_to_infer=["Sp4"],
    )
    inferred_sp4 = float(result.params["Sp4"])
    inferred_state = _static_state(inferred_sp4, true_int, ext, sim)
    inferred_loss = float(_default_loss_fn(inferred_state, gt))
    n_iter = int(result.n_iter)
    n_fev = int(getattr(result.optimizer_result, "nfev", 0))
    rel_err = abs(inferred_sp4 - 1.0) * 100.0

    # Cost landscape over a log-spaced grid of Sp4 values.
    grid = np.geomspace(0.03, 5.0, 121)
    losses = np.array(
        [
            _default_loss_fn(_static_state(float(sp), true_int, ext, sim), gt)
            for sp in grid
        ],
        dtype=float,
    )

    def shape_nodes(state: np.ndarray) -> np.ndarray:
        nodes, _ = states_to_geometry(state.reshape(N + 2, 1), N)
        return nodes[0]

    n_start = shape_nodes(start_state)
    n_obs = shape_nodes(gt)
    n_inf = shape_nodes(inferred_state)

    fig = plt.figure(figsize=FIG_SIZE, dpi=DPI, facecolor=BG)

    # Left: observed vs initial-guess vs inferred equilibrium shapes.
    ax = fig.add_axes([0.055, 0.09, 0.40, 0.84], facecolor=PANEL)
    _style_axes(ax)
    ax.set_aspect("equal")
    ax.set_xlim(-0.45, 8.6)
    ax.set_ylim(-0.45, 9.55)
    ax.plot(n_obs[:, 0], n_obs[:, 1], color=TEXT, lw=3.0, alpha=0.9, zorder=2, label="observed (Sp⁴ = 1)")
    ax.plot(n_inf[:, 0], n_inf[:, 1], color=GREEN, lw=2.0, ls=(0, (3, 2.3)), zorder=3, label=f"inferred ({inferred_sp4:.5f})")
    ax.plot(n_start[:, 0], n_start[:, 1], color=PURPLE, lw=2.2, ls=(0, (5, 2.5)), zorder=4, label=f"initial guess ({start_sp4:.2f})")
    ax.scatter([0], [0], s=50, color=GREEN, zorder=5, edgecolors=BG, linewidths=1)
    ax.scatter(n_obs[-1, 0], n_obs[-1, 1], s=48, color=ORANGE, zorder=6, edgecolors=BG, linewidths=1)
    ax.set_title("Equilibrium shape", color=TEXT, loc="left", fontsize=16.5, fontweight="bold", pad=9)
    leg = ax.legend(
        facecolor=PANEL,
        edgecolor=GRID,
        labelcolor=SOFT,
        fontsize=11.2,
        loc="lower right",
        framealpha=0.85,
        handlelength=2.2,
        borderpad=0.55,
    )
    for text in leg.get_texts():
        text.set_color(SOFT)

    # Right: cost landscape.
    ax2 = fig.add_axes([0.56, 0.34, 0.40, 0.57], facecolor=PANEL)
    _style_axes(ax2)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.plot(grid, np.maximum(losses, 1e-14), color=BLUE, lw=2.0, label="MSE loss")
    ax2.axvline(1.0, color=TEXT, ls=(0, (4, 3)), lw=1.1, alpha=0.55, label="true Sp⁴", zorder=1)
    ax2.scatter([start_sp4], [start_loss], s=58, color=PURPLE, edgecolors=BG, linewidths=1.1, zorder=6, label="start")
    ax2.scatter([inferred_sp4], [max(inferred_loss, 1e-14)], s=78, color=GREEN, edgecolors=BG, linewidths=1.1, zorder=7, label="inferred")
    ax2.set_xlim(0.025, 6.0)
    ax2.set_ylim(3e-12, 5.0)
    ax2.set_xticks([0.05, 0.1, 0.25, 0.5, 1, 2, 5])
    ax2.set_xticklabels(["0.05", "0.1", "0.25", "0.5", "1", "2", "5"])
    ax2.set_yticks([1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1e0])
    ax2.set_xlabel("Sp⁴", color=SOFT, fontsize=12.5, labelpad=5)
    ax2.set_ylabel("MSE loss", color=SOFT, fontsize=12.5, labelpad=5)
    ax2.set_title("Cost landscape", color=TEXT, loc="left", fontsize=16.5, fontweight="bold", pad=9)
    ax2.legend(
        facecolor=PANEL,
        edgecolor=GRID,
        labelcolor=SOFT,
        fontsize=10.2,
        loc="upper center",
        ncol=2,
        framealpha=0.85,
        columnspacing=1.0,
        handlelength=1.6,
        borderpad=0.45,
    )

    # Run metadata box below the cost landscape.
    ax_meta = fig.add_axes([0.56, 0.055, 0.40, 0.165], facecolor=PANEL)
    for spine in ax_meta.spines.values():
        spine.set_color(GRID)
    ax_meta.set_xticks([])
    ax_meta.set_yticks([])
    ax_meta.text(
        0.04,
        0.79,
        f"True Sp⁴ 1.000  ·  start {start_sp4:.3f}  ·  inferred {inferred_sp4:.5f}",
        color=TEXT,
        fontsize=10.2,
        va="center",
    )
    ax_meta.text(
        0.04,
        0.51,
        f"L-BFGS-B · {n_iter} iterations · {n_fev} model evaluations",
        color=MUTED,
        fontsize=10.2,
        va="center",
    )
    ax_meta.text(
        0.04,
        0.23,
        f"Relative error {rel_err:.3f}%",
        color=GREEN,
        fontsize=10.2,
        va="center",
    )

    rgb = _figure_array(fig)
    _save_webp(rgb, OUT_DIR / "inverse-recovery.webp")
    plt.close(fig)

    print(
        "Inverse recovery:",
        f"true=1 start={start_sp4} inferred={inferred_sp4:.6f}",
        f"loss_start={start_loss:.3e} loss_inferred={inferred_loss:.3e}",
        f"iters={n_iter} nfev={n_fev} rel_err={rel_err:.4f}%",
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Writing walkthrough media to {OUT_DIR}")

    for name, slug in [
        ("Relaxation", "relaxation"),
        ("Oscillatory flow", "oscillatory-flow"),
        ("Viscous filament", "viscous-filament"),
    ]:
        print(f"Rendering forward clip: {name}")
        render_forward_clip(name, slug)

    print("Rendering steady bend figure")
    render_steady_bend()

    print("Rendering inverse recovery figure")
    render_inverse_figure()
    print("Done.")


if __name__ == "__main__":
    main()
