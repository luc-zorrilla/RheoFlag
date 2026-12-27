# RheoFlag — Python

Python simulation, inference and GUI code for the viscoelastic filament
problem.

The folder contains:

- **`models/`** — data-model classes (`Model`, `ModelList`, `SimpleModel`,
  `SquareModel`) and the viscoelastic filament model (`filament.py`).
- **`model_api/`** — Qt-free contracts for parameter schemas, simulation
  requests/traces, model adapters and forward/inverse GUI plugins.
- **`model_plugins/`** — model registry and the filament implementation
  (`model_plugins/filament/`: adapter, backend, GUI plugin and inverse view).
- **`gui_common/`** — reusable Qt/PySide6/PyQtGraph GUI infrastructure,
  including the generic `ForwardWindow` / `InverseWindow` shells, parameter
  panels, plot settings, workers and script handling.
- **`forward/`** — forward simulation layer: cached ground-truth generation
  (`simulation.py`) and the forward PySide6 GUI (`forward_gui/`).
- **`inference/`** — inference layer: `InferenceEngine`, `InferenceResult`,
  multi-pass orchestration (`passes.py`), grid inference (`workflow.py`),
  loss scanning (`loss_scan.py`), optimizers (`optimizers.py`), transforms
  (`transforms.py`) and the inverse-problem PySide6 GUI (`inverse_gui/`).
- **`figures/`** — figure scripts (`figures.py` + per-figure `fig_*.py`) that
  write paper figures to `Paper/Figures` and simulation results to
  `Paper/Results` at the repository root.
- **`forward_filament_app.py`**, **`inverse_filament_app.py`** — GUI launchers.
- **`requirements.txt`** — Python dependencies.

## Installation

```bash
cd Python
python -m pip install -r requirements.txt
# Additional packages imported by the current simulation/inference/figure code:
python -m pip install joblib dill plotly kaleido
```

Required: Python ≥ 3.9. `requirements.txt` lists the core dependencies
(`PySide6`, `pyqtgraph`, `numpy`, `scipy`, `matplotlib`, `markdown-it-py` and
`Pillow`). Simulation and inference also import `joblib` and `dill`; figure
scripts require `plotly`, with `kaleido` needed for Plotly PDF/PNG export.

Run scripts from the `Python` folder, or put that folder on `PYTHONPATH` when
importing from elsewhere:

```bash
export PYTHONPATH=.
```

The GUI launchers add the `Python` folder to `sys.path` automatically.

## Folder structure

```
Python/
├── forward_filament_app.py     launcher for the forward GUI
├── inverse_filament_app.py     launcher for the inverse GUI
├── models/
│   ├── core.py                 Model, ModelList, SimpleModel, SquareModel
│   └── filament.py             ViscoElasticFilament model
├── model_api/                  Qt-free schemas, traces and plugin contracts
├── model_plugins/
│   ├── __init__.py             model/plugin registry
│   └── filament/
│       ├── adapter.py          filament model adapter
│       ├── backend.py          simulation/inference backend entry points
│       ├── plugin.py           forward/inverse GUI plugin
│       └── inverse_view.py     Filament inverse pass view
├── gui_common/                 shared Qt/PyQtGraph shells and helpers
├── forward/
│   ├── simulation.py           simulate_grid, GroundTruthDataset, helpers
│   └── forward_gui/            forward GUI app, schema, widgets, examples
├── inference/
│   ├── engine.py               InferenceEngine, InferenceResult
│   ├── passes.py               PassSpec, elastic_viscous_passes, single_pass
│   ├── workflow.py             infer_grid, run_workflow, ResultsTable
│   ├── optimizers.py           basinhopping, dual annealing, local optimizers
│   ├── transforms.py           parameter transforms
│   ├── loss_scan.py            ground-truth loss/gradient/Hessian scans
│   └── inverse_gui/            inverse GUI app, config schema and widgets
├── figures/                    paper figure scripts
├── requirements.txt
└── README.md
```

## Architecture

The codebase is layered so additional mathematical models can reuse the GUI
shells without copying a window implementation:

- **`model_api/`** — Qt-free contracts for parameter schemas, simulation
  requests/traces, model adapters and forward/inverse GUI plugins.
- **`model_plugins/`** — model registry. `get_model_adapter()` lazily loads
  Qt-free model bindings; `get_forward_plugin()` / `get_inverse_plugin()`
  return the GUI contribution.
- **`gui_common/`** — reusable Qt/PyQtGraph infrastructure, including the
  generic `ForwardWindow` and `InverseWindow` shells driven by plugins.
- **`forward/forward_gui/`** and **`inference/inverse_gui/`** — filament GUI
  entry points and thin model-specific wrappers around the shared shells.

Model physics, inference and backend adapters stay Qt-free; model-specific
widgets, views and rendering are contributed by the plugin's GUI modules.

## Scripts and APIs

The non-GUI code is organized as importable Python modules. The only
command-line entry points are the two GUI launchers and
`python -m figures.figures`; the per-figure `fig_*.py` modules are import
helpers, not standalone scripts.

- **`forward/simulation.py`** — forward simulation and cached ground-truth
  datasets: `simulate_grid`, `GroundTruthDataset`, `GroundTruthEntry`,
  `resolve_simulation_conditions`, `model_params_only_flow`, and the
  `make_ground_truth_*` / `make_sim_params_for_w0` parameter helpers.
- **`models/core.py`** — base data-model and composition classes: `Model`,
  `ModelList`, `SimpleModel`, `SquareModel`.
- **`models/filament.py`** — viscoelastic filament physics and initial shapes:
  `ViscoElasticFilament`, `ViscoElasticFilament_Simulate`,
  `ViscoElasticFilament_FlowParams_ScalarBending`, `StraightLine`, `Bend`,
  `ProximalBend`, `SecondBend`.
- **`inference/engine.py`** — single-optimization engine: `InferenceEngine`,
  `InferenceResult`, `make_bounds`, `compute_hessian_bounded`.
- **`inference/passes.py`** — multi-pass orchestration: `PassSpec`,
  `elastic_viscous_passes`, `single_pass`, `run_passes`.
- **`inference/workflow.py`** — grid workflows and tabular results:
  `run_workflow`, `infer_grid`, `ResultsTable`, `ResultsTableRow`,
  `workflow_elastic_viscous_general` and `workflow_elastic_viscous_simulation`
  (backward-compatible wrappers used by the figure scripts).
- **`inference/optimizers.py`** — optimization algorithms and loss helpers:
  `basinhopping_optimizer`, `dual_annealing_optimizer`,
  `dual_annealing_optimizer_multistart`, `dual_annealing_optimizer_three_pass`,
  `lbfgsb_optimizer`, `nelder_mead_optimizer`, `powell_optimizer`,
  `slsqp_optimizer`, `identity_optimizer`, `rel_mse` and `rel_mse_loss_fn`.
- **`inference/transforms.py`** — parameter-scale transforms:
  `to_log10_scale`, `from_log10_scale`, `to_bounded_scale`,
  `from_bounded_scale`, `to_log10_bounded_scale`, `from_log10_bounded_scale`.
- **`inference/loss_scan.py`** — 1D ground-truth scans: `compute_loss_scan`
  (loss, gradient, Hessian), `finite_difference_derivatives`, and scan-grid
  validation/bounds helpers.
- **`figures/figures.py`** — Plotly plotting functions (`plot_fig_*`,
  `plot_vid_S5c`, `CheckEquilibrium`) and the full-suite `__main__` driver.
- **`figures/io.py`**, **`figures/style.py`** — figure persistence (`FigureRecord`,
  `save_figure`) and publication styling (`_publication_style`).
- **`figures/fig_*.py`**, **`figures/check_equilibrium.py`** — per-figure import
  modules that re-export individual helpers from `figures/figures.py`, for
  example `from figures.fig_5 import plot_fig_5` or
  `from figures.check_equilibrium import CheckEquilibrium`.

## Forward simulation

Generate a cached ground-truth dataset over a grid of internal × external
parameters:

```python
from forward.simulation import simulate_grid

dataset = simulate_grid(
    int_param_ranges={"Sp4": [0.5, 1.0, 2.0]},
    ext_param_ranges={"A": [1e-3, 1e-2], "w0": [0.0, 1.0]},
    n_jobs=1,
    checkpoint_str="./Paper/Results/my_simulation",
)
```

`simulate_grid` returns a `GroundTruthDataset` with one entry per
`(int_idx, ext_idx)` pair. Simulation results are written under
`checkpoint_str`. Conditions with `w0 == 0` are static equilibria; conditions
with `w0 > 0` are dynamic trajectories. Datasets can be cached with
`dataset.save(path)` and restored with `GroundTruthDataset.load(path)`, and
queried with `get(int_idx, ext_idx)`, `by_int(int_idx)`, `by_ext(ext_idx)`,
`n_int` and `n_ext`.

The batch helpers support the same Product/Rows and 1-to-1/Product conventions
as the inverse GUI through `ext_batch_mode`, `ext_param_rows`,
`sim_batch_mode`, `sim_param_ranges`, `sim_param_rows` and `combine_mode`.
`resolve_simulation_conditions` resolves those specifications directly.
Low-level single-run access is available through
`models.filament.ViscoElasticFilament_Simulate` and
`ViscoElasticFilament`; most scripts should use `simulate_grid` or the model
adapter so parameter construction and static/dynamic solver selection are
handled consistently.

You can also build ground-truth parameter dicts directly:

```python
from forward.simulation import (
    make_ground_truth_int_params,
    make_ground_truth_ext_params,
    make_sim_params_for_w0,
)

int_params = make_ground_truth_int_params(Sp4=1.0, N=10)
ext_params = make_ground_truth_ext_params(A=1e-2, w0=1.0)
sim_params = make_sim_params_for_w0(1.0)
```

## Inference

There are three ways to run inference, from high-level to low-level.

### 1. `run_workflow` — simulate + infer in one call (recommended entry point)

```python
from inference.workflow import run_workflow
from inference.passes import elastic_viscous_passes

out = run_workflow(
    int_param_ranges={"Sp4": [1.0], "tau_b": [0.5]},
    ext_param_ranges={"A": [1e-2], "w0": [0.0, 1.0]},
    pass_specs=elastic_viscous_passes(["Sp4"], ["tau_b"]),
    optimizer_kwargs=None,
    compute_hessian=False,
    n_jobs_simulation=1,
    n_jobs_inference=1,
    checkpoint_str="./Paper/Results/my_run",
)

print("passed:", out["passed"], "failed:", out["failed"])
for row in out["results_table"]:
    print(row.param, row.true, row.inferred, row.rel_error, row.converged)
```

`run_workflow` runs `simulate_grid` once, then `infer_grid` against the cached
ground truths. It returns a dict with `dataset`, `results_table`,
`results_table_rows`, `passed`, `failed` and batch metadata.

### 2. `infer_grid` — infer against an existing dataset

```python
from inference.workflow import infer_grid
from inference.passes import elastic_viscous_passes
from inference.optimizers import basinhopping_optimizer

table = infer_grid(
    dataset=dataset,
    pass_specs=elastic_viscous_passes(["Sp4"], ["tau_b"]),
    engine_kwargs={
        "optimizer": basinhopping_optimizer,
        "compute_hessian": False,
        "n_jobs": 1,
    },
    initial_guess={"Sp4": 0.5, "tau_b": 0.1},
)

rows = table.to_dicts()          # list of row dicts
table.to_csv("results.csv")      # save to CSV
```

For each internal model, `infer_grid` runs joint inference over all selected
batch conditions for each pass. Rows are emitted per `(int_idx, pass, param)`
and carry `n_conditions`, `ext_params_list` and `sim_params_list` metadata.
`ResultsTable` supports iteration, `to_dicts()`, `to_full_dicts()` (includes
Hessian/covariance/trajectory details), `to_csv(path)` and `load_csv(path)`.
The backward-compatible wrappers `workflow_elastic_viscous_general` and
`workflow_elastic_viscous_simulation` in `inference.workflow` return the
legacy dictionary shapes used by `figures/figures.py`.

### 3. `InferenceEngine` — single-optimization engine (low-level)

Configure once, call `.run()` repeatedly:

```python
from inference.engine import InferenceEngine
from models.core import SimpleModel
import numpy as np
from scipy.optimize import minimize

engine = InferenceEngine(
    model_class=SimpleModel,
    ground_truths=[np.array([15.0])],
    loss_fn=lambda pred, gt: float(
        np.mean((np.asarray(pred).ravel() - np.asarray(gt).ravel()) ** 2)
    ),
    ext_params_list=[3],
    sim_params_list=[None],
    optimizer=minimize,
    optimizer_kwargs=None,
    compute_hessian=False,
)

result = engine.run(
    initial_guess={"int_params": 1.0},
    ground_truth_int_params={"int_params": 15.0},
    param_keys_to_infer=["int_params"],
)

print(result.params)        # {'int_params': ...}
print(result.converged)     # True/False
print(result.loss)          # final objective value
```

`InferenceResult` fields: `params`, `loss`, `converged`, `message`, `hessian`,
`covariance`, `std_errors`, `n_iter`, `trajectory`, `optimizer_result`.

### Optimizers, transforms, and loss scans

- **Optimizers (`inference.optimizers`)** — `basinhopping_optimizer` (default),
  `dual_annealing_optimizer`, `dual_annealing_optimizer_multistart`,
  `dual_annealing_optimizer_three_pass`, plus local `lbfgsb_optimizer`,
  `nelder_mead_optimizer`, `powell_optimizer` and `slsqp_optimizer`.
  `rel_mse` and `rel_mse_loss_fn` provide the relative-MSE loss used by
  inference and figure diagnostics.
- **Transforms (`inference.transforms`)** — log10 and bounded-scale parameter
  transforms and their inverses (`to_log10_scale`, `from_log10_scale`,
  `to_bounded_scale`, `from_bounded_scale`, `to_log10_bounded_scale`,
  `from_log10_bounded_scale`), used to keep positive and bounded parameters
  well-scaled during optimization.
- **Loss scans (`inference.loss_scan`)** — `compute_loss_scan(config)` simulates
  a ground-truth dataset and evaluates the objective across a 1D internal
  parameter grid. Config keys include `loss_scan_param`, `loss_scan_min`,
  `loss_scan_max`, `loss_scan_points` or `loss_scan_step`,
  `loss_scan_spacing` (`linear`/`log`), `loss_scan_quantity`
  (`loss`/`gradient`/`hessian`), `true_params`, `base_ext_params` and batch
  options. It returns values, losses, gradients, Hessians and scan metadata.
  Lower-level grid and finite-difference helpers are exported from the same
  module.

### Two-pass vs single-pass inference

- **Two-pass (default)**: `elastic_viscous_passes(elastic_params,
  viscous_params)` runs an elastic pass on the lowest-frequency/elastic data
  (`min(w0)`, with viscous parameters fixed to zero) followed by a viscous pass
  on `w0 > 0`, which recovers viscosity without contaminating the elastic fit.
- **Single-pass**: `single_pass(["Sp4", "tau_b"])` infers all parameters in one
  pass over all data.

### PassSpec

```python
from inference.passes import PassSpec

ps = PassSpec(
    name="Elastic",
    params=["Sp4"],
    data_filter=lambda w0: w0 == 0.0,   # only w0 == 0 ground truths
    fixed_params={"tau_b": 0.0},        # held fixed in this pass
)
```

`data_filter` is a single-arg callable `w0 -> bool`. Passes with no params or
no matching data are skipped automatically. In the GUI, pass filters are named
(`min(w0)`, `w0 = 0`, `w0 > 0`, `all`) and resolve against the batch
conditions.

## GUIs

Two finished PySide6/PyQtGraph GUIs are provided, each with its own launcher at
the `Python` folder root.

### Forward GUI — live filament simulator

```bash
cd Python
python forward_filament_app.py
```

Launcher: `forward_filament_app.py` → `forward.forward_gui.app`.
Package: `forward/forward_gui/` (window shell in `gui_common/forward_window.py`,
filament view/plugin in `model_plugins/filament/` and
`forward/forward_gui/main_window.py`).

Features:

- **Static and Dynamic simulation modes.** Static equilibria call
  `scipy.optimize.root` (methods: `hybr`, `lm`, `broyden1`, `broyden2`,
  `anderson`, `linearmixing`, `diagbroyden`, `excitingmixing`, `krylov`,
  `df-sane`; default `hybr`) with solver tolerance and work-limit controls.
  Dynamic trajectories call `scipy.integrate.solve_ivp` (methods: `BDF`,
  `RK23`, `RK45`, `DOP853`, `Radau`, `LSODA`; default `BDF`) with relative and
  absolute tolerances, max step and initial step controls. Dynamic mode exposes
  the linked time grid (`T_min`, `T_max`, `N_T`, `dT`) and `T_sim_max`; static
  mode disables `w0` and the time grid.
- **Collapsible parameter groups.** Internal, External and Simulation
  parameters use log-aware sliders/inputs; `k0`, `Beta`, `tau_b`, `tau_s`,
  `A`, `w0` and `T` ranges include a zero position where applicable, and the
  flow angle `psi` is edited in units of π with a direction dial.
- **Initial position (`X0`) controls.** Named shapes (`Straight`,
  `Proximal bend`, `Second bend`), loading a Python script that defines
  `initial_position(N)` (returning `(N+1, 2)` node coordinates or the `(N+2,)`
  state vector), persistent script registration via `SCRIPT_NAME` /
  `SCRIPT_SAVE = True`, and **Current** to copy the current trace frame's
  state as the initial position.
- **Output transformation / view selector.** `Full filament` (filament shape
  and flow direction), `Filament Tip` (2D tip trajectory plus `x(t)` and
  `y(t)`), `PCA` (non-static traces only, with PCA mode selector; mode 0 is the
  mean shape), and `Spatial Fourier` (modulus and phase). Transformation
  scripts (`compress(trace)` or `transform(trace)` returning series data) can be
  loaded from `forward/forward_gui/examples/` or saved persistently and appear
  in the same selector.
- **Playback and plot controls.** Play/pause button, time scrubber, time
  readout and editable playback speed multiplier (for example `0.5x`, `1x`,
  `7x`). Plot settings and log-aware autofit are available per view.
  Per-view ranges and settings persist across frames.
- **Presets and export.** Reset, Save and Load presets capture parameters,
  simulation mode, solver selections, the full initial position vector and
  script references; built-in `Default (static)` and `Default (dynamic)`
  presets are included. Trace Import/Export supports JSON and compressed NPZ;
  `Save PNG` exports the plot area.
- **Shortcuts.** `Ctrl+Return` runs Simulate, `Ctrl+P` toggles playback and
  `Esc` cancels a running simulation.

Example scripts live in `forward/forward_gui/examples/`:
`custom_initial.py`, `tip_compression.py`, `spatial_fourier_transform.py`, plus
sample trace and preset JSON files.

### Inverse GUI — viscoelastic filament parameter inference

```bash
cd Python
python inverse_filament_app.py
```

Launcher: `inverse_filament_app.py` → `inference.inverse_gui.app`.
Package: `inference/inverse_gui/` (window shell in
`gui_common/inverse_window.py`, filament inverse view/plugin in
`model_plugins/filament/`).

Setup and controls:

- **Collapsible parameter panel.** The left setup panel collapses to a narrow
  vertical rail; width and collapse state are preserved. A pinned
  **Run inference** button stays visible, and the **Experiment | Inference**
  setup-mode switch keeps the scrolling form compact.
- **Ground truth.** The true internal parameters (`N`, `Sp4`, `k0`, `Beta`,
  `tau_b`, `tau_s`, `gamma`) and initial condition (`Straight`,
  `Proximal bend`) are edited in the Ground truth section. Built-in truth
  presets and JSON save/load are available in the section header.
- **Experimental Parameters.** Batch external parameters (`A`, `w0`, `psi`)
  and batch simulation parameters (`T_min`, `T_max`, `N_T`, `T_sim_max`) can
  each be authored in **Product** mode (comma-separated per-parameter value
  lists combined as a Cartesian product) or **Rows** mode (one full condition
  per table row, with Add/Remove). The two batches are paired **1-to-1** or
  combined as a **Product** (cross product). The simulation batch also offers
  an **Optimal** action that rebuilds one row per external condition using an
  optimal frequency-adapted time grid (`T_min = 10/w0`, `T_max = 20/w0`,
  `N_T = 101`) and pairs the batches 1-to-1. Experimental presets and JSON
  save/load are available in the section header.
- **Inference Parameters.** The editable Passes table defines each pass with
  Name, Infer parameters, Filter, Guess and Fixed columns (`+ Add pass` /
  `– Remove selected`). Filters include `min(w0) (elastic)`, `w0 = 0
  (elastic)`, `w0 > 0 (viscous)` and `all data`. Built-in pass presets include
  the default two-pass elastic + viscous workflow, a single `Sp4` pass and a
  single all-parameter pass. The optimizer selector offers Basin-hopping
  (default), Dual annealing, Dual annealing (three-pass), L-BFGS-B,
  Nelder-Mead, Powell and SLSQP; optimizer-specific controls are shown where
  available. **Compute final hessian** toggles numerical Hessian computation at
  the optimum (otherwise the optimizer-provided inverse Hessian is used).
  Inference-parameter and passes presets plus JSON save/load are available in
  their section headers.
- **Presets.** Footer **Reset**, **Save** and **Load** operate on the full
  inverse setup (ground truth, batches, passes, optimizer and Hessian
  settings). Built-in full presets include `Default (batch, two-pass)` and
  `Simple static (one-pass, Sp4)`; saved presets are JSON configs that round-trip
  through `InferenceConfig`.

Result views:

- **Inference steps.** Top plot shows inferred parameter trajectories along
  optimizer steps (or relative error with the **Value | Error** toggle); the
  bottom plot shows loss versus global step. Initial guesses, true-reference
  lines and completed/local trajectories are shown, and clicking a trace
  selects the matching result row.
- **Loss landscape.** **Loss scan** controls choose a parameter, central
  value, min/max bounds, number of points or step size, linear or log spacing,
  and quantity: **Loss**, **Gradient (dL/dp)** or **Hessian (d²L/dp²)** along
  the selected parameter scan grid. **Compute loss function** evaluates the
  ground-truth dataset and plots the scan together with selected-parameter
  optimizer trajectories and 1D gradient/Hessian markers.
- **Filament.** Available for non-live inference results with eligible pass
  entries. Shows one pass at a time with a pass selector, truth and inferred
  filament traces, and a **Static** / **Dynamic** badge. Each pass has
  independent iteration playback (using optimizer trajectory snapshots) and,
  for dynamic passes, time playback with a time slider and playback button.

Inspector:

- The bottom **Inspector** is a collapsible, resizable panel below the plots
  in a vertical splitter. It starts collapsed to a rail and opens automatically
  when results arrive; on narrow windows opening is deferred until the window
  is widened.
- **Results** and **Log** tabs are placed in the Inspector header on the
  right and are only visible while the Inspector panel is open. The Log tab
  shows an unread marker (`Log •`) and the collapsed rail shows an unread
  badge for new log output.
- The **Results** tab has a pass-grouped tree (`Pass N (name) · M cond.`)
  with one child row per parameter showing parameter, relative error and
  convergence status. Selecting a row updates the detail card with horizontal
  columns `True | Inferred | Error | σ | Converged`.
- Inspector selection is synchronized with the plots and the Filament pass
  view: selecting a parameter row highlights the matching parameter traces
  (dimming unrelated traces) and updates the Filament view to that pass;
  selecting a pass or clicking a plot trace updates the Inspector row.
- The Inspector auto-fits its height to the visible detail card and tree rows
  with no blank space below the rows, growing/shrinking as passes expand or
  collapse and as text wraps. Large result sets cap and scroll. Manual drag
  resizing is preserved across collapse/reopen and window resizing until a new
  inference result resets the Inspector to auto-fit.

## Figures

Figure scripts live in `figures/`. `figures/figures.py` contains the Plotly
plotting functions and the `__main__` driver, which runs forward simulations
and inference workflows, caches their outputs under `Paper/Results`, and
writes PDF and HTML figures to `Paper/Figures`:

```bash
cd Python
export PYTHONPATH=.
python -m figures.figures       # regenerate the full paper figure suite (long-running)
```

The full-suite command needs `plotly`, `dill`, `joblib` and (for PDF export)
`kaleido` in addition to the core requirements. Output paths are resolved
relative to the repository root via `FIGURES_DIR` and `RESULTS_DIR`
(`Paper/Figures`, `Paper/Results`), independent of the current working
directory.

Per-figure modules are import-only helpers that re-export the corresponding
plotting function from `figures.figures`:

- Forward/simulation figures: `fig_1.py` (`plot_fig_1`), `fig_2.py`
  (`plot_fig_2`), `fig_3.py` (`plot_fig_3`), `fig_s1.py` (`plot_fig_S1`),
  `fig_s4.py` (`plot_fig_S4`), `fig_s5.py` (`plot_fig_S5`) and
  `fig_vid_s5c.py` (`plot_vid_S5c`).
- Inference figures: `fig_5.py` (`plot_fig_5`), `fig_6.py` (`plot_fig_6`),
  and `fig_s6a.py` / `fig_s6b.py` / `fig_s6c.py` (`plot_fig_S6a`,
  `plot_fig_S6b`, `plot_fig_S6c`).
- Analytical helper: `check_equilibrium.py` exposes `CheckEquilibrium` for the
  small-deflection equilibrium solutions used by the benchmark figures.

For example:

```python
from figures.fig_5 import plot_fig_5
from figures.check_equilibrium import CheckEquilibrium
```

`figures/io.py` provides `FigureRecord` and `save_figure` for saving/replaying
figure data (JSON plus optional HTML/PNG), and `figures/style.py` provides the
shared publication styling. `figures/__init__.py` re-exports the plotting
helpers so `from figures import plot_fig_5` also works.

## Key parameters

**Internal:** `Sp4` (elasto-hydrodynamic timescale), `k0` (base elasticity),
`Beta` (shear elasticity), `tau_b` (bending viscosity), `tau_s` (shear
viscosity), `gamma` (drag ratio), `N` (segments); plus initial condition
(`Straight` or `Proximal bend` in the inverse GUI).

**External:** `A` (flow amplitude), `w0` (flow frequency; `0` = static),
`psi` (flow angle in units of π).

**Simulation:** `T_min`, `T_max`, `N_T` / `dT` (time grid), `T_sim_max`
(simulation wall-clock limit).
