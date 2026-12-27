# RheoFlag — Python

Python code for the viscoelastic filament model: forward simulation
(`forward/`), parameter inference (`inference/`), model infrastructure
(`models/`, `model_api/`, `model_plugins/`, `gui_common/`), paper figure
scripts (`figures/`), and two PySide6/PyQtGraph GUIs.

## GUIs

Install dependencies once, then launch either GUI:

```bash
cd Python
python -m pip install -r requirements.txt
python -m pip install joblib dill plotly kaleido  # also imported by scripts/figures
export PYTHONPATH=.
```

Required: Python ≥ 3.9. `requirements.txt` covers the core GUI/simulation
packages; `joblib` and `dill` are imported by simulation/inference, `plotly`
is used by figure scripts, and `kaleido` enables PDF/PNG export.

### Forward GUI — live filament simulator

```bash
python forward_filament_app.py
```

Launcher for `forward.forward_gui.app`; plugin/view code in
`model_plugins/filament/`, shared shell in `gui_common/forward_window.py`.

- **Static / Dynamic modes** — SciPy `root` (static) or `solve_ivp` (dynamic)
  with selectable methods and solver controls; dynamic mode exposes the linked
  time grid (`T_min`, `T_max`, `N_T`, `dT`) and `T_sim_max`.
- **Parameters** — collapsible Internal, External and Simulation groups with
  log-aware sliders/inputs, zero positions where applicable, and a direction
  dial for `psi`.
- **Initial position** — named shapes (`Straight`, `Proximal bend`,
  `Second bend`), Python initial-position scripts (`initial_position(N)`),
  persistent scripts (`SCRIPT_NAME`, `SCRIPT_SAVE = True`), or **Current**.
- **Views and transforms** — `Full filament`, `Filament Tip`, `PCA` (non-static)
  and `Spatial Fourier`, plus loaded transform scripts
  (`compress(trace)` / `transform(trace)`).
- **Playback and output** — play/pause, time scrubber, speed multiplier, plot
  settings/log-aware autofit, JSON/NPZ trace import/export, plot PNG export and
  resettable presets.
- **Shortcuts** — `Ctrl+Return` Simulate, `Ctrl+P` play/pause, `Esc` cancel.

Example scripts are in `forward/forward_gui/examples/`.

### Inverse GUI — parameter inference

```bash
python inverse_filament_app.py
```

Launcher for `inference.inverse_gui.app`; plugin/view code in
`model_plugins/filament/`, shared shell in `gui_common/inverse_window.py`.

- **Setup** — collapsible parameter panel with Experiment/Inference modes;
  ground-truth internal parameters and initial condition; batch external and
  simulation conditions in **Product** or **Rows** mode, paired **1-to-1** or
  combined as a **Product**; simulation **Optimal** frequency-adapted grid
  action; section and full presets as JSON.
- **Inference configuration** — editable Passes table (Name, Infer parameters,
  Filter, Guess, Fixed), pass presets, and optimizer choices: Basin-hopping,
  Dual annealing (including three-pass), L-BFGS-B, Nelder-Mead, Powell, SLSQP,
  with optimizer options and **Compute final hessian**.
- **Inference steps** — inferred parameter trajectories or relative error
  (**Value | Error**), loss versus global step, initial guesses and true
  references; clicking a trace selects the matching result.
- **Loss landscape** — **Loss scan** over one parameter with linear/log spacing
  and quantity **Loss**, **Gradient (dL/dp)** or **Hessian (d²L/dp²)**;
  **Compute loss function** evaluates and plots the scan with optimizer traces.
- **Filament** — per-pass playback for non-live results: pass selector, truth
  and inferred traces, iteration playback, time playback for dynamic passes,
  and a **Static** / **Dynamic** badge.
- **Inspector** — collapsible/resizable bottom panel with **Results** and
  **Log** tabs, pass-grouped result tree, detail card (`True | Inferred |
  Error | σ | Converged`), synchronized plot/tree/Filament selection, unread
  log badge, and content-aware auto-fit height.

## Scripts and APIs

Non-GUI code is importable modules; the only command-line entry points are the
two GUI launchers and `python -m figures.figures`.

| Module | Purpose and main symbols |
|---|---|
| `forward/simulation.py` | Forward grids and datasets: `simulate_grid`, `GroundTruthDataset`, `resolve_simulation_conditions`, `make_ground_truth_*`, `make_sim_params_for_w0` |
| `models/core.py`, `models/filament.py` | `Model`, `ModelList`, `SimpleModel`, `SquareModel`; `ViscoElasticFilament`, `ViscoElasticFilament_Simulate`, `StraightLine`, `Bend`, `ProximalBend`, `SecondBend` |
| `inference/engine.py` | `InferenceEngine`, `InferenceResult`, `make_bounds`, `compute_hessian_bounded` |
| `inference/passes.py` | `PassSpec`, `elastic_viscous_passes`, `single_pass`, `run_passes` |
| `inference/workflow.py` | `run_workflow`, `infer_grid`, `ResultsTable`, `workflow_elastic_viscous_general`, `workflow_elastic_viscous_simulation` |
| `inference/optimizers.py` | `basinhopping_optimizer`, `dual_annealing_optimizer` (+ multistart/three-pass), `lbfgsb_optimizer`, `nelder_mead_optimizer`, `powell_optimizer`, `slsqp_optimizer`, `rel_mse` |
| `inference/transforms.py` | `to_log10_scale`, `from_log10_scale`, `to_bounded_scale`, `from_bounded_scale`, `to_log10_bounded_scale`, `from_log10_bounded_scale` |
| `inference/loss_scan.py` | `compute_loss_scan`, `finite_difference_derivatives`, scan-grid helpers |
| `figures/figures.py` | Plotly helpers (`plot_fig_*`, `plot_vid_S5c`, `CheckEquilibrium`) and full-suite `__main__` |
| `figures/fig_*.py`, `check_equilibrium.py` | Import-only per-figure helpers re-exporting from `figures.figures` |
| `figures/io.py`, `style.py` | `FigureRecord`, `save_figure`; publication styling |

### Forward simulation

```python
from forward.simulation import simulate_grid

dataset = simulate_grid(
    int_param_ranges={"Sp4": [0.5, 1.0, 2.0]},
    ext_param_ranges={"A": [1e-3, 1e-2], "w0": [0.0, 1.0]},
    n_jobs=1,
    checkpoint_str="./Paper/Results/my_simulation",
)
```

`GroundTruthDataset` holds one entry per `(int_idx, ext_idx)` with `get`,
`by_int`, `by_ext`, `n_int`, `n_ext`, and `save(path)` / `load(path)`.
`w0 == 0` conditions are static; `w0 > 0` are dynamic. Batch options mirror the
inverse GUI (`ext_batch_mode`, `ext_param_rows`, `sim_batch_mode`,
`sim_param_ranges`, `sim_param_rows`, `combine_mode`). Parameter dictionaries
can be built with `make_ground_truth_int_params`, `make_ground_truth_ext_params`,
`make_ground_truth_sim_params` and `make_sim_params_for_w0`.

### Inference

```python
from inference.workflow import run_workflow
from inference.passes import elastic_viscous_passes

out = run_workflow(
    int_param_ranges={"Sp4": [1.0], "tau_b": [0.5]},
    ext_param_ranges={"A": [1e-2], "w0": [0.0, 1.0]},
    pass_specs=elastic_viscous_passes(["Sp4"], ["tau_b"]),
    compute_hessian=False,
    n_jobs_simulation=1,
    n_jobs_inference=1,
    checkpoint_str="./Paper/Results/my_run",
)
for row in out["results_table"]:
    print(row.param, row.true, row.inferred, row.rel_error, row.converged)
```

- `run_workflow` simulates once, then calls `infer_grid` over cached ground
  truths. `infer_grid(dataset, pass_specs, ...)` runs joint inference over batch
  conditions per pass and returns a `ResultsTable` with iteration, `to_dicts()`,
  `to_full_dicts()`, `to_csv(path)` and `load_csv(path)`.
- `elastic_viscous_passes(elastic_params, viscous_params)` runs the default
  elastic pass (`min(w0)`, viscous fixed to zero) then viscous pass (`w0 > 0`);
  `single_pass(params)` infers all parameters in one pass. `PassSpec` accepts a
  `data_filter` (`"w0_min"`, `"w0_gt_0"`, `"w0_eq_0"`, `"all"` or a callable).
- For one run, use `InferenceEngine(...).run(...)`; `InferenceResult` provides
  `params`, `loss`, `converged`, `hessian`, `covariance`, `std_errors`,
  `n_iter`, `trajectory` and `optimizer_result`.
- `compute_loss_scan(config)` evaluates loss/gradient/Hessian over a 1D
  parameter grid; config keys include `loss_scan_param`, `loss_scan_min`,
  `loss_scan_max`, `loss_scan_points`/`loss_scan_step`, `loss_scan_spacing`
  (`linear`/`log`), `loss_scan_quantity` and batch/ground-truth settings.
- The backward-compatible `workflow_elastic_viscous_general` and
  `workflow_elastic_viscous_simulation` wrappers return the dict shapes used by
  the figure scripts.

### Figures

```bash
python -m figures.figures   # regenerate full figure suite (long-running)
```

`figures/figures.py` writes figures to `Paper/Figures` and cached results to
`Paper/Results` using repository-relative `FIGURES_DIR`/`RESULTS_DIR`.
Per-figure modules are import helpers, for example:

```python
from figures.fig_5 import plot_fig_5
from figures.check_equilibrium import CheckEquilibrium
```

Modules: `fig_1`, `fig_2`, `fig_3`, `fig_5`, `fig_6`, `fig_s1`, `fig_s4`,
`fig_s5`, `fig_s6a`, `fig_s6b`, `fig_s6c`, `fig_vid_s5c` and
`check_equilibrium`. `figures/io.py` provides `FigureRecord`/`save_figure` and
`figures/style.py` publication styling.

## Key parameters

**Internal:** `Sp4`, `k0`, `Beta`, `tau_b`, `tau_s`, `gamma`, `N`, plus initial
condition (`Straight`, `Proximal bend`, `Second bend`).

**External:** `A`, `w0` (`0` = static), `psi` (units of π).

**Simulation:** `T_min`, `T_max`, `N_T` / `dT`, `T_sim_max`.
