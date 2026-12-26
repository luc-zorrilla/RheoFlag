# RheoFlag — Python

Python simulation and inference code for the viscoelastic filament inverse problem.

This folder contains the reorganized Python codebase:

- **`models/`** — data-model classes (`Model`, `ModelList`, `SimpleModel`, `SquareModel`) and the viscoelastic filament model (`filament.py`).
- **`forward/`** — forward simulation layer: ground-truth generation (`simulation.py`) and the forward PySide6 GUI (`forward_gui/`).
- **`inference/`** — inference layer: `InferenceEngine`, `InferenceResult`, multi-pass orchestration (`passes.py`), grid inference (`workflow.py`), optimizers (`optimizers.py`), transforms (`transforms.py`), and the inverse-problem PySide6 GUI (`inverse_gui/`).
- **`figures/`** — figure scripts (`figures.py` + per-figure `fig_*.py`) that produce the paper figures in `/Paper/Figures` and write simulation results to `/Paper/Results`.
- **`tests/`** — pytest suite.
- **`inverse_filament_app.py`**, **`live_filament_app.py`** — GUI launchers.

Old monolithic scripts (`Figures.py`, `Inferences.py`, `core.py`, etc.) have been archived/removed; the new engine (`inference/engine.py`) replaces them.

## Installation

```bash
cd /home/lyv/Work/OngoingProjects/LLM/RheoFlag/Python
pip install -r requirements.txt
```

Required: Python ≥ 3.9, plus `PySide6`, `pyqtgraph`, `numpy`, `scipy`, `matplotlib`, `markdown-it-py`, `Pillow`.

Set `PYTHONPATH` to this folder so the top-level packages (`models`, `forward`, `inference`, `figures`) import correctly:

```bash
export PYTHONPATH=/home/lyv/Work/OngoingProjects/LLM/RheoFlag/Python
```

## Folder structure

```
Python/
├── models/
│   ├── core.py          Model, ModelList, SimpleModel, SquareModel
│   └── filament.py      ViscoElasticFilament model
├── forward/
│   ├── simulation.py    simulate_grid, GroundTruthDataset, ground-truth helpers
│   └── forward_gui/     forward PySide6 GUI (was live_gui)
├── inference/
│   ├── engine.py        InferenceEngine, InferenceResult
│   ├── passes.py        PassSpec, elastic_viscous_passes, single_pass, run_passes
│   ├── workflow.py      infer_grid, run_workflow, ResultsTable
│   ├── optimizers.py    basinhopping, dual annealing, etc.
│   ├── transforms.py    parameter transforms
│   └── inverse_gui/     inverse-problem PySide6 GUI (was live_gui_inverse)
├── figures/             figure scripts; writes to /Paper/Figures and /Paper/Results
├── tests/               pytest suite
├── inverse_filament_app.py   launcher for the inverse GUI
├── live_filament_app.py      launcher for the forward GUI
└── requirements.txt
```

## Architecture

The codebase is layered so additional mathematical models can reuse the GUI
without copying a window implementation:

- **`model_api/`** — Qt-free contracts for parameter schemas, simulation
  requests/traces, model adapters and forward/inverse GUI plugins.
- **`model_plugins/`** — model registry. `get_model_adapter()` lazily loads
  Qt-free model bindings; `get_forward_plugin()` / `get_inverse_plugin()`
  return the GUI contribution. The viscoelastic filament implementation lives
  in `model_plugins/filament/` (`adapter.py`, `backend.py`, `plugin.py`).
- **`gui_common/`** — reusable Qt/PyQtGraph infrastructure, including shared
  parameter panels, plot settings, workers, script handling, and the generic
  `ForwardWindow` / `InverseWindow` shells driven by model plugins.
- **`forward/forward_gui/`** and **`inference/inverse_gui/`** — filament GUI
  entry points and thin compatibility wrappers around the generic shells;
  their themes and schema helpers re-export the shared implementations.

Model physics, inference and backend adapters stay Qt-free; model-specific
widgets, views and rendering are contributed by the plugin's GUI module.

## Forward simulation

Generate a cached ground-truth dataset over a grid of internal × external parameters:

```python
from forward.simulation import simulate_grid

dataset = simulate_grid(
    int_param_ranges={"Sp4": [0.5, 1.0, 2.0]},
    ext_param_ranges={"A": [1e-3, 1e-2], "w0": [0.0, 1.0]},
    n_jobs=1,
    checkpoint_str="./Paper/Results/my_simulation",
)
```

`simulate_grid` returns a `GroundTruthDataset` with one entry per `(int_idx, ext_idx)` pair. Simulation results are written under `checkpoint_str` (by default under `/Paper/Results`).

You can also build ground-truth parameter dicts directly:

```python
from forward.simulation import (
    make_ground_truth_int_params,
    make_ground_truth_ext_params,
    make_sim_params_for_w0,
)

int_params  = make_ground_truth_int_params(Sp4=1.0, N=10)
ext_params  = make_ground_truth_ext_params(A=1e-2, w0=1.0)
sim_params  = make_sim_params_for_w0(1.0)
```

## Inference

There are three ways to run inference, from high-level to low-level.

### 1. `run_workflow` — simulate + infer in one call (recommended entry point)

```python
from inference.workflow import run_workflow, elastic_viscous_passes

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
for row in out["results_table_rows"]:
    print(row.param, row.true, row.inferred, row.rel_error, row.converged)
```

`run_workflow` runs `simulate_grid` once, then `infer_grid` against the cached ground truths. It returns a dict with `dataset`, `results_table`, `results_table_rows`, `passed`, `failed`.

### 2. `infer_grid` — infer against an existing dataset

```python
from inference.workflow import infer_grid, elastic_viscous_passes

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

Each `(int_idx, ext_idx)` pair is inferred independently (single-inference semantics): one row per inferred parameter per external condition.

### 3. `InferenceEngine` — single-optimization engine (low-level)

Configure once, call `.run()` repeatedly:

```python
from inference.engine import InferenceEngine
from models.core import SimpleModel
import numpy as np

engine = InferenceEngine(
    model_class=SimpleModel,
    ground_truths=[np.array([15.0])],
    loss_fn=lambda pred, gt: float(np.mean((np.asarray(pred).ravel() - np.asarray(gt).ravel()) ** 2)),
    ext_params_list=[3],
    sim_params_list=[None],
    optimizer=__import__("scipy.optimize", fromlist=["minimize"]).minimize,
    optimizer_kwargs=None,
    compute_hessian=False,
)

result = engine.run(
    initial_guess={"int_params": 1.0},
    ground_truth_int_params={"int_params": 15.0},
    param_keys_to_infer=["int_params"],
)

print(result.params)        # {'int_params': ~5.0}
print(result.converged)     # True
print(result.loss)          # final objective value
```

`InferenceResult` fields: `params`, `loss`, `converged`, `message`, `hessian`, `covariance`, `std_errors`, `n_iter`, `trajectory`, `optimizer_result`.

### Two-pass vs single-pass inference

- **Two-pass (default)**: `elastic_viscous_passes(elastic_params, viscous_params)` runs an elastic pass at `w0 == 0` (viscous params fixed to 0) followed by a viscous pass at `w0 != 0`. This is how `Sp4` is recovered cleanly without viscosity contamination.
- **Single-pass**: `single_pass(["Sp4", "tau_b"])` infers all parameters in one pass over all data.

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

`data_filter` is a single-arg callable `w0 -> bool`. Passes with no params or no matching data are skipped automatically.

## GUIs

Two PySide6 GUIs are provided, each with its own launcher at the `/Python` top level.

### Forward GUI (live filament simulator)

```bash
export PYTHONPATH=/home/lyv/Work/OngoingProjects/LLM/RheoFlag/Python
python live_filament_app.py
```

Launcher: `live_filament_app.py` → `forward.forward_gui.app`.
Package: `forward/forward_gui/` (was `live_gui/`).

### Inverse-problem GUI

```bash
export PYTHONPATH=/home/lyv/Work/OngoingProjects/LLM/RheoFlag/Python
python inverse_filament_app.py
```

Launcher: `inverse_filament_app.py` → `inference.inverse_gui.app`.
Package: `inference/inverse_gui/` (was `live_gui_inverse/`).

## Figures

Figure scripts live in `figures/`. They read cached results from `/Paper/Results` and write figures to `/Paper/Figures`:

```bash
export PYTHONPATH=/home/lyv/Work/OngoingProjects/LLM/RheoFlag/Python
python -m figures.fig_5
python -m figures.fig_6
```

Output paths are resolved relative to the project root via `FIGURES_DIR` and `RESULTS_DIR` (`/Paper/Figures`, `/Paper/Results`), independent of the current working directory.

## Tests

Run the pytest suite from the repository root:

```bash
export PYTHONPATH=/home/lyv/Work/OngoingProjects/LLM/RheoFlag/Python
python -m pytest Python/tests/ -q
```

## Key parameters

**Internal:** `Sp4` (hydrodynamic timescale), `k0` (elasticity), `Beta` (shear dissipation), `tau_b` (bending viscosity), `tau_s` (shear viscosity), `gamma` (drag ratio), `N` (segments).

**External:** `A` (flow amplitude), `w0` (flow frequency), `psi` (flow angle in units of π).
