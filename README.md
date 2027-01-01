# RheoFlag - Viscoelastic Filament Simulator

This project simulates the behavior of viscoelastic filaments under various external forcings and internal parameters. The codebase has been reorganized into a clear folder structure for better maintainability and GitHub integration.

## Project Structure

The repository is organized as follows:

- **Python/** - Python simulation, inference, figure-generation and GUI code (see `Python/README.md` for full API and feature documentation)
  - `forward_filament_app.py`, `inverse_filament_app.py` - PySide6/PyQtGraph GUI launchers
  - `forward/` - forward simulation API (`simulation.py`) and forward GUI package (`forward_gui/`)
  - `inference/` - inference engine, passes, workflows, optimizers, transforms, loss scans and inverse GUI package (`inverse_gui/`)
  - `models/` - core model classes (`core.py`) and viscoelastic filament model (`filament.py`)
  - `model_api/`, `model_plugins/`, `gui_common/` - Qt-free model contracts, filament adapter/backend/plugin and shared GUI infrastructure
  - `figures/` - paper figure scripts and helpers (`figures.py`, `fig_*.py`, `check_equilibrium.py`)
  - `requirements.txt` - Python dependencies

- **Julia/** - Julia implementations and examples
  - `src/` - 17 Julia source files (RheoFlag.jl, analysis.jl, flow.jl, simulate.jl, etc.)
  - `examples/` - 3 simulation examples (autocorrelation, spatial_fourier_transform, tip_compression)
  - `live_filament_app.jl` - Julia live GUI app
  - `Project.toml`, `Manifest.toml` - Julia package management
  - `scripts/` - run_simulation.jl and worker_server.jl

- **Web/** - React/Vite web interface for interactive simulations
  - Full frontend setup with TypeScript, Vite, and Pyodide integration
  - Browser-only simulation (no server computation required)
  - `src/` - TypeScript source files
  - `public/` - Static assets and manifest
  - `package.json`, `vite.config.ts` - Build configuration

- **Paper/** - Paper-related files, figures, and results
  - **Figures/** - 28+ figure files (PDF and HTML versions) including key results:
    - `fig_1a.pdf`, `fig_1b.pdf`, `fig_2a.pdf`, `fig_2b.pdf`, `fig_3a.pdf`, `fig_3b.pdf`
    - `fig_4.pdf`, `fig_5a.pdf`, `fig_5b.pdf`, `fig_6a.pdf`, `fig_6b.pdf`
    - Supplementary figures: `fig_S1a.pdf`, `fig_S1b.pdf`, `fig_S4a.pdf`, `fig_S4b.pdf`
    - `fig_S5a.pdf`, `fig_S5b.pdf`, `fig_S6a_1.pdf`, `fig_S6a_2.pdf`, `fig_S6b_1.pdf`, `fig_S6b_2.pdf`
    - `filament_color_Beta_subplot_A.pdf`
  - **Results/** - Simulation result directories:
    - `BasinHopping/`, `BendingElasticity/`, `BendingShearElasticity/`, `BendingShearViscosity/`
    - `BendingViscosity/`, `ShearElasticity/`, `ShearViscosity/`
    - Each contains `Full/` and `single_inference/` subdirectories with `.pkl` model files
  - `forward_simulations_summary.md` - Summary of forward simulation results
  - `inference_summary.md` - Summary of inference results
  - `paper_workflow_summary.md` - Workflow documentation

- **Old/** - Archive of simulation folders (bending_distance_*, shear_*, etc.)
  - Original simulation data no longer in active development

## Key Features

- **Viscoelastic filament simulation** - Models filament behavior under external forces and internal parameters
- **Multiple interfaces** - Forward and inverse Python GUIs and script APIs, Julia, and Web (browser-based)
- **Inverse inference** - Multi-pass workflows, grid inference, Basin-hopping/dual-annealing/local optimizers, loss/gradient/Hessian scans and cached results tables
- **Figure generation** - Plotly figure suite that reads cached simulations/inferences from `Paper/Results` and writes to `Paper/Figures`
- **Parameter exploration** - Internal parameters (Sp4, k0, Beta, tau_b, tau_s, gamma, N) and external parameters (A, w0, psi)
- **Simulation controls** - T_min, T_max, N_T, dT, T_sim_max
- **Visualization options** - Filament shape, tip trajectory, PCA reconstruction, spatial Fourier transform, custom scripts

## Getting Started

### Python Version

```bash
cd Python
python -m pip install -r requirements.txt
# Additional imports used by the Python scripts/figures:
python -m pip install joblib dill plotly kaleido

# Launch the GUIs
python forward_filament_app.py   # forward / live filament simulator
python inverse_filament_app.py   # inverse / parameter inference
```

To regenerate the paper figures from cached results (long-running):

```bash
cd Python
export PYTHONPATH=.
python -m figures.figures
```

### Julia Version

```bash
cd Julia
# Install dependencies
julia --project -e 'using Pkg; Pkg.instantiate()'
# Run simulations
julia --project examples/run_simulation.jl
```

### Web Version

```bash
cd Web
npm install
npm run dev
# Or visit the deployed version at: luc-zorrilla.github.io/RheoFlag/
```

## Python Scripts and GUIs

The main desktop Python code lives in `Python/`; browser-side Python helpers live under `Web/python/`. See `Python/README.md` for installation details, API examples, preset formats, and full GUI documentation.

### Python Scripts and APIs

- **Forward simulation** - `Python/forward/simulation.py` provides `simulate_grid` and `GroundTruthDataset` for cached internal x external parameter grids, plus `make_ground_truth_int_params`, `make_ground_truth_ext_params`, `make_ground_truth_sim_params`, and `make_sim_params_for_w0` helpers. Low-level filament physics and initial shapes live in `Python/models/filament.py` (`ViscoElasticFilament`, `ViscoElasticFilament_Simulate`, `StraightLine`, `Bend`, `ProximalBend`, `SecondBend`).
- **Inference** - `Python/inference/engine.py` provides `InferenceEngine` / `InferenceResult`; `passes.py` defines `PassSpec`, `elastic_viscous_passes`, `single_pass`, and `run_passes`; `workflow.py` provides `run_workflow`, `infer_grid`, `ResultsTable`, and compatibility wrappers used by the figure scripts. `optimizers.py` contains Basin-hopping, dual-annealing (including three-pass), L-BFGS-B, Nelder-Mead, Powell and SLSQP optimizers; `transforms.py` handles log/bounded parameter scaling; `loss_scan.py` computes 1D loss, gradient, and Hessian scans.
- **Model and GUI infrastructure** - `Python/model_api/` defines Qt-free parameter schemas, traces and plugin contracts; `Python/model_plugins/filament/` contains the filament adapter, backend and GUI plugin; `Python/gui_common/` contains the reusable PySide6/PyQtGraph shells.
- **Figure scripts** - `Python/figures/figures.py` implements the Plotly plotting functions and the full-suite entry point (`python -m figures.figures`). Per-figure modules `fig_1.py`, `fig_2.py`, `fig_3.py`, `fig_5.py`, `fig_6.py`, `fig_s1.py`, `fig_s4.py`, `fig_s5.py`, `fig_s6a.py`, `fig_s6b.py`, `fig_s6c.py`, and `fig_vid_s5c.py` re-export individual plotting helpers; `check_equilibrium.py` exposes the analytical `CheckEquilibrium` helper. `io.py` and `style.py` provide figure save/replay and publication styling.

### Python GUIs

- **Forward / live simulator** - `forward_filament_app.py` opens the static/dynamic filament simulator with SciPy root/ODE solver controls, named or scripted initial positions, custom transform scripts, `Full filament` / `Filament Tip` / `PCA` / `Spatial Fourier` views, playback controls, presets, trace JSON/NPZ import/export, and PNG export.
- **Inverse / parameter inference** - `inverse_filament_app.py` opens the multi-pass inference GUI with ground-truth and batch setup, elastic/viscous pass configuration, optimizer and Hessian controls, `Inference steps`, `Loss landscape` (loss/gradient/Hessian scans), the `Filament` pass view, and the synchronized collapsible `Inspector` with Results and Log tabs.

## Key Parameters

### Internal Parameters:
- `Sp4`: Hydrodynamic timescale
- `k0`: Elasticity timescale  
- `Beta`: Shear dissipation
- `tau_b`: Bending viscosity
- `tau_s`: Shear viscosity
- `gamma`: Drag ratio
- `N`: Number of filament segments (integer)

### External Parameters:
- `A`: Flow amplitude
- `w0`: Flow frequency
- `psi`: Flow angle (in units of π, i.e. `[-1, 1)` maps to `[-π, π)` radians)

### Simulation Parameters:
- `T_min`: Start time
- `T_max`: End time
- `N_T`: Number of time samples
- `dT`: Time step (`dT = (T_max - T_min) / (N_T - 1)`)
- `T_sim_max`: Maximum simulation wall-clock time before aborting

## Repository Organization

This project is part of a larger set of research projects. The reorganization into separate folders enables:

- Clear separation of concerns (Python simulation, Julia implementations, Web interface)
- Independent GitHub repos for related but distinct projects
- Easy contribution and collaboration on specific aspects
- Better navigation and discovery of code

## Citation

If you use this code in your research, please cite the associated paper and reference the GitHub repository. The model and inference framework are described in:

> L. Zorrilla, “Viscoelastic properties of *C. reinhardtii* flagella,” PhD thesis, Universitat de les Illes Balears, 2025. <https://hdl.handle.net/11201/172287>

BibTeX:

```bibtex
@phdthesis{Zorrilla2025RheoFlag,
  author  = {Zorrilla, Luc},
  title   = {Viscoelastic properties of \textit{C. reinhardtii} flagella},
  school  = {Universitat de les Illes Balears},
  year    = {2025},
  url     = {https://hdl.handle.net/11201/172287}
}
```

## License

[Add license information here]