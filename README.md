# RheoFlag - Viscoelastic Filament Simulator

This project simulates the behavior of viscoelastic filaments under various external forcings and internal parameters. The codebase has been reorganized into a clear folder structure for better maintainability and GitHub integration.

## Project Structure

The repository is organized as follows:

- **Python/** - Core Python simulation and inference code
  - `Figures.py`, `Inferences.py`, `ModelInferenceWorkflow.py`, `Models.py`
  - `live_filament_app.py`, `live_gui/` - GUI applications (PySide6/pyqtgraph)
  - `live_gui_inverse/` - Inverse problem GUI applications
  - `requirements.txt`, `rheoflag/` - Package code and CLI
  - `tests/` - Test files for inference and models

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
- **Multiple interfaces** - Python CLI/GUI, Julia, and Web (browser-based)
- **Parameter exploration** - Internal parameters (Sp4, k0, Beta, tau_b, tau_s, gamma, N) and external parameters (A, w0, psi)
- **Simulation controls** - T_min, T_max, N_T, dT, T_sim_max
- **Visualization options** - Filament shape, tip trajectory, PCA reconstruction, spatial Fourier transform, custom scripts

## Getting Started

### Python Version

```bash
cd /home/lyv/Work/OngoingProjects/LLM/Reorganized/RheoFlag/Python
pip install -r requirements.txt
python live_filament_app.py
```

### Julia Version

```bash
cd /home/lyv/Work/OngoingProjects/LLM/Reorganized/RheoFlag/Julia
# Install dependencies
julia --project -e 'using Pkg; Pkg.instantiate()'
# Run simulations
julia --project examples/run_simulation.jl
```

### Web Version

```bash
cd /home/lyv/Work/OngoingProjects/LLM/Reorganized/RheoFlag/Web
npm install
npm run dev
# Or visit the deployed version at: luc-zorrilla.github.io/RheoFlag/
```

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

If you use this code in your research, please cite the associated paper and reference the GitHub repository.

## License

[Add license information here]