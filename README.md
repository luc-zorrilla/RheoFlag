---
title: README
created_at: Monday, December 21st 2026, 10:15:55 am
last_modified_at: Monday, December 21st 2026, 11:35:58 am
---
# RheoFlag AI - Viscoelastic Filament Simulator

This project simulates the behavior of viscoelastic filaments under various external forcings and internal parameters.

## Project Structure

- `Models.py`: Base model classes and utilities for parameter handling and simulation
- `ViscoElasticFilament_Models.py`: Core filament simulation models and functions
- `simple_filament_gui.py`: Interactive GUI for live simulation of filament behavior

## Features

The simulation can model:
- Viscoelastic filament behavior under external forces
- Flow field interactions
- Elastic and viscous properties
- Various boundary conditions

## GUI Usage

The GUI allows you to:

1. **Adjust parameters in real-time** using sliders:
   - Internal parameters (viscoelastic properties)
   - External parameters (flow field conditions)
   - Simulation parameters (number of segments, etc.)

2. **Visualize filament shape** in real-time as parameters change

3. **Run simulations** with current settings

## Running the GUI

For Tkinter version:
```bash
cd /home/lyv/Work/OngoingProjects/RheoFlag_AI/Python
python simple_filament_gui.py
```

For Qt version:
```bash
cd /home/lyv/Work/OngoingProjects/RheoFlag_AI/Python
python viscoelastic_filament_qt.py
```

For the live PySide6 + pyqtgraph visualiser:
```bash
cd /home/lyv/Work/OngoingProjects/LLM/RheoFlag_AI/Python
python live_filament_app.py
```
This version runs simulations in a cancellable subprocess triggered by the large
**Simulate** button (the adjacent square **Cancel** button cancels a running simulation). It offers
logarithmic sliders plus typed values for `Sp4`, `k0`, `Beta`, `tau_b`, `tau_s`, `A` and
`w0` (with a dedicated zero position where allowed). `psi` uses a circular flow-direction
dial in units of `pi` covering the full circle `[-1, 1)` (i.e. `[-pi, pi)` in radians).
Simulation controls `T_min`, `T_max`, `N_T` and `dT` stay linked through
`dT = (T_max - T_min) / (N_T - 1)`. `T_sim_max` sets the maximum wall-clock simulation
time before a run is aborted. Only the selected output view is plotted: full filament,
tip trajectory/response, PCA reconstruction/scores, spatial Fourier transform of the
complex centerline, or a custom compression/transformation script. The built-in
**Spatial Fourier** view plots the mode amplitudes `|Z_k|` of `z(s) = x(s) + i y(s)` and
works for static single-snapshot runs as well as dynamic trajectories. Custom scripts may
perform either compression or transformations (Fourier, autocorrelation, etc.): they
must define `compress(trace)` (or `transform(trace)`) returning a dict with `series` (or
a 1D/2D array). The default script (`live_gui/examples/tip_compression.py`) selects the
filament tip; `live_gui/examples/spatial_fourier_transform.py` shows a spatial Fourier
transformation. Labels, titles, tooltips and status messages are rendered as
Markdown/LaTeX where applicable. The interface uses a modern dark theme with a
high-contrast plot palette (see `live_gui/theme.py`). Defaults start in static equilibrium
mode with a straight initial filament, and `k0 = 1e12`,
`Beta = tau_b = tau_s = w0 = 0`, `psi = 0.5` (in units of π, i.e. `psi = π/2`). Install
`pyqtgraph` if it is missing (`python3 -m pip install pyqtgraph`); math/markdown rendering
uses `markdown-it-py` and `Pillow` (see `requirements.txt`).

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
- `psi`: Flow angle

### Simulation Parameters:
- `T_min`: Start time
- `T_max`: End time
- `N_T`: Number of time samples
- `dT`: Time step
- `T_sim_max`: Maximum simulation wall-clock time before aborting

## Requirements

For Tkinter version:
- Python 3.7+
- numpy
- scipy
- matplotlib
- tkinter (usually included with Python)

For Qt version:
- Python 3.7+
- numpy
- scipy
- matplotlib
- PySide6

To install Qt dependencies:
```bash
pip install -r requirements.txt
```