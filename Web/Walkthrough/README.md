# RheoFlag project-site media generator

Generated from the Python solver and reduced inference engine in `../../Python` by
[`generate_media.py`](generate_media.py). Outputs are written directly to
`../public/walkthrough/` and bundled into the GitHub Pages site built from `Web/`.

| File | Contents |
| --- | --- |
| `relaxation.mp4`, `relaxation.webp` | Relaxation preset clip + poster |
| `steady-bend.webp` | Steady-bend equilibrium figure |
| `oscillatory-flow.mp4`, `oscillatory-flow.webp` | Oscillatory-flow preset clip + poster |
| `viscous-filament.mp4`, `viscous-filament.webp` | Viscous-filament preset clip + poster |
| `inverse-recovery.webp` | Fresh `Sp4` inference run + cost landscape |

The three clips use the same preset patches as `Web/src/simulate.ts` (`N = 10`,
`T_max = 10`, `N_T = 200`, BDF dynamics). The inverse figure optimises `Sp4`
from `0.25` against a static steady-bend observation at `Sp4 = 1` using the
`InferenceEngine` with its default bounded L-BFGS-B setup.

## Regenerate

Requires NumPy, SciPy, Matplotlib, Pillow and `ffmpeg`:

```bash
python3 Web/Walkthrough/generate_media.py
```

## Walkthrough figures

[`generate_walkthrough_figures.py`](generate_walkthrough_figures.py) builds the
five dark-theme figures used by the portfolio walkthrough page. It reads the
saved simulation and inference artifacts in `../../Paper/Results` and writes
WebP files to [`Figures/`](Figures/), which are copied into the portfolio site
under `assets/media/projects/rheoflag/walkthrough/`.

| File | Contents |
| --- | --- |
| `counterbend.webp` | Stationary filament shapes under a middle torque for increasing $\beta$ |
| `tip-relaxation.webp` | Exponential tip decay and recovered dominant timescale |
| `harmonic-response.webp` | Oscillatory tip amplitude with spring–dashpot fits |
| `two-pass-inversion.webp` | Elastic-then-viscous inference schematic |
| `inference-windows.webp` | Elastic amplitude sweep and viscous frequency sweep uncertainties |

These are simplified walkthrough versions adapted from the plotting logic in
`../../Python/figures/figures.py`; they do not overwrite `Paper/Figures`.

```bash
python3 Web/Walkthrough/generate_walkthrough_figures.py
```
