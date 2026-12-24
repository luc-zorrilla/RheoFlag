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
