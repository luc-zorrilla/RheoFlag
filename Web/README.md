# RheoFlag Lab (Web)

Static GitHub Pages site for the viscoelastic-filament model. **All computation
and rendering happen in the visitor's browser**; GitHub Pages only serves
static files.

The single Vite app serves three views from `/RheoFlag/`:

- `/RheoFlag/` — an overview/walkthrough of the physical system, forward model,
  generated media and inverse problem.
- `/RheoFlag/?view=simulate` — the interactive forward simulation lab
  (synthetic/captured presets, static equilibria and BDF dynamics, live shape
  playback, tip/end-to-end charts, custom JS transform worker, CSV/PNG export).
- `/RheoFlag/?view=infer` — the in-browser inference lab (synthetic or
  captured/imported observations, parameter guesses/bounds, multi-pass
  filters and fixed overrides, L-BFGS-B/multistart/Nelder-Mead/Powell,
  time budget, optional Hessian, live loss, fit/trajectory charts, 1D cost
  landscape, JSON/CSV exports and apply-to-simulate).

Legacy forward-lab query parameters (`?Sp4=…&mode=…&ic=…`) route to the simulate
view. `?embed=1` keeps the compact notebook-style preset-only simulate view.

## Architecture

- **Frontend:** Vite + vanilla TypeScript, uPlot (charts), KaTeX (labels),
  2D-canvas playback — no framework, no server GUI.
- **Shared physics core:** `python/rheoflag_web/model.py` builds cases and runs
  the solver (vendored copy of the desktop physics, kept so this repo is
  standalone). `engine.py` is the forward adapter consumed by the simulate view.
- **Inference core:** the browser worker imports the canonical desktop
  `Python/inference/{engine,passes,transforms}.py` files, synced into
  `python/rheoflag_web/desktop_inference/inference/` by
  `scripts/sync_python.py`. CI runs `scripts/sync_python.py --check` so the web
  copies cannot drift from the desktop source. `inference_runner.py` adds a
  slim sequential, browser-safe orchestration layer (no joblib/dill/signal or
  filesystem checkpoints): MSE over full state trajectories, bounded optimizers,
  sequential multistart, cooperative time budgets, optional finite-difference
  Hessian, and JSON progress events.
- **Solver worker:** a Web Worker loads pinned Pyodide (CPython + NumPy/SciPy
  WASM) from jsDelivr and runs both the forward and inference Python paths.
  Cancellation terminates and respawns the worker (GitHub Pages cannot set
  COOP/COEP, so there is no `SharedArrayBuffer`).
- **Fixed web parameters:** `N=10`, `k0=1e12`, `gamma=2`, `T_min=0`,
  `T_sim_max=60`, `N_T ≤ 500`; tunable simulate parameters come from
  `src/paramSpec.generated.json` (`npm run gen:schema`).
- **State and sharing:** simulate parameters and synthetic inference configs
  are encoded in the URL query string. Captured/imported observation arrays are
  not put in the URL; export/import them as JSON or CSV.
- **Offline-ready:** the service worker caches same-origin assets and the pinned
  Pyodide runtime on first use.

## Develop

```bash
npm install
npm run gen:schema   # regenerate src/paramSpec.generated.json
npm run dev          # http://localhost:5173
npm run build        # typecheck + production build into dist/
npm run preview
```

Node ≥ 18 required. The Pyodide runtime (~tens of MB) downloads on first
*Run* (not on page load).

## Deploy (GitHub Pages)

The repository-root `.github/workflows/pages.yml` checks the synced inference
copies, runs the Python tests, builds `Web/` with Vite and publishes `Web/dist/`
via `upload-pages-artifact` / `deploy-pages`. Vite uses a relative base path so
the project site at `https://luc-zorrilla.github.io/RheoFlag/` works.

Enable **Settings → Pages → Build and deployment: GitHub Actions**. Pages for
a **private** repo requires a paid GitHub plan — the solver code is public by
design since it ships to browsers.

## Tests

```bash
npm run sync:python
python3 scripts/sync_python.py --check
python3 python/test_engine.py
python3 python/test_inference.py   # RF_SKIP_DYNAMIC=1 skips the slow dynamic check
npm run build                      # tsc + vite build as smoke test
```

## Walkthrough media

`Walkthrough/generate_media.py` regenerates the clips/figures from the Python
solver into `public/walkthrough/`; see `Walkthrough/README.md`.
