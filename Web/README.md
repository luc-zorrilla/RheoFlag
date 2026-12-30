# RheoFlag Showcase (Web)

Static GitHub Pages site for the viscoelastic-filament model. **All computation
and rendering happen in the visitor's browser**; GitHub Pages only serves
static files.

The Vite multi-page app serves dedicated showcase GUIs:

- `/RheoFlag/forward/` — preset-first forward showcase. All curated forward
  presets are precomputed and bundled as a static asset, so visualization and
  playback are instant. Editing a parameter switches to a custom case (initial
  shape preview and empty tip chart) and **Run** solves it locally with the
  Python engine; returning exactly to a stored preset restores its stored
  trace without rerunning. Includes the initial-shape controls (`Straight`,
  `Bent`), static/dynamic mode, linked `T` / `N_T` / `dT` time grid, flow dial,
  filament playback and `y_tip(t)` chart with linear/log scale (automatic
  linear fallback for non-positive tip heights).
- `/RheoFlag/inverse/` — reserved page for the inverse showcase GUI (shown as
  a placeholder until its workflow is implemented).
- `/RheoFlag/` — redirects to `./forward/`.

## Model contract

- Fixed browser parameters: `N=10`, `k0=1e12`, `gamma=2`, `psi=π/2`, `T_min=0`,
  `T_sim_max=30` s. Dynamic runs allow `N_T` in `2..1000`.
- Forward tunables: `Sp4` (`1e-3..1e3`), `Beta` (`0` or `1e-3..1e3`), `tau`
  (`0` or `1e-6..1e6`), `A` (`0` or `1e-6..1`), `w0` (`0` or `1e-6..1e6`),
  `T` (`1e-6..1e6`), `N_T` (`2..1000`). Static mode bypasses the time grid and
  uses `w0=0`.
- A single `tau` maps to `tau_b = tau_s = tau / 2` consistently for presets and
  custom runs. Legacy split `tau_b`/`tau_s` inputs remain accepted by the shared
  Python model for the inference runner; mixing both forms is rejected.
- `Bent` is not computed at runtime: it is the stored model state vector from
  the first preset's static solution, versioned in the generated showcase asset
  and reused by relaxation presets and custom `Bent` runs.

## Presets and generated assets

The preset catalogue lives in `scripts/generate_showcase.py` (`PRESETS`). It
stores each preset's parameters and metadata; the script solves them with the
same Python engine used in the browser and writes
`src/showcase/forwardShowcase.generated.json` together with the stored `Bent`
state.

```bash
npm run gen:showcase     # regenerate src/showcase/forwardShowcase.generated.json
npm run check:showcase   # verify the committed asset matches the catalogue
```

`npm run build` runs `check:showcase` automatically via `prebuild`, so CI fails
if the generated asset drifts from the preset catalogue or Python engine.

## Architecture

- **Frontend:** Vite + vanilla TypeScript, uPlot (`y_tip(t)` charts), 2D-canvas
  playback/flow dial — no framework, no server GUI. Dark graphite/electric
  theme shared by both showcase pages.
- **Shared physics core:** `python/rheoflag_web/model.py` builds cases and runs
  the solver; `engine.py` is the forward adapter used by the generator and the
  browser worker. `physics.py`/`models.py` are a vendored copy of the desktop
  physics core so this repo is standalone.
- **Inference core:** `python/rheoflag_web/inference_runner.py` orchestrates
  browser-safe inference using the canonical desktop
  `Python/inference/{engine,passes,transforms}.py` files synced into
  `python/rheoflag_web/desktop_inference/inference/` by
  `scripts/sync_python.py`. CI runs `scripts/sync_python.py --check` so the web
  copies cannot drift from the desktop source. This backs the inverse GUI when
  it is added.
- **Solver worker:** `src/pyodide.worker.ts` loads pinned Pyodide (CPython +
  NumPy/SciPy WASM) from jsDelivr and runs the forward/inference Python paths.
  The forward page warms the engine up in the background without blocking
  preset interaction. Cancellation terminates and respawns the worker (GitHub
  Pages cannot set COOP/COEP, so there is no `SharedArrayBuffer`).
- **Offline-ready:** the service worker precaches both showcase pages and
  caches same-origin assets and the pinned Pyodide runtime on first use.
  Navigations are network-first with cached page fallbacks.

## Develop

```bash
npm install
npm run dev          # http://localhost:5173/forward/ and /inverse/
npm run build        # showcase check + typecheck + production build into dist/
npm run preview
```

Node ≥ 18 required. The Pyodide runtime (~tens of MB) downloads in the
background on page load for custom runs; preset visualization does not wait
for it.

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
python3 scripts/generate_showcase.py --check
python3 python/test_engine.py
python3 python/test_inference.py   # RF_SKIP_DYNAMIC=1 skips the slow dynamic check
npm run build                      # showcase check + tsc + vite build smoke test
```

## Legacy media

`public/walkthrough/` and `Walkthrough/generate_media.py` are retained from the
previous overview page but are not referenced by the showcase pages.
