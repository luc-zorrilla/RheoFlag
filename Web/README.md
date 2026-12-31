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
- `/RheoFlag/inverse/` — preset-first inverse showcase. Four curated recovery
  scenarios (**Elasticity recovery**, **Viscous recovery**, **Two-pass
  recovery**, **Joint recovery**) are precomputed and bundled as a static
  asset; selecting a preset restores estimates, diagnostics, inference steps
  and filament traces instantly. Editing the setup switches to **Custom**,
  keeps the previous result visible with a stale-result notice, and enables
  **Run** for in-browser inference via Pyodide with progress and **Cancel**.
  Three inspection views: **Filaments** (default; ground truth, initial guess
  and inferred traces with manual Play/Pause playback for dynamic
  observations), **Results** (estimates, relative error, loss, and technical
  Hessian/covariance diagnostics) and **Steps** (loss/parameter charts and
  collapsible step log).
- `/RheoFlag/` — redirects to `./forward/`.

Both showcase pages share the portfolio-style header and footer from
`src/showcase/siteChrome.{ts,css}`: the `LZ` brand links back to
`https://luc-zorrilla.github.io/`, the RheoFlag wordmark in both the header and
footer, along with the `Walkthrough` links, open the portfolio walkthrough at
`https://luc-zorrilla.github.io/projects/rheoflag/`, and `Forward` / `Inverse`
links switch between the two showcases (active page highlighted) in both the
top header and the footer. The footer also carries the same contact links as
the portfolio.
The chrome mirrors the portfolio's Jekyll templates/styles from
`luc-zorrilla.github.io`, so keep those small header/footer blocks in sync when
the portfolio chrome changes; the workspace palette remains unchanged.

## Model contract

### Forward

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

### Inverse

- The inverse UI always uses `τ`; internally it maps to `tau_b` with `τ_s = 0`
  and `τ = τ_b`. Other fixed model values: `N=10`, `k0=1e12`, `gamma=2`,
  `psi=π/2`, `T_sim_max=30` s, `f0 = ω0/(2π)`, `T0 = 1/f0`.
- Ground truth is `Sp4` (strictly positive) and `τ` (`≥ 0`). When true `τ = 0`,
  only static observations (`ω0 = 0`) are allowed. When true `τ > 0`, static
  and dynamic observations are both allowed.
- Inference observations use `A = 1e-3` for curated presets and editable `A`
  and `ω0` per observation. `ψ` is fixed. Dynamic observations derive their
  read-only grid as `T_min = 10 T0`, `T_max = 20 T0`, `N_T = 501`,
  `dT = T0/50` where `T0 = 2π/ω0` (`[20π, 40π]`, `dT = π/25` for `ω0 = 1`);
  static observations solve equilibrium directly.
- Fixed parameter bounds (shown in the setup pill, not editable):
  `Sp4 ∈ [1e-6, 1e6]`, `τ ∈ [0, 1e6]`. Initial guesses default to
  `Sp4 = 0.1` (elastic/joint) and `τ = 0` (viscous/joint).
- Optimizer is fixed to basin-hopping defaults with L-BFGS-B local searches
  and an L-BFGS-B fallback; there is no optimizer selector. Runs use a 600 s
  total time budget. The Hessian is always computed at the converged optimum
  (no checkbox); missing or non-finite Hessian/covariance is reported
  gracefully and standard errors are omitted.
- Pass plan is derived read-only from the selected scenario and retained while
  editing a custom setup:
  - **Elastic pass**: infer `Sp4` from static observations, assuming `τ = 0`.
  - **Viscous pass**: infer `τ` from dynamic observations, using the previously
    inferred `Sp4` (or ground-truth `Sp4` on a first pass).
  - **Joint pass**: infer `Sp4` and `τ` together from all observations.
- Loss is relative MSE (energy-normalized MSE) over the full state trajectory.

## Presets and generated assets

- Forward: the preset catalogue lives in `scripts/generate_showcase.py`
  (`PRESETS`), which solves each preset with the browser Python engine and
  writes `src/showcase/forwardShowcase.generated.json` together with the stored
  `Bent` state.
- Inverse: the curated scenarios live in `scripts/generate_inverse_showcase.py`
  (`PRESETS`), which runs the same browser inference runner used for custom
  Pyodide runs and writes `src/showcase/inverseShowcase.generated.json` with
  setup metadata, estimates, diagnostics, optimization steps and filament
  traces.

```bash
npm run gen:showcase     # regenerate forwardShowcase.generated.json
npm run check:showcase   # verify the committed forward asset matches
npm run gen:inverse      # regenerate inverseShowcase.generated.json
npm run check:inverse    # verify the committed inverse asset matches
```

Both generated assets include a deterministic `provenance` fingerprint
(SHA-256 over the generator and simulation/model/inference sources that
produced them). `npm run build` runs both `check:showcase` and `check:inverse`
automatically via `prebuild`, so CI fails immediately if the source fingerprint
changes or either generated asset drifts from its preset catalogue or the
Python engine.

## Architecture

- **Frontend:** Vite + vanilla TypeScript, uPlot (`y_tip(t)` and inference-step
  charts), 2D-canvas playback/flow dial/filament comparison — no framework, no
  server GUI. Dark graphite/electric theme shared by both showcase pages,
  framed by the portfolio-style shared header/footer chrome.
- **Shared physics core:** `python/rheoflag_web/model.py` builds cases and runs
  the solver; `engine.py` is the forward adapter used by the generator and the
  browser worker. `physics.py`/`models.py` are a vendored copy of the desktop
  physics core so this repo is standalone.
- **Inference core:** `python/rheoflag_web/inference_runner.py` orchestrates
  browser-safe inference using the canonical desktop
  `Python/inference/{engine,passes,transforms}.py` files synced into
  `python/rheoflag_web/desktop_inference/inference/` by
  `scripts/sync_python.py`. It provides default basin-hopping with bounded
  steps, always-computed finite-difference Hessian, relative MSE loss,
  automatic elastic/viscous/joint passes and structured JSON progress events.
  CI runs `scripts/sync_python.py --check` so the web copies cannot drift from
  the desktop source.
- **Solver worker:** `src/pyodide.worker.ts` loads pinned Pyodide (CPython +
  NumPy/SciPy WASM) from jsDelivr and runs the forward/inference Python paths,
  forwarding inference progress events to the page. Each page warms the engine
  up in the background without blocking preset interaction. Cancellation
  terminates and respawns the worker (GitHub Pages cannot set COOP/COEP, so
  there is no `SharedArrayBuffer`).
- **Offline-ready:** the service worker precaches both showcase pages and
  caches same-origin assets and the pinned Pyodide runtime on first use.
  Navigations are network-first with cached page fallbacks.

## Develop

```bash
npm install
npm run dev          # http://localhost:5173/forward/ and /inverse/
npm run build        # asset checks + typecheck + production build into dist/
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

Enable **Settings → Pages → Build and deployment → GitHub Actions**. Pages for
a **private** repo requires a paid GitHub plan — the solver code is public by
design since it ships to browsers.

## Tests

```bash
npm run sync:python
python3 scripts/sync_python.py --check
python3 scripts/generate_showcase.py --check
python3 scripts/generate_inverse_showcase.py --check
python3 python/test_engine.py
python3 python/test_inference.py   # RF_SKIP_DYNAMIC=1 skips dynamic checks
npm run build                      # asset checks + tsc + vite build smoke test
```

## Legacy media

`public/walkthrough/` and `Walkthrough/generate_media.py` are retained from the
previous overview page but are not referenced by the showcase pages.
