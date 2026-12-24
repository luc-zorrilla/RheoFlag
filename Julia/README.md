---
title: README
created_at: Tuesday, December 22nd 2026, 7:38:35 pm
last_modified_at: Tuesday, December 22nd 2026, 10:01:30 pm
---
# RheoFlag (Julia)

Native Julia port of the RheoFlag viscoelastic filament simulator and its live
visualisation GUI. The scientific core follows `../Python/ViscoElasticFilament_Models.py`
and the GUI mirrors `../Python/live_gui`.

## Package layout

- `src/types.jl` — typed parameters, simulation clock, `SimulatedTrace`, errors.
- `src/geometry.jl`, `src/operators.jl`, `src/flow.jl`, `src/boundary_conditions.jl`, `src/rhs.jl` — discretisation, operators, flow fields and the filament right-hand side.
- `src/simulate.jl` — static equilibrium (`NLsolve.jl`) and dynamic implicit BDF integration (`OrdinaryDiffEq.jl`).
- `src/schema.jl` — parameter specifications, defaults, slider mapping (including log scales and zero support), typed value parsing/formatting and `params_from_dict`.
- `src/analysis.jl` — tip extraction, PCA/POD and the built-in spatial Fourier transform.
- `src/transformations.jl` — built-in compressions/transformations and custom `.jl` script loading.
- `src/persistence.jl` — self-contained `rheoflag.trace.v1` JSON traces and legacy checkpoint metadata reader.
- `src/gui.jl` — native Makie/GLMakie GUI (loaded lazily by `launch_gui()`).
- `src/inference/types.jl` — `InferenceResult`, `InferenceEngine`, `PassSpec`,
  `GroundTruth(Entry,Dataset)`, `ResultsTableRow/Table`.
- `src/inference/finite_differences.jl` — scale-aware central-difference
  gradients/Hessians (see the ForwardDiff note below).
- `src/inference/engine.jl` — `infer` / `hessian_at` (Optim.LBFGS + FD gradients,
  opt-in exact-ish Hessian/covariance).
- `src/inference/optimizers.jl` — `multistart_lbfgs` (multistart L-BFGS replacing
  Python basinhopping/dual annealing).
- `scripts/run_simulation.jl` — one-shot JSON-in/JSON-out worker CLI.
- `scripts/worker_server.jl` — persistent worker used by the GUI: one
  long-lived process serving JSON-line requests, with warm-up simulations
  at startup so JIT compilation is amortised across Simulate clicks.
- `examples/` — example custom `.jl` compression/transformation scripts.
- `test/runtests.jl` — package tests.

## Dependencies

Declared in `Project.toml`:

- SciML/numerics: `OrdinaryDiffEq`, `SciMLBase`, `NLsolve`
- Data: `JSON3`
- GUI/plotting: `GLMakie`, `Makie`, `LaTeXStrings`, `Observables`
- Julia standard libraries: `LinearAlgebra`, `Printf`, `Statistics`
- Tests: `Test`

No dependencies are installed by this repository. In a Julia session run
(requires internet access and explicit approval in restricted environments):

```julia
using Pkg
Pkg.activate("Julia")   # or start Julia with --project=Julia
Pkg.instantiate()       # resolves Project.toml and installs packages
Pkg.test()
```

Run the tests without `Pkg.test()` with:

```bash
julia --project=Julia Julia/test/runtests.jl
```

## Launching the GUI

```bash
julia --project=Julia Julia/live_filament_app.jl
```

or from the REPL:

```julia
using Pkg; Pkg.activate("Julia")
using RheoFlag
RheoFlag.launch_gui()
```

The GUI opens a GLMakie window and blocks until it is closed. Features mirror
the Python app:

- **Sliders and typed numeric entry:** `A`, `Sp4`, `Beta`, `tau_b`, `tau_s`
  and `w0` use logarithmic slider scaling. Parameters that may be zero
  (`A`, `Beta`, `tau_b`, `tau_s`, `w0`, `k0`) have a dedicated zero position at
  the left end of the slider. Typed values accept scientific notation, and
  non-scaled parameters also accept simple `pi` expressions such as `2*pi`.
  `psi` is edited in units of `pi` over `[-1, 1)` and wraps periodically.
- **Linked simulation parameters:** editing `T_min`, `T_max`, `N_T`, or `dT`
  re-derives `dT = (T_max - T_min) / (N_T - 1)` and updates the linked fields.
- **Defaults:** static equilibrium (not dynamic ODE), initial condition
  `Straight`, `k0 = 1e12`, `Beta = 0`, `tau_b = 0`, `tau_s = 0`, `w0 = 0`,
  `psi = 0.5*pi`, all other defaults as in the Python schema.
- **Views:** only the selected view is plotted — `Full filament`, `Tip`, `PCA`,
  `Spatial Fourier`, or `Custom script`. The spatial Fourier view works for
  static snapshots as well as dynamic trajectories.
- **Simulation control:** the large central **Simulate** button sends the
  request to a persistent worker subprocess (`scripts/worker_server.jl`,
  spawned at launch and warmed up in the background); the adjacent square
  **Cancel** button terminates that worker (the next Simulate respawns it).
  `T_sim_max` is enforced inside the worker as a wall-clock limit and aborts
  with `Simulation exceeded T_sim_max and was aborted.`
- **Startup performance:** PrecompileTools workloads in `src/RheoFlag.jl`
  precompile the static/dynamic simulation paths and the GUI
  construction/rendering at install time, so first launch and first
  simulation avoid most JIT compilation cost.
- **Responsive parameter panel:** the `Internal parameters`,
  `External parameters` and `Simulation parameters` sections are foldable
  (click a section header to expand/collapse it). When the window is resized
  or not tall enough, sections collapse automatically so the parameter list
  and the **Simulate**/**Cancel** controls remain visible; the right-hand
  controls narrow with the window. Menus and textbox focus are warmed up in a
  hidden frame at launch to avoid first-click latency.
- **Playback:** dynamic traces animate using the Makie render loop with
  play/pause, frame scrubbing and speed selection.
- **Styling:** dark palette shared with the Python app, LaTeX labels for
  mathematical variables and markdown-aware custom output labels.

## Simulation worker CLI

The GUI uses the persistent server (`scripts/worker_server.jl`, JSON lines
on stdin/stdout; see that file for the protocol). The one-shot CLI below
remains available for scripting:

```bash
julia --startup-file=no --project=Julia Julia/scripts/run_simulation.jl \
    REQUEST.json RESULT.json
```

It also accepts a request path as its only argument (writes the trace JSON to
stdout) or reads the request JSON from stdin.

Request JSON:

```json
{
  "params": {
    "N": 10, "Sp4": 1.0, "k0": 1e12, "Beta": 0.0,
    "tau_b": 0.0, "tau_s": 0.0, "gamma": 2.0,
    "A": 0.001, "w0": 0.0, "psi": 1.5707963267948966,
    "T_min": 0.0, "T_max": 10.0, "N_T": 200,
    "dT": 0.05025125628140704, "T_sim_max": 20.0,
    "dynamic": false
  },
  "initial_kind": "Straight"
}
```

`initial_kind` is `"Straight"` or `"Proximal bend"`. When omitted it defaults
to `"Straight"` in the worker (the low-level Julia `run_simulation(params)`
method retains the Python-compatible default `"Proximal bend"`; the GUI always
passes an explicit value).

## Trace JSON schema (`rheoflag.trace.v1`)

`save_trace` writes a self-contained JSON document; `load_trace` reads it back
into a `SimulatedTrace`. Source arrays are documented in row-major layout so
the format is language-neutral:

```json
{
  "format": "rheoflag.trace.v1",
  "time": [0.0, 0.05, ...],                         // (n_t,)
  "nodes": [[[x, y], ...], ...],                    // [n_t][N+1][2]
  "theta": [[theta_1, ...], ...],                   // [n_t][N]
  "states": [[...], ...],                           // [N+2][n_t]
  "static": false,
  "elapsed_s": 0.123,
  "params": { "...": "effective GUI parameters" },
  "N": 10,
  "n_t": 200
}
```

Julia in-memory layout inside `SimulatedTrace`:

- `time::Vector{Float64}` — `(n_t,)`
- `nodes::Array{Float64,3}` — `(n_t, N+1, 2)`
- `theta::Matrix{Float64}` — `(n_t, N)`
- `states::Matrix{Float64}` — `(N+2, n_t)`

Static runs produce one frame at `T_max` (`static = true`); dynamic runs produce
`N_T` frames on `[T_min, T_max]`.

Legacy Python checkpoint JSON files contain only metadata and paths to pickled
artifacts. `read_checkpoint(path)` accepts both the new trace JSON and legacy
metadata JSON, returning plain Julia dictionaries/vectors; pickled numeric
artifacts still require Python to decode.

## Custom compression/transformation scripts

A custom script is a Julia `.jl` file defining either `compress(trace)` or
`transform(trace)`. It receives a `SimulatedTrace` with fields `time`, `nodes`,
`theta`, `states`, `static`, `elapsed_s` and `params`, and can return:

1. a `NamedTuple` or `Dict` with optional `title`, `xlabel`, `ylabel`, `x`, and
   `series`. Each series needs `y` and may define `x`, `label`/`name`, and
   `color` (hex string such as `"#6cb6ff"`), or
2. a 1D/2D array of values plotted against `trace.time`.

Labels, titles and axis names may contain markdown bold markers and LaTeX math
delimited by `$...$`. Scripts are loaded into a fresh anonymous module each
time, so the file can `using RheoFlag: ...` for helpers such as
`spatial_fourier` or `tip_autocorrelation`.

Built-in examples in `examples/`:

- `tip_compression.jl` — selects tip `(x, y)` trajectories (default script).
- `spatial_fourier_transform.jl` — spatial Fourier amplitudes of the final
  frame (or the single static snapshot).
- `autocorrelation.jl` — temporal autocorrelation of the tip signal.

The default script path shown in the GUI resolves to
`Julia/examples/tip_compression.jl`.

## Inverse problems (Julia)

`src/inference/` implements the same two-pass / single-pass inverse workflow as
the Python port, on top of the compiled forward simulator:

- `infer(engine, initial_guess, ground_truth_int_params, param_keys)` — one
  L-BFGS optimization (exact via Optim, gradients by central differences) with
  optional on-demand Hessian/covariance/std-errors.
- `multistart_lbfgs(...)` — multistart L-BFGS (replaces Python
  `basinhopping` / `dual_annealing`); cheap random restarts refined locally,
  keeping the best.
- `elastic_viscous_passes` / `single_pass` / `PassSpec` — multi-pass
  orchestration with a `w0 -> Bool` `data_filter` and per-pass `fixed_params`.
- `GroundTruthDataset` / `simulate_grid` / `ResultsTable` — grid ground truths
  and results (Phase 3).

The engine works directly on the typed `InternalParams`/`ExternalParams`/
`SimParams` and the compiled `run_simulation`, so there is no Python interop or
process overhead: a ground-truth trace is a plain `Matrix{Float64}` of states.

**Why finite differences instead of ForwardDiff.** Forward-mode automatic
differentiation was the natural first choice, but it is blocked here by two
constraints: (1) `InternalParams`/`ExternalParams`/`SimParams` have concrete
`Float64` fields, so Dual numbers cannot be stored in them; and (2) ForwardDiff
through the adaptive ODE integrator (`OrdinaryDiffEq` `FBDF`) fails with a
Dual-tag ordering error. `src/inference/finite_differences.jl` therefore uses
scale-aware central differences, which work with the existing simulation and
match the Python port's default of a numerical (on-demand) Hessian. Phase 4
targets ForwardDiff exact gradients by making the parameter structs parametric
in their real type and switching the dynamic integrator to a dual-compatible
fixed-step scheme.

Example (recover `Sp4` and `gamma` from a synthetic dynamic ground truth):

```julia
using RheoFlag
sim = SimParams(T_min = 0.0, T_max = 0.05, N_T = 11, dynamic = true)
ext = ExternalParams(A = 0.001, w0 = 1.0, psi = pi/2)
gt_int = Dict("N" => 10, "Sp4" => 1.5, "k0" => 1e12, "Beta" => 0.0,
              "tau_b" => 0.0, "tau_s" => 0.5, "gamma" => 2.0, "bool_EI" => true)
gt_ip, _, _ = params_from_dict(gt_int; initial_kind = "Proximal bend")
gt_states = run_simulation(gt_ip, ext, sim).states
eng = InferenceEngine([gt_states], [ext], [sim]; initial_kind = "Proximal bend")
res = infer(eng, Dict("Sp4" => 1.0, "gamma" => 1.0), gt_int, ["Sp4", "gamma"])
# res.params["Sp4"] ≈ 1.5, res.params["gamma"] ≈ 2.0
```

Note `initial_kind = "Proximal bend"` must match how the ground-truth states were
generated; a straight-line start (`params_from_dict`'s default) makes `Sp4`/
`gamma` nearly inert over short windows and the parameters become unidentifiable.

## Intentional differences from the Python port

- Dynamic simulations always integrate the ODE in Julia, including when the
  flow is zero or constant. The Python adapter can accidentally take the static
  root-solver branch for non-callable interpolation flow objects when
  `dynamic=True`.
- Static equilibrium in Julia uses NLsolve's trust-region solver with a
  finite-difference Jacobian (Python uses SciPy `hybr`), plus an explicit
  stability check `Re(λ) <= 1e-6`.
- Custom scripts are Julia files (`.jl`) rather than Python files (`.py`).
- `T_sim_max` and the trace JSON schema are first-class in Julia; the Python
  checkpoint format is metadata-only and therefore cannot carry numeric traces.
