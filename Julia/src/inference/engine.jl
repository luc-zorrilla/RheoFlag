"""Single-optimization inference engine for RheoFlag.

Mirrors the Python `InferenceEngine` / `InferenceResult` API but is implemented
with Julia's compiled forward simulation (`run_simulation`), scale-aware
central finite-difference gradients/Hessians (`finite_differences.jl` —
ForwardDiff is blocked by the Float64 param structs and the adaptive ODE
integrator), and `Optim.jl` L-BFGS for fast convergence.

Configure once with ground-truth data, loss function, and optimizer settings;
call `infer` repeatedly with different initial guesses or internal parameters.
"""

using LinearAlgebra
using Optim

# ---------------------------------------------------------------------------
# InferenceEngine
# ---------------------------------------------------------------------------

"""
Single-optimization inference engine.

Fields:
- `ground_truths`: vector of ground-truth states matrices `(N+2, n_t)`
- `ext_params_list`: matching `ExternalParams` for each ground truth
- `sim_params_list`: matching `SimParams` for each ground truth
- `loss_fn`: `(predicted::AbstractVector, ground_truth::AbstractVector) -> Float64`
  Defaults to mean-squared-error over raveled states.
- `optimizer`: `Optim` algorithm (default `LBFGS()`)
- `options`: `Optim.Options` (default `iterations=200, g_tol=1e-4`)
- `compute_hessian`: if `true` and converged, compute exact Hessian via
  `ForwardDiff.hessian` and its inverse (covariance + std errors)
"""
@kwdef struct InferenceEngine
    ground_truths::Vector{Matrix{Float64}}
    ext_params_list::Vector{ExternalParams}
    sim_params_list::Vector{SimParams}
    # Initial condition used to rebuild internal params from the ground-truth
    # dict. Must match how the ground-truth states were generated. Defaults to
    # "Proximal bend" because a straight-line start makes Sp4/gamma nearly inert
    # over short windows (params_from_dict's own default is "Straight").
    initial_kind::String = "Proximal bend"
    loss_fn::Function = (predicted, ground_truth) ->
        mean((predicted .- ground_truth) .^ 2)
    optimizer::Any = Optim.LBFGS()
    options::Optim.Options = Optim.Options(iterations=200, g_tol=1e-6, show_trace=false)
    compute_hessian::Bool = false
end

# ---------------------------------------------------------------------------
# Objective builder
# ---------------------------------------------------------------------------

"""
Build a scalar objective function for one inference call.

Given the ground-truth internal parameters and the keys being inferred, returns
`objective(x)` that:
1. Merges `x` into the ground-truth internal params (overriding `param_keys`)
2. Converts to typed `InternalParams` via `params_from_dict`
3. Runs `run_simulation` for each ground-truth entry
4. Returns the sum of `loss_fn(predicted, ground_truth)` across all entries
"""
function _make_objective(engine::InferenceEngine,
                         ground_truth_int_params::Dict{String,Any},
                         param_keys::Vector{String})
    gt = copy(ground_truth_int_params)

    function objective(x::AbstractVector{<:Real})
        # Override inferred params in a copy of the ground-truth dict.
        full = Dict{String,Any}(gt)
        for (i, k) in enumerate(param_keys)
            full[k] = Float64(x[i])
        end
        # params_from_dict returns (InternalParams, ExternalParams, SimParams);
        # the engine already holds the typed ext/sim params, so keep the int part.
        # initial_kind must match how the ground-truth states were generated.
        int_params, _, _ = params_from_dict(full; initial_kind = engine.initial_kind)

        total = 0.0
        for (gt_states, ep, sp) in zip(engine.ground_truths,
                                        engine.ext_params_list,
                                        engine.sim_params_list)
            trace = run_simulation(int_params, ep, sp)
            predicted = Float64.(trace.states[:])        # ravel (N+2, n_t) -> vector
            total += engine.loss_fn(predicted, gt_states[:])
        end
        return total
    end

    return objective
end

# ---------------------------------------------------------------------------
# infer: single optimization
# ---------------------------------------------------------------------------

"""
Run one optimization against ground-truth data and return an `InferenceResult`.

Args:
- `engine`: configured `InferenceEngine`
- `initial_guess`: `{param_name => starting_value}` for the params to infer
- `ground_truth_int_params`: full ground-truth internal-parameter dict (all
  params; only `param_keys` will be varied)
- `param_keys`: parameter names being optimized in this call

The objective is built once, then optimized with `Optim.optimize` using the
engine's algorithm and options, with central finite-difference gradients
(see `finite_differences.jl`). If `engine.compute_hessian` is `true` and the
optimizer converges, a finite-difference Hessian is computed via `fd_hessian`,
along with its inverse (covariance) and standard errors.

If `progress_callback` (a callable invoked on each Optim iteration) is given,
it is called as `progress_callback(iteration, x, objective_value)` so callers
(e.g. a GUI worker) can stream live progress without mutating this engine.
"""
function infer(engine::InferenceEngine,
               initial_guess::Dict{String,<:Real},
               ground_truth_int_params::Dict{String,Any},
               param_keys::AbstractVector{<:AbstractString};
               progress_callback::Union{Nothing,Function} = nothing)
    keys = collect(String, param_keys)
    x0 = Float64[Float64(initial_guess[k]) for k in keys]
    n_params = length(x0)

    objective = _make_objective(engine, ground_truth_int_params, keys)

    # Live-progress streaming (GUI worker). `last_f` holds the most recent
    # objective value seen by `objective`; `grad!` calls `progress_callback`
    # once per gradient evaluation with that value, so a GUI can draw a live
    # loss trace without querying Optim internals (which exposes no per-iteration
    # user callback in this signature). ~1 callback per iteration. We deliberately
    # do NOT re-evaluate `objective` inside `grad!` (that would double sim cost).
    last_f = Ref{Float64}(objective(x0))
    nit = Ref(0)
    if progress_callback !== nothing
        try
            progress_callback(0, copy(x0), last_f[])
        catch
        end
    end

    # Central finite-difference gradient (ForwardDiff is blocked by the Float64
    # param structs and the adaptive ODE integrator; see finite_differences.jl).
    grad! = (g::AbstractVector{Float64}, x::AbstractVector{Float64}) -> begin
        fd_gradient!(g, objective, x)
        nit[] += 1
        if progress_callback !== nothing
            try
                progress_callback(nit[], copy(x), last_f[])
            catch
            end
        end
        return nothing
    end

    # Optimize with the configured algorithm (default L-BFGS).
    opt_result = Optim.optimize(objective, grad!, x0, engine.optimizer, engine.options)

    converged = Optim.converged(opt_result)
    minimum_val = Optim.minimum(opt_result)
    minimizer = Optim.minimizer(opt_result)
    n_iter = Optim.iterations(opt_result)
    message = try
        string(opt_result.message)
    catch
        string(opt_result)
    end

    # Build inferred params dict.
    inferred = Dict{String,Float64}()
    for (i, k) in enumerate(keys)
        inferred[k] = Float64(minimizer[i])
    end

    # ---- Hessian / covariance (opt-in) ----
    hessian = nothing
    covariance = nothing
    std_errors = nothing

    if converged && engine.compute_hessian
        try
            H = fd_hessian(objective, minimizer)
            H = 0.5 * (H + H')  # symmetrize to suppress round-trip asymmetry
            C = try
                inv(H)
            catch
                fill(Inf, n_params, n_params)
            end
            hessian = H
            covariance = C
            if all(isfinite, C)
                # Standard errors = sqrt(diagonal covariance); clamp tiny
                # negative round-off to zero. If the Hessian is singular or
                # non-finite the covariance is Inf and we report Inf standard
                # errors rather than silently dropping them to nothing.
                std_errors = sqrt.(max.(diag(C), 0.0))
                if any(!isfinite, std_errors)
                    std_errors = fill(Inf, n_params)
                end
            else
                covariance = fill(Inf, n_params, n_params)
                std_errors = fill(Inf, n_params)
            end
        catch
            hessian = nothing
            covariance = nothing
            std_errors = nothing
        end
    elseif converged
        hessian = nothing
        covariance = nothing
        std_errors = nothing
    else
        hessian = zeros(n_params, n_params)
        covariance = fill(Inf, n_params, n_params)
        std_errors = fill(Inf, n_params)
    end

    return InferenceResult(
        params = inferred,
        loss = Float64(minimum_val),
        converged = converged,
        message = message,
        hessian = hessian,
        covariance = covariance,
        std_errors = std_errors,
        n_iter = n_iter,
        optimizer_result = opt_result,
    )
end

"""
Compute the exact Hessian at an arbitrary parameter vector (on-demand), without
running an optimization. Returns `(hessian, covariance)` or `(nothing, nothing)`
on failure.

Useful for step-by-step Hessian visualization during optimization.
"""
function hessian_at(engine::InferenceEngine,
                    param_vector::AbstractVector{<:Real},
                    ground_truth_int_params::Dict{String,Any},
                    param_keys::AbstractVector{<:AbstractString})
    keys = collect(String, param_keys)
    x = Float64[Float64(v) for v in param_vector]
    n_params = length(x)

    objective = _make_objective(engine, ground_truth_int_params, keys)

    try
        hessian = fd_hessian(objective, x)
        try
            covariance = inv(hessian)
            return hessian, covariance
        catch
            return hessian, fill(Inf, n_params, n_params)
        end
    catch
        return nothing, nothing
    end
end
