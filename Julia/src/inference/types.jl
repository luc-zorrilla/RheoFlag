"""Inference types for RheoFlag.

Mirrors the Python `InferenceResult`, `InferenceEngine`, `PassSpec`, and
`GroundTruthDataset` concepts, but implemented with type-stable Julia structs
for speed. All structs are defined here so that `engine.jl`, `passes.jl`,
`workflow.jl`, and `optimizers.jl` can share them without circular dependencies.
"""

# ---------------------------------------------------------------------------
# Inference result (single optimization)
# ---------------------------------------------------------------------------

"""
Result of a single inference run.

Fields mirror the Python `InferenceResult`:

- `params`: inferred parameter values `{name => value}`
- `loss`: final objective value
- `converged`: whether the optimizer reported success
- `message`: optimizer status message
- `hessian`: exact Hessian at the optimum (only when `compute_hessian=true`)
- `covariance`: inverse Hessian (parameter covariance) or `nothing`
- `std_errors`: `sqrt.(diag(covariance))` or `nothing`
- `n_iter`: number of optimizer iterations
- `optimizer_result`: raw `Optim.OptimizationResult` (or `nothing`)
"""
@kwdef struct InferenceResult
    params::Dict{String,Float64}
    loss::Float64
    converged::Bool
    message::String
    hessian::Union{Nothing,Matrix{Float64}}
    covariance::Union{Nothing,Matrix{Float64}}
    std_errors::Union{Nothing,Vector{Float64}}
    n_iter::Int
    optimizer_result::Union{Nothing,Any}
end

# ---------------------------------------------------------------------------
# Pass specification (multi-pass orchestration)
# ---------------------------------------------------------------------------

"""
Specification of a single inference pass.

- `name`: human-readable label (e.g. `"Elastic"` or `"Viscous"`)
- `params`: parameter names optimized in this pass
- `data_filter`: optional callable `w0 -> Bool`; when non-nothing, the pass is
  skipped if `data_filter(w0)` returns `false` for the current external params
- `fixed_params`: parameter values held fixed during this pass (merged into the
  ground-truth internal params before optimization)
"""
@kwdef struct PassSpec
    name::String
    params::Vector{String}
    data_filter::Union{Nothing,Function} = nothing
    fixed_params::Dict{String,Float64} = Dict{String,Float64}()
end

# Convenience positional constructor: filter/fixed params default to none.
PassSpec(name::AbstractString, params::AbstractVector{<:AbstractString};
         data_filter = nothing,
         fixed_params::Dict{String,Float64} = Dict{String,Float64}()) =
    PassSpec(String(name), collect(String, params), data_filter, fixed_params)

"""Single-pass specification: infer all given params, no filtering."""
single_pass(params::AbstractVector{<:AbstractString}) =
    PassSpec("Single", collect(String, params))

"""Elastic + viscous two-pass specification."""
function elastic_viscous_passes(elastic_params::AbstractVector{<:AbstractString},
                                viscous_params::AbstractVector{<:AbstractString})
    return [
        PassSpec("Elastic", collect(String, elastic_params),
                 w0 -> w0 == 0.0,
                 Dict(p => 0.0 for p in viscous_params)),
        PassSpec("Viscous", collect(String, viscous_params),
                 w0 -> w0 != 0.0,
                 Dict{String,Float64}()),
    ]
end

# ---------------------------------------------------------------------------
# Ground truth dataset
# ---------------------------------------------------------------------------

"""
One entry of a ground-truth dataset: the simulated states for one (int, ext)
parameter combination.
"""
@kwdef struct GroundTruthEntry
    int_idx::Int
    ext_idx::Int
    int_params::Dict{String,Any}
    ext_params::ExternalParams
    sim_params::SimParams
    ground_truth::Matrix{Float64}  # states (N+2, n_t)
end

"""
Collection of ground-truth traces over a grid of internal × external parameters.

- `entries`: one entry per grid point (flattened)
- `int_param_ranges`: names -> possible values for internal params
- `ext_param_ranges`: names -> possible values for external params
- `n_int`, `n_ext`: grid dimensions
"""
@kwdef struct GroundTruthDataset
    entries::Vector{GroundTruthEntry}
    int_param_ranges::Dict{String,Vector{Any}}
    ext_param_ranges::Dict{String,Vector{Any}}
    n_int::Int
    n_ext::Int
end

# ---------------------------------------------------------------------------
# Results table (flat row per (pass, int_idx, ext_idx))
# ---------------------------------------------------------------------------

"""
One row of the inference results table: one pass at one grid point.
"""
@kwdef struct ResultsTableRow
    pass_name::String
    int_idx::Int
    ext_idx::Int
    inferred_params::Dict{String,Float64}
    loss::Float64
    converged::Bool
    message::String
    n_iter::Int
end

"""
Collection of result rows from a grid inference run.

- `rows`: one row per (pass, int_idx, ext_idx) combination
- `n_int`, `n_ext`: grid dimensions
- `n_passes`: number of passes
"""
@kwdef struct ResultsTable
    rows::Vector{ResultsTableRow}
    n_int::Int
    n_ext::Int
    n_passes::Int
end
