"""External flow fields (`Flow`, `TT_flow`, `CreateFlowField`).

The Python implementation stores a homogeneous flow as a `2 x 1` array, a
sampled time-dependent flow as a `2 x n_t` array, and wraps the latter in a
SciPy linear interpolator (`fill_value="extrapolate"`). The typed flows below
reproduce those cases without SciPy.
"""

struct NoFlow <: AbstractFlow end

struct ConstantFlow <: AbstractFlow
    vx::Float64
    vy::Float64
end

"""Piecewise-linear flow on `times`, extrapolating outside the sampled range."""
struct SampledFlow <: AbstractFlow
    times::Vector{Float64}
    vx::Vector{Float64}
    vy::Vector{Float64}
end

"""Arbitrary callable flow `t -> (vx, vy)` (or `[0]` for no flow)."""
struct FunctionFlow <: AbstractFlow
    f::Any
end

"""Evaluate a flow at time `t`. Returns `nothing` for no flow or `(vx, vy)`."""
evaluate_flow(::NoFlow, t::Real) = nothing
evaluate_flow(f::ConstantFlow, t::Real) = (f.vx, f.vy)

function evaluate_flow(f::SampledFlow, t::Real)
    n = length(f.times)
    n >= 1 || return nothing
    n == 1 && return (f.vx[1], f.vy[1])
    # Clamp to a segment; outside the range this extrapolates linearly, like
    # scipy.interpolate.interp1d(..., fill_value="extrapolate").
    i = searchsortedlast(f.times, t)
    i = clamp(i, 1, n - 1)
    t0 = f.times[i]
    t1 = f.times[i + 1]
    w = t1 == t0 ? 0.0 : (t - t0) / (t1 - t0)
    return (f.vx[i] + w * (f.vx[i + 1] - f.vx[i]),
            f.vy[i] + w * (f.vy[i + 1] - f.vy[i]))
end

function evaluate_flow(f::FunctionFlow, t::Real)
    value = f.f(t)
    value === nothing && return nothing
    if value isa AbstractVector || value isa Tuple
        length(value) >= 2 || return nothing
        return (Float64(value[1]), Float64(value[2]))
    elseif value isa AbstractMatrix
        size(value, 1) >= 2 || return nothing
        return (Float64(value[1, 1]), Float64(value[2, 1]))
    end
    return nothing
end

"""
Create a non-dimensional flow field from `(A, w0, psi)` and sample times
`T_meas`. Mirrors Python `CreateFlowField` for the analytic cases 1-3.

Returns `(description, flow)`.
"""
function CreateFlowField(A::Real = 0.0, w0::Real = 0.0, psi::Real = 0.0,
                         T_meas::AbstractVector = Float64[])
    if isempty(T_meas) && A == 0
        return "NO FLOW", NoFlow()
    end
    direction = (cos(psi), sin(psi))
    if length(T_meas) <= 1
        if A == 0
            return "NO FLOW", NoFlow()
        elseif A > 0 && w0 == 0
            flow = ConstantFlow(A * direction[1], A * direction[2])
            return "CONSTANT FLOW: (psi, A) = ($(psi), $(A))", flow
        else
            throw(ArgumentError("w0 > 0 but T_span is 0-dimensional. w0 = $w0"))
        end
    end
    # Constant flow can be represented exactly without an interpolator.
    if w0 == 0
        flow = ConstantFlow(A * direction[1], A * direction[2])
        return "CONSTANT FLOW: (psi, A) = ($(psi), $(A))", flow
    end
    times = Float64.(collect(T_meas))
    vx = Float64[A * direction[1] * sin(w0 * t) for t in times]
    vy = Float64[A * direction[2] * sin(w0 * t) for t in times]
    return "SINE FLOW: (psi, A, w0) = ($(psi), $(A), $(w0))",
           SampledFlow(times, vx, vy)
end

"""
Build the flow used by a simulation from external and simulation parameters.

Static simulations are time-independent and ignore `w0`; dynamic simulations
sample the analytic flow on the output time grid, matching the Python
interpolation of `FlowParams_to_InterpFlow`.
"""
function flow_from_params(ext::ExternalParams, sim::SimParams)
    supplied = ext.InterpFlow
    if supplied !== nothing
        supplied isa AbstractFlow && return supplied
        supplied isa Function && return FunctionFlow(supplied)
        if supplied isa AbstractVector || supplied isa Tuple
            if isempty(supplied) || (length(supplied) == 1 && supplied[1] == 0)
                return NoFlow()
            elseif length(supplied) == 2
                return ConstantFlow(Float64(supplied[1]), Float64(supplied[2]))
            end
        elseif supplied isa AbstractMatrix
            if size(supplied, 1) == 2 && size(supplied, 2) == 1
                return ConstantFlow(Float64(supplied[1, 1]), Float64(supplied[2, 1]))
            end
        end
        throw(ArgumentError("Unsupported InterpFlow specification."))
    end

    if sim.dynamic
        times = range(sim.T_min, sim.T_max; length = max(2, sim.N_T))
        _, flow = CreateFlowField(ext.A, ext.w0, ext.psi, collect(times))
        return flow
    else
        _, flow = CreateFlowField(ext.A, 0.0, ext.psi, [sim.T_max])
        return flow
    end
end

"""
Compute the 4N-vector of segment flow velocities and first moments.

`velocity` is `nothing` for no flow or `(vx, vy)` for homogeneous flow.
Layout: `[vx_1..vx_N, vy_1..vy_N, moment_x_1.., moment_y_1..]`.
"""
function Flow(X3N::AbstractVector, velocity::Nothing)
    N = length(X3N) ÷ 3
    return zeros(Float64, 4 * N)
end

function Flow(X3N::AbstractVector, velocity::NTuple{2,<:Real})
    N = length(X3N) ÷ 3
    T = promote_type(eltype(X3N), typeof(velocity[1]), typeof(velocity[2]), Float64)
    vx, vy = T(velocity[1]), T(velocity[2])
    out = Vector{T}(undef, 4 * N)
    for i in 1:N
        out[i] = vx
        out[N + i] = vy
        out[2 * N + i] = vx / 2
        out[3 * N + i] = vy / 2
    end
    return out
end

"""Flow components contributing to segment `k`: length-5 vector."""
function TT_flow(X_dot_flow::AbstractVector, k::Integer)
    N = length(X_dot_flow) ÷ 4
    (1 <= k <= N) || throw(BoundsError(X_dot_flow, k))
    T = eltype(X_dot_flow)
    return T[-X_dot_flow[k], -X_dot_flow[N + k], zero(T),
             X_dot_flow[2 * N + k], X_dot_flow[3 * N + k]]
end

"""Compose external parameters into `(Lambdas, Zetas, InterpFlow)`."""
function FlowParams_to_InterpFlow(int_params::InternalParams,
                                  ext_params::ExternalParams,
                                  sim_params::SimParams)
    N = int_params.N
    Lambdas = ext_params.Lambdas === nothing ? fill((0.0, 0.0), N) : ext_params.Lambdas
    Zetas = ext_params.Zetas === nothing ? zeros(Float64, N) : ext_params.Zetas
    return (Lambdas = Lambdas, Zetas = Zetas,
            InterpFlow = flow_from_params(ext_params, sim_params))
end

"""Resolve uniform scalar `tau_b` into the per-joint vector `taus_b`."""
function resolved_taus_b(int_params::InternalParams)
    if int_params.taus_b !== nothing
        length(int_params.taus_b) == max(int_params.N - 1, 0) || throw(ArgumentError(
            "taus_b must have length N-1=$(int_params.N - 1), got $(length(int_params.taus_b))."))
        return Float64.(int_params.taus_b)
    end
    return fill(Float64(int_params.tau_b), max(int_params.N - 1, 0))
end

"""Return `InternalParams` with `taus_b` filled from `tau_b` (Python helper)."""
function tau_b_to_taus_b(int_params::InternalParams)
    return InternalParams(
        N = int_params.N, Sp4 = int_params.Sp4, k0 = int_params.k0,
        bool_EI = int_params.bool_EI, Beta = int_params.Beta,
        tau_b = int_params.tau_b, tau_s = int_params.tau_s,
        gamma = int_params.gamma, n_L = int_params.n_L, m_L = int_params.m_L,
        taus_b = resolved_taus_b(int_params), X0 = int_params.X0,
    )
end
