"""Declarative parameter definitions mirroring Python/live_gui/schema.py."""

using Printf

@kwdef struct ParameterSpec
    key::String
    group::String
    label::String
    lo::Float64
    hi::Float64
    default::Float64
    log::Bool = false
    allow_zero::Bool = false
    integer::Bool = false
    decimals::Int = 5
    # Slider/editor values are in display units; physical value = display *
    # display_scale (used by psi, which is edited in units of pi).
    display_scale::Float64 = 1.0
    dial::Bool = false
    periodic::Bool = false
end

const DEFAULT_T_MAX = 10.0
const DEFAULT_N_T = 200
const DEFAULT_DT = DEFAULT_T_MAX / (DEFAULT_N_T - 1)

# Labels use LaTeX `$...$` wherever Makie can render math. This list is the
# authoritative source for defaults and slider ranges.
const PARAM_SPECS = ParameterSpec[
    # Internal parameters
    ParameterSpec(key = "N", group = "Internal", label = "Segments \$N\$",
                  lo = 10.0, hi = 100.0, default = 10.0, integer = true),
    ParameterSpec(key = "Sp4", group = "Internal",
                  label = "Hydrodynamic timescale \$\\mathrm{Sp}^4\$",
                  lo = 1e-12, hi = 1e12, default = 1.0, log = true),
    ParameterSpec(key = "k0", group = "Internal", label = "Base elasticity \$k_0\$",
                  lo = 1e-12, hi = 1e12, default = 1e12,
                  log = true, allow_zero = true),
    ParameterSpec(key = "Beta", group = "Internal", label = "Shear elasticity \$\\beta\$",
                  lo = 1e-12, hi = 1e12, default = 0.0,
                  log = true, allow_zero = true),
    ParameterSpec(key = "tau_b", group = "Internal", label = "Bending viscosity \$\\tau_b\$",
                  lo = 1e-12, hi = 1e12, default = 0.0,
                  log = true, allow_zero = true),
    ParameterSpec(key = "tau_s", group = "Internal", label = "Shear viscosity \$\\tau_s\$",
                  lo = 1e-12, hi = 1e12, default = 0.0,
                  log = true, allow_zero = true),
    ParameterSpec(key = "gamma", group = "Internal", label = "Drag ratio \$\\gamma\$",
                  lo = 1.0, hi = 10.0, default = 2.0),
    # External parameters
    ParameterSpec(key = "A", group = "External", label = "Flow amplitude \$A\$",
                  lo = 1e-12, hi = 1e12, default = 1e-3,
                  log = true, allow_zero = true),
    ParameterSpec(key = "w0", group = "External", label = "Flow frequency \$\\omega_0\$",
                  lo = 1e-12, hi = 1e12, default = 0.0,
                  log = true, allow_zero = true),
    ParameterSpec(key = "psi", group = "External",
                  label = "Flow angle \$\\psi\$ (\$\\times\\pi\$)",
                  lo = -1.0, hi = 1.0, default = 0.5 * pi,
                  decimals = 4, display_scale = pi, dial = true, periodic = true),
    # Simulation parameters
    ParameterSpec(key = "T_min", group = "Simulation",
                  label = "Start time \$T_{\\mathrm{min}}\$",
                  lo = 0.0, hi = 1000.0, default = 0.0, decimals = 4),
    ParameterSpec(key = "T_max", group = "Simulation",
                  label = "End time \$T_{\\mathrm{max}}\$",
                  lo = 0.001, hi = 1000.0, default = DEFAULT_T_MAX, decimals = 4),
    ParameterSpec(key = "N_T", group = "Simulation",
                  label = "Number of samples \$N_T\$",
                  lo = 2.0, hi = 5000.0, default = DEFAULT_N_T, integer = true),
    ParameterSpec(key = "dT", group = "Simulation", label = "Time step \$\\Delta T\$",
                  lo = 1e-9, hi = 1e4, default = DEFAULT_DT, log = true),
    ParameterSpec(key = "T_sim_max", group = "Simulation",
                  label = "Max simulation time \$T_{\\mathrm{sim,max}}\$",
                  lo = 0.1, hi = 100000.0, default = 20.0, log = true, decimals = 2),
]

"""Return a fresh dictionary of all default GUI parameter values."""
default_values() = Dict{String,Float64}(spec.key => spec.default for spec in PARAM_SPECS)

param_spec(key::AbstractString) = first(s for s in PARAM_SPECS if s.key == key)

"""Map a physical value to slider position on `[0, 1]`.

Sliders operate on display units (`physical / display_scale`), e.g. psi is
shown in units of pi over `[-1, 1)`.
"""
function value_to_position(spec::ParameterSpec, value::Float64)
    lo, hi = spec.lo, spec.hi
    display_value = value / spec.display_scale
    if spec.periodic
        display_value = mod(display_value - lo, hi - lo) + lo
        return clamp((display_value - lo) / (hi - lo), 0.0, 1.0)
    end
    if spec.allow_zero
        # Dedicated zero position at the left end; positive log range follows.
        if display_value <= 0.0
            return 0.0
        end
        p = spec.log ? (log(display_value) - log(lo)) / (log(hi) - log(lo)) :
                       (display_value - lo) / (hi - lo)
        return clamp(0.02 + 0.98 * p, 0.02, 1.0)
    end
    p = spec.log ? (log(display_value) - log(lo)) / (log(hi) - log(lo)) :
                   (display_value - lo) / (hi - lo)
    return clamp(p, 0.0, 1.0)
end

"""Map a slider position on `[0, 1]` to a physical value."""
function position_to_value(spec::ParameterSpec, pos::Float64)
    p = clamp(pos, 0.0, 1.0)
    if spec.periodic
        display_value = spec.lo + p * (spec.hi - spec.lo)
        if display_value >= spec.hi - 1e-12
            display_value = spec.lo
        end
        return display_value * spec.display_scale
    end
    if spec.allow_zero
        if p <= 0.02
            return 0.0
        end
        p = (p - 0.02) / 0.98
    end
    display_value = spec.log ? exp(log(spec.lo) + p * (log(spec.hi) - log(spec.lo))) :
                               spec.lo + p * (spec.hi - spec.lo)
    spec.integer && (display_value = round(display_value))
    return display_value * spec.display_scale
end

"""Format a physical value for the numeric parameter editor (display units)."""
function format_value(spec::ParameterSpec, value::Float64)
    display_value = value / spec.display_scale
    if spec.integer
        return string(round(Int, display_value))
    end
    display_value == 0 && return "0"
    return @sprintf("%.5g", display_value)
end

"""Parse typed numeric input (including scientific notation and `pi`)."""
function parse_value(spec::ParameterSpec, text::AbstractString)
    s = strip(replace(text, "π" => "pi", "−" => "-"))
    isempty(s) && throw(ArgumentError("Value must not be empty."))
    if spec.display_scale == 1.0
        # Accept simple expressions like "0.5*pi" or "2pi" without eval.
        m = match(r"^([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*\*?\s*pi$"i, s)
        val = m !== nothing ? parse(Float64, m.captures[1]) * pi : parse(Float64, s)
    else
        # Display units already include the scale (e.g. psi is in units of pi).
        val = parse(Float64, s)
    end
    isfinite(val) || throw(ArgumentError("Value must be finite."))
    # `val` is in display units (e.g. multiples of pi for psi).
    if spec.periodic
        # Wrap to [lo, hi) on the display circle, then convert to physical.
        wrapped = mod(val - spec.lo, spec.hi - spec.lo) + spec.lo
        if wrapped >= spec.hi - 1e-12
            wrapped = spec.lo
        end
        return wrapped * spec.display_scale
    end
    if spec.allow_zero && val <= 0.0
        return 0.0
    end
    display_value = clamp(val, spec.lo, spec.hi)
    spec.integer && (display_value = round(display_value))
    return display_value * spec.display_scale
end

"""Build `InternalParams`, `ExternalParams`, `SimParams` from GUI parameters."""
function params_from_dict(values::AbstractDict; initial_kind::AbstractString = "Straight")
    N = Int(round(get(values, "N", 10)))
    A = Float64(get(values, "A", 1e-3))
    w0 = Float64(get(values, "w0", 0.0))
    psi = Float64(get(values, "psi", 0.5 * pi))
    int_params = InternalParams(
        N = N,
        Sp4 = Float64(get(values, "Sp4", 1.0)),
        k0 = Float64(get(values, "k0", 1e12)),
        bool_EI = true,
        Beta = Float64(get(values, "Beta", 0.0)),
        tau_b = Float64(get(values, "tau_b", 0.0)),
        tau_s = Float64(get(values, "tau_s", 0.0)),
        gamma = Float64(get(values, "gamma", 2.0)),
        n_L = (0.0, 0.0),
        m_L = 0.0,
        taus_b = nothing,
        X0 = initial_state(N, initial_kind),
    )
    dynamic = Bool(get(values, "dynamic", false))
    ext_params = ExternalParams(
        A = A,
        w0 = dynamic ? w0 : 0.0,
        psi = psi,
        Lambdas = nothing,
        Zetas = nothing,
        InterpFlow = nothing,
    )
    sim_params = SimParams(
        T_min = Float64(get(values, "T_min", 0.0)),
        T_max = Float64(get(values, "T_max", DEFAULT_T_MAX)),
        N_T = max(2, Int(round(get(values, "N_T", DEFAULT_N_T)))),
        dT = Float64(get(values, "dT", DEFAULT_DT)),
        T_sim_max = max(0.01, Float64(get(values, "T_sim_max", 20.0))),
        dynamic = dynamic,
    )
    return int_params, ext_params, sim_params
end
