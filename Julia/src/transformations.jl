"""Built-in and user-defined compression/transformation scripts.

User scripts are Julia files defining either `compress(trace)` or
`transform(trace)`. A `trace` is a [`SimulatedTrace`](@ref) with fields
`time`, `nodes`, `theta`, `states`, `static`, `elapsed_s`, `params`.

Accepted return values mirror the Python GUI:
- a `NamedTuple` or dictionary with optional `title`, `xlabel`, `ylabel`,
  `x`, and `series` (a vector/dictionary of series descriptions);
- a 1D or 2D array/sequence plotted against `trace.time`.

Each series description needs `y` and optionally `x`, `label`/`name`, `color`.
Labels, titles and axis names may contain LaTeX math delimited by dollar signs for the GUI.
"""

const _PALETTE = [
    "#6cb6ff", "#ffb86c", "#7ee787", "#ff7b8a",
    "#c4a7f5", "#f78fb3", "#5ed6e6", "#f7d774",
]

# ---------------------------------------------------------------------------
# Built-in transformations
# ---------------------------------------------------------------------------

"""Select the filament tip position `(x, y)` for every frame."""
function tip_compression(trace::SimulatedTrace)
    N = size(trace.states, 1) - 2
    n_t = length(trace.time)
    tip_x = [trace.nodes[t, N + 1, 1] for t in 1:n_t]
    tip_y = [trace.nodes[t, N + 1, 2] for t in 1:n_t]
    return (
        title = "**Custom compression:** filament tip position",
        xlabel = raw"$t$",
        ylabel = raw"$\mathrm{tip\ position}\ (x, y)$",
        x = trace.time,
        series = [
            (label = raw"$\mathrm{tip}\ x$", y = tip_x, color = "#6cb6ff"),
            (label = raw"$\mathrm{tip}\ y$", y = tip_y, color = "#ffb86c"),
        ],
    )
end

"""Spatial Fourier spectrum of the final (or only static) frame."""
function spatial_fourier_transform(trace::SimulatedTrace)
    fourier = spatial_fourier(trace.nodes)
    final_spectrum = fourier.amplitudes[end, :]
    frame_label = trace.static ? "static snapshot" : "final frame"
    return (
        title = "**Spatial Fourier transform** ($frame_label)",
        xlabel = raw"mode $k$",
        ylabel = raw"$|\hat{z}_k|$",
        series = [
            (label = raw"$|\hat{z}_k|$",
             x = fourier.modes, y = final_spectrum, color = "#5ed6e6"),
        ],
    )
end

"""
Temporal autocorrelation of the complex tip position (or overridden series).
Returns normalized autocorrelations of the tip `x` and `y` signals.
"""
function tip_autocorrelation(trace::SimulatedTrace)
    N = size(trace.states, 1) - 2
    n_t = length(trace.time)
    tip_x = [trace.nodes[t, N + 1, 1] for t in 1:n_t]
    tip_y = [trace.nodes[t, N + 1, 2] for t in 1:n_t]
    xc = tip_x .- mean(tip_x)
    yc = tip_y .- mean(tip_y)
    lags = collect(0:(n_t - 1))
    acf(v) = begin
        denom = sum(abs2, v)
        [denom == 0 ? 0.0 : sum(v[1:(n_t - lag)] .* v[(1 + lag):n_t]) / denom
         for lag in lags]
    end
    return (
        title = "**Tip autocorrelation**",
        xlabel = raw"$\mathrm{lag}\ \Delta t$",
        ylabel = raw"$\mathrm{normalized\ correlation}\ C(\Delta t)$",
        series = [
            (label = raw"$\mathrm{tip}\ x$", x = lags, y = acf(xc), color = "#6cb6ff"),
            (label = raw"$\mathrm{tip}\ y$", x = lags, y = acf(yc), color = "#ffb86c"),
        ],
    )
end

# ---------------------------------------------------------------------------
# Script loading
# ---------------------------------------------------------------------------

"""Path to the default example compression script shipped with RheoFlag."""
function default_script_path()
    return normpath(joinpath(@__DIR__, "..", "examples", "tip_compression.jl"))
end

"""
Load `compress(trace)` or `transform(trace)` from a Julia source file.

The file is included into a fresh anonymous module per call; unsupported or
broken scripts raise informative errors.
"""
function load_compress_function(script_path::AbstractString)
    path = abspath(expanduser(script_path))
    isfile(path) || throw(ArgumentError("Compression script not found: $path"))
    mod = Module(gensym(:RheoFlagUserScript))
    try
        Base.include(mod, path)
    catch err
        throw(ErrorException("Could not load compression script $path: $(sprint(showerror, err))"))
    end
    # Julia 1.12+ requires latest-world access for bindings created by include.
    fn = Base.invokelatest() do
        if isdefined(mod, :compress) && getfield(mod, :compress) isa Function
            return getfield(mod, :compress)
        elseif isdefined(mod, :transform) && getfield(mod, :transform) isa Function
            return getfield(mod, :transform)
        end
        return nothing
    end
    fn !== nothing && return fn
    throw(ArgumentError(
        "Script $path must define a callable function named compress(trace) or transform(trace)."))
end

# ---------------------------------------------------------------------------
# Result normalisation
# ---------------------------------------------------------------------------

function _get_field(obj, key::AbstractString, default = nothing)
    if obj isa AbstractDict
        haskey(obj, key) && return obj[key]
        sk = Symbol(key)
        haskey(obj, sk) && return obj[sk]
        return default
    elseif obj isa NamedTuple
        sk = Symbol(key)
        return haskey(obj, sk) ? getfield(obj, sk) : default
    end
    return default
end

_has_field(obj, key::AbstractString) =
    _get_field(obj, key, nothing) !== nothing ||
    (obj isa AbstractDict && (haskey(obj, key) || haskey(obj, Symbol(key)))) ||
    (obj isa NamedTuple && haskey(obj, Symbol(key)))

function _normalise_series(raw_series, default_x::AbstractVector, ::SimulatedTrace)
    if raw_series isa AbstractDict || raw_series isa NamedTuple
        raw_series = [(label = string(k), y = v) for (k, v) in pairs(raw_series)]
    end
    (raw_series isa AbstractVector || raw_series isa Tuple) ||
        throw(ArgumentError("'series' must be a list or dict of series definitions."))

    normalised = NamedTuple[]
    for (idx, entry) in enumerate(raw_series)
        if !(entry isa AbstractDict || entry isa NamedTuple)
            throw(ArgumentError("Each series must be a dict/NamedTuple with at least 'y'."))
        end
        !_has_field(entry, "y") && throw(ArgumentError("Each series dict must contain 'y'."))
        y = Float64.(collect(_get_field(entry, "y")))
        ndims(y) == 1 || throw(ArgumentError("Series 'y' arrays must be one-dimensional."))
        xraw = _get_field(entry, "x", default_x)
        x = Float64.(collect(xraw))
        (ndims(x) == 1 && length(x) == length(y)) ||
            throw(ArgumentError("Each series needs 'x' with the same length as 'y'."))
        label = _get_field(entry, "label", _get_field(entry, "name", "series $(idx)"))
        color = _get_field(entry, "color", _PALETTE[mod1(idx, length(_PALETTE))])
        symbol = _get_field(entry, "symbol", "o")
        push!(normalised, (label = string(label), x = x, y = y,
                           color = string(color), symbol = string(symbol)))
    end
    isempty(normalised) && throw(ArgumentError("Compression function returned no series."))
    return normalised
end

"""Call a user compression/transformation function and normalise its output."""
function run_compression(fn, trace::SimulatedTrace)
    raw = Base.invokelatest(fn, trace)
    default_x = trace.time
    if raw isa AbstractDict || raw isa NamedTuple
        title = string(_get_field(raw, "title", "Custom compressed output"))
        xlabel = string(_get_field(raw, "xlabel", raw"$t$"))
        ylabel = string(_get_field(raw, "ylabel", "value"))
        _has_field(raw, "series") ||
            throw(ArgumentError("Dict returned by compress() must contain 'series'."))
        series = _normalise_series(_get_field(raw, "series"),
                                   _get_field(raw, "x", default_x), trace)
    else
        raw isa Number && (raw = [raw])
        array = Float64.(collect(raw))
        ndims(array) == 1 && (array = reshape(array, :, 1))
        ndims(array) == 2 || throw(ArgumentError(
            "compress() must return a dict/NamedTuple or a 1D/2D array of values."))
        series = _normalise_series(
            [(label = "series $(i)", y = array[:, i]) for i in 1:size(array, 2)],
            default_x, trace)
        title = "Custom compressed output"
        xlabel = raw"$t$"
        ylabel = "value"
    end
    return (title = title, xlabel = xlabel, ylabel = ylabel, series = series)
end
