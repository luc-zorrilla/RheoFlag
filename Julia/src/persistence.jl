"""JSON trace persistence and portable checkpoint helpers.

The legacy Python `checkpoint.json` files store only inference/simulation
metadata and pickled artifact paths, not numeric trajectories. They cannot be
used to exchange simulated traces with Julia. RheoFlag therefore writes a
self-contained, language-neutral JSON trace schema (`rheoflag.trace.v1`) that
retains the Python `SimulatedTrace` field names and array shapes.
"""

const TRACE_FORMAT = "rheoflag.trace.v1"

"""Convert a trace to a plain JSON-serialisable dictionary.

Matrices are written as nested arrays of rows (row-major orientation) and
`nodes` as `[n_t][n_nodes][2]`, independent of the JSON library's handling of
multi-dimensional Julia arrays.
"""
function trace_to_dict(trace::SimulatedTrace)
    n_t, n_nodes, _ = size(trace.nodes)
    N = size(trace.states, 1) - 2
    nodes_json = [[Float64[trace.nodes[t, j, 1], trace.nodes[t, j, 2]]
                   for j in 1:n_nodes] for t in 1:n_t]
    theta_json = [Float64.(collect(trace.theta[t, :])) for t in 1:n_t]
    states_json = [Float64.(collect(trace.states[i, :])) for i in 1:(N + 2)]
    return Dict{String,Any}(
        "format" => TRACE_FORMAT,
        "time" => Float64.(collect(trace.time)),
        "nodes" => nodes_json,
        "theta" => theta_json,
        "states" => states_json,
        "static" => trace.static,
        "elapsed_s" => trace.elapsed_s,
        "params" => trace.params,
        "N" => N,
        "n_t" => n_t,
    )
end

"""Serialize a trace dictionary to a JSON string."""
trace_to_json(trace::SimulatedTrace) = JSON3.write(trace_to_dict(trace))

"""Save a trace to a JSON file."""
function save_trace(path::AbstractString, trace::SimulatedTrace)
    dir = dirname(abspath(path))
    isdir(dir) || mkpath(dir)
    open(path, "w") do io
        JSON3.write(io, trace_to_dict(trace))
    end
    return path
end

# Recursively convert JSON3 values into plain Julia dictionaries/vectors.
_plain(x) = x
function _plain(x::AbstractDict)
    return Dict{String,Any}(string(k) => _plain(v) for (k, v) in pairs(x))
end
_plain(x::JSON3.Object) =
    Dict{String,Any}(string(k) => _plain(v) for (k, v) in pairs(x))
_plain(x::AbstractVector) = Any[_plain(v) for v in x]
_plain(x::JSON3.Array) = Any[_plain(v) for v in x]

function _json_get(obj, key::String, default)
    try
        return obj[key]
    catch
    end
    try
        return obj[Symbol(key)]
    catch
    end
    return default
end

function _json_has(obj, key::String)
    try
        obj[key]
        return true
    catch
    end
    try
        obj[Symbol(key)]
        return true
    catch
    end
    return false
end

_floatvec(v) = Float64.(collect(v))

function _floatmat(v)
    rows = [_floatvec(r) for r in v]
    isempty(rows) && return zeros(Float64, 0, 0)
    return permutedims(hcat(rows...))
end

function _floatarray3(v)
    frames = collect(v)
    n_t = length(frames)
    n_t == 0 && return zeros(Float64, 0, 0, 0)
    n_nodes = length(frames[1])
    out = Array{Float64,3}(undef, n_t, n_nodes, 2)
    for t in 1:n_t
        for j in 1:n_nodes
            out[t, j, 1] = Float64(frames[t][j][1])
            out[t, j, 2] = Float64(frames[t][j][2])
        end
    end
    return out
end

"""Parse a trace dictionary (e.g. from `JSON3.read`) into a `SimulatedTrace`."""
function trace_from_dict(obj)
    if _json_has(obj, "format")
        fmt = string(_json_get(obj, "format", ""))
        fmt == TRACE_FORMAT || throw(ArgumentError(
            "Unsupported trace format: $fmt. Expected $TRACE_FORMAT."))
    end
    time = _floatvec(_json_get(obj, "time", Any[]))
    nodes = _floatarray3(_json_get(obj, "nodes", Any[]))
    theta = _floatmat(_json_get(obj, "theta", Any[]))
    states = _floatmat(_json_get(obj, "states", Any[]))
    N = size(states, 1) - 2
    N >= 1 || throw(ArgumentError("Trace JSON states must have N+2 rows with N >= 1."))
    size(nodes, 1) == length(time) || throw(ArgumentError("Inconsistent n_t in trace JSON."))
    size(nodes, 2) == N + 1 || throw(ArgumentError("Inconsistent N in trace JSON."))
    size(theta) == (length(time), N) || throw(ArgumentError("Inconsistent theta shape in trace JSON."))
    size(states, 2) == length(time) || throw(ArgumentError("Inconsistent states shape in trace JSON."))
    static = Bool(_json_get(obj, "static", false))
    elapsed = Float64(_json_get(obj, "elapsed_s", 0.0))
    params_raw = _json_get(obj, "params", nothing)
    params = params_raw === nothing ? Dict{String,Any}() : _plain(params_raw)
    params isa Dict{String,Any} || (params = Dict{String,Any}(string(k) => v for (k, v) in pairs(params)))
    return SimulatedTrace(time, nodes, theta, states, static, elapsed, params)
end

"""Load a `SimulatedTrace` from a JSON file written by [`save_trace`](@ref)."""
function load_trace(path::AbstractString)
    obj = JSON3.read(read(path, String))
    return trace_from_dict(obj)
end

"""
Read any JSON checkpoint file as plain Julia data.

This accepts both RheoFlag trace JSON and the legacy Python checkpoint metadata
(the latter is returned as a dictionary; its `.pkl` artifacts still require
Python to decode).
"""
function read_checkpoint(path::AbstractString)
    return _plain(JSON3.read(read(path, String)))
end

# JSON3 may deserialize nested arrays as JSON3.Array and objects as JSON3.Object;
# the methods above normalise both to plain Julia containers.
