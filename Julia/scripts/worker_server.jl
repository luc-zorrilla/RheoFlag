#!/usr/bin/env julia
"""Persistent simulation worker server for the RheoFlag GUI.

Protocol: one JSON object per line on stdin/stdout.

Startup: runs small warm-up simulations (static ConstantFlow, dynamic
SampledFlow, dynamic NoFlow) so that JIT compilation of the NLsolve and
FBDF paths happens before the first real request, then emits
`{"event": "ready"}`.

Request:  `{"seq": <int>, "params": {...}, "initial_kind": "Straight"}`
Response: `{"seq": <int>, "status": "ok", "trace": {...trace dict...}}`
       or `{"seq": <int>, "status": "error", "error": "<message>"}`

The trace dict is the `rheoflag.trace.v1` schema (see `trace_to_dict`),
parseable by `trace_from_dict` on the GUI side. Requests are processed
sequentially; to cancel, the GUI kills this process and spawns a new one.
"""

using RheoFlag
using JSON3

function _warmup_params(dynamic::Bool; A::Float64 = 0.001, w0::Float64 = 0.0)
    return Dict{String,Any}(
        "N" => 10, "Sp4" => 1.0, "k0" => 1e12, "Beta" => 0.0,
        "tau_b" => 0.0, "tau_s" => 0.0, "gamma" => 2.0,
        "A" => A, "w0" => w0, "psi" => 1.5707963267948966,
        "T_min" => 0.0, "T_max" => dynamic ? 0.1 : 1.0,
        "N_T" => dynamic ? 3 : 3,
        "dT" => dynamic ? 0.05 : 0.5,
        "T_sim_max" => 60.0, "dynamic" => dynamic,
    )
end

"""Compile the simulation/serialisation paths before serving requests."""
function _warmup()
    cases = [
        _warmup_params(false),                    # static, ConstantFlow
        _warmup_params(true; w0 = 1.0),           # dynamic, SampledFlow
        _warmup_params(true; A = 0.0, w0 = 0.0),  # dynamic, NoFlow
    ]
    for params in cases
        try
            trace = run_simulation(params, "Straight")
            _ = trace_to_dict(trace)
            _ = trace_to_json(trace)
        catch err
            println(stderr, "warmup case failed: ", sprint(showerror, err))
            flush(stderr)
        end
    end
    return nothing
end

function _getkey(obj, key::String, default = nothing)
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

function main()
    _warmup()
    println(stdout, JSON3.write(Dict("event" => "ready")))
    flush(stdout)

    for line in eachline(stdin)
        stripped = strip(line)
        isempty(stripped) && continue
        seq = 0
        local response
        try
            payload = JSON3.read(stripped)
            seq_raw = _getkey(payload, "seq", 0)
            seq = seq_raw === nothing ? 0 : Int(seq_raw)
            params_raw = _getkey(payload, "params", nothing)
            params_raw === nothing && throw(ArgumentError("Request must contain 'params'."))
            params = Dict{String,Any}(string(k) => v for (k, v) in pairs(params_raw))
            initial_raw = _getkey(payload, "initial_kind", nothing)
            initial_kind = initial_raw === nothing ? "Straight" : String(initial_raw)
            trace = run_simulation(params, initial_kind)
            response = Dict{String,Any}(
                "seq" => seq, "status" => "ok", "trace" => trace_to_dict(trace))
        catch err
            response = Dict{String,Any}(
                "seq" => seq, "status" => "error", "error" => sprint(showerror, err))
        end
        println(stdout, JSON3.write(response))
        flush(stdout)
    end
    return 0
end

exit(main())
