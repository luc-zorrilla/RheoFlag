#!/usr/bin/env julia
"""CLI worker for RheoFlag simulations.

Usage:
    julia --project=Julia scripts/run_simulation.jl INPUT.json OUTPUT.json
    echo '{"params": {...}, "initial_kind": "Straight"}' |
        julia --project=Julia scripts/run_simulation.jl

Input JSON: {"params": {...}, "initial_kind": "Straight"}.
Output: a `rheoflag.trace.v1` JSON trace written to OUTPUT.json or stdout.
"""

using RheoFlag
using JSON3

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

function main(args)
    try
        if length(args) >= 2
            raw = read(args[1], String)
            output_path = args[2]
        elseif length(args) == 1
            raw = read(args[1], String)
            output_path = nothing
        else
            raw = read(stdin, String)
            output_path = nothing
        end

        payload = JSON3.read(raw)
        params_raw = _getkey(payload, "params", nothing)
        params_raw === nothing && throw(ArgumentError("Input JSON must contain 'params'."))
        params = Dict{String,Any}(string(k) => v for (k, v) in pairs(params_raw))
        initial_raw = _getkey(payload, "initial_kind", nothing)
        initial_kind = initial_raw === nothing ? "Straight" : String(initial_raw)
        trace = run_simulation(params, initial_kind)
        if output_path === nothing
            write(stdout, trace_to_json(trace))
            write(stdout, "\n")
        else
            save_trace(output_path, trace)
        end
        return 0
    catch err
        # One-line error message only: the GUI shows stderr in its status
        # bar, and a full backtrace would bury the actual message.
        showerror(stderr, err)
        write(stderr, "\n")
        return 1
    end
end

exit(main(ARGS))
