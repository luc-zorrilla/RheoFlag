# Example compression script: select the filament tip.
#
# A compression/transformation script must define either
#     compress(trace) -> result
# or
#     transform(trace) -> result
#
# `trace` is a RheoFlag.SimulatedTrace with fields:
#     trace.time   :: Vector{Float64}       (n_t,)
#     trace.nodes  :: Array{Float64,3}      (n_t, N+1, 2)
#     trace.theta  :: Matrix{Float64}       (n_t, N)
#     trace.states :: Matrix{Float64}       (N+2, n_t)
#     trace.static :: Bool
#
# Return a NamedTuple or Dict with optional `title`, `xlabel`, `ylabel`,
# `x`, and `series` (a vector/dict of series with `y` and optional `x`,
# `label`/`name`, `color`), or a 1D/2D array plotted against `trace.time`.

function compress(trace)
    N = size(trace.states, 1) - 2
    tip_x = [trace.nodes[t, N + 1, 1] for t in 1:length(trace.time)]
    tip_y = [trace.nodes[t, N + 1, 2] for t in 1:length(trace.time)]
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
