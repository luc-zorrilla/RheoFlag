# Example transformation script: temporal autocorrelation of the tip signal.

using RheoFlag: tip_autocorrelation

function transform(trace)
    return tip_autocorrelation(trace)
end
