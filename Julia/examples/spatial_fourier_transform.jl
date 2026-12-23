# Example transformation script: spatial Fourier transform of the centerline.
#
# Works for both dynamic trajectories and static equilibrium snapshots. The
# spectrum of the final frame (the only frame of a static run) is returned.

using RheoFlag: spatial_fourier

function transform(trace)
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
