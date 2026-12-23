"""Publication styling for figures."""
import plotly.graph_objects as go
import plotly.express as px


def _publication_style(fig):
    fig.update_layout(
        template="plotly_white",
        width=900,
        height=650,
        font=dict(family="Arial, sans-serif", size=20, color="black"),
        margin=dict(l=100, r=110, t=35, b=90),
    )

    fig.update_xaxes(
        title_font=dict(size=24),
        tickfont=dict(size=20),
        showline=True,
        zeroline=False,
        showgrid=False,
        linewidth=3,
        linecolor="black",
        ticks="outside",
        tickwidth=1.5,
        ticklen=6,
        mirror=True,
    )
    fig.update_yaxes(
        title_font=dict(size=24),
        tickfont=dict(size=20),
        showline=True,
        zeroline=False,
        showgrid=False,
        linewidth=3,
        linecolor="black",
        ticks="outside",
        tickwidth=1.5,
        ticklen=6,
        mirror=True,
    )

    fig.update_traces(
        line=dict(width=6),
        marker=dict(size=12),
        selector=dict(type="scatter"),
    )

    for trace in fig.data:
        colorbar = getattr(trace, "colorbar", None)
        if colorbar is not None:
            colorbar.title.font.size = 22
            colorbar.tickfont.size = 20

    fig.update_coloraxes(colorbar=dict(
        title_font=dict(size=22),
        tickfont=dict(size=20),
    ))

    return fig
