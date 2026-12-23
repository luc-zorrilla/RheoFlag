"""Figure I/O: save/load/replay with additive save_path support."""
import json
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import plotly.graph_objects as go


class FigureRecord:
    """Container for a saved figure's data (traces, layout, metadata)."""

    def __init__(self, fig: go.Figure, metadata: Optional[dict] = None):
        self.fig = fig
        self.metadata = metadata or {}

    def to_dict(self) -> dict:
        return {
            "data": [t.to_plotly_json() for t in self.fig.data],
            "layout": self.fig.layout.to_plotly_json(),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FigureRecord":
        fig = go.Figure(data=d.get("data", []), layout=d.get("layout", {}))
        return cls(fig, metadata=d.get("metadata", {}))

    def save(self, path: str, formats: Optional[Sequence[str]] = None) -> None:
        """Save figure data (JSON) plus optional HTML/PNG/NPZ."""
        formats = list(formats or ["json"])
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        prefix = p.stem
        out_dir = p.parent

        if "json" in formats:
            with open(out_dir / f"{prefix}_data.json", "w") as f:
                json.dump(self.to_dict(), f, indent=2, default=str)

        if "html" in formats:
            self.fig.write_html(out_dir / f"{prefix}.html")

        if "png" in formats:
            try:
                self.fig.write_image(out_dir / f"{prefix}.png")
            except Exception:
                pass

    @classmethod
    def load(cls, path: str) -> "FigureRecord":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def replay(self) -> go.Figure:
        return self.fig


def save_figure(fig: go.Figure, save_path=None, save_formats=None, metadata=None) -> go.Figure:
    """Additive save helper: returns fig unchanged; writes files if save_path given."""
    if save_path is not None:
        rec = FigureRecord(fig, metadata=metadata)
        rec.save(save_path, formats=save_formats)
    return fig
