"""Markdown + LaTeX-to-image helpers for Qt rich-text widgets and plots.

Text is parsed as Markdown (using markdown-it-py) and inline/display math
(``$...$``, ``$$...$$``, ``\\(...\\)``, ``\\[...\\]``) is rendered with
Matplotlib's mathtext engine into small transparent PNG data URIs, which Qt's
rich-text engine can display inside QLabel, QToolTip, pyqtgraph labels, plot
titles and legends.
"""

from __future__ import annotations

import base64
import html as html_lib
import io
import re
from functools import lru_cache

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

try:
    from markdown_it import MarkdownIt
except ImportError:  # pragma: no cover - markdown_it is installed here
    MarkdownIt = None

from .theme import TEXT


_MATH_RE = re.compile(
    r"\$\$(.+?)\$\$|\$(.+?)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]",
    re.DOTALL,
)

_TOKEN_TEMPLATE = "MDMATHTOKEN{}END"

_RENDER_DPI = 192.0
_CSS_DPI = 96.0
_SCALE = _RENDER_DPI / _CSS_DPI

if MarkdownIt is not None:
    _MD = MarkdownIt("commonmark")
else:  # pragma: no cover
    _MD = None


@lru_cache(maxsize=512)
def _math_img(expr: str, color: str, font_px: int) -> str:
    """Render one LaTeX expression to an HTML <img> tag with cached PNG data."""
    expr = expr.strip()
    if not expr:
        return ""
    # Render at 2x resolution for crisp display, then set CSS dimensions to
    # match the surrounding text height.
    font_pt = max(5.0, font_px * 72.0 / _CSS_DPI)
    try:
        fig = Figure(figsize=(8.0, 1.0), dpi=_RENDER_DPI)
        fig.patch.set_alpha(0.0)
        canvas = FigureCanvasAgg(fig)
        fig.text(
            0.01,
            0.5,
            f"${expr}$",
            fontsize=font_pt,
            color=color,
            ha="left",
            va="center",
        )
        canvas.draw()
        rgba = np.asarray(canvas.buffer_rgba())
        alpha = rgba[..., 3]
        ys, xs = np.where(alpha > 8)
        if xs.size == 0:
            return ""
        pad = 2
        y0 = max(0, int(ys.min()) - pad)
        y1 = min(rgba.shape[0], int(ys.max()) + pad + 1)
        x0 = max(0, int(xs.min()) - pad)
        x1 = min(rgba.shape[1], int(xs.max()) + pad + 1)
        crop = rgba[y0:y1, x0:x1]
        image = Image.fromarray(crop, mode="RGBA")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        css_w = max(1, int(round(crop.shape[1] / _SCALE)))
        css_h = max(1, int(round(crop.shape[0] / _SCALE)))
        return (
            f'<img src="data:image/png;base64,{encoded}" '
            f'width="{css_w}" height="{css_h}" '
            f'style="vertical-align: middle;" />'
        )
    except Exception:
        # Unsupported LaTeX: degrade gracefully instead of breaking the UI.
        return f"<code>{html_lib.escape(expr)}</code>"


def _replace_math(text: str, color: str, font_px: int):
    expressions: list[str] = []

    def repl(match):
        expr = next(group for group in match.groups() if group is not None)
        token = _TOKEN_TEMPLATE.format(len(expressions))
        expressions.append(expr)
        return token

    protected = _MATH_RE.sub(repl, text)
    return protected, expressions


def _restore_math(html: str, expressions, color: str, font_px: int) -> str:
    for idx, expr in enumerate(expressions):
        token = _TOKEN_TEMPLATE.format(idx)
        html = html.replace(token, _math_img(expr, color, font_px))
    return html


def _fallback_markdown_inline(text: str) -> str:
    # Very small fallback; markdown-it is normally available.
    escaped = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)


@lru_cache(maxsize=512)
def md_latex(text: str, color: str = TEXT, font_px: int = 14, block: bool = False) -> str:
    """Render Markdown with inline LaTeX math into Qt-compatible HTML."""
    text = str(text)
    protected, expressions = _replace_math(text, color, font_px)
    if _MD is not None:
        html = _MD.render(protected) if block else _MD.renderInline(protected)
    else:  # pragma: no cover
        html = protected if block else _fallback_markdown_inline(protected)
    html = _restore_math(html, expressions, color, font_px)
    if block:
        # QLabel looks best with compact paragraphs.
        html = html.replace("<p>", '<p style="margin: 0 0 6px 0;">')
    return html


def math_html(expr: str, color: str = TEXT, font_px: int = 14) -> str:
    """Render a bare LaTeX expression (no surrounding dollar signs)."""
    return _math_img(expr.strip(), color, font_px)
