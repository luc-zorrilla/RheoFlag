"""Qt-free helpers for displaying model parameter identifiers as LaTeX.

Parameter keys such as ``tau_b`` or ``w0`` are stable identifiers used in
presets, payloads and editable expressions.  User-visible labels can instead
show their mathematical symbols supplied by the active model plugin.
"""

from __future__ import annotations

import re
from typing import Iterable, Mapping


_LATEX_ESCAPES = {
    "\\": r"\backslash ",
    "{": r"\{",
    "}": r"\}",
    "_": r"\_",
    "%": r"\%",
    "#": r"\#",
    "&": r"\&",
    "$": r"\$",
}

# Segments that already contain formatting/math and must not be rewritten.
_PROTECTED_SPAN_RE = re.compile(
    r"(\$\$.+?\$\$|\$.+?\$|\\\(.+?\\\)|\\\[.+?\\\]|`[^`]*`)",
    re.DOTALL,
)


def _escape_latex_text(text: str) -> str:
    return "".join(_LATEX_ESCAPES.get(ch, ch) for ch in str(text))


def fallback_parameter_symbol(key: object) -> str:
    """Render an unknown parameter key as a safe LaTeX math expression."""
    text = str(key).strip()
    if not text:
        return r"\mathrm{?}"
    return rf"\mathrm{{{_escape_latex_text(text)}}}"


# Explicit alias for callers that prefer the fuller name.
fallback_parameter_latex = fallback_parameter_symbol


def parameter_symbol(
    key: object,
    symbols: Mapping[str, str] | None = None,
) -> str:
    """Return the LaTeX math expression (without ``$``) for *key*."""
    table = {} if symbols is None else symbols
    raw_key = str(key)
    if raw_key in table:
        value = str(table[raw_key] or "").strip()
        if value.startswith("$") and value.endswith("$"):
            value = value[1:-1].strip()
        if value:
            return value
    return fallback_parameter_symbol(raw_key)


def parameter_latex(
    key: object,
    symbols: Mapping[str, str] | None = None,
) -> str:
    """Return an inline LaTeX math span ``$...$`` for *key*."""
    return f"${parameter_symbol(key, symbols)}$"


# Convenience alias matching math_html() naming conventions.
parameter_math = parameter_latex


def _is_ambiguous_single_letter(key: str) -> bool:
    return len(key) == 1 and key.isalpha()


def format_parameter_text(
    text: object,
    symbols: Mapping[str, str] | None = None,
    *,
    keys: Iterable[str] | None = None,
    include_single_letter: bool = False,
) -> str:
    """Replace raw parameter identifiers in prose with inline LaTeX math.

    Existing inline/display math spans and Markdown code spans are left
    untouched.  Single-letter parameter keys (such as ``A`` or ``N``) are
    ignored by default because replacing them in ordinary prose would corrupt
    text like ``"A loss scan"``; pass them explicitly via *keys* or set
    ``include_single_letter=True`` when the surrounding text is known to
    contain only parameter names.
    """
    source = str(text)
    if not source:
        return source
    table = {} if symbols is None else dict(symbols or {})
    if keys is None:
        selected = list(table)
    else:
        selected = [str(key) for key in keys if str(key)]
    if not include_single_letter:
        selected = [
            key for key in selected
            if not _is_ambiguous_single_letter(key)
        ]
    selected = sorted(
        {str(key) for key in selected if str(key)},
        key=lambda key: (-len(key), key),
    )
    if not selected:
        return source

    pattern = re.compile(
        r"(?<![A-Za-z0-9_\\])("
        + "|".join(re.escape(key) for key in selected)
        + r")(?![A-Za-z0-9_])"
    )

    chunks = _PROTECTED_SPAN_RE.split(source)
    for idx in range(0, len(chunks), 2):
        chunk = chunks[idx]
        if not chunk:
            continue

        def _replace(match: re.Match) -> str:
            key = match.group(1)
            return parameter_latex(key, table)

        chunks[idx] = pattern.sub(_replace, chunk)
    return "".join(chunks)
