"""Inverse-GUI numeric display formatting.

Values are stored internally at full precision; this module only formats the
text shown to the user.  Fixed-point displays use at most three decimal places
with trailing zeros removed.  Very small and very large magnitudes use compact
scientific notation.
"""

from __future__ import annotations

import math


_FIXED_DECIMALS = 3
_SCIENTIFIC_LOW = 1e-3
_SCIENTIFIC_HIGH = 1e6


def _trim_decimal(text: str) -> str:
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def format_inverse_number(value: object, *, decimals: int = _FIXED_DECIMALS) -> str:
    """Return the inverse-GUI display string for *value*.

    Non-finite values preserve the existing GUI labels.  Numeric values are
    formatted with at most *decimals* decimal places, trimming trailing zeros.
    Scientific notation is used for non-zero magnitudes below ``1e-3`` or at
    least ``1e6``; its mantissa and exponent are compacted as well.
    """
    if value is None:
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(number):
        return "nan"
    if math.isinf(number):
        return "∞" if number > 0.0 else "-∞"
    if number == 0.0:
        return "0"

    magnitude = abs(number)
    if magnitude < _SCIENTIFIC_LOW or magnitude >= _SCIENTIFIC_HIGH:
        mantissa, exponent = f"{number:.{decimals}e}".split("e")
        mantissa = _trim_decimal(mantissa)
        if mantissa in ("-0", ""):
            mantissa = "0"
        return f"{mantissa}e{int(exponent)}"

    text = _trim_decimal(f"{number:.{decimals}f}")
    if text in ("-0", ""):
        return "0"
    return text
