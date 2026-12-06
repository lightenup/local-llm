"""How a stored metric value is shown on the site.

Accuracy is stored as a fraction (0.734) and shown as a percentage (73.4);
token counts get thousands separators; rates get one decimal. Tables and
charts both use this, so a charted value always matches its table cell.
"""

from __future__ import annotations


def display_value(value, unit: str) -> tuple[str, str]:
    """(text, unit) for a value; the stored value itself is unchanged."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value), unit
    if unit == "score" and 0 <= v <= 1:
        return f"{v * 100:.1f}", "%"
    if unit in ("tok/s", "t/s", "s", "GiB", "GB"):
        return f"{v:,.1f}", unit
    if unit == "tokens" or (v.is_integer() and abs(v) >= 1000):
        return f"{int(v):,}", unit
    return str(value), unit
