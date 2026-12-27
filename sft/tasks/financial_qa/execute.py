"""Execute the teacher-written operation on the synthetic statement; the result is the label."""

from __future__ import annotations

KINDS = ("value", "difference", "pct_change", "ratio", "sum", "mean", "max", "min")


def _number(value):
    """Numbers as reports write them: 70.07, "1,234.5", "$1.2", "8.7%"."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = (value.strip().replace(",", "").replace("$", "").replace("%", "")
                .replace("`", ""))
        if not text or text in ("-", "–", "—"):
            return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def flatten(context: dict) -> dict:
    """Nested report sections flattened to "Section|Key" for the executor."""
    flat = {}
    for section, items in context.items():
        if not isinstance(items, dict):
            continue
        for key, value in items.items():
            number = _number(value)
            if number is not None:
                flat[f"{section}|{key}"] = number
    return flat


def execute(context: dict, op: dict):
    kind = op.get("kind")
    if kind not in KINDS:
        return None

    def num(field):
        if field not in context:
            return None
        value = context[field]
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None

    if kind == "value":
        return num(op.get("field"))
    if kind in ("difference", "pct_change", "ratio"):
        a, b = num(op.get("field_a")), num(op.get("field_b"))
        if a is None or b is None:
            return None
        if kind == "difference":
            return a - b
        if b == 0:
            return None
        if kind == "ratio":
            return a / b
        if kind == "pct_change":
            return (a - b) / b * 100
        return (a - b) / b
    fields = op.get("fields") or []
    values = [num(f) for f in fields]
    if not values or any(v is None for v in values):
        return None
    if kind == "sum":
        return sum(values)
    if kind == "mean":
        return sum(values) / len(values)
    return max(values) if kind == "max" else min(values)
