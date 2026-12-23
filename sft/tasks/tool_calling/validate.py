"""Deterministic validation of a generated function call.

Two layers, both cheap:

1. Shape: known arguments only, every required argument present, declared types respected,
   enum values honoured.
2. Grounding: arguments marked as copyable in the schema must appear in the user request,
   after normalisation. A call that invents a customer name is rejected even when its types
   are right.

There is no execution here: the functions are synthetic, so there is nothing to run. That
limit is stated in the report rather than hidden.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel

TYPES = {
    "string": str,
    "integer": int,
    "float": (int, float),
    "boolean": bool,
    "list": list,
    "dict": dict,
}


class CallReport(BaseModel):
    passed: bool
    parsed: bool
    name_ok: bool
    arguments_ok: bool
    grounded_ok: bool
    error: str | None = None


def norm(text: str) -> str:
    return " ".join(re.findall(r"\w+", str(text).casefold()))


def parse_object(text: str) -> dict | None:
    """First JSON object in the text, tolerant of surrounding prose."""
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


def _type_ok(value: Any, declared: str) -> bool:
    if declared == "boolean":
        return isinstance(value, bool)
    if declared in ("integer", "float") and isinstance(value, bool):
        return False
    expected = TYPES.get(declared)
    return isinstance(value, expected) if expected else True


def validate_arguments(schema: dict, arguments: dict) -> tuple[bool, str | None]:
    parameters = schema["parameters"]
    properties = parameters.get("properties", {})
    required = set(parameters.get("required", []))

    unknown = set(arguments) - set(properties)
    if unknown:
        return False, f"unknown arguments: {sorted(unknown)}"
    missing = required - set(arguments)
    if missing:
        return False, f"missing required: {sorted(missing)}"

    for name, value in arguments.items():
        declared = properties[name].get("type", "string")
        if value is None:
            continue
        if not _type_ok(value, declared):
            return False, f"{name} is not {declared}"
        allowed = properties[name].get("enum")
        if allowed and value not in allowed:
            return False, f"{name} not in enum"
    return True, None


def validate_grounding(schema: dict, arguments: dict, request: str) -> tuple[bool, str | None]:
    """Copyable arguments must appear in the request; a fabricated name is rejected here."""
    haystack = norm(request)
    for name in schema.get("_ground", []):
        value = arguments.get(name)
        if isinstance(value, str) and norm(value) not in haystack:
            return False, f"{name} not found in request"
    return True, None


def validate_call(schema: dict, text_or_object) -> CallReport:
    """Shape only: parseable, right name, arguments respect the schema."""
    if isinstance(text_or_object, dict):
        call, parsed = text_or_object, True
    else:
        call = parse_object(text_or_object)
        parsed = call is not None
    if not parsed or call is None:
        return CallReport(passed=False, parsed=False, name_ok=False, arguments_ok=False,
                          grounded_ok=False, error="no JSON object")

    name_ok = call.get("name") == schema["name"]
    if not name_ok:
        return CallReport(passed=False, parsed=True, name_ok=False, arguments_ok=False,
                          grounded_ok=False, error=f"wrong name: {call.get('name')}")

    arguments = call.get("arguments")
    if not isinstance(arguments, dict):
        return CallReport(passed=False, parsed=True, name_ok=True, arguments_ok=False,
                          grounded_ok=False, error="arguments is not an object")

    arguments_ok, error = validate_arguments(schema, arguments)
    if not arguments_ok:
        return CallReport(passed=False, parsed=True, name_ok=True, arguments_ok=False,
                          grounded_ok=False, error=error)

    return CallReport(passed=True, parsed=True, name_ok=True, arguments_ok=True,
                      grounded_ok=True)


def validate_with_request(schema: dict, text_or_object, request: str) -> CallReport:
    """Shape plus grounding: the rule the dataset is filtered with."""
    report = validate_call(schema, text_or_object)
    if not report.passed:
        return report
    call = text_or_object if isinstance(text_or_object, dict) else parse_object(text_or_object)
    grounded_ok, error = validate_grounding(schema, call.get("arguments") or {}, request)
    return report.model_copy(update={"passed": grounded_ok, "grounded_ok": grounded_ok,
                                     "error": error})
