"""The teacher writes a triplet: an input document, the target contract, and the same data
restructured to fit it. This module is the auditor that decides whether the triplet is coherent.

A transform keeps every input value; a project keeps only the fields its contract declares.
Neither may compute or invent values. That restriction is what makes the audit exact instead
of heuristic, and it keeps this task away from task 2, where the answer is a computed number.

A triplet is admitted only when:

    output parses and validates against the contract
    no scalar in the output is missing from the input     (no invented value)
    a transform keeps every input scalar; a project drops only undeclared fields
    the transformation is consistent with its kind

An auditor cannot prove that the transformation is the intended one. It proves that the label is
consistent with its own input, which is the part that can be proved.
"""

from __future__ import annotations

from collections import Counter

TYPES = {"object", "array", "string", "number", "integer", "boolean"}
SCHEMA_KEYS = {"type", "properties", "required", "additionalProperties", "items"}


def canon(value) -> str:
    """A scalar as one comparable string. Formatting differences must not fail a correct answer."""
    if isinstance(value, bool):
        return f"bool:{value}"
    if isinstance(value, (int, float)):
        return f"num:{round(float(value), 6)}"
    if value is None:
        return "null"
    text = " ".join(str(value).split())
    try:
        return f"num:{round(float(text.replace(',', '')), 6)}"
    except ValueError:
        return f"str:{text.casefold()}"


def leaves(document, prefix: str = "") -> Counter:
    """Every scalar in the document, as a multiset. Containers are walked, keys are not values."""
    counts: Counter = Counter()
    if isinstance(document, dict):
        for key, value in document.items():
            counts.update(leaves(value, f"{prefix}.{key}"))
    elif isinstance(document, list):
        for index, value in enumerate(document):
            counts.update(leaves(value, f"{prefix}[{index}]"))
    else:
        counts[canon(document)] += 1
    return counts


def paths(document, prefix: str = "$") -> Counter:
    """Every scalar with its path, so a renamed field can be scored where it belongs."""
    counts: Counter = Counter()
    if isinstance(document, dict):
        for key, value in document.items():
            counts.update(paths(value, f"{prefix}.{key}"))
    elif isinstance(document, list):
        for index, value in enumerate(document):
            counts.update(paths(value, f"{prefix}[{index}]"))
    else:
        counts[f"{prefix}|{canon(document)}"] += 1
    return counts


def schema_errors(schema, path: str = "$") -> list[str]:
    """Check every schema node uses only the keywords the prompt allows."""
    if not isinstance(schema, dict):
        return [f"{path}: schema node is not an object"]
    unknown = sorted(set(schema) - SCHEMA_KEYS)
    if unknown:
        return [f"{path}: unsupported keyword {unknown[0]!r}"]
    errors: list[str] = []
    kind = schema.get("type")
    if isinstance(kind, list):
        real = [item for item in kind if item != "null"]
        if len(real) != 1 or "null" not in kind or real[0] not in TYPES:
            errors.append(f"{path}: unsupported type {kind!r}")
    elif kind not in TYPES:
        errors.append(f"{path}: unsupported type {kind!r}")
    if "properties" in schema:
        properties = schema["properties"]
        if not isinstance(properties, dict):
            errors.append(f"{path}: properties is not an object")
        else:
            for name, sub in properties.items():
                errors += schema_errors(sub, f"{path}.properties.{name}")
    if "required" in schema:
        required = schema["required"]
        if not isinstance(required, list) or any(not isinstance(name, str) for name in required):
            errors.append(f"{path}: required is not a list of strings")
    if "additionalProperties" in schema and schema["additionalProperties"] is not False:
        errors.append(f"{path}: additionalProperties must be false")
    if "items" in schema:
        items = schema["items"]
        if not isinstance(items, dict):
            errors.append(f"{path}: items is not an object")
        else:
            errors += schema_errors(items, f"{path}.items")
    return errors


def check_contract(document, contract, path: str = "$") -> list[str]:
    """Validate against the subset of JSON Schema the teacher is allowed to write."""
    if not isinstance(contract, dict):
        return [f"{path}: schema node is not an object"]
    errors: list[str] = []
    kind = contract.get("type")
    if isinstance(kind, list):
        # A nullable field is allowed and is the only union accepted: one real type plus "null".
        real = [item for item in kind if item != "null"]
        if len(real) != 1 or "null" not in kind or real[0] not in TYPES:
            return [f"{path}: unsupported type {kind!r}"]
        if document is None:
            return []
        return check_contract(document, {**contract, "type": real[0]}, path)
    if not isinstance(kind, str) or kind not in TYPES:
        return [f"{path}: unsupported type {kind!r}"]
    if kind == "object":
        if not isinstance(document, dict):
            return [f"{path}: expected object"]
        properties = contract.get("properties") or {}
        for name in contract.get("required") or []:
            if name not in document:
                errors.append(f"{path}.{name}: missing required field")
        for name, value in document.items():
            if name in properties:
                errors += check_contract(value, properties[name], f"{path}.{name}")
            elif contract.get("additionalProperties") is False:
                errors.append(f"{path}.{name}: not declared and additionalProperties is false")
    elif kind == "array":
        if not isinstance(document, list):
            return [f"{path}: expected array"]
        item_schema = contract.get("items")
        if isinstance(item_schema, dict):
            for index, value in enumerate(document):
                errors += check_contract(value, item_schema, f"{path}[{index}]")
    elif kind == "integer":
        if not isinstance(document, int) or isinstance(document, bool):
            errors.append(f"{path}: expected integer")
    elif kind == "number":
        if not isinstance(document, (int, float)) or isinstance(document, bool):
            errors.append(f"{path}: expected number")
    elif kind == "boolean":
        if not isinstance(document, bool):
            errors.append(f"{path}: expected boolean")
    elif kind == "string":
        if not isinstance(document, str):
            errors.append(f"{path}: expected string")
    return errors


def key_names(document, out=None):
    """Every key in the document, in order of appearance."""
    out = out if out is not None else []
    if isinstance(document, dict):
        for key, value in document.items():
            out.append(key)
            key_names(value, out)
    elif isinstance(document, list):
        for value in document:
            key_names(value, out)
    return out


def depths(document, level: int = 0) -> Counter:
    """How deep each scalar sits. Renaming keeps this; moving changes it."""
    counts: Counter = Counter()
    if isinstance(document, dict):
        for value in document.values():
            counts.update(depths(value, level + 1))
    elif isinstance(document, list):
        for value in document:
            counts.update(depths(value, level + 1))
    else:
        counts[level] += 1
    return counts


def kind_of(triplet: dict) -> str:
    """The transformation actually performed, derived from the data and not from the label.

    project   some values are not carried over, and the contract does not mention them
    transform every value survives; values move and keys change name
    copy      nothing changed: not admitted
    excluded  values moved but no key renamed: outside the two levels of this benchmark
    """
    if (leaves(triplet["input"]) - leaves(triplet["output"])):
        return "project"
    same_names = sorted(key_names(triplet["input"])) == sorted(key_names(triplet["output"]))
    same_depth = depths(triplet["input"]) == depths(triplet["output"])
    if same_names and same_depth:
        return "copy"
    if same_names:
        return "excluded"
    return "transform"


def audit(triplet: dict) -> list[str]:
    """The reasons a triplet must not enter the dataset. Empty means admitted."""
    for field in ("instruction", "contract", "input", "output"):
        if field not in triplet:
            return [f"missing_field({field})"]
    contract = triplet["contract"]
    if not isinstance(contract, dict) or contract.get("type") != "object":
        return ["contract_not_an_object"]
    if not (contract.get("properties") or {}):
        return ["contract_without_properties"]
    errors = schema_errors(contract)
    if errors:
        return ["contract:" + errors[0]]
    errors = check_contract(triplet["output"], contract)
    if errors:
        return ["contract:" + errors[0]]
    inside = leaves(triplet["input"])
    outside = leaves(triplet["output"])
    invented = outside - inside
    if invented:
        return ["invented:" + list(invented)[0][:60]]
    if not outside:
        return ["empty_output"]
    instruction = " ".join(str(triplet["instruction"]).split())
    if not 30 <= len(instruction) <= 400:
        return [f"instruction_length({len(instruction)})"]
    if instruction.casefold() in {"", "transform the input"}:
        return ["instruction_empty"]
    return []


