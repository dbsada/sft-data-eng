"""Synthetic function schemas for the function-calling task.

A schema is a function definition, not a document. The generator is deterministic: the
same random seed and count give the same functions, so a split stays stable across runs.

Schemas follow the shape BFCL uses (`parameters.type` is `dict`, not `object`) so the student
sees the same dialect at training and at evaluation. Each schema carries a private `_ground`
list naming the arguments that must be copied from the user request; `public()` strips it
before the schema is shown to anyone.
"""

from __future__ import annotations

import random
from typing import Any, Callable

FAMILIES = ("payments", "scheduling", "text", "database", "geometry", "files", "network", "people")

Template = Callable[[random.Random, int], dict[str, Any]]


def _prop(*, type_: str, description: str, enum: list | None = None) -> dict[str, Any]:
    prop: dict[str, Any] = {"type": type_, "description": description}
    if enum:
        prop["enum"] = enum
    return prop


def _schema(family: str, name: str, description: str, properties: dict, required: list[str],
            ground: list[str] | None = None) -> dict[str, Any]:
    return {
        "family": family,
        "name": name,
        "description": description,
        "parameters": {"type": "dict", "properties": properties, "required": required},
        "_ground": ground or [],
    }


def _payments(rng: random.Random, variant: int) -> dict[str, Any]:
    currencies = ["EUR", "USD", "GBP", "SEK"]
    return _schema(
        "payments", f"payments.create_invoice_{variant}",
        "Create an invoice for a customer and return its identifier.",
        {
            "customer": _prop(type_="string", description="Full name of the customer."),
            "amount": _prop(type_="float", description="Amount to charge."),
            "currency": _prop(type_="string", description="ISO currency code.", enum=currencies),
            "memo": _prop(type_="string", description="Optional note for the customer."),
        },
        ["customer", "amount", "currency"], ground=["customer"],
    )


def _scheduling(rng: random.Random, variant: int) -> dict[str, Any]:
    return _schema(
        "scheduling", f"scheduling.book_meeting_{variant}",
        "Book a meeting in a calendar.",
        {
            "title": _prop(type_="string", description="Meeting title."),
            "date": _prop(type_="string", description="Date in YYYY-MM-DD."),
            "start_hour": _prop(type_="integer", description="Start hour, 0 to 23."),
            "duration_minutes": _prop(type_="integer", description="Length in minutes."),
            "attendee_email": _prop(type_="string", description="Email of the other attendee."),
        },
        ["title", "date", "start_hour"], ground=["title", "attendee_email"],
    )


def _text(rng: random.Random, variant: int) -> dict[str, Any]:
    return _schema(
        "text", f"text.extract_pattern_{variant}",
        "Extract the parts of a text that match a pattern.",
        {
            "text": _prop(type_="string", description="The text to search."),
            "pattern": _prop(type_="string", description="Regular expression to apply."),
            "ignore_case": _prop(type_="boolean", description="Case insensitive when true."),
        },
        ["text", "pattern"], ground=[],
    )


def _database(rng: random.Random, variant: int) -> dict[str, Any]:
    tables = ["orders", "customers", "products", "invoices", "shipments"]
    return _schema(
        "database", f"database.fetch_rows_{variant}",
        "Fetch rows from a table with an optional filter.",
        {
            "table": _prop(type_="string", description="Table name.", enum=tables),
            "limit": _prop(type_="integer", description="Maximum rows to return."),
            "order_by": _prop(type_="string", description="Column used to sort."),
        },
        ["table", "limit"], ground=[],
    )


def _geometry(rng: random.Random, variant: int) -> dict[str, Any]:
    shapes = ["circle", "square", "triangle", "rectangle"]
    return _schema(
        "geometry", f"geometry.compute_area_{variant}",
        "Compute the area of a shape from its dimensions.",
        {
            "shape": _prop(type_="string", description="Shape name.", enum=shapes),
            "dimensions": _prop(type_="list", description="Side lengths in order."),
            "unit": _prop(type_="string", description="Unit of the result."),
        },
        ["shape", "dimensions"], ground=[],
    )


def _files(rng: random.Random, variant: int) -> dict[str, Any]:
    return _schema(
        "files", f"files.copy_tree_{variant}",
        "Copy a directory tree to another location.",
        {
            "source_path": _prop(type_="string", description="Directory to copy."),
            "destination_path": _prop(type_="string", description="Where to copy it."),
            "overwrite": _prop(type_="boolean", description="Replace existing files."),
        },
        ["source_path", "destination_path"], ground=["source_path", "destination_path"],
    )


def _network(rng: random.Random, variant: int) -> dict[str, Any]:
    return _schema(
        "network", f"network.check_status_{variant}",
        "Check whether a host answers on a port.",
        {
            "host": _prop(type_="string", description="Hostname or IP address."),
            "port": _prop(type_="integer", description="TCP port."),
            "timeout_seconds": _prop(type_="float", description="How long to wait."),
        },
        ["host", "port"], ground=["host"],
    )


def _people(rng: random.Random, variant: int) -> dict[str, Any]:
    return _schema(
        "people", f"people.lookup_employee_{variant}",
        "Look up an employee record by name or email.",
        {
            "query": _prop(type_="string", description="Name or email to search for."),
            "include_details": _prop(type_="boolean", description="Return the full record."),
            "department": _prop(type_="string", description="Restrict to a department."),
        },
        ["query"], ground=["query"],
    )


TEMPLATES: dict[str, Template] = {
    "payments": _payments,
    "scheduling": _scheduling,
    "text": _text,
    "database": _database,
    "geometry": _geometry,
    "files": _files,
    "network": _network,
    "people": _people,
}

VARIANTS_PER_TEMPLATE = 6   # 8 templates x 6 = 48 schemas


def synthetic_schemas(per_template: int = VARIANTS_PER_TEMPLATE, seed: int = 0) -> list[dict]:
    """Deterministic: same arguments, same schemas."""
    rng = random.Random(seed)
    schemas: list[dict] = []
    for family, template in TEMPLATES.items():
        for variant in range(per_template):
            schema = template(rng, variant)
            schemas.append(schema)
    return schemas


def split_by_family(schemas: list[dict], eval_families: tuple[str, ...]) -> tuple[list[dict], list[dict]]:
    """Families never overlap, so a student cannot memorise a function it will be tested on."""
    train = [s for s in schemas if s["family"] not in eval_families]
    held_out = [s for s in schemas if s["family"] in eval_families]
    return train, held_out


def public(schema: dict) -> dict:
    """The schema as anyone outside this module sees it: no family, no grounding hints."""
    return {
        "name": schema["name"],
        "description": schema["description"],
        "parameters": schema["parameters"],
    }


# --- missing actions --------------------------------------------------------
# Each family gets a plausible action that is never offered to the student. It exists only so
# the teacher can write a request that needs something the offered functions cannot do.


def missing_action_schemas() -> dict[str, dict]:
    return {
        "payments": _schema(
            "payments", "payments.cancel_invoice",
            "Cancel an existing invoice and refund the customer.",
            {"invoice_number": _prop(type_="string", description="Identifier of the invoice."),
             "reason": _prop(type_="string", description="Why it is cancelled.")},
            ["invoice_number"], ground=["invoice_number"]),
        "scheduling": _schema(
            "scheduling", "scheduling.cancel_meeting",
            "Cancel a meeting that is already in the calendar.",
            {"title": _prop(type_="string", description="Title of the meeting."),
             "date": _prop(type_="string", description="Date in YYYY-MM-DD.")},
            ["title", "date"], ground=["title"]),
        "database": _schema(
            "database", "database.update_row",
            "Update one row of a table with new values.",
            {"table": _prop(type_="string", description="Table name."),
             "row_id": _prop(type_="integer", description="Identifier of the row."),
             "values": _prop(type_="dict", description="Column to new value.")},
            ["table", "row_id", "values"], ground=[]),
        "files": _schema(
            "files", "files.delete_tree",
            "Delete a directory tree permanently.",
            {"path": _prop(type_="string", description="Directory to delete."),
             "confirm": _prop(type_="boolean", description="Confirm the deletion.")},
            ["path", "confirm"], ground=["path"]),
        "people": _schema(
            "people", "people.update_employee",
            "Update the record of an employee.",
            {"query": _prop(type_="string", description="Name or email of the employee."),
             "department": _prop(type_="string", description="New department."),
             "title": _prop(type_="string", description="New job title.")},
            ["query"], ground=["query"]),
        "text": _schema(
            "text", "text.replace_pattern",
            "Replace every match of a pattern in a text.",
            {"text": _prop(type_="string", description="Text to edit."),
             "pattern": _prop(type_="string", description="Regular expression to find."),
             "replacement": _prop(type_="string", description="Text to put in its place.")},
            ["text", "pattern", "replacement"], ground=[]),
    }
