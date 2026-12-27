"""Teacher output parsing: reasoning traces, code fences and JSON."""

from __future__ import annotations

import re

_THINK = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.S)
_FENCE = re.compile(r"```[a-zA-Z]*\s*(.*?)```", re.S)


def extract_output(text: str) -> str:
    """Strip reasoning traces and code fences."""
    text = _THINK.sub("", text)
    fence = _FENCE.search(text)
    if fence:
        return fence.group(1).strip()
    return text.strip()


