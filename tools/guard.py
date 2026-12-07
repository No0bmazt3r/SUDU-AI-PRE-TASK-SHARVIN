"""Tool output serialization and 2,000-character budget guard."""

from __future__ import annotations

import copy
import json
from typing import Any, Dict

MAX_TOOL_OUTPUT_CHARS = 2000


def _dumps(payload: Dict[str, Any]) -> str:
    # Same call ToolNode uses on dict results (langgraph/prebuilt/tool_node.py,
    # msg_content_output), so what we measure is exactly what the model receives.
    return json.dumps(payload, ensure_ascii=False)


def _trim_descriptions(obj: Any, max_len: int) -> None:
    if isinstance(obj, dict):
        if isinstance(obj.get("description"), str) and len(obj["description"]) > max_len:
            if max_len <= 0:
                obj.pop("description", None)
            else:
                obj["description"] = obj["description"][: max(0, max_len - 3)].rstrip() + "..."
        for val in obj.values():
            _trim_descriptions(val, max_len)
    elif isinstance(obj, list):
        for item in obj:
            _trim_descriptions(item, max_len)


def enforce_char_limit(
    payload: Dict[str, Any], max_chars: int = MAX_TOOL_OUTPUT_CHARS
) -> Dict[str, Any]:
    """Ensure ``json.dumps(payload)`` is <= ``max_chars`` characters.

    Progressively trims description fields (and list lengths if still needed)
    and sets ``truncated: True`` whenever trimming was required.
    """
    data = copy.deepcopy(payload)
    if len(_dumps(data)) <= max_chars:
        return data

    data["truncated"] = True

    for desc_limit in (240, 120, 60, 0):
        _trim_descriptions(data, desc_limit)
        if len(_dumps(data)) <= max_chars:
            return data

    # Trim list fields such as choices/results/items if still oversized
    for list_key in ("results", "choices", "items", "suggested_categories"):
        if isinstance(data.get(list_key), list):
            while len(data[list_key]) > 1 and len(_dumps(data)) > max_chars:
                data[list_key].pop()
            if len(_dumps(data)) <= max_chars:
                return data

    # Final hard fallback for any unexpectedly huge string value
    for key, val in list(data.items()):
        if isinstance(val, str) and key not in {"status", "truncated"} and len(_dumps(data)) > max_chars:
            excess = len(_dumps(data)) - max_chars + 10
            keep = max(20, len(val) - excess)
            data[key] = val[:keep].rstrip() + "..."

    return data


def serialize_tool_payload(
    payload: Dict[str, Any], max_chars: int = MAX_TOOL_OUTPUT_CHARS
) -> str:
    """Enforce the 2,000-char limit and return a compact JSON string."""
    bounded = enforce_char_limit(payload, max_chars=max_chars)
    text = _dumps(bounded)
    if len(text) > max_chars:
        # Emergency minimal envelope that never violates the hard cap
        minimal = {
            "status": bounded.get("status", "ok"),
            "truncated": True,
            "message": str(bounded.get("message", "Output truncated to fit 2,000-char limit."))[:500],
        }
        return _dumps(minimal)[:max_chars]
    return text
