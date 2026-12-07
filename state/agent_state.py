"""Agent state schema and custom reducers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Annotated, Any, Dict, List, Optional
from typing_extensions import NotRequired

from langchain.agents import AgentState
from langchain_core.messages import HumanMessage


REPLACE_SHORTLIST_KEY = "__replace__"


@dataclass(frozen=True)
class ShortlistReplace:
    """Typed replace signal for resetting the shortlist via ``add_shortlist_items``."""

    items: List[Dict[str, Any]]


def _copy_items(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [dict(item) for item in items]


def _merge_items(
    base: List[Dict[str, Any]], incoming: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Append new items and sum quantities when an item with the same id exists."""
    result: List[Dict[str, Any]] = []
    index_by_id: Dict[str, int] = {}

    for raw in base + incoming:
        item = dict(raw)
        pid = item.get("id")
        if pid is not None and pid in index_by_id:
            idx = index_by_id[pid]
            existing_item = dict(result[idx])
            existing_item["quantity"] = existing_item.get("quantity", 0) + item.get(
                "quantity", 0
            )
            # Keep latest snapshot metadata (e.g. price/name) if provided
            for key, val in item.items():
                if key != "quantity" and val is not None:
                    existing_item[key] = val
            result[idx] = existing_item
        else:
            if pid is not None:
                index_by_id[pid] = len(result)
            result.append(item)

    return result


def add_shortlist_items(
    existing: Optional[List[Dict[str, Any]]],
    new: Optional[Any],
) -> List[Dict[str, Any]]:
    """Custom LangGraph state reducer for ``shortlist``.

    Supports:
    - Initial ``None`` values for ``existing`` or ``new``.
    - Appending new shortlist entries while preserving order.
    - Summing ``quantity`` when an item with the same ``id`` is already present.
    - Replace signals: ``ShortlistReplace(items=[...])`` or
      ``{"__replace__": [...]}`` to clear and reset the shortlist.
    """
    current = _copy_items(existing) if existing else []

    if new is None:
        return current

    if isinstance(new, ShortlistReplace):
        return _merge_items([], _copy_items(new.items))

    if isinstance(new, dict):
        if REPLACE_SHORTLIST_KEY in new:
            replacement = new[REPLACE_SHORTLIST_KEY] or []
            return _merge_items([], _copy_items(list(replacement)))
        return _merge_items(current, [dict(new)])

    if isinstance(new, list):
        # Also allow a single-element list containing the replace sentinel dict
        if len(new) == 1 and isinstance(new[0], dict) and REPLACE_SHORTLIST_KEY in new[0]:
            replacement = new[0][REPLACE_SHORTLIST_KEY] or []
            return _merge_items([], _copy_items(list(replacement)))
        return _merge_items(current, _copy_items(new))

    raise TypeError(f"Unsupported shortlist update type: {type(new).__name__}")


def merge_seen_product_ids(
    existing: Optional[List[str]],
    new: Optional[List[str]],
) -> List[str]:
    """Order-preserving union reducer for product IDs surfaced to the user."""
    seen: List[str] = list(existing) if existing else []
    known = set(seen)
    if new:
        for pid in new:
            if pid and pid not in known:
                seen.append(pid)
                known.add(pid)
    return seen


def id_is_grounded(state: Optional[Dict[str, Any]], product_id: str) -> bool:
    """True if ``product_id`` came from a tool result or was typed by the user.

    Anything else is an id the model made up, even if it happens to exist.
    """
    state = state or {}
    if product_id in (state.get("seen_product_ids") or []):
        return True
    pattern = re.compile(rf"(?<![\w-]){re.escape(product_id)}(?![\w-])", re.IGNORECASE)
    return any(
        isinstance(m, HumanMessage) and pattern.search(str(m.content))
        for m in state.get("messages") or []
    )


class CatalogAgentState(AgentState):
    """State schema for the Product Catalog Research Agent."""

    selected_product: NotRequired[Optional[Dict[str, Any]]]
    shortlist: NotRequired[Annotated[Optional[List[Dict[str, Any]]], add_shortlist_items]]
    seen_product_ids: NotRequired[Annotated[Optional[List[str]], merge_seen_product_ids]]
