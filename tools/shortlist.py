"""Shortlist management tools (add_to_shortlist and get_shortlist)."""

from __future__ import annotations

from typing import Annotated, Any, Dict, List

from langchain.tools import InjectedToolCallId, tool
from langchain_core.messages import ToolMessage
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from catalog import ProductNotFound
from services.catalog_adapter import CatalogAdapter
from state.agent_state import REPLACE_SHORTLIST_KEY, id_is_grounded, quantity_is_grounded
from tools.guard import enforce_char_limit, serialize_tool_payload

MAX_QUANTITY_PER_CALL = 100_000


def _validate_quantity(quantity: Any) -> tuple[bool, int | str]:
    """Validate integer quantity >= 1 (rejects booleans, floats, zero, negatives)."""
    if isinstance(quantity, bool) or not isinstance(quantity, int):
        return False, f"Quantity must be a whole integer >= 1, got {quantity!r}."
    if quantity < 1:
        return False, f"Quantity must be at least 1, got {quantity}."
    if quantity > MAX_QUANTITY_PER_CALL:
        return False, f"Quantity {quantity} exceeds maximum allowed per request ({MAX_QUANTITY_PER_CALL})."
    return True, quantity


def build_shortlist_tools(adapter: CatalogAdapter):
    """Create ``add_to_shortlist`` and ``get_shortlist`` tools."""

    @tool
    def add_to_shortlist(
        product_id: str,
        quantity: int,  # required: no default, so the model can't silently use 1
        replace: bool = False,
        state: Annotated[Dict[str, Any], InjectedState] = None,  # type: ignore[assignment]
        tool_call_id: Annotated[str, InjectedToolCallId] = "",
    ) -> Command | Dict[str, Any]:
        """Add a product to the shortlist (merging duplicate IDs and summing quantities).

        Only call this when the user asked to add. ``quantity`` is the number the user gave;
        if they gave none, ask them how many instead of calling this tool.
        Set ``replace=True`` to clear the existing shortlist and start fresh with this item.
        """
        pid = (product_id or "").strip()
        ok_qty, qty_or_err = _validate_quantity(quantity)
        if not ok_qty:
            return enforce_char_limit(
                {
                    "status": "error",
                    "error": "invalid_quantity",
                    "product_id": pid,
                    "message": str(qty_or_err),
                }
            )

        try:
            row = adapter.get_product(pid)
        except ProductNotFound:
            return enforce_char_limit(
                {
                    "status": "error",
                    "error": "product_not_found",
                    "product_id": pid,
                    "message": (
                        f"Product ID '{pid}' does not exist in the catalog. "
                        "Use search_products to find a valid product first."
                    ),
                }
            )
        if not id_is_grounded(state, pid):
            return enforce_char_limit(
                {
                    "status": "error",
                    "error": "unverified_product_id",
                    "product_id": pid,
                    "message": (
                        f"Product ID '{pid}' was not returned by a search and was not given by the user. "
                        "Use search_products to find the product."
                    ),
                }
            )

        if not quantity_is_grounded(state, qty_or_err):
            return enforce_char_limit(
                {
                    "status": "error",
                    "error": "quantity_not_given",
                    "product_id": pid,
                    "message": (
                        f"The user did not say how many of {row['name']} ({pid}) they want. "
                        "Ask the user how many, then call add_to_shortlist with that number."
                    ),
                }
            )

        caveats = adapter.availability_caveats(row)
        entry: Dict[str, Any] = {
            "id": row["id"],
            "code": row["code"].strip(),
            "name": row["name"],
            "category": row["category"],
            "price": row["price"],
            "currency": row["currency"],
            "uom": row["uom"],
            "stock": row["stock"],
            "quantity": qty_or_err,
        }
        if caveats:
            entry["caveats"] = caveats

        shortlist_update: Any = (
            {REPLACE_SHORTLIST_KEY: [entry]} if replace else [entry]
        )
        payload = {
            "status": "ok",
            "action": "replaced" if replace else "added",
            "item": entry,
            "message": (
                f"{'Replaced shortlist with' if replace else 'Added'} "
                f"{qty_or_err} x {row['name']} ({row['id']})."
            ),
        }
        content = serialize_tool_payload(payload)
        return Command(
            update={
                "shortlist": shortlist_update,
                "messages": [ToolMessage(content=content, tool_call_id=tool_call_id)],
            }
        )

    @tool
    def get_shortlist(
        state: Annotated[Dict[str, Any], InjectedState] = None,  # type: ignore[assignment]
    ) -> Dict[str, Any]:
        """Show the current shortlist with quantities and a null-safe running total.

        Reads directly from agent state, never querying the product catalog.
        """
        items: List[Dict[str, Any]] = list((state or {}).get("shortlist") or [])
        if not items:
            return enforce_char_limit(
                {
                    "status": "empty",
                    "items": [],
                    "item_count": 0,
                    "total_quantity": 0,
                    "running_total": 0.0,
                    "currency": "MYR",
                    "message": "Your shortlist is currently empty.",
                }
            )

        running_total = 0.0
        total_quantity = 0
        unpriced_items: List[str] = []
        currencies = set()
        formatted_items: List[Dict[str, Any]] = []

        for raw in items:
            qty = int(raw.get("quantity", 0))
            price = raw.get("price")
            currency = raw.get("currency", "MYR")
            currencies.add(currency)
            total_quantity += qty

            line_total = None
            if price is not None:
                line_total = round(float(price) * qty, 2)
                running_total += line_total
            else:
                unpriced_items.append(f"{raw.get('id')} ({raw.get('name')})")

            entry = {
                "id": raw.get("id"),
                "code": raw.get("code"),
                "name": raw.get("name"),
                "price": price,
                "currency": currency,
                "uom": raw.get("uom"),
                "quantity": qty,
                "line_total": line_total,
            }
            if raw.get("caveats"):
                entry["caveats"] = raw["caveats"]
            formatted_items.append(entry)

        result: Dict[str, Any] = {
            "status": "ok",
            "items": formatted_items,
            "item_count": len(formatted_items),
            "total_quantity": total_quantity,
            "running_total": round(running_total, 2),
            "currency": next(iter(currencies)) if len(currencies) == 1 else "MIXED",
        }
        if unpriced_items:
            result["unpriced_items"] = unpriced_items
            result["note"] = (
                "Running total excludes items whose price is currently null (price on request)."
            )
        return enforce_char_limit(result)

    return add_to_shortlist, get_shortlist
