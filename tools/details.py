"""Product detail lookup tool."""

from __future__ import annotations

from typing import Annotated, Any, Dict

from langchain.tools import InjectedToolCallId, tool
from langchain_core.messages import ToolMessage
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from catalog import ProductNotFound
from services.catalog_adapter import CatalogAdapter
from services.normalize import normalize_code
from state.agent_state import id_is_grounded
from tools.guard import enforce_char_limit, serialize_tool_payload


def build_details_tool(adapter: CatalogAdapter):
    """Create the ``get_product_details`` tool bound to ``CatalogAdapter``."""

    @tool
    def get_product_details(
        product_id: str,
        state: Annotated[Dict[str, Any], InjectedState] = None,  # type: ignore[assignment]
        tool_call_id: Annotated[str, InjectedToolCallId] = "",
    ) -> Command | Dict[str, Any]:
        """Get full details (price, stock, description, caveats) for one product ID or product code."""
        given = pid = (product_id or "").strip()
        try:
            row = adapter.get_product(pid)
        except ProductNotFound:
            # Models often pass the code ("CBL-PVC-25") as the id. Resolve it only when exactly one
            # product has that code: P-0030/P-0031 differ only by case, P-0023/P-0024 by a dash.
            by_code = [p for p in adapter.all_products() if normalize_code(p["code"]) == normalize_code(pid)]
            row = by_code[0] if len(by_code) == 1 else None
        if row is None:
            return enforce_char_limit(
                {
                    "status": "error",
                    "error": "product_not_found",
                    "product_id": pid,
                    "message": (
                        f"Product ID '{pid}' was not found in the catalog. "
                        "Use search_products to find a valid product ID."
                    ),
                }
            )

        pid = row["id"]
        if not (id_is_grounded(state, pid) or id_is_grounded(state, given)):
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

        caveats = adapter.availability_caveats(row)
        record: Dict[str, Any] = {
            "id": row["id"],
            "code": row["code"].strip(),
            "name": row["name"],
            "category": row["category"],
            "price": row["price"],
            "currency": row["currency"],
            "uom": row["uom"],
            "stock": row["stock"],
            "description": adapter.clean_description(row, max_chars=900),
        }
        if caveats:
            record["caveats"] = caveats

        payload = {
            "status": "ok",
            "product": record,
        }
        content = serialize_tool_payload(payload)
        return Command(
            update={
                "selected_product": record,
                "seen_product_ids": [record["id"]],
                "messages": [ToolMessage(content=content, tool_call_id=tool_call_id)],
            }
        )

    return get_product_details
