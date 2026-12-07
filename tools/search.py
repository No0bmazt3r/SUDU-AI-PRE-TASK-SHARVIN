"""Async hybrid product search tool."""

from __future__ import annotations

from typing import Annotated, Any, Dict, List, Optional

from langchain.tools import InjectedToolCallId, tool
from langchain_core.messages import ToolMessage
from langgraph.prebuilt import InjectedState
from langgraph.types import Command

from services.catalog_adapter import CatalogAdapter
from services.scorer import HybridSearchEngine, ScoredProduct
from tools.guard import serialize_tool_payload


def _format_candidate(
    scored: ScoredProduct,
    adapter: CatalogAdapter,
    *,
    option_num: Optional[int] = None,
    desc_chars: int = 90,
) -> Dict[str, Any]:
    p = scored.product
    entry: Dict[str, Any] = {}
    if option_num is not None:
        entry["option"] = option_num
    entry.update(
        {
            "id": p["id"],
            "code": p["code"].strip(),
            "name": p["name"],
            "category": p["category"],
            "price": p["price"],
            "currency": p["currency"],
            "uom": p["uom"],
            "stock": p["stock"],
            "confidence": scored.confidence,
            "description": adapter.clean_description(p, max_chars=desc_chars),
        }
    )
    caveats = adapter.availability_caveats(p)
    if caveats:
        entry["caveats"] = caveats
    return entry


def build_search_tool(engine: HybridSearchEngine):
    """Create the ``search_products`` async tool bound to a shared search engine."""
    adapter = engine.adapter

    @tool
    async def search_products(
        query: str,
        category: Optional[str] = None,
        state: Annotated[Dict[str, Any], InjectedState] = None,  # type: ignore[assignment]
        tool_call_id: Annotated[str, InjectedToolCallId] = "",
    ) -> Command:
        """Search the product catalog by name, SKU code, or description.

        Combines normalized keyword matching and semantic similarity. Automatically
        selects a single high-confidence match, or returns top choices when ambiguous.
        """
        _ = state  # available via InjectedState for context if needed
        res = await engine.search(query, category=category)
        status = res["status"]
        # artifact is kept on the ToolMessage for the CLI but never sent to the model
        artifact = {"status": status, "timings_ms": res.get("timings_ms", {})}

        if status == "selected":
            top: ScoredProduct = res["selected"]
            selected_record = _format_candidate(top, adapter, desc_chars=180)
            payload = {
                "status": "selected",
                "query": query,
                "selected_product": selected_record,
                "confidence": top.confidence,
                "results": [selected_record],
                "message": (
                    f"High-confidence match selected: {selected_record['name']} "
                    f"(ID: {selected_record['id']}, code: {selected_record['code']}, "
                    f"confidence: {top.confidence:.2f})."
                ),
            }
            content = serialize_tool_payload(payload)
            return Command(
                update={
                    "selected_product": selected_record,
                    "seen_product_ids": [selected_record["id"]],
                    "messages": [ToolMessage(content=content, tool_call_id=tool_call_id, artifact=artifact)],
                }
            )

        if status == "needs_clarification":
            scored_list: List[ScoredProduct] = res["results"]
            choices = [
                _format_candidate(sp, adapter, option_num=i, desc_chars=80)
                for i, sp in enumerate(scored_list, 1)
            ]
            seen_ids = [c["id"] for c in choices]
            payload = {
                "status": "needs_clarification",
                "query": query,
                "question": (
                    "Multiple matching products were found. Which one would you like? "
                    "Reply with the option number or product ID:"
                ),
                "choices": choices,
            }
            content = serialize_tool_payload(payload)
            return Command(
                update={
                    "selected_product": None,  # previous selection no longer applies
                    "seen_product_ids": seen_ids,
                    "messages": [ToolMessage(content=content, tool_call_id=tool_call_id, artifact=artifact)],
                }
            )

        payload = {
            "status": "not_found",
            "query": query,
            "results": [],
            "message": res["message"],
            "suggested_categories": res["suggested_categories"],
        }
        content = serialize_tool_payload(payload)
        return Command(
            update={
                "selected_product": None,
                "messages": [ToolMessage(content=content, tool_call_id=tool_call_id, artifact=artifact)],
            }
        )

    return search_products
