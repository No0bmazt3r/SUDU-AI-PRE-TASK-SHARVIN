"""Unit and agent-wiring tests for tools, 2,000-char guard, and middleware."""

from __future__ import annotations

import asyncio
import json
from typing import Any, List, Optional

import pytest
from pydantic import ValidationError

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent.build_agent import build_catalog_agent
from agent.prompts import CLARIFICATION_ADDENDUM
from services.catalog_adapter import CatalogAdapter
from services.kev_client import KEV_TOP_K, KevClient
from services.scorer import HybridSearchEngine, ScoringConfig
from state.agent_state import id_is_grounded
from tools.details import build_details_tool
from tools.guard import MAX_TOOL_OUTPUT_CHARS, enforce_char_limit
from tools.search import build_search_tool
from tools.shortlist import build_shortlist_tools


def test_guard_enforces_2000_char_limit():
    big = {
        "status": "ok",
        "product": {
            "id": "P-0061",
            "name": "Gate Valve 50mm",
            "description": "X" * 4000,
        },
    }
    bounded = enforce_char_limit(big)
    assert bounded.get("truncated") is True
    assert len(json.dumps(bounded)) <= MAX_TOOL_OUTPUT_CHARS


def test_details_tool_handles_long_row_and_not_found():
    adapter = CatalogAdapter()
    details_tool = build_details_tool(adapter)

    cmd = details_tool.func(product_id="P-0061", state={"seen_product_ids": ["P-0061"]}, tool_call_id="tc-1")
    msg = cmd.update["messages"][0]
    assert len(msg.content) <= MAX_TOOL_OUTPUT_CHARS
    parsed = json.loads(msg.content)
    assert parsed["status"] == "ok"
    assert parsed["product"]["id"] == "P-0061"

    err = details_tool.func(product_id="P-9999", state={}, tool_call_id="tc-2")
    assert err["status"] == "error"
    assert err["error"] == "product_not_found"

    # Real id the model made up (never searched, never typed by the user) is refused
    made_up = details_tool.func(product_id="P-0002", state={"messages": []}, tool_call_id="tc-3")
    assert made_up["error"] == "unverified_product_id"

    # Same id typed by the user is fine
    typed = details_tool.func(
        product_id="P-0002",
        state={"messages": [HumanMessage(content="details for p-0002 please")]},
        tool_call_id="tc-4",
    )
    assert json.loads(typed.update["messages"][0].content)["product"]["id"] == "P-0002"

    # A product code the user typed resolves to its product (models pass codes as ids)
    by_code = details_tool.func(
        product_id="CBL-PVC-25", state={"messages": [HumanMessage(content="CBL-PVC-25")]}, tool_call_id="tc-5"
    )
    assert json.loads(by_code.update["messages"][0].content)["product"]["id"] == "P-0011"
    # ...but not a code two products share once normalized
    clash = details_tool.func(
        product_id="sw-2g-13a", state={"messages": [HumanMessage(content="sw-2g-13a")]}, tool_call_id="tc-6"
    )
    assert clash["error"] == "product_not_found"


def test_id_is_grounded():
    assert id_is_grounded({"seen_product_ids": ["P-0001"]}, "P-0001")
    assert id_is_grounded({"messages": [HumanMessage(content="add 3 of P-0053")]}, "P-0053")
    assert not id_is_grounded({"messages": [HumanMessage(content="add 3 of P-00531")]}, "P-0053")
    assert not id_is_grounded({"messages": [AIMessage(content="maybe P-0053?")]}, "P-0053")
    assert not id_is_grounded(None, "P-0053")


def test_shortlist_tools_validation_merge_replace_and_null_price():
    adapter = CatalogAdapter()
    add_tool, get_tool = build_shortlist_tools(adapter)

    # Reject invented ID
    inv = add_tool.func(
        product_id="P-9999",
        quantity=1,
        state={"seen_product_ids": ["P-0001"]},
        tool_call_id="tc-1",
    )
    assert inv["status"] == "error"
    assert inv["error"] == "product_not_found"

    # Reject real ID never seen in conversation
    unseen = add_tool.func(
        product_id="P-0002",
        quantity=1,
        state={"seen_product_ids": ["P-0001"]},
        tool_call_id="tc-2",
    )
    assert unseen["status"] == "error"
    assert unseen["error"] == "unverified_product_id"

    # Reject invalid quantities
    for bad_qty in (0, -3, 1.5, True, 999999):
        err = add_tool.func(
            product_id="P-0001",
            quantity=bad_qty,
            state={"seen_product_ids": ["P-0001"]},
            tool_call_id="tc-qty",
        )
        assert err["status"] == "error"
        assert err["error"] == "invalid_quantity"

    # Valid add
    cmd_add = add_tool.func(
        product_id="P-0001",
        quantity=2,
        state={"seen_product_ids": ["P-0001", "P-0053"], "messages": [HumanMessage(content="add 2 of those")]},
        tool_call_id="tc-3",
    )
    assert cmd_add.update["shortlist"][0]["price"] == 1.85

    # Quantity the user never stated is refused, so the model has to ask
    made_up_qty = add_tool.func(
        product_id="P-0001",
        quantity=1,
        state={"seen_product_ids": ["P-0001"], "messages": [HumanMessage(content="add P-0001 to my shortlist")]},
        tool_call_id="tc-q",
    )
    assert made_up_qty["error"] == "quantity_not_given"

    # Null-price safety in get_shortlist
    shortlist_state = [
        {"id": "P-0001", "code": "FST-HB-M12X50", "name": "Hex Bolt M12 x 50mm", "price": 1.85, "currency": "MYR", "uom": "PCS", "quantity": 2},
        {"id": "P-0053", "code": "SFT-BOT-S7", "name": "Safety Boots Size 7", "price": None, "currency": "MYR", "uom": "PRS", "quantity": 1},
    ]
    summary = get_tool.func(state={"shortlist": shortlist_state})
    assert summary["status"] == "ok"
    assert summary["running_total"] == 3.7
    assert summary["total_quantity"] == 3
    assert len(summary["unpriced_items"]) == 1

    # Replace flag emits sentinel
    cmd_rep = add_tool.func(
        product_id="P-0053",
        quantity=1,
        replace=True,
        state={"seen_product_ids": ["P-0053"], "messages": [HumanMessage(content="replace my list with one pair")]},
        tool_call_id="tc-4",
    )
    assert "__replace__" in cmd_rep.update["shortlist"]


def test_quantity_through_real_tool_schema():
    """The agent calls tools through their pydantic schema, not .func, so test that path."""
    add_tool, _ = build_shortlist_tools(CatalogAdapter())

    def call(qty):
        return add_tool.invoke(
            {
                "type": "tool_call",
                "id": "tc",
                "name": "add_to_shortlist",
                "args": {"product_id": "P-0001", "quantity": qty, "state": {"seen_product_ids": ["P-0001"]}},
            }
        )

    for bad in (0, -3):
        assert json.loads(call(bad).content)["error"] == "invalid_quantity"
    with pytest.raises(ValidationError):  # quantity is required: no silent default of 1
        add_tool.invoke({"type": "tool_call", "id": "tc", "name": "add_to_shortlist",
                         "args": {"product_id": "P-0001", "state": {"seen_product_ids": ["P-0001"]}}})
    with pytest.raises(ValidationError):  # ToolNode turns this into an error message for the model
        call(1.5)


def test_big_shortlist_fits_cap_as_actually_sent():
    """ToolNode serializes dict results with json.dumps(ensure_ascii=False); measure exactly that."""
    adapter = CatalogAdapter()
    _, get_tool = build_shortlist_tools(adapter)
    items = [
        {**{k: p[k] for k in ("id", "name", "price", "currency", "uom")}, "code": p["code"].strip(), "quantity": 2}
        for p in adapter.all_products()[:20]
    ]
    out = get_tool.func(state={"shortlist": items})
    assert len(json.dumps(out, ensure_ascii=False)) <= MAX_TOOL_OUTPUT_CHARS
    assert out["item_count"] == 20  # count stays honest even if the item list is trimmed


def test_kev_payload_matches_system_one_protocol():
    rows = CatalogAdapter().all_products()
    payload = KevClient.build_payload("kev:0.8b-q8_0", "elcb", rows)
    q = payload["questions"]["match"]
    assert q["type"] == "choice"
    assert list(q["criteria"])[:2] == ["P-0001", "P-0002"]  # ids, not names (names collide)
    assert "none" in q["criteria"]
    assert len(q["criteria"]) == KEV_TOP_K + 1


def test_async_search_tool_selected_and_clarification():
    engine = HybridSearchEngine(config=ScoringConfig(w_kw=0.35, w_sem=0.65))
    search_tool = build_search_tool(engine)

    # Exact SKU -> auto-select
    cmd_sel = asyncio.run(
        search_tool.coroutine(query="FST-HB-M12X50", state={}, tool_call_id="tc-s1")
    )
    assert cmd_sel.update["selected_product"]["id"] == "P-0001"
    assert "P-0001" in cmd_sel.update["seen_product_ids"]
    msg_sel = json.loads(cmd_sel.update["messages"][0].content)
    assert msg_sel["status"] == "selected"

    # Ambiguous query -> needs_clarification + records all surfaced IDs
    cmd_clar = asyncio.run(
        search_tool.coroutine(query="Cable Gland PG16", state={}, tool_call_id="tc-s2")
    )
    msg_clar = json.loads(cmd_clar.update["messages"][0].content)
    assert msg_clar["status"] == "needs_clarification"
    assert len(msg_clar["choices"]) >= 2
    assert len(cmd_clar.update["seen_product_ids"]) == len(msg_clar["choices"])
    assert len(cmd_clar.update["messages"][0].content) <= MAX_TOOL_OUTPUT_CHARS


class _RecordingFakeChatModel(BaseChatModel):
    """Minimal scripted chat model that records system prompts seen by middleware."""

    recorded_system_prompts: List[str] = []
    step: int = 0

    @property
    def _llm_type(self) -> str:
        return "recording-fake"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "_RecordingFakeChatModel":
        return self

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        sys_msgs = [m.content for m in messages if isinstance(m, SystemMessage)]
        if sys_msgs:
            self.recorded_system_prompts.append(str(sys_msgs[0]))

        # First call -> call search_products; second call -> answer after tool output
        if not any(isinstance(m, ToolMessage) for m in messages):
            ai = AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call_1",
                        "name": "search_products",
                        "args": {"query": "Cable Gland PG16"},
                    }
                ],
            )
        else:
            ai = AIMessage(content="Please pick option 1 (P-0017) or option 2 (P-0018).")
        return ChatResult(generations=[ChatGeneration(message=ai)])


def test_create_agent_and_clarification_middleware():
    fake = _RecordingFakeChatModel()
    agent = build_catalog_agent(model=fake, use_checkpointer=False)
    out = asyncio.run(
        agent.ainvoke({"messages": [HumanMessage(content="I need a Cable Gland PG16")]})
    )
    assert len(fake.recorded_system_prompts) == 2
    assert "[ACTIVE CLARIFICATION TURN]" not in fake.recorded_system_prompts[0]
    assert CLARIFICATION_ADDENDUM.strip() in fake.recorded_system_prompts[1]
    assert len(out.get("seen_product_ids", [])) >= 2


class _LazyFakeChatModel(_RecordingFakeChatModel):
    """Answers in plain text unless the middleware's reminder is the last message."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        last = messages[-1]
        if isinstance(last, HumanMessage) and str(last.content).startswith("[app reminder"):
            ai = AIMessage(content="", tool_calls=[{"id": "call_r", "name": "get_shortlist", "args": {}}])
        elif isinstance(last, ToolMessage):
            ai = AIMessage(content="Your shortlist is empty.")
        else:
            ai = AIMessage(content="Your shortlist is empty.")  # made up, no tool called
        return ChatResult(generations=[ChatGeneration(message=ai)])


def test_middleware_retries_when_model_skips_tools():
    agent = build_catalog_agent(model=_LazyFakeChatModel(), use_checkpointer=False)
    out = asyncio.run(agent.ainvoke({"messages": [HumanMessage(content="show my shortlist")]}))
    assert any(isinstance(m, ToolMessage) for m in out["messages"])  # the tool really ran
    assert not any(str(m.content).startswith("[app reminder") for m in out["messages"])  # nudge not saved


def test_chat_model_provider_switch(monkeypatch):
    from agent.build_agent import DEFAULT_CLOUD_BASE_URL, build_chat_model

    for var in ("CLOUD_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    assert type(build_chat_model(provider="local")).__name__ == "ChatOllama"
    with pytest.raises(RuntimeError):
        build_chat_model(provider="cloud")  # no key -> clear error, not a crash mid-turn
    with pytest.raises(ValueError):
        build_chat_model(provider="gpu-cluster")
    monkeypatch.setenv("CLOUD_API_KEY", "test-key")
    cloud = build_chat_model(provider="cloud")  # constructing it makes no network call
    assert type(cloud).__name__ == "ChatOpenAI"
    assert cloud.openai_api_base == DEFAULT_CLOUD_BASE_URL


def test_envfile_loader(tmp_path, monkeypatch):
    from envfile import load_env

    f = tmp_path / ".env"
    f.write_text(
        "# comment\nexport SEARCH_MODE=kev\nCLOUD_MODEL=\nAGENT_MODEL='qwen-x'  # trailing\nAGENT_BASE_URL=http://shell-should-win\n"
    )
    for k in ("SEARCH_MODE", "CLOUD_MODEL", "AGENT_MODEL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("AGENT_BASE_URL", "http://from-shell")
    load_env(f)
    import os

    assert os.environ["SEARCH_MODE"] == "kev"
    assert os.environ["AGENT_MODEL"] == "qwen-x"
    assert "CLOUD_MODEL" not in os.environ  # blank -> code default
    assert os.environ["AGENT_BASE_URL"] == "http://from-shell"


def test_quantity_is_grounded():
    from state.agent_state import quantity_is_grounded

    def said(text):
        return {"messages": [HumanMessage(content="earlier: add 7"), AIMessage(content="ok"), HumanMessage(content=text)]}

    assert quantity_is_grounded(said("3 of each"), 3)
    assert quantity_is_grounded(said("add five of P-0004"), 5)
    assert quantity_is_grounded(said("a dozen please"), 12)
    assert quantity_is_grounded(said("add a hex nut"), 1)
    assert quantity_is_grounded(said("5"), 5)  # answering "how many?"
    assert not quantity_is_grounded(said("add P-0001"), 1)  # digits inside an ID don't count
    assert not quantity_is_grounded(said("add the M12 bolt"), 12)  # nor inside a spec
    assert not quantity_is_grounded(said("add them"), 7)  # only the latest message counts
    assert not quantity_is_grounded(said("add 2.5"), 2)
    assert not quantity_is_grounded({}, 1)

    # "yes" to an agent question that offered the quantity
    offer = AIMessage(content="It's 1.40 MYR, stock 610. Would you like to add 6 of these to your shortlist?")
    def answered(text):
        return {"messages": [HumanMessage(content="I need 6 bolts"), offer, HumanMessage(content=text)]}

    assert quantity_is_grounded(answered("yes"), 6)
    assert quantity_is_grounded(answered("ok please"), 6)
    assert not quantity_is_grounded(answered("yes"), 610)  # stock, not in the question
    assert not quantity_is_grounded(answered("no thanks"), 6)


class _ParallelDetailsFake(_RecordingFakeChatModel):
    """Calls get_product_details for two products in one step, like "5 and 3"."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if isinstance(messages[-1], HumanMessage):
            ai = AIMessage(content="", tool_calls=[
                {"id": "c1", "name": "get_product_details", "args": {"product_id": "P-0004"}},
                {"id": "c2", "name": "get_product_details", "args": {"product_id": "P-0009"}},
            ])
        else:
            ai = AIMessage(content="Here are both.")
        return ChatResult(generations=[ChatGeneration(message=ai)])


def test_parallel_details_calls_do_not_crash():
    agent = build_catalog_agent(model=_ParallelDetailsFake(), use_checkpointer=False)
    out = asyncio.run(agent.ainvoke({"messages": [HumanMessage(content="details for P-0004 and P-0009")]}))
    assert out["selected_product"]["id"] in {"P-0004", "P-0009"}
    assert sum(isinstance(m, ToolMessage) for m in out["messages"]) == 2


def test_kev_standalone_search_decides_and_falls_back():
    class FakeKev(KevClient):
        probs: Optional[dict] = None

        async def pick(self, query, products):
            return self.probs

    kev = FakeKev(mode="kev")
    engine = HybridSearchEngine(kev_client=kev)

    def status(probs, q="hex bolt"):
        kev.probs = probs
        return asyncio.run(engine.search(q))

    assert status({"P-0001": 0.6, "P-0002": 0.1, "none": 0.1})["status"] == "selected"
    assert status({"P-0001": 0.2, "P-0002": 0.15, "none": 0.1})["status"] == "needs_clarification"
    # same-name twins are never auto-selected
    assert status({"P-0017": 0.6, "P-0018": 0.1, "none": 0.1}, "cable gland pg16")["status"] == "needs_clarification"
    assert status({"P-0001": 0.01, "none": 0.9})["status"] == "not_found"
    # Kev down -> hybrid search runs instead
    res = status(None, "hex bolt m12 x 50mm")
    assert res["timings_ms"]["kev"].startswith("failed, fell back")
    assert res["selected"].product["id"] == "P-0001"
