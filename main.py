"""Interactive CLI for the Product Catalog Research Agent.

Streams the reply token by token and shows every tool call, its result, and where
the time went (model calls, tools, and inside search_products: semantic / keyword / Kev).

Commands: /help /tools /shortlist /state /raw /reset /quit
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import time
import uuid
import warnings

import langchain_core  # noqa: E402,F401  (installs its own warning filters; ours must come after)

warnings.filterwarnings("ignore", message=".*allowed_objects.*")  # noisy langgraph notice

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

from agent.build_agent import build_catalog_agent, build_chat_model
from services.catalog_adapter import CatalogAdapter
from services.kev_client import KevClient

_COLOR = sys.stdout.isatty() and not os.getenv("NO_COLOR")


def _c(code: str, text: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _COLOR else text


dim = lambda s: _c("2", s)  # noqa: E731
bold = lambda s: _c("1", s)  # noqa: E731
cyan = lambda s: _c("36", s)  # noqa: E731
green = lambda s: _c("32", s)  # noqa: E731
yellow = lambda s: _c("33", s)  # noqa: E731
red = lambda s: _c("31", s)  # noqa: E731

HELP = """Commands (answered locally, no model call):
  /tools      list the agent's tools and their arguments
  /shortlist  print the shortlist straight from agent state
  /state      print selected product and product ids seen this conversation
  /raw        toggle printing the full JSON each tool returns
  /reset      start a new conversation (fresh state)
  /quit       exit (also: exit, quit, Ctrl-D)"""


def _secs(t: float) -> str:
    return f"{t * 1000:.0f}ms" if t < 1 else f"{t:.2f}s"


def _args(args: dict) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in args.items())


def _summarize_tool(name: str, content: str) -> tuple[str, bool]:
    """One-line human summary of a tool result, plus whether it was an error."""
    try:
        data = json.loads(content)
    except (TypeError, ValueError):
        return content.splitlines()[0][:100] if content else "(empty)", True  # e.g. arg validation error
    status = data.get("status")
    if status == "error":
        return f"{data.get('error')}: {data.get('message', '')}", True
    if name == "search_products":
        if status == "selected":
            p = data["selected_product"]
            return f"selected {p['id']} {p['name']} (confidence {data['confidence']:.2f})", False
        if status == "needs_clarification":
            return f"needs_clarification, {len(data.get('choices', []))} choices", False
        return "not_found", False
    if name == "get_product_details":
        p = data["product"]
        return f"{p['id']} {p['name']}, {p['currency']} {p['price']} / {p['uom']}, stock {p['stock']}", False
    if name == "get_shortlist":
        return f"{data.get('item_count', 0)} items, total {data.get('currency', '')} {data.get('running_total', 0):.2f}", False
    return data.get("message") or str(status), False


def _search_breakdown(artifact) -> str:
    t = (artifact or {}).get("timings_ms") or {}
    parts = []
    if "semantic_ms" in t:
        parts.append(f"semantic {t['semantic_ms']:.0f}ms")
    if "keyword_ms" in t:
        parts.append(f"keyword {t['keyword_ms']:.0f}ms")
    parts.append(f"kev {t['kev_ms']:.0f}ms" if "kev_ms" in t else f"kev {t.get('kev', 'off')}")
    return " · ".join(parts)


def print_tools(agent) -> None:
    for name, tool in agent.nodes["tools"].bound.tools_by_name.items():
        props = tool.tool_call_schema.model_json_schema().get("properties", {})
        sig = ", ".join(f"{k}: {v.get('type', 'any')}" for k, v in props.items())
        doc = (tool.description or "").strip().splitlines()[0]
        print(f"  {cyan(name)}({sig})\n      {dim(doc)}")


async def print_state(agent, config, what: str) -> None:
    values = (await agent.aget_state(config)).values
    if what == "shortlist":
        items = values.get("shortlist") or []
        if not items:
            print(dim("  (shortlist is empty)"))
            return
        total = 0.0
        for it in items:
            line = None if it.get("price") is None else it["price"] * it["quantity"]
            total += line or 0.0
            price = "price on request" if line is None else f"{it['currency']} {line:.2f}"
            print(f"  {it['quantity']:>5} x {it['id']:8} {it['name'][:40]:40} {price}")
        print(bold(f"  total {total:.2f} (excludes unpriced items)"))
    else:
        sel = values.get("selected_product")
        print(f"  selected_product: {sel['id'] + ' ' + sel['name'] if sel else None}")
        print(f"  seen_product_ids: {values.get('seen_product_ids') or []}")


async def run_turn(agent, config, text: str, raw: bool) -> None:
    turn_start = mark = time.perf_counter()
    pending: dict[str, str] = {}  # tool_call_id -> tool name
    streamed = False
    stream_id = None  # id of the model call currently streaming
    model_calls, model_time, tool_time = 0, 0.0, 0.0
    tok_in = tok_out = 0

    async for mode, chunk in agent.astream(
        {"messages": [HumanMessage(content=text)]},
        config=config,
        stream_mode=["updates", "messages"],
    ):
        if mode == "messages":
            msg, meta = chunk
            if meta.get("langgraph_node") == "model" and isinstance(msg, AIMessageChunk):
                if isinstance(msg.content, str) and msg.content:
                    if streamed and msg.id != stream_id:
                        # middleware threw that draft away: it answered without calling a tool
                        print("\n" + yellow("  ↻ draft above skipped the tools; model asked again"))
                        streamed = False
                    stream_id = msg.id
                    if not streamed:
                        print(bold(green("Agent › ")), end="")
                        streamed = True
                    print(msg.content, end="", flush=True)
            continue

        tool_results = False
        for node, update in chunk.items():
            for msg in (update or {}).get("messages", []) if isinstance(update, dict) else []:
                now = time.perf_counter()
                if isinstance(msg, AIMessage):
                    model_calls += 1
                    model_time += now - mark
                    usage = msg.usage_metadata or {}
                    tok_in += usage.get("input_tokens", 0)
                    tok_out += usage.get("output_tokens", 0)
                    took = dim(f"model {_secs(now - mark)} · {usage.get('input_tokens', '?')}→{usage.get('output_tokens', '?')} tok")
                    if streamed:
                        print()
                    for tc in msg.tool_calls:
                        pending[tc["id"]] = tc["name"]
                        print(f"  {yellow('⚙')} {cyan(tc['name'])}({_args(tc['args'])})  {took}")
                    if not msg.tool_calls and not streamed and msg.content:
                        print(bold(green("Agent › ")) + str(msg.content))
                    mark = now
                elif isinstance(msg, ToolMessage):
                    name = pending.get(msg.tool_call_id, msg.name or "tool")
                    summary, is_err = _summarize_tool(name, msg.content)
                    timing = f"tool {_secs(now - mark)}"
                    if name == "search_products":
                        timing += f" ({_search_breakdown(msg.artifact)})"
                    arrow = red("  ✗") if is_err else green("  ↳")
                    print(f"{arrow} {summary}  {dim(timing)}")
                    if raw:
                        print(dim(f"     {msg.content}"))
                    tool_time += now - mark
                    tool_results = True
        if tool_results:  # next model call starts now and streams a fresh reply
            mark = time.perf_counter()
            streamed = False

    total = time.perf_counter() - turn_start
    print(dim(
        f"  ─ turn {_secs(total)} · model {model_calls} call(s) {_secs(model_time)} · "
        f"tools {_secs(tool_time)} · tokens {tok_in}→{tok_out}"
    ))


async def _warm_up(llm, kev: KevClient) -> str:
    """Load models into VRAM now so the first turn's timings are real, not load time."""
    t = time.perf_counter()
    try:
        await llm.ainvoke("Reply with OK.")
        parts = [f"model {_secs(time.perf_counter() - t)}"]
    except Exception as exc:
        return red(f"model unreachable ({type(exc).__name__}): is `ollama serve` running and the model pulled?")
    if kev.enabled:
        t = time.perf_counter()
        ok = await kev.rerank_candidates("warm up", CatalogAdapter().all_products()[:2])
        parts.append(f"kev {_secs(time.perf_counter() - t)}" if ok is not None else red(f"kev failed: {kev.last_error}"))
    return "warm-up " + " · ".join(parts)


async def run_cli() -> None:
    t0 = time.perf_counter()
    llm = build_chat_model()
    agent = build_catalog_agent(model=llm)
    kev = KevClient()
    print(bold("Product Catalog Research Agent"))
    print(dim(f"  model  {llm.model} @ {getattr(llm, 'base_url', None) or 'default'}"))
    print(dim(f"  search hybrid keyword + semantic · kev {'on (' + kev.model + ')' if kev.enabled else 'off'} · index ready in {_secs(time.perf_counter() - t0)}"))
    print(dim("  " + await _warm_up(llm, kev)))
    print(dim("  tools  " + ", ".join(agent.nodes["tools"].bound.tools_by_name)))
    print(dim("  /help for commands\n"))

    config = {"configurable": {"thread_id": f"cli-{uuid.uuid4().hex[:8]}"}}
    raw = False
    while True:
        try:
            text = input(bold("You › ")).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        cmd = text.lower()
        if cmd in {"exit", "quit", "/quit", "/exit"}:
            break
        if cmd == "/help":
            print(HELP)
        elif cmd == "/tools":
            print_tools(agent)
        elif cmd in {"/shortlist", "/state"}:
            await print_state(agent, config, cmd[1:])
        elif cmd == "/raw":
            raw = not raw
            print(dim(f"  raw tool output {'on' if raw else 'off'}"))
        elif cmd == "/reset":
            config = {"configurable": {"thread_id": f"cli-{uuid.uuid4().hex[:8]}"}}
            print(dim("  new conversation"))
        elif cmd.startswith("/"):
            print(red(f"  unknown command {text}; try /help"))
        else:
            try:
                await run_turn(agent, config, text, raw)
            except KeyboardInterrupt:
                print(red("\n  turn cancelled"))
            except Exception as exc:  # e.g. Ollama not running / model not pulled
                print(red(f"\n  error: {type(exc).__name__}: {exc}"))
        print()


if __name__ == "__main__":
    asyncio.run(run_cli())
