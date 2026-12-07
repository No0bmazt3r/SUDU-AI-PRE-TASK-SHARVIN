"""Interactive CLI for the Product Catalog Research Agent.

Streams the reply into a live panel and shows every tool call, its result, and where
the time went (model calls, tools, and inside search_products: semantic / keyword / Kev).
Rendering is Rich; input history is stdlib readline.

Commands: /help /tools /shortlist /state /raw /model /search /reset /quit
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
import warnings

from envfile import load_env  # noqa: E402

load_env()  # .env at the repo root; shell variables win

import langchain_core  # noqa: E402,F401  (installs its own warning filters; ours must come after)

warnings.filterwarnings("ignore", message=".*allowed_objects.*")  # noisy langgraph notice

try:
    import readline  # noqa: F401  (arrow-key history for input(); not on Windows)
except ImportError:
    pass

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from rich import box
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from agent.build_agent import build_catalog_agent, build_chat_model
from services.catalog_adapter import CatalogAdapter
from services.kev_client import SEARCH_MODES, KevClient

console = Console(highlight=False)

COMMANDS = [
    ("/tools", "list the agent's tools and their arguments"),
    ("/shortlist", "show the shortlist straight from agent state"),
    ("/state", "selected product and product IDs seen this conversation"),
    ("/raw", "toggle printing the exact JSON each tool returns"),
    ("/model [local|cloud]", "show or switch the chat model (conversation is kept)"),
    ("/search [hybrid|rerank|kev]", "show or switch search: hybrid, hybrid + Kev reranker, Kev alone"),
    ("/reset", "start a new conversation (fresh state)"),
    ("/quit", "exit (also: exit, quit, Ctrl-D)"),
]


# ---------------------------------------------------------------- formatting helpers


def _secs(t: float) -> str:
    return f"{t * 1000:.0f}ms" if t < 1 else f"{t:.2f}s"


def _money(value) -> str:
    return "on request" if value is None else f"{value:,.2f}"


def _args(args: dict) -> str:
    return ", ".join(f"{k}={v!r}" for k, v in args.items())


def _summarize_tool(name: str, content: str) -> tuple[str, bool, dict | None]:
    """One-line summary of a tool result, whether it was an error, and the parsed payload."""
    try:
        data = json.loads(content)
    except (TypeError, ValueError):
        return (content.splitlines()[0][:120] if content else "(empty)"), True, None  # e.g. schema error
    status = data.get("status")
    if status == "error":
        return f"{data.get('error')}: {data.get('message', '')}", True, data
    if name == "search_products":
        if status == "selected":
            p = data["selected_product"]
            return f"selected {p['id']} · {p['name']} · confidence {data['confidence']:.2f}", False, data
        if status == "needs_clarification":
            return f"needs clarification · {len(data.get('choices', []))} choices", False, data
        return "no confident match", False, data
    if name == "get_product_details":
        p = data["product"]
        return f"{p['id']} · {p['name']} · {p['currency']} {_money(p['price'])} / {p['uom']} · stock {p['stock']}", False, data
    if name == "get_shortlist":
        return f"{data.get('item_count', 0)} items · total {data.get('currency', '')} {data.get('running_total', 0):,.2f}", False, data
    return data.get("message") or str(status), False, data


def _search_breakdown(artifact) -> str:
    t = (artifact or {}).get("timings_ms") or {}
    parts = []
    if "semantic_ms" in t:
        parts.append(f"semantic {t['semantic_ms']:.0f}ms")
    if "keyword_ms" in t:
        parts.append(f"keyword {t['keyword_ms']:.0f}ms")
    parts.append(f"kev {t['kev_ms']:.0f}ms" if "kev_ms" in t else f"kev {t.get('kev', 'off')}")
    return " · ".join(parts)


def _choices_table(choices: list[dict]) -> Table:
    table = Table(box=box.SIMPLE_HEAD, padding=(0, 1), header_style="dim", show_edge=False)
    for col, kw in [("#", {"justify": "right"}), ("ID", {}), ("Code", {}), ("Product", {}),
                    ("Price", {"justify": "right"}), ("Stock", {"justify": "right"}), ("Conf.", {"justify": "right"})]:
        table.add_column(col, **kw)
    for c in choices:
        conf = c.get("confidence", 0)
        table.add_row(
            str(c.get("option", "")), c["id"], c["code"], c["name"],
            f"{_money(c['price'])} /{c['uom']}", str(c["stock"]),
            Text(f"{conf:.2f}", style="green" if conf >= 0.72 else "yellow"),
        )
    return table


def _reply_panel(text: str, *, draft: bool = False) -> Panel:
    if draft:
        return Panel(Markdown(text), title="draft · no tool called · asked again", title_align="left",
                     border_style="yellow dim", style="dim", box=box.ROUNDED)
    return Panel(Markdown(text or "…"), title="Agent", title_align="left", border_style="green", box=box.ROUNDED)


def _describe(llm) -> str:
    name = getattr(llm, "model", None) or getattr(llm, "model_name", "?")
    where = getattr(llm, "base_url", None) or getattr(llm, "openai_api_base", None) or "default"
    kind = "local" if "ollama" in type(llm).__name__.lower() else "cloud"
    return f"{kind} · {name} @ {where}"


def _search_status(kev: KevClient) -> str:
    return {
        "hybrid": "hybrid keyword + semantic",
        "rerank": f"hybrid keyword + semantic + Kev reranker ({kev.model})",
        "kev": f"Kev standalone ({kev.model})",
    }[kev.mode]


# ---------------------------------------------------------------- commands


def print_help() -> None:
    table = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    table.add_column(style="bold cyan")
    table.add_column(style="dim")
    for cmd, what in COMMANDS:
        table.add_row(Text(cmd), what)  # Text: '[local|cloud]' is not markup
    console.print(table)
    console.print("  [dim]Commands are answered locally, with no model call.[/]")


def print_tools(agent) -> None:
    table = Table(box=box.ROUNDED, header_style="bold", title="Agent tools", title_style="bold")
    table.add_column("Tool", style="bold cyan")
    table.add_column("Arguments")
    table.add_column("What it does", style="dim")
    for name, tool in agent.nodes["tools"].bound.tools_by_name.items():
        props = tool.tool_call_schema.model_json_schema().get("properties", {})
        args = ", ".join(f"{k}: {v.get('type', 'any')}" for k, v in props.items()) or "—"
        table.add_row(name, args, (tool.description or "").strip().splitlines()[0])
    console.print(table)


async def print_state(agent, config, what: str) -> None:
    values = (await agent.aget_state(config)).values
    if what == "shortlist":
        items = values.get("shortlist") or []
        if not items:
            console.print("  [dim](shortlist is empty)[/]")
            return
        total, units, unpriced = 0.0, 0, 0
        table = Table(box=box.ROUNDED, header_style="bold", show_footer=True, footer_style="bold",
                      title=f"Shortlist · {len(items)} item{'s' if len(items) != 1 else ''}", title_style="bold")
        table.add_column("Qty", justify="right", footer="")
        table.add_column("ID", style="cyan")
        table.add_column("Product", footer="Total")
        table.add_column("Unit price", justify="right")
        table.add_column("Line total", justify="right")
        for it in items:
            line = None if it.get("price") is None else it["price"] * it["quantity"]
            total += line or 0.0
            units += it["quantity"]
            unpriced += line is None
            name = Text(it["name"])
            for cav in it.get("caveats") or []:
                name.append(f"\n{cav}", style="yellow")
            table.add_row(
                f"{it['quantity']:,}", it["id"], name,
                f"{_money(it.get('price'))} /{it.get('uom', '')}",
                Text(_money(line), style="yellow" if line is None else ""),
            )
        currency = items[0].get("currency", "")
        table.columns[0].footer = f"{units:,}"
        table.columns[4].footer = f"{currency} {total:,.2f}"
        console.print(table)
        if unpriced:
            console.print(f"  [yellow]{unpriced} item(s) priced on request are not in the total.[/]")
    else:
        sel = values.get("selected_product")
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="dim")
        grid.add_column()
        grid.add_row("selected product", f"{sel['id']} · {sel['name']}" if sel else "—")
        grid.add_row("seen product IDs", ", ".join(values.get("seen_product_ids") or []) or "—")
        grid.add_row("shortlist items", str(len(values.get("shortlist") or [])))
        console.print(Panel(grid, title="State", title_align="left", border_style="dim", box=box.ROUNDED))


# ---------------------------------------------------------------- one turn


async def run_turn(agent, config, text: str, raw: bool) -> None:
    turn_start = mark = time.perf_counter()
    pending: dict[str, str] = {}  # tool_call_id -> tool name
    live: Live | None = None
    buf, stream_id = "", None
    model_calls, model_time, tool_time = 0, 0.0, 0.0
    tok_in = tok_out = 0

    def stop_live(draft: bool = False) -> None:
        nonlocal live, buf
        if live is not None:
            live.update(_reply_panel(buf, draft=draft))
            live.stop()
            if not console.is_terminal:  # piped output: Live doesn't end its last line
                console.print()
        live, buf = None, ""

    try:
        async for mode, chunk in agent.astream(
            {"messages": [HumanMessage(content=text)]},
            config=config,
            stream_mode=["updates", "messages"],
        ):
            if mode == "messages":
                msg, meta = chunk
                if meta.get("langgraph_node") == "model" and isinstance(msg, AIMessageChunk):
                    if isinstance(msg.content, str) and msg.content:
                        if live is not None and msg.id != stream_id:
                            stop_live(draft=True)  # middleware discarded it: no tool was called
                        stream_id = msg.id
                        if live is None:
                            live = Live(_reply_panel(""), console=console, refresh_per_second=15,
                                        vertical_overflow="visible")
                            live.start()
                        buf += msg.content
                        live.update(_reply_panel(buf))
                continue

            tool_results = False
            for update in chunk.values():
                for msg in (update or {}).get("messages", []) if isinstance(update, dict) else []:
                    now = time.perf_counter()
                    if isinstance(msg, AIMessage):
                        model_calls += 1
                        model_time += now - mark
                        usage = msg.usage_metadata or {}
                        tok_in += usage.get("input_tokens", 0)
                        tok_out += usage.get("output_tokens", 0)
                        streamed_reply = live is not None
                        stop_live()
                        took = f"model {_secs(now - mark)} · {usage.get('input_tokens', '?')}→{usage.get('output_tokens', '?')} tok"
                        for tc in msg.tool_calls:
                            pending[tc["id"]] = tc["name"]
                            console.print(Text.assemble(
                                ("  ⚙ ", "yellow"), (tc["name"], "bold cyan"), (f"({_args(tc['args'])})", ""),
                                (f"   {took}", "dim"),
                            ))
                        if not msg.tool_calls and not streamed_reply and msg.content:
                            console.print(_reply_panel(str(msg.content)))
                        mark = now
                    elif isinstance(msg, ToolMessage):
                        name = pending.get(msg.tool_call_id, msg.name or "tool")
                        summary, is_err, data = _summarize_tool(name, msg.content)
                        timing = f"tool {_secs(now - mark)}"
                        if name == "search_products":
                            timing += f" ({_search_breakdown(msg.artifact)})"
                        console.print(Text.assemble(
                            ("  ✗ " if is_err else "  ↳ ", "bold red" if is_err else "green"),
                            (summary, "red" if is_err else ""), (f"   {timing}", "dim"),
                        ))
                        if data and data.get("status") == "needs_clarification":
                            console.print(_choices_table(data.get("choices", [])), style="dim")
                        if raw:
                            try:
                                console.print_json(msg.content)
                            except Exception:
                                console.print(msg.content, style="dim")
                        tool_time += now - mark
                        tool_results = True
            if tool_results:  # the next model call starts now
                mark = time.perf_counter()
    finally:
        stop_live()

    total = time.perf_counter() - turn_start
    console.rule(
        f"[dim]turn {_secs(total)} · model {model_calls} call(s) {_secs(model_time)} · "
        f"tools {_secs(tool_time)} · tokens {tok_in:,}→{tok_out:,}[/]",
        style="dim", align="right",
    )


# ---------------------------------------------------------------- startup + loop


async def _warm_up(llm, kev: KevClient) -> str:
    """Load models now so the first turn's timings are real, not load time."""
    t = time.perf_counter()
    try:
        await llm.ainvoke("Reply with OK.")
        parts = [f"model {_secs(time.perf_counter() - t)}"]
    except Exception as exc:
        return f"[red]model unreachable ({type(exc).__name__}: {str(exc)[:120]})[/]"
    if kev.enabled:
        parts.append(await _warm_kev(kev))
    return " · ".join(parts)


async def _warm_kev(kev: KevClient) -> str:
    t = time.perf_counter()
    ok = await kev.ask("warm up", CatalogAdapter().all_products()[:2])
    return f"kev {_secs(time.perf_counter() - t)}" if ok is not None else f"[red]kev failed: {kev.last_error}[/]"


def _prompt() -> str:
    if not console.is_terminal or console.no_color:
        return "You › "
    # \001 \002 tell readline the colour codes take no width, so line editing stays aligned
    return "\001\033[1;36m\002You ›\001\033[0m\002 "


async def run_cli() -> None:
    t0 = time.perf_counter()
    kev = KevClient()
    saver = InMemorySaver()  # shared across model switches, so the conversation survives them
    llm = build_chat_model()
    agent = build_catalog_agent(model=llm, checkpointer=saver, kev_client=kev)
    index_time = time.perf_counter() - t0
    with console.status("[dim]warming up models…[/]"):
        warm = await _warm_up(llm, kev)

    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="dim", justify="right")
    grid.add_column()
    grid.add_row("model", _describe(llm))
    grid.add_row("search", f"{_search_status(kev)} · index ready in {_secs(index_time)}")
    grid.add_row("warm-up", warm)
    grid.add_row("tools", ", ".join(agent.nodes["tools"].bound.tools_by_name))
    console.print(Panel(grid, title="[bold]Product Catalog Research Agent[/]", title_align="left",
                        subtitle="[dim]/help for commands[/]", subtitle_align="right",
                        border_style="cyan", box=box.ROUNDED))

    config = {"configurable": {"thread_id": f"cli-{uuid.uuid4().hex[:8]}"}}
    raw = False
    while True:
        try:
            text = input(_prompt()).strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not text:
            continue
        cmd, _, arg = text.lower().partition(" ")
        arg = arg.strip()
        if cmd in {"exit", "quit", "/quit", "/exit"}:
            break
        if cmd == "/help":
            print_help()
        elif cmd == "/tools":
            print_tools(agent)
        elif cmd in {"/shortlist", "/state"}:
            await print_state(agent, config, cmd[1:])
        elif cmd == "/raw":
            raw = not raw
            console.print(f"  [dim]raw tool output {'on' if raw else 'off'}[/]")
        elif cmd == "/reset":
            config = {"configurable": {"thread_id": f"cli-{uuid.uuid4().hex[:8]}"}}
            console.print("  [dim]new conversation[/]")
        elif cmd == "/model":
            if arg not in {"local", "cloud"}:
                console.print(f"  [dim]model[/] {_describe(llm)}   [dim](/model local or /model cloud)[/]")
            else:
                try:
                    new_llm = build_chat_model(provider=arg)
                except Exception as exc:
                    console.print(f"  [red]can't switch to {arg}: {exc}[/]")
                else:
                    llm = new_llm
                    agent = build_catalog_agent(model=llm, checkpointer=saver, kev_client=kev)
                    with console.status("[dim]warming up…[/]"):
                        warm = await _warm_up(llm, KevClient(mode="hybrid"))
                    console.print(f"  [dim]model[/] {_describe(llm)} [dim]· {warm}[/]")
        elif cmd == "/search":
            if arg in SEARCH_MODES:
                kev.mode = arg
                extra = ""
                if kev.enabled:
                    with console.status("[dim]warming up Kev…[/]"):
                        extra = f" [dim]· {await _warm_kev(kev)}[/]"
                console.print(f"  [dim]search[/] {_search_status(kev)}{extra}")
            else:
                console.print(f"  [dim]search[/] {_search_status(kev)}   [dim](/search hybrid, rerank or kev)[/]")
        elif cmd.startswith("/"):
            console.print(f"  [red]unknown command {text}[/] [dim]· try /help[/]")
        else:
            try:
                await run_turn(agent, config, text, raw)
            except KeyboardInterrupt:
                console.print("  [red]turn cancelled[/]")
            except Exception as exc:  # e.g. Ollama not running / model not pulled / bad API key
                console.print(Panel(f"{type(exc).__name__}: {exc}", title="error", title_align="left",
                                    border_style="red", box=box.ROUNDED))
        console.print()


if __name__ == "__main__":
    asyncio.run(run_cli())
