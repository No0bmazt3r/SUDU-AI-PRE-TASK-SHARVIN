"""Run the three required demo flows against the compiled agent and save transcripts.

Usage:
    .venv/bin/python demo/run_demos.py
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envfile import load_env  # noqa: E402

load_env()

from agent.build_agent import build_catalog_agent, build_chat_model


async def run_scenario(
    agent,
    title: str,
    thread_id: str,
    turns: List[str],
) -> Tuple[str, bool]:
    lines: List[str] = [f"## {title}", ""]
    config = {"configurable": {"thread_id": thread_id}}
    prev_msg_count = 0
    ok = True

    for i, user_text in enumerate(turns, 1):
        lines.append(f"### Turn {i}")
        lines.append(f"**User:** {user_text}")
        t0 = time.perf_counter()
        result = await agent.ainvoke(
            {"messages": [HumanMessage(content=user_text)]},
            config=config,
        )
        dt = time.perf_counter() - t0
        msgs = result["messages"]
        new_msgs = msgs[prev_msg_count:]
        prev_msg_count = len(msgs)

        for m in new_msgs:
            if isinstance(m, AIMessage) and m.tool_calls:
                for tc in m.tool_calls:
                    lines.append(f"- *Tool call:* `{tc['name']}({tc['args']})`")
            elif isinstance(m, ToolMessage):
                lines.append(f"- *Tool result (`{m.name}`):* `{m.content}`")
        final_reply = msgs[-1].content
        if not final_reply:
            ok = False
        lines.append("")
        lines.append(f"**Agent ({dt:.2f}s):**\n{final_reply}")
        lines.append("")

    # Snapshot key state fields at end of scenario
    selected = result.get("selected_product")
    shortlist = result.get("shortlist")
    seen = result.get("seen_product_ids")
    lines.append("**Final State Snapshot:**")
    lines.append(f"- `selected_product`: `{selected['id'] if selected else None}`")
    lines.append(f"- `seen_product_ids`: `{seen}`")
    lines.append(
        "- `shortlist`: `"
        + str([(item["id"], item["quantity"], item.get("price")) for item in (shortlist or [])])
        + "`"
    )
    lines.append("")
    return "\n".join(lines), ok


async def main() -> None:
    provider = os.getenv("AGENT_PROVIDER", "local").lower()
    llm = build_chat_model()
    model_name = getattr(llm, "model", None) or getattr(llm, "model_name", "?")
    print(f"Building agent with {provider} model={model_name}...")
    await llm.ainvoke("Reply with OK.")  # load the model first so turn timings aren't load time
    agent = build_catalog_agent(model=llm)

    scenarios = [
        (
            "Demo 1: Ambiguous Search -> Clarification -> Selection",
            "demo-clarify-1",
            [
                "I need a Cable Gland PG16",
                "2",
            ],
        ),
        (
            "Demo 2: State Across Turns (Shortlist Merge & Running Total)",
            "demo-shortlist-2",
            [
                "Find FST-HB-M12X50 and add 3 to my shortlist",
                "Search for steel toe boots size 7",
                "Add 2 more of P-0001 and 1 of P-0053 to my shortlist",
                "Show my shortlist and running total",
            ],
        ),
        (
            "Demo 3: Graceful Error Handling",
            "demo-errors-3",
            [
                "Add P-0001 to my shortlist",
                "Add 0 of P-0001 to my shortlist",
                "Get product details for P-9999",
            ],
        ),
    ]

    sections = [
        "# Agent Demo Transcripts",
        "",
        f"Generated live by `demo/run_demos.py` against `create_agent` + `{model_name}` "
        f"({'Ollama, local' if provider in ('local', 'ollama') else 'cloud API'}), "
        f"search mode {os.getenv('SEARCH_MODE', 'hybrid')}. Tool results are the exact JSON the model received.",
        "",
    ]
    for title, tid, turns in scenarios:
        print(f"Running {title}...")
        md, ok = await run_scenario(agent, title, tid, turns)
        sections.append(md)
        print(f"  Completed (ok={ok})")

    out_path = ROOT / "docs" / ("transcripts.md" if provider in ("local", "ollama") else "transcripts_cloud.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(sections), encoding="utf-8")
    print(f"Saved transcripts to {out_path}")


if __name__ == "__main__":
    asyncio.run(main())
