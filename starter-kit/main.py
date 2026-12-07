"""Interactive CLI for chatting with the Product Catalog Research Agent."""

from __future__ import annotations

import asyncio
import uuid

from langchain_core.messages import HumanMessage

from agent.build_agent import build_catalog_agent


async def run_cli() -> None:
    agent = build_catalog_agent()
    config = {"configurable": {"thread_id": f"cli-{uuid.uuid4().hex[:8]}"}}
    print("Product Catalog Research Agent ready. Type 'exit' or 'quit' to stop.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input or user_input.lower() in {"exit", "quit"}:
            break

        result = await agent.ainvoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
        )
        reply = result["messages"][-1].content
        print(f"\nAgent: {reply}\n")


if __name__ == "__main__":
    asyncio.run(run_cli())
