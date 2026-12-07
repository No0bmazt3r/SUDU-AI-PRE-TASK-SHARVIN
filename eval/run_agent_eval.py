"""End-to-end agent eval: each query goes to the whole agent (chat model + tools), local vs cloud.

run_eval.py tests the search tool alone. This one types each query into the agent like a user
would and checks where it ended up: did it search, and did it pick the right product, ask with
the right product among the choices, or get it wrong?

Run:
    python eval/run_agent_eval.py                      # local and cloud (cloud skipped without a key)
    python eval/run_agent_eval.py --provider local     # one provider
    python eval/run_agent_eval.py --queries other.json # another eval set
SEARCH_MODE in .env applies as usual.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envfile import load_env  # noqa: E402

load_env()

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402

from agent.build_agent import build_catalog_agent, build_chat_model  # noqa: E402

OUTCOMES = {
    "picked_right": "picked the right product",
    "asked_right": "asked, right product among the choices",
    "picked_wrong": "picked the WRONG product",
    "asked_missed": "asked, right product not among the choices",
    "not_found": "said not found",
    "no_search": "never searched or looked it up",
    "error": "error",
}


def classify(messages: List[Any], expected: str) -> Dict[str, Any]:
    """Outcome of one turn, from the last search_products result the agent got."""
    searches = [m for m in messages if isinstance(m, ToolMessage) and m.name == "search_products"]
    asked_with = [
        call["args"].get("query")
        for m in messages
        if isinstance(m, AIMessage)
        for call in m.tool_calls
        if call["name"] == "search_products"
    ]
    if not searches:
        # the model may look a typed code up directly ("CBL-PVC-25") instead of searching
        details = [json.loads(m.content) for m in messages if isinstance(m, ToolMessage) and m.name == "get_product_details"]
        got = next((d["product"]["id"] for d in reversed(details) if d.get("status") == "ok"), None)
        if got:
            return {"outcome": "picked_right" if got == expected else "picked_wrong", "searched": ["(direct lookup)"], "got": got}
        return {"outcome": "no_search", "searched": asked_with, "got": None}
    res = json.loads(searches[-1].content)
    if res["status"] == "selected":
        got = res["selected_product"]["id"]
        return {"outcome": "picked_right" if got == expected else "picked_wrong", "searched": asked_with, "got": got}
    if res["status"] == "needs_clarification":
        ids = [c["id"] for c in res["choices"]]
        return {"outcome": "asked_right" if expected in ids else "asked_missed", "searched": asked_with, "got": ids}
    return {"outcome": "not_found", "searched": asked_with, "got": None}


async def run_provider(provider: str, pairs: List[Dict[str, str]]) -> Dict[str, Any] | None:
    try:
        llm = build_chat_model(provider=provider)
    except Exception as exc:
        print(f"\n[{provider}] skipped: {exc}")
        return None
    name = getattr(llm, "model", None) or getattr(llm, "model_name", "?")
    agent = build_catalog_agent(model=llm)
    print(f"\n=== Agent eval: {provider} ({name}) ===")
    await llm.ainvoke("Reply with OK.")  # warm-up, so the first query doesn't carry load time

    rows: List[Dict[str, Any]] = []
    for item in pairs:
        q, exp = item["query"], item["expected_id"]
        for attempt in range(4):
            config = {"configurable": {"thread_id": f"eval-{uuid.uuid4().hex[:8]}"}}  # fresh chat each time
            t0 = time.perf_counter()
            try:
                out = await agent.ainvoke({"messages": [HumanMessage(content=q)]}, config)
                row = classify(out["messages"], exp)
                ai = [m for m in out["messages"] if isinstance(m, AIMessage)]
                row["model_calls"] = len(ai)
                row["tokens"] = sum((m.usage_metadata or {}).get("total_tokens", 0) for m in ai)
                break
            except Exception as exc:
                row = {"outcome": "error", "searched": [], "got": f"{type(exc).__name__}: {str(exc)[:80]}",
                       "model_calls": 0, "tokens": 0}
                # free cloud tiers cap tokens per minute: wait it out instead of scoring a miss.
                # A daily cap won't reset in 30s, so record it and move on.
                if "RateLimit" not in type(exc).__name__ or "per day" in str(exc) or attempt == 3:
                    break
                print(f"  (rate limited, waiting 30s)")
                await asyncio.sleep(30)
        row.update(query=q, expected=exp, secs=time.perf_counter() - t0)
        rows.append(row)
        print(f"  {q!r:38} {OUTCOMES[row['outcome']]:44} {row['secs']:5.1f}s")

    counts = {k: sum(r["outcome"] == k for r in rows) for k in OUTCOMES}
    n = len(rows)
    print(f"\nRight product picked     : {counts['picked_right']}/{n}")
    print(f"Asked, right in choices  : {counts['asked_right']}/{n}")
    print(f"Reached right product    : {counts['picked_right'] + counts['asked_right']}/{n}")
    print(f"Wrong product picked     : {counts['picked_wrong']}/{n}")
    print(f"Searched or looked up    : {n - counts['no_search'] - counts['error']}/{n}")
    print(f"Turn time                : p50 {statistics.median(r['secs'] for r in rows):.2f}s, "
          f"max {max(r['secs'] for r in rows):.2f}s")
    print(f"Per query                : {statistics.mean(r['model_calls'] for r in rows):.1f} model calls, "
          f"{statistics.mean(r['tokens'] for r in rows):,.0f} tokens")
    misses = [r for r in rows if r["outcome"] not in ("picked_right", "asked_right")]
    print(f"Not reached ({len(misses)}):")
    for r in misses:
        print(f"  - {r['query']!r:38} expected={r['expected']} {r['outcome']} got={r['got']} searched={r['searched']}")
    return {"provider": provider, "model": name, "counts": counts, "n": n,
            "p50": statistics.median(r["secs"] for r in rows)}


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--provider", nargs="+", choices=["local", "cloud"], default=["local", "cloud"])
    ap.add_argument("--queries", type=Path, default=ROOT / "eval" / "queries.json")
    args = ap.parse_args()
    pairs = json.loads(args.queries.read_text(encoding="utf-8"))
    print(f"Eval set   : {args.queries} ({len(pairs)} queries)")
    print(f"Search mode: {os.getenv('SEARCH_MODE', 'hybrid')}")

    results = [r for p in args.provider if (r := await run_provider(p, pairs))]
    if len(results) > 1:
        print("\n=== Side by side ===")
        print(f"{'':28}" + "".join(f"{r['provider'] + ' (' + r['model'] + ')':>38}" for r in results))
        for key, label in [("picked_right", "Right product picked"), ("asked_right", "Asked, right in choices"),
                           ("picked_wrong", "Wrong product picked"), ("no_search", "Never searched or looked up")]:
            print(f"{label:28}" + "".join(f"{str(r['counts'][key]) + '/' + str(r['n']):>38}" for r in results))
        print(f"{'Turn time p50':28}" + "".join(f"{r['p50']:>37.2f}s" for r in results))


if __name__ == "__main__":
    asyncio.run(main())
