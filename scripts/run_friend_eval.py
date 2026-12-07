"""Script to run evals on a friend's laptop (or any machine with sufficient GPU VRAM).

This runs the full hybrid eval benchmark: baseline CatalogService search,
then the HybridSearchEngine BEFORE and AFTER one tuning change (weight shift).

Run: .venv/bin/python scripts/run_friend_eval.py

This script assumes:
- Ollama is running with qwen3:1.7b (or another agent model)
- Dependencies are installed (langchain==1.0.4, langgraph==1.0.3, etc.)
- The HybridSearchEngine services are properly configured
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.run_eval import load_eval_pairs, eval_catalog_baseline, eval_hybrid, print_report, ScoringConfig, HybridSearchEngine


async def main() -> None:
    print("=" * 60)
    print("Hybrid Eval Benchmark - Friend's Laptop")
    print("=" * 60)

    pairs = load_eval_pairs()

    # Run baseline CatalogService search
    print("\n--- Step 1: CatalogService Baseline ---")
    baseline = eval_catalog_baseline(pairs)
    print_report(baseline)

    # Initialize HybridSearchEngine
    print("\n--- Step 2: HybridSearchEngine Evaluation ---")
    engine = HybridSearchEngine()
    print(f"Embedding backend: {engine.embedder.backend_name}")

    # Before tuning: keyword-leaning config
    print("\n--- Before Tuning (w_kw=0.65, w_sem=0.35) ---")
    before_cfg = ScoringConfig(w_kw=0.65, w_sem=0.35)
    before_res = await eval_hybrid(engine, pairs, before_cfg, "HybridSearchEngine BEFORE (w_kw=0.65, w_sem=0.35)")

    # After tuning: semantic-leaning config (the single tuning change)
    print("\n--- After Tuning (w_kw=0.35, w_sem=0.65) ---")
    after_cfg = ScoringConfig(w_kw=0.35, w_sem=0.65)
    after_res = await eval_hybrid(engine, pairs, after_cfg, "HybridSearchEngine AFTER (w_kw=0.35, w_sem=0.65)")

    print_report(before_res)
    print_report(after_res)

    # Per-query diff
    print("\n--- Per-Query Diff (BEFORE -> AFTER) ---")
    changed = False
    for item in pairs:
        q = item["query"]
        b = before_res["per_query"][q]
        a = after_res["per_query"][q]
        if b["got"] != a["got"] or b["ok"] != a["ok"] or b["status"] != a["status"]:
            changed = True
            print(
                f"  {q!r:38} BEFORE=({b['got']}, ok={b['ok']}, {b['status']}) "
                f"-> AFTER=({a['got']}, ok={a['ok']}, {a['status']})"
            )
    if not changed:
        print("  (no changes between runs)")

    print("\n" + "=" * 60)
    print("Eval complete!")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())