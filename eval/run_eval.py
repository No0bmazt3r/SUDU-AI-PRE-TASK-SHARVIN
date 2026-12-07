"""Evaluate CatalogService baseline and HybridSearchEngine before/after one tuning change.

Run:
    python eval/run_eval.py                    # eval/queries.json
    python eval/run_eval.py path/to/other.json # any [{"query", "expected_id"}] list
SEARCH_MODE in .env picks what is evaluated: hybrid, rerank (hybrid + Kev) or kev (Kev alone).
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envfile import load_env  # noqa: E402

load_env()

from catalog import CatalogService
from services.scorer import HybridSearchEngine, ScoringConfig


def load_eval_pairs() -> List[Dict[str, str]]:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "eval" / "queries.json"
    print(f"Eval set: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def eval_catalog_baseline(pairs: List[Dict[str, str]]) -> Dict[str, Any]:
    svc = CatalogService()
    top1_ok = 0
    top5_ok = 0
    failures: List[Dict[str, Any]] = []

    for item in pairs:
        q = item["query"]
        exp = item["expected_id"]
        rows = svc.search(q, limit=63)
        ids = [r["id"] for r in rows]
        got = ids[0] if ids else None
        if got == exp:
            top1_ok += 1
        else:
            failures.append({"query": q, "expected": exp, "got": got})
        if exp in ids[:5]:
            top5_ok += 1

    return {
        "name": "CatalogService.search (baseline)",
        "top1": top1_ok,
        "top5": top5_ok,
        "total": len(pairs),
        "failures": failures,
    }


async def eval_hybrid(
    engine: HybridSearchEngine,
    pairs: List[Dict[str, str]],
    cfg: ScoringConfig,
    label: str,
) -> Dict[str, Any]:
    top1_ok = 0
    top5_ok = 0
    auto_selected = 0
    auto_selected_ok = 0
    failures: List[Dict[str, Any]] = []
    per_query: Dict[str, Dict[str, Any]] = {}
    latencies_ms: List[float] = []

    for item in pairs:
        q = item["query"]
        exp = item["expected_id"]
        t0 = time.perf_counter()
        res = await engine.search(q, config=cfg)
        latencies_ms.append((time.perf_counter() - t0) * 1000)
        all_scored = res.get("all_scored") or []
        ids = [s.product["id"] for s in all_scored]
        got = ids[0] if ids else None
        top1_score = all_scored[0].score if all_scored else 0.0
        status = res["status"]

        if status == "selected":
            auto_selected += 1
            if got == exp:
                auto_selected_ok += 1

        if got == exp:
            top1_ok += 1
        else:
            failures.append(
                {
                    "query": q,
                    "expected": exp,
                    "got": got,
                    "status": status,
                    "top1_score": top1_score,
                    "expected_rank": ids.index(exp) + 1 if exp in ids else None,
                }
            )
        if exp in ids[:5]:
            top5_ok += 1

        per_query[q] = {
            "expected": exp,
            "got": got,
            "status": status,
            "score": top1_score,
            "ok": got == exp,
        }

    return {
        "name": label,
        "top1": top1_ok,
        "top5": top5_ok,
        "total": len(pairs),
        "auto_selected": auto_selected,
        "auto_selected_ok": auto_selected_ok,
        "failures": failures,
        "per_query": per_query,
        "latency_ms_p50": round(statistics.median(latencies_ms), 1),
        "latency_ms_max": round(max(latencies_ms), 1),
    }


def print_report(res: Dict[str, Any]) -> None:
    print(f"\n=== {res['name']} ===")
    print(f"Top-1 accuracy : {res['top1']}/{res['total']}")
    print(f"Recall@5       : {res['top5']}/{res['total']}")
    if "auto_selected" in res:
        print(
            f"Auto-selected  : {res['auto_selected_ok']}/{res['auto_selected']} correct "
            f"({res['auto_selected']}/{res['total']} queries auto-selected)"
        )
    if "latency_ms_p50" in res:
        print(f"Search latency : p50 {res['latency_ms_p50']}ms, max {res['latency_ms_max']}ms")
    print(f"Failing queries ({len(res['failures'])}):")
    for f in res["failures"]:
        extra = ""
        if "status" in f:
            extra = f" | status={f['status']} score={f['top1_score']} exp_rank={f['expected_rank']}"
        print(f"  - {f['query']!r:38} expected={f['expected']} got={f['got']}{extra}")


async def main() -> None:
    pairs = load_eval_pairs()
    baseline = eval_catalog_baseline(pairs)
    print_report(baseline)

    engine = HybridSearchEngine()
    kev = engine.kev_client
    print(f"\nEmbedding backend: {engine.embedder.backend_name}")
    print(f"Search mode      : {kev.mode}" + (f" ({kev.model})" if kev.enabled else ""))
    if kev.enabled:  # warm-up so the first query doesn't carry the model load time
        await engine.search("warm up")

    if kev.mode == "kev":  # tuning weights don't apply: Kev alone decides
        print_report(await eval_hybrid(engine, pairs, ScoringConfig(), "Kev standalone (all products as options)"))
        return
    suffix = " + Kev reranker" if kev.mode == "rerank" else ""

    # Single tuning change: keyword-leaning 0.65/0.35 -> semantic-leaning 0.35/0.65.
    # Everything else in ScoringConfig is identical between the two runs.
    before_cfg = ScoringConfig(w_kw=0.65, w_sem=0.35)
    after_cfg = ScoringConfig()  # the shipped default

    before_res = await eval_hybrid(
        engine, pairs, before_cfg, f"Hybrid BEFORE tuning (w_kw=0.65, w_sem=0.35){suffix}"
    )
    after_res = await eval_hybrid(
        engine, pairs, after_cfg, f"Hybrid AFTER tuning  (w_kw=0.35, w_sem=0.65){suffix}"
    )

    print_report(before_res)
    print_report(after_res)

    print("\n=== Per-query diff (BEFORE -> AFTER) ===")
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


if __name__ == "__main__":
    asyncio.run(main())
