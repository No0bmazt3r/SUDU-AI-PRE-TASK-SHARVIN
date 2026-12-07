"""Benchmark the chat model (TTFT, latency, tok/s, and tool-calling check).

Benchmarks whatever AGENT_PROVIDER selects: the local Ollama model or the cloud model.

Usage:
    python scripts/benchmark_model.py                       # provider from .env
    AGENT_PROVIDER=cloud python scripts/benchmark_model.py  # force cloud
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import httpx
from langchain_core.tools import tool

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envfile import load_env  # noqa: E402

load_env()

PROMPTS = [
    "Summarize in one sentence why SKU normalization matters for industrial catalogs.",
    "Given two products: Cable Gland PG16 Nylon (P-0017) and Cable Gland PG16 Brass (P-0018), ask the user to choose in two concise lines.",
    "Explain in one short paragraph how a shortlist running total should handle null prices.",
]


def _gpu_summary() -> str:
    if not shutil.which("nvidia-smi"):
        return "No NVIDIA GPU detected (nvidia-smi not found)"
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=5,
        ).strip()
        return out or "nvidia-smi returned empty output"
    except Exception as exc:
        return f"nvidia-smi error: {exc}"


def _stream_ollama_prompt(
    base_url: str,
    model: str,
    prompt: str,
    *,
    think: bool,
) -> Dict[str, Any]:
    """Stream one chat request to Ollama /api/chat and measure TTFT + throughput."""
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "think": think,
        "options": {"temperature": 0.0},
    }

    t_start = time.perf_counter()
    ttft: float | None = None
    chunks = 0
    eval_count = 0
    eval_duration_ns = 0

    with httpx.Client(timeout=180.0) as client:
        with client.stream("POST", f"{base_url}/api/chat", json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                msg = data.get("message") or {}
                content = msg.get("content") or ""
                if content and ttft is None:
                    ttft = time.perf_counter() - t_start
                if content:
                    chunks += 1
                if data.get("done"):
                    eval_count = int(data.get("eval_count") or 0)
                    eval_duration_ns = int(data.get("eval_duration") or 0)
                    break

    total_s = time.perf_counter() - t_start
    if ttft is None:
        ttft = total_s

    if eval_count > 0 and eval_duration_ns > 0:
        tok_per_s = eval_count / (eval_duration_ns / 1e9)
    else:
        gen_s = max(1e-6, total_s - ttft)
        tok_per_s = chunks / gen_s

    return {
        "ttft_s": round(ttft, 3),
        "total_s": round(total_s, 3),
        "eval_tokens": eval_count or chunks,
        "tok_per_s": round(tok_per_s, 2),
    }


def _stream_chat_prompt(llm: Any, prompt: str) -> Dict[str, Any]:
    """Stream one prompt through a LangChain chat model (used for the cloud API)."""
    t_start = time.perf_counter()
    ttft: float | None = None
    tokens = 0
    for chunk in llm.stream(prompt):
        if chunk.content and ttft is None:
            ttft = time.perf_counter() - t_start
        if chunk.usage_metadata:
            tokens = chunk.usage_metadata.get("output_tokens", 0)
    total_s = time.perf_counter() - t_start
    return {
        "ttft_s": round(ttft if ttft is not None else total_s, 3),
        "total_s": round(total_s, 3),
        "eval_tokens": tokens,
        # over the whole request, so it includes network time (Ollama reports pure generation time)
        "tok_per_s": round(tokens / max(total_s, 1e-6), 2),
    }


def _check_tool_calling(llm: Any) -> tuple[bool, str]:
    """Verify the agent's chat model emits a structured tool call for search_products."""

    @tool
    def search_products(query: str) -> str:
        """Search the product catalog by name, SKU code, or description."""
        return query

    llm = llm.bind_tools([search_products])

    t0 = time.perf_counter()
    resp = llm.invoke("Find Hex Bolt M12 x 50mm in the catalog.")
    dt = time.perf_counter() - t0
    calls = getattr(resp, "tool_calls", None) or []
    if calls:
        first = calls[0]
        return True, f"called {first.get('name')}({first.get('args')}) in {dt:.2f}s"
    return False, f"no tool call emitted in {dt:.2f}s (content={str(resp.content)[:120]!r})"


def main() -> int:
    from agent.build_agent import DEFAULT_CLOUD_BASE_URL, DEFAULT_CLOUD_MODEL, DEFAULT_OLLAMA_MODEL, build_chat_model

    cloud = os.getenv("AGENT_PROVIDER", "local").strip().lower() in {"cloud", "openai"}
    llm = build_chat_model()
    if cloud:
        base_url = os.getenv("CLOUD_BASE_URL", DEFAULT_CLOUD_BASE_URL)
        model = os.getenv("CLOUD_MODEL", DEFAULT_CLOUD_MODEL)
        think = False
        run = lambda prompt: _stream_chat_prompt(llm, prompt)  # noqa: E731
    else:
        base_url = os.getenv("AGENT_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
        model = os.getenv("AGENT_MODEL", DEFAULT_OLLAMA_MODEL)
        think = os.getenv("AGENT_THINKING", "false").strip().lower() in {"1", "true", "yes"}
        run = lambda prompt: _stream_ollama_prompt(base_url, model, prompt, think=think)  # noqa: E731

    print(f"=== Hardware & {'Cloud' if cloud else 'Ollama'} Environment ===")
    print(f"Host         : {platform.node()} ({platform.system()} {platform.machine()})")
    print(f"CPU cores    : {os.cpu_count()}")
    print(f"GPU          : {_gpu_summary()}")
    print(f"{'API URL' if cloud else 'Ollama URL'}   : {base_url}")
    print(f"Model        : {model} (thinking={think})")

    if not cloud:
        try:
            tags = httpx.get(f"{base_url}/api/tags", timeout=5.0)
            tags.raise_for_status()
            available = [m.get("name") for m in tags.json().get("models", [])]
        except Exception as exc:
            print(f"\n[ERROR] Cannot reach Ollama at {base_url}: {exc}")
            return 1

        print(f"Pulled models: {available}")
        if not any(m == model or m.startswith(f"{model}:") for m in available):
            print(f"\n[ERROR] Model '{model}' is not pulled yet. Run: ollama pull {model}")
            return 1

    print("\n=== Warm-up Call ===")
    warm = run("Reply with OK.")
    print(f"Warm-up: total={warm['total_s']}s, ttft={warm['ttft_s']}s")

    print("\n=== Latency & Throughput Benchmark (3 prompts) ===")
    runs: List[Dict[str, Any]] = []
    for idx, prompt in enumerate(PROMPTS, 1):
        res = run(prompt)
        runs.append(res)
        print(
            f"  Prompt {idx}: ttft={res['ttft_s']:.3f}s | "
            f"total={res['total_s']:.3f}s | tokens={res['eval_tokens']} | "
            f"speed={res['tok_per_s']:.2f} tok/s"
        )

    ttft_p50 = round(statistics.median(r["ttft_s"] for r in runs), 3)
    total_p50 = round(statistics.median(r["total_s"] for r in runs), 3)
    tps_mean = round(statistics.mean(r["tok_per_s"] for r in runs), 2)

    print("\n=== Tool-Calling Sanity Check ===")
    tool_ok, tool_detail = _check_tool_calling(llm)
    print(f"Tool calling : {'PASS' if tool_ok else 'FAIL'} — {tool_detail}")

    summary = {
        "host": platform.node(),
        "gpu": _gpu_summary(),
        "model": model,
        "thinking": think,
        "ttft_p50_s": ttft_p50,
        "total_p50_s": total_p50,
        "mean_tok_per_s": tps_mean,
        "tool_calling_ok": tool_ok,
        "tool_calling_detail": tool_detail,
        "runs": runs,
    }

    cache_dir = ROOT / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_file = cache_dir / "last_model_benchmark.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Benchmark Summary ===")
    print(f"TTFT p50     : {ttft_p50} s")
    print(f"End-to-end p50: {total_p50} s")
    print(f"Throughput   : {tps_mean} tok/s")
    print(f"Saved JSON   : {out_file}")
    return 0 if tool_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
