"""Optional Kev reranker client (System One protocol). Falls back silently when off.

Kev is a decision model: it scores a fixed set of options instead of generating text.
Served either by Ollama (``ollama pull kev:0.8b-q8_0``) or by ``kev.serve``; both expose
``POST /v1/systemone`` with the same body:

    {"model": ..., "state": ..., "questions": {"<id>": {"type": "choice",
     "instructions": ..., "criteria": {"<option>": "<description>", ...}}}}

and answer with ``answers.<id>.probabilities`` = {option: probability}.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import httpx

from services.normalize import dedupe_description

# Ollama's Kev runner rejects question+options over its 512-token batch, so send at most
# KEV_TOP_K stage-1 candidates with short descriptions (~350 tokens). ponytail: raise both
# with a Modelfile `PARAMETER num_batch 2048` if Kev needs to see more candidates.
KEV_TOP_K = 10
KEV_DESC_CHARS = 100


class KevClient:
    def __init__(
        self,
        *,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        enabled: Optional[bool] = None,
        timeout_s: float = 30.0,  # first call loads the model into VRAM
    ) -> None:
        self.base_url = (base_url or os.getenv("KEV_BASE_URL", "http://127.0.0.1:11434")).rstrip("/")
        self.model = model or os.getenv("KEV_MODEL", "kev:0.8b-q8_0")
        if enabled is None:
            enabled = os.getenv("KEV_ENABLED", "0").strip().lower() in {"1", "true", "yes"}
        self.enabled = enabled
        self.timeout_s = timeout_s
        self.last_error: Optional[str] = None

    @staticmethod
    def build_payload(model: str, query: str, candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Option labels are product ids: names collide (P-0017/P-0018 are both "Cable Gland PG16").
        criteria = {
            p["id"]: (
                f"{p['name']} (code {p['code'].strip()}, {p['category']}): "
                f"{dedupe_description(p['description'])[:KEV_DESC_CHARS]}"
            )
            for p in candidates[:KEV_TOP_K]
        }
        criteria["none"] = "None of these products matches the search."
        return {
            "model": model,
            "state": f"Customer search query: {query}",
            "questions": {
                "match": {
                    "type": "choice",
                    "instructions": "Which catalog product is the customer searching for?",
                    "criteria": criteria,
                }
            },
        }

    async def rerank_candidates(
        self, query: str, candidates: List[Dict[str, Any]]
    ) -> Optional[Dict[str, float]]:
        """Return {product_id: probability}, or None if Kev is off or failed (caller falls back)."""
        self.last_error = None
        if not self.enabled or not candidates:
            return None
        payload = self.build_payload(self.model, query, candidates)
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(f"{self.base_url}/v1/systemone", json=payload)
                resp.raise_for_status()
                probs = resp.json()["answers"]["match"]["probabilities"]
        except Exception as exc:  # unreachable, timeout, 4xx/5xx, unexpected shape
            self.last_error = f"{type(exc).__name__}: {exc}"[:200]
            return None
        return {pid: float(probs.get(pid, 0.0)) for pid in payload["questions"]["match"]["criteria"] if pid != "none"}
