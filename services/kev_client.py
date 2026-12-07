"""Kev client (System One protocol): reranker or standalone search, per SEARCH_MODE.

SEARCH_MODE=hybrid  keyword + semantic only, Kev unused (default)
SEARCH_MODE=rerank  Kev scores the hybrid top 10 and is blended into the score
SEARCH_MODE=kev     Kev alone picks from the whole catalog (needs kev-full, created by setup.sh / setup.bat)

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
SEARCH_MODES = ("hybrid", "rerank", "kev")


class KevClient:
    def __init__(
        self,
        *,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        mode: Optional[str] = None,
        timeout_s: float = 60.0,  # first call loads the model into VRAM
    ) -> None:
        self.base_url = (base_url or os.getenv("KEV_BASE_URL", "http://127.0.0.1:11434")).rstrip("/")
        self.model = model or os.getenv("KEV_MODEL", "kev-full")
        self.mode = (mode or os.getenv("SEARCH_MODE", "hybrid")).strip().lower()
        if self.mode not in SEARCH_MODES:
            raise ValueError(f"SEARCH_MODE must be one of {SEARCH_MODES}, got {self.mode!r}")
        self.timeout_s = timeout_s
        self.last_error: Optional[str] = None

    @property
    def enabled(self) -> bool:
        return self.mode != "hybrid"

    @staticmethod
    def build_payload(
        model: str, query: str, candidates: List[Dict[str, Any]], top_k: Optional[int] = KEV_TOP_K
    ) -> Dict[str, Any]:
        # Option labels are product ids: names collide (P-0017/P-0018 are both "Cable Gland PG16").
        criteria = {
            p["id"]: (
                f"{p['name']} (code {p['code'].strip()}, {p['category']}): "
                f"{dedupe_description(p['description'])[:KEV_DESC_CHARS]}"
            )
            for p in candidates[:top_k]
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

    async def ask(
        self, query: str, candidates: List[Dict[str, Any]], top_k: Optional[int] = KEV_TOP_K
    ) -> Optional[Dict[str, float]]:
        """{option: probability} over the candidates plus "none", or None if Kev failed."""
        self.last_error = None
        if not candidates:
            return None
        payload = self.build_payload(self.model, query, candidates, top_k=top_k)
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(f"{self.base_url}/v1/systemone", json=payload)
                resp.raise_for_status()
                probs = resp.json()["answers"]["match"]["probabilities"]
        except Exception as exc:  # unreachable, timeout, 4xx/5xx, unexpected shape
            self.last_error = f"{type(exc).__name__}: {exc}"[:200]
            return None
        return {opt: float(probs.get(opt, 0.0)) for opt in payload["questions"]["match"]["criteria"]}

    async def rerank_candidates(
        self, query: str, candidates: List[Dict[str, Any]]
    ) -> Optional[Dict[str, float]]:
        """Reranker: {product_id: probability} for the top 10, or None if not in rerank mode or failed."""
        if self.mode != "rerank":
            return None
        probs = await self.ask(query, candidates)
        return None if probs is None else {k: v for k, v in probs.items() if k != "none"}

    async def pick(self, query: str, products: List[Dict[str, Any]]) -> Optional[Dict[str, float]]:
        """Standalone: {product_id or "none": probability} over every product, or None if failed."""
        return await self.ask(query, products, top_k=None)
