"""Optional async client for Kev decision reranker (silently falls back when off)."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import httpx

from services.normalize import dedupe_description


class KevClient:
    """Calls an optional local Kev HTTP server (``POST /v1/systemone``) for choice reranking."""

    def __init__(
        self,
        *,
        base_url: Optional[str] = None,
        enabled: Optional[bool] = None,
        timeout_s: float = 4.0,
    ) -> None:
        self.base_url = (base_url or os.getenv("KEV_BASE_URL", "http://127.0.0.1:8009")).rstrip("/")
        if enabled is None:
            self.enabled = os.getenv("KEV_ENABLED", "0").strip().lower() in {"1", "true", "yes"}
        else:
            self.enabled = enabled
        self.timeout_s = timeout_s

    async def rerank_candidates(
        self, query: str, candidates: List[Dict[str, Any]]
    ) -> Optional[Dict[str, float]]:
        """Ask Kev to pick the best candidate id (or 'none') and return probabilities.

        Returns ``None`` if Kev is disabled or unreachable so the caller falls back cleanly.
        """
        if not self.enabled or not candidates:
            return None

        # Kev caps choice questions at 255 options
        trimmed = candidates[:254]
        options = [
            {
                "label": p["id"],
                "description": (
                    f"{p['name']} (code: {p['code'].strip()}, category: {p['category']}): "
                    f"{dedupe_description(p['description'])[:160]}"
                ),
            }
            for p in trimmed
        ]
        options.append({"label": "none", "description": "None of the listed products match."})

        payload = {
            "question_type": "choice",
            "question": f"Which catalog product best matches the user search query: {query!r}?",
            "options": options,
        }

        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                resp = await client.post(f"{self.base_url}/v1/systemone", json=payload)
                resp.raise_for_status()
                data = resp.json()
        except Exception:
            return None

        probs: Dict[str, float] = {}
        raw_probs = data.get("probabilities") or data.get("scores") or {}
        if isinstance(raw_probs, dict):
            for p in trimmed:
                val = raw_probs.get(p["id"], 0.0)
                probs[p["id"]] = float(max(0.0, min(1.0, val)))
            return probs
        return None
