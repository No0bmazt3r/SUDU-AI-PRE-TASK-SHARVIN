"""Product search: hybrid keyword + semantic (+ Kev reranker), or Kev standalone (SEARCH_MODE)."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from services.catalog_adapter import CatalogAdapter
from services.embeddings import SemanticEmbedder
from services.kev_client import KevClient
from services.normalize import normalize_code, normalize_text, squash_alnum, tokenize


@dataclass(frozen=True)
class ScoringConfig:
    """Single source of truth for hybrid search weights and thresholds."""

    # Tuned values (eval/run_eval.py "AFTER"); the "BEFORE" run uses w_kw=0.65, w_sem=0.35.
    w_kw: float = 0.35
    w_sem: float = 0.65
    w_kev: float = 0.30  # only used when Kev is enabled AND answers; weights are re-normalized
    exact_bonus: float = 0.35
    agreement_bonus: float = 0.12
    placeholder_penalty: float = 0.30
    description_only_scale: float = 0.55
    t_high: float = 0.72
    margin: float = 0.10
    min_score: float = 0.28
    top_k_agreement: int = 5
    top_k_clarify: int = 5
    # SEARCH_MODE=kev: Kev's probabilities are on a different scale from the hybrid score.
    # ponytail: set on the 20 eval queries (9 auto-selects, all right; worst wrong pick was 0.21),
    # re-check on a bigger eval set before trusting it.
    kev_t_high: float = 0.25
    kev_margin: float = 0.15
    kev_min: float = 0.05  # below this, and "none" wins, it's not_found


@dataclass
class ScoredProduct:
    product: Dict[str, Any]
    score: float
    confidence: float
    kw_score: float
    sem_score: float
    kev_score: float
    exact_match: bool
    both_agreed: bool
    is_placeholder: bool


class HybridSearchEngine:
    """Combines normalized keyword scoring and dense CPU semantic similarity."""

    def __init__(
        self,
        adapter: Optional[CatalogAdapter] = None,
        embedder: Optional[SemanticEmbedder] = None,
        kev_client: Optional[KevClient] = None,
        config: Optional[ScoringConfig] = None,
    ) -> None:
        self.adapter = adapter or CatalogAdapter()
        self._products = self.adapter.all_products()
        self.embedder = embedder or SemanticEmbedder(self._products)
        self.kev_client = kev_client or KevClient()
        self.config = config or ScoringConfig()

        # Precompute normalized lexical fields per product
        self._lex: Dict[str, Dict[str, Any]] = {}
        for p in self._products:
            name_norm = normalize_text(p["name"])
            code_norm = normalize_code(p["code"])
            desc_norm = normalize_text(self.adapter.clean_description(p, max_chars=800))
            name_code_tokens = set(tokenize(f"{p['name']} {p['code']}"))
            desc_tokens = set(tokenize(desc_norm))
            squashed_name_code = squash_alnum(f"{p['name']} {p['code']}")
            self._lex[p["id"]] = {
                "name_norm": name_norm,
                "code_norm": code_norm,
                "name_squash": squash_alnum(p["name"]),
                "code_squash": squash_alnum(p["code"]),
                "name_code_tokens": name_code_tokens,
                "desc_tokens": desc_tokens,
                "squashed_name_code": squashed_name_code,
            }

    @staticmethod
    def _twins(q: str, top1: ScoredProduct, runner_up: Optional[ScoredProduct]) -> bool:
        # Same display name (P-0017/P-0018 "Cable Gland PG16") means the score alone can't
        # tell them apart; found when Kev auto-selected the nylon gland at confidence 1.00.
        return (
            runner_up is not None
            and normalize_text(top1.product["name"]) == normalize_text(runner_up.product["name"])
            and normalize_code(q) != normalize_code(top1.product["code"])
        )

    async def _kev_search(
        self, query: str, q: str, candidates: List[Dict[str, Any]], cfg: ScoringConfig
    ) -> Optional[Dict[str, Any]]:
        """SEARCH_MODE=kev: Kev alone picks from every candidate. None if Kev failed."""
        t0 = time.perf_counter()
        probs = await self.kev_client.pick(q, candidates)
        if probs is None:
            return None
        ms = round((time.perf_counter() - t0) * 1000, 1)
        timings: Dict[str, Any] = {"kev_ms": ms, "total_ms": ms}
        scored = sorted(
            (
                ScoredProduct(
                    product=p,
                    score=round(probs.get(p["id"], 0.0), 4),
                    confidence=round(probs.get(p["id"], 0.0), 4),
                    kw_score=0.0,
                    sem_score=0.0,
                    kev_score=round(probs.get(p["id"], 0.0), 4),
                    exact_match=False,
                    both_agreed=False,
                    is_placeholder=self.adapter.is_placeholder(p),
                )
                for p in candidates
            ),
            key=lambda s: (-s.score, s.product["id"]),
        )
        top1 = scored[0]
        runner_up = scored[1] if len(scored) > 1 else None
        lead = top1.score - (runner_up.score if runner_up else 0.0)
        none_p = probs.get("none", 0.0)

        if none_p > top1.score and top1.score < cfg.kev_min:
            return {
                "status": "not_found",
                "query": query,
                "results": [],
                "top_raw_candidate": top1.product["id"],
                "message": (
                    f"No confident product matches found for '{q}'. "
                    "Try rephrasing with key specs (e.g. size, wattage, amperage) or browse one of the categories."
                ),
                "suggested_categories": self.adapter.list_categories(),
                "config": asdict(cfg),
                "timings_ms": timings,
            }
        if (
            top1.score >= cfg.kev_t_high
            and lead >= cfg.kev_margin
            and top1.score > none_p
            and not top1.is_placeholder
            and not self._twins(q, top1, runner_up)
        ):
            status = "selected"
        else:
            status = "needs_clarification"
        return {
            "status": status,
            "query": query,
            "selected": top1 if status == "selected" else None,
            # don't offer options Kev itself rules out (e.g. a hex bolt at 0.02 for a cable gland)
            "results": [s for s in scored[: cfg.top_k_clarify] if s.score >= cfg.kev_min] or scored[:1],
            "all_scored": scored,
            "lead_margin": round(lead, 4),
            "embedding_backend": "kev standalone",
            "kev_used": True,
            "timings_ms": timings,
        }

    def _keyword_score(self, query: str, product: Dict[str, Any]) -> tuple[float, bool]:
        """Compute lexical score in [0, 1] plus exact code/name flag."""
        q_norm = normalize_text(query)
        q_code = normalize_code(query)
        q_squash = squash_alnum(query)
        q_tokens = tokenize(query, drop_stopwords=True)
        if not q_tokens:
            q_tokens = tokenize(query, drop_stopwords=False)

        lex = self._lex[product["id"]]
        exact_match = bool(
            q_code
            and (
                q_code == lex["code_norm"]
                or q_code == product["id"].lower()  # models often search by the ID they saw
                or q_norm == lex["name_norm"]
                or (len(q_squash) >= 4 and q_squash in {lex["code_squash"], lex["name_squash"]})
            )
        )

        if not q_tokens and not q_squash:
            return 0.0, False

        q_set = set(q_tokens)
        nc_overlap = len(q_set & lex["name_code_tokens"]) / max(1, len(q_set))
        desc_overlap = len(q_set & lex["desc_tokens"]) / max(1, len(q_set))

        # Weight name/code token overlap significantly higher than incidental description mentions
        token_score = max(nc_overlap, desc_overlap * self.config.description_only_scale)

        phrase_boost = 0.0
        if q_norm and (q_norm in lex["name_norm"] or q_code in lex["code_norm"]):
            phrase_boost = 0.25
        elif len(q_squash) >= 4 and q_squash in lex["squashed_name_code"]:
            # Handles e.g. 'wd40' inside 'WD-40/400ML' -> 'wd40400ml'
            phrase_boost = 0.45

        kw = min(1.0, token_score + phrase_boost)
        if exact_match:
            kw = 1.0
        return kw, exact_match

    async def search(
        self,
        query: str,
        *,
        category: Optional[str] = None,
        config: Optional[ScoringConfig] = None,
    ) -> Dict[str, Any]:
        """Score candidates and decide auto-select vs clarification vs not_found."""
        cfg = config or self.config
        q = (query or "").strip()
        if not q:
            return {
                "status": "not_found",
                "query": query,
                "results": [],
                "message": "Empty search query. Try a product name, SKU code, or category.",
                "suggested_categories": self.adapter.list_categories(),
            }

        # The model fills `category` freely ("cable accessories"); an unknown category
        # would wrongly turn a good search into not_found, so only filter on real ones.
        candidates = self.adapter.filter_by_category(self._products, category) or self._products

        if self.kev_client.mode == "kev":
            res = await self._kev_search(query, q, candidates, cfg)
            if res is not None:
                return res  # else Kev failed: fall through to hybrid; timings show why

        timings: Dict[str, Any] = {}
        t0 = time.perf_counter()
        sem_scores = await self.embedder.async_score_all(q)
        t1 = time.perf_counter()
        timings["semantic_ms"] = round((t1 - t0) * 1000, 1)
        kw_map: Dict[str, float] = {}
        exact_map: Dict[str, bool] = {}
        for p in candidates:
            kw, exact = self._keyword_score(q, p)
            kw_map[p["id"]] = kw
            exact_map[p["id"]] = exact
        timings["keyword_ms"] = round((time.perf_counter() - t1) * 1000, 1)

        # Identify top-k lists per leg for agreement bonus
        top_kw_ids = {
            pid
            for pid, score in sorted(kw_map.items(), key=lambda kv: -kv[1])[: cfg.top_k_agreement]
            if score > 0.15
        }
        top_sem_ids = {
            pid
            for pid, _ in sorted(
                ((p["id"], sem_scores.get(p["id"], 0.0)) for p in candidates),
                key=lambda kv: -kv[1],
            )[: cfg.top_k_agreement]
        }

        # Stage 1 shortlist for optional Kev reranker
        stage1_sorted = sorted(
            candidates,
            key=lambda p: -(cfg.w_kw * kw_map[p["id"]] + cfg.w_sem * sem_scores.get(p["id"], 0.0)),
        )
        t2 = time.perf_counter()
        kev_scores = await self.kev_client.rerank_candidates(q, stage1_sorted)
        if not self.kev_client.enabled:
            timings["kev"] = "off"
        elif kev_scores is None:
            timings["kev"] = f"failed, fell back ({self.kev_client.last_error})"
        else:
            timings["kev_ms"] = round((time.perf_counter() - t2) * 1000, 1)
        active_w_kev = cfg.w_kev if kev_scores is not None else 0.0
        # Re-normalize base weights if Kev is off
        base_sum = cfg.w_kw + cfg.w_sem + active_w_kev
        w_kw = cfg.w_kw / base_sum if base_sum > 0 else 0.5
        w_sem = cfg.w_sem / base_sum if base_sum > 0 else 0.5
        w_kev = active_w_kev / base_sum if base_sum > 0 else 0.0

        scored: List[ScoredProduct] = []
        for p in candidates:
            pid = p["id"]
            kw = kw_map[pid]
            sem = sem_scores.get(pid, 0.0)
            kev = kev_scores.get(pid, 0.0) if kev_scores else 0.0
            exact = exact_map[pid]
            agreed = pid in top_kw_ids and pid in top_sem_ids
            is_stub = self.adapter.is_placeholder(p)

            raw_score = (
                w_kw * kw
                + w_sem * sem
                + w_kev * kev
                + (cfg.exact_bonus if exact else 0.0)
                + (cfg.agreement_bonus if agreed else 0.0)
                - (cfg.placeholder_penalty if is_stub else 0.0)
            )
            confidence = round(max(0.0, min(1.0, raw_score)), 4)
            scored.append(
                ScoredProduct(
                    product=p,
                    score=round(raw_score, 4),
                    confidence=confidence,
                    kw_score=round(kw, 4),
                    sem_score=round(sem, 4),
                    kev_score=round(kev, 4),
                    exact_match=exact,
                    both_agreed=agreed,
                    is_placeholder=is_stub,
                )
            )

        scored.sort(key=lambda s: (-s.score, s.product["id"]))
        timings["total_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        viable = [s for s in scored if s.score >= cfg.min_score]

        if not viable:
            return {
                "status": "not_found",
                "query": query,
                "results": [],
                "top_raw_candidate": scored[0].product["id"] if scored else None,
                "message": (
                    f"No confident product matches found for '{q}'. "
                    "Try rephrasing with key specs (e.g. size, wattage, amperage) or browse one of the categories."
                ),
                "suggested_categories": self.adapter.list_categories(),
                "config": asdict(cfg),
                "timings_ms": timings,
            }

        top1 = viable[0]
        runner_up = viable[1] if len(viable) > 1 else None
        lead = top1.score - (runner_up.score if runner_up else 0.0)

        twins = self._twins(q, top1, runner_up)
        if not twins and top1.score >= cfg.t_high and (runner_up is None or lead >= cfg.margin):
            status = "selected"
        else:
            status = "needs_clarification"

        return {
            "status": status,
            "query": query,
            "selected": top1 if status == "selected" else None,
            "results": viable[: cfg.top_k_clarify],
            "all_scored": viable,
            "lead_margin": round(lead, 4),
            "embedding_backend": self.embedder.backend_name,
            "kev_used": kev_scores is not None,
            "timings_ms": timings,
        }
