"""Local CPU semantic embedding service with disk caching and TF-IDF fallback."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from services.normalize import dedupe_description, normalize_text

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"


def _product_document(product: Dict[str, Any]) -> str:
    """Build a compact, clean semantic representation of a product."""
    name = product.get("name", "").strip()
    code = normalize_text(product.get("code", ""))
    category = product.get("category", "").strip()
    desc = dedupe_description(product.get("description", ""))
    return f"{name} | SKU: {code} | Category: {category} | {desc}"


def _catalog_digest(products: List[Dict[str, Any]], model_name: str) -> str:
    payload = json.dumps(
        [(p["id"], p["code"], p["name"], p["category"], p["description"]) for p in products],
        sort_keys=True,
    )
    return hashlib.sha256(f"v2:{model_name}:{payload}".encode("utf-8")).hexdigest()[:16]


class SemanticEmbedder:
    """Precomputes normalized dense embeddings on CPU (falls back to TF-IDF if needed)."""

    def __init__(
        self,
        products: List[Dict[str, Any]],
        *,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        cache_dir: Path = DEFAULT_CACHE_DIR,
    ) -> None:
        self.products = products
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.backend_name = "fastembed"
        self._model = None
        self._tfidf = None
        self._tfidf_matrix = None
        self._matrix: Optional[np.ndarray] = None
        self._id_to_idx = {p["id"]: i for i, p in enumerate(products)}

        self._init_index()

    def _init_index(self) -> None:
        docs = [_product_document(p) for p in self.products]
        digest = _catalog_digest(self.products, self.model_name)
        vec_cache = self.cache_dir / f"embeddings_{digest}.npz"

        try:
            from fastembed import TextEmbedding

            fastembed_dir = str(self.cache_dir / "fastembed")
            try:
                self._model = TextEmbedding(
                    model_name=self.model_name,
                    cache_dir=fastembed_dir,
                    local_files_only=True,
                )
            except Exception:
                self._model = TextEmbedding(
                    model_name=self.model_name,
                    cache_dir=fastembed_dir,
                )

            if vec_cache.exists():
                data = np.load(vec_cache)
                self._matrix = data["matrix"].astype(np.float32)
            else:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                vecs = np.asarray(list(self._model.embed(docs)), dtype=np.float32)
                norms = np.linalg.norm(vecs, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                self._matrix = vecs / norms
                np.savez_compressed(vec_cache, matrix=self._matrix)
            return
        except Exception:
            # Graceful fallback: TF-IDF word + char_wb cosine similarity
            from sklearn.feature_extraction.text import TfidfVectorizer

            self.backend_name = "tfidf_fallback"
            self._tfidf = TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                sublinear_tf=True,
            )
            self._tfidf_matrix = self._tfidf.fit_transform(docs)

    def score_all(self, query: str) -> Dict[str, float]:
        """Return cosine similarity scores mapped into [0.0, 1.0] keyed by product id."""
        q = (query or "").strip()
        if not q:
            return {p["id"]: 0.0 for p in self.products}

        if self._model is not None and self._matrix is not None:
            q_vec = np.asarray(list(self._model.embed([q]))[0], dtype=np.float32)
            norm = float(np.linalg.norm(q_vec))
            if norm > 0:
                q_vec = q_vec / norm
            sims = self._matrix @ q_vec
            # Clamp cosine similarities to [0, 1]
            sims = np.clip(sims, 0.0, 1.0)
            return {p["id"]: float(sims[i]) for i, p in enumerate(self.products)}

        assert self._tfidf is not None and self._tfidf_matrix is not None
        q_mat = self._tfidf.transform([q])
        sims = (self._tfidf_matrix @ q_mat.T).toarray().ravel()
        sims = np.clip(sims, 0.0, 1.0)
        return {p["id"]: float(sims[i]) for i, p in enumerate(self.products)}

    async def async_score_all(self, query: str) -> Dict[str, float]:
        """Run CPU embedding scoring off the event loop."""
        return await asyncio.to_thread(self.score_all, query)
