"""Adapter wrapping the read-only CatalogService."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from catalog import CatalogService, ProductNotFound
from services.normalize import dedupe_description, normalize_category, normalize_text


class CatalogAdapter:
    """Clean, bug-workaround wrapper over the read-only ``CatalogService``."""

    def __init__(self, service: Optional[CatalogService] = None) -> None:
        self._service = service or CatalogService()
        self._products = self._service.all_products()

    @property
    def raw_service(self) -> CatalogService:
        return self._service

    def all_products(self) -> List[Dict[str, Any]]:
        """Return all catalog rows in file order."""
        return list(self._products)

    def get_product(self, product_id: str) -> Dict[str, Any]:
        """Look up a single product by ID; propagates ``ProductNotFound``."""
        return self._service.get_product(product_id)

    def list_categories(self) -> List[str]:
        """Return sorted raw category names."""
        return self._service.list_categories()

    def filter_by_category(
        self, products: List[Dict[str, Any]], category: Optional[str]
    ) -> List[Dict[str, Any]]:
        """Client-side category filter (works around CatalogService.search ignoring category)."""
        if not category or not category.strip():
            return list(products)
        target = normalize_category(category)
        return [p for p in products if normalize_category(p["category"]) == target]

    @staticmethod
    def is_placeholder(product: Dict[str, Any]) -> bool:
        """Detect legacy stub rows without real specifications (e.g. P-0042)."""
        desc = normalize_text(product.get("description", ""))
        return "no specification recorded" in desc or "brand listing carried over" in desc

    @staticmethod
    def availability_caveats(product: Dict[str, Any]) -> List[str]:
        """Return human-readable stock/pricing caveats for a catalog product."""
        caveats: List[str] = []
        stock = product.get("stock")
        desc = normalize_text(product.get("description", ""))
        if "discontinued" in desc:
            caveats.append("discontinued line")
        if stock is None:
            caveats.append("stock unknown / availability unconfirmed")
        elif stock == 0:
            caveats.append("currently out of stock (stock: 0)")
        if product.get("price") is None:
            caveats.append("price on request (price under review)")
        return caveats

    @staticmethod
    def clean_description(product: Dict[str, Any], max_chars: int = 160) -> str:
        """Deduplicate and truncate overly long descriptions (e.g. P-0061)."""
        text = dedupe_description(product.get("description", ""))
        if len(text) <= max_chars:
            return text
        return text[: max_chars - 3].rstrip() + "..."
