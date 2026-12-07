"""Unit tests for normalization and CatalogAdapter workarounds."""

from __future__ import annotations

from services.catalog_adapter import CatalogAdapter
from services.normalize import (
    dedupe_description,
    normalize_category,
    normalize_code,
    squash_alnum,
    tokenize,
)


def test_code_and_squash_normalization():
    assert normalize_code("CBL-PVC-25 ") == "cbl-pvc-25"
    assert normalize_code("MCB\u201363A\u2013C") == "mcb-63a-c"
    assert "wd40" in squash_alnum("WD-40/400ML")


def test_unit_and_punctuation_tokenization():
    assert "6mm" in tokenize("Armoured Cable 6.0mm")
    assert "6" in tokenize("Armoured Cable 6.0mm")
    assert "calibrated" in tokenize("40 to 210 Nm, calibrated.")
    assert "with" not in tokenize("hard hat with vents")


def test_category_normalization_and_filter():
    adapter = CatalogAdapter()
    all_rows = adapter.all_products()
    elec = adapter.filter_by_category(all_rows, "Electrical")
    elecs = adapter.filter_by_category(all_rows, "Electricals")
    assert len(elec) == 9
    assert elec == elecs
    assert normalize_category("Electricals") == normalize_category("Electrical")


def test_dedupe_gate_valve_description():
    adapter = CatalogAdapter()
    p61 = adapter.get_product("P-0061")
    assert len(p61["description"]) > 2000
    deduped = dedupe_description(p61["description"])
    assert len(deduped) < len(p61["description"])
