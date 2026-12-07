"""Unit tests for state reducers in state/agent_state.py."""

from __future__ import annotations

import copy

from state.agent_state import (
    ShortlistReplace,
    add_shortlist_items,
    merge_seen_product_ids,
)


def test_none_inputs():
    assert add_shortlist_items(None, None) == []
    items = [{"id": "P-0001", "name": "Hex Bolt", "quantity": 2}]
    assert add_shortlist_items(None, items) == items
    assert add_shortlist_items(items, None) == items


def test_append_different_ids():
    existing = [{"id": "P-0001", "name": "Hex Bolt", "quantity": 2}]
    incoming = [{"id": "P-0004", "name": "Hex Nut", "quantity": 5}]
    result = add_shortlist_items(existing, incoming)
    assert [r["id"] for r in result] == ["P-0001", "P-0004"]
    assert result[0]["quantity"] == 2
    assert result[1]["quantity"] == 5


def test_merge_same_id_sums_quantity():
    existing = [
        {"id": "P-0001", "name": "Hex Bolt", "price": 1.85, "quantity": 2},
        {"id": "P-0004", "name": "Hex Nut", "price": 0.35, "quantity": 4},
    ]
    incoming = [{"id": "P-0001", "name": "Hex Bolt", "price": 1.85, "quantity": 3}]
    result = add_shortlist_items(existing, incoming)
    assert len(result) == 2
    assert result[0]["id"] == "P-0001"
    assert result[0]["quantity"] == 5
    assert result[1]["quantity"] == 4


def test_replace_sentinel_and_dataclass():
    existing = [{"id": "P-0001", "quantity": 5}]
    replaced = add_shortlist_items(
        existing, {"__replace__": [{"id": "P-0010", "quantity": 2}]}
    )
    assert replaced == [{"id": "P-0010", "quantity": 2}]

    cleared = add_shortlist_items(replaced, ShortlistReplace(items=[]))
    assert cleared == []

    # Replace also merges duplicates within the replacement payload
    merged_replace = add_shortlist_items(
        existing,
        ShortlistReplace(
            items=[
                {"id": "P-0002", "quantity": 1},
                {"id": "P-0002", "quantity": 3},
            ]
        ),
    )
    assert merged_replace == [{"id": "P-0002", "quantity": 4}]


def test_input_immutability():
    existing = [{"id": "P-0001", "quantity": 2}]
    incoming = [{"id": "P-0001", "quantity": 3}]
    existing_snap = copy.deepcopy(existing)
    incoming_snap = copy.deepcopy(incoming)

    result = add_shortlist_items(existing, incoming)
    result[0]["quantity"] = 999

    assert existing == existing_snap
    assert incoming == incoming_snap


def test_merge_seen_product_ids():
    assert merge_seen_product_ids(None, None) == []
    assert merge_seen_product_ids(["P-0001", "P-0002"], ["P-0002", "P-0003"]) == [
        "P-0001",
        "P-0002",
        "P-0003",
    ]
