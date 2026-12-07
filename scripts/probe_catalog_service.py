"""Verify CatalogService behaviour against its signatures and docstrings.

Run:
    .venv/bin/python scripts/probe_catalog_service.py
"""

from __future__ import annotations

import asyncio
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from catalog import CatalogService, ProductNotFound


async def main() -> None:
    svc = CatalogService()
    svc_legacy = CatalogService(page_mode="legacy")

    print("=== 1. Contract Checks ===")
    all_rows = svc.all_products()
    print(f"Total rows: {len(all_rows)}")
    cats = svc.list_categories()
    derived_cats = sorted({r["category"] for r in all_rows})
    print(f"list_categories matches all_products: {cats == derived_cats} ({len(cats)} categories)")

    round_trip_ok = all(svc.get_product(r["id"]) == r for r in all_rows)
    print(f"get_product round-trips all {len(all_rows)} ids: {round_trip_ok}")

    try:
        svc.get_product("DOES-NOT-EXIST")
    except ProductNotFound as exc:
        print(f"Missing id raises ProductNotFound (KeyError subclass): {type(exc).__name__}")

    sync_res = svc.search("hex bolt", limit=10)
    async_res = await svc.search_async("hex bolt", limit=10)
    print(f"search == search_async for 'hex bolt': {sync_res == async_res}")

    print("\n=== 2. Bugs in CatalogService ===")
    plumbing_cables = svc.search("cable", category="Plumbing", limit=20)
    print(
        f"[BUG 1] search('cable', category='Plumbing') returned {len(plumbing_cables)} rows "
        f"(categories={[r['category'] for r in plumbing_cables[:4]]}...)"
    )

    strict_oob = [r["id"] for r in svc.search("cable", limit=5, offset=100)]
    legacy_oob = [r["id"] for r in svc_legacy.search("cable", limit=5, offset=100)]
    legacy_unaligned = [r["id"] for r in svc_legacy.search("cable", limit=5, offset=3)]
    legacy_page0 = [r["id"] for r in svc_legacy.search("cable", limit=5, offset=0)]
    print(
        f"[BUG 2] offset=100, limit=5 -> strict={strict_oob}, legacy={legacy_oob} "
        f"| legacy offset=3 == offset=0: {legacy_unaligned == legacy_page0}"
    )

    print("\n=== 3. Design Weaknesses in CatalogService ===")
    print(f"[WEAKNESS 3] search('wd40') -> {len(svc.search('wd40'))} hits")
    armoured = [(r["id"], r["name"]) for r in svc.search("armoured cable 6mm", limit=5)]
    print(f"[WEAKNESS 3] search('armoured cable 6mm') -> {armoured}")
    calibrated = [r["id"] for r in svc.search("calibrated", limit=5)]
    print(f"[WEAKNESS 3] search('calibrated') (ends with '.' in P-0043) -> {calibrated}")
    copper_tie = [(r["id"], r["name"]) for r in svc.search("copper", limit=5)]
    print(f"[WEAKNESS 4] search('copper') tie-break order -> {copper_tie[:3]}")

    src_async = inspect.getsource(svc.search_async)
    print("[WEAKNESS 5] search_async source:")
    for line in src_async.strip().splitlines():
        print(f"    {line}")

    print("\n=== 4. Data Export Checks ===")
    over_2k = [(r["id"], len(r["description"])) for r in all_rows if len(r["description"]) > 2000]
    print(f"Descriptions > 2000 chars: {over_2k}")
    dirty_codes = [
        (r["id"], repr(r["code"]))
        for r in all_rows
        if r["code"] != r["code"].strip() or not r["code"].isascii()
    ]
    print(f"Dirty codes (whitespace / non-ASCII): {dirty_codes}")
    null_prices = [r["id"] for r in all_rows if r["price"] is None]
    bad_stock = [(r["id"], r["stock"]) for r in all_rows if r["stock"] in (None, 0)]
    print(f"Null price ids: {null_prices} | Zero/null stock: {bad_stock}")
    print(f"Split categories present: Electrical={sum(r['category']=='Electrical' for r in all_rows)}, Electricals={sum(r['category']=='Electricals' for r in all_rows)}")


if __name__ == "__main__":
    asyncio.run(main())
