# Repository Context & Full Technical Analysis

## 1. What This Repository Is About

This repository is a **starter kit for an AI product-catalog agent pre-task**. It provides a deliberately basic, read-only product catalog data layer, a real-world-style dirty product export, and a 20-query evaluation benchmark.

According to [README.md](README.md), your task is to **build the intelligent agent / search layer on top of `CatalogService`**—including hybrid scoring, confidence thresholds, and disambiguation—while adhering to these constraints:

- **Do not edit `data/products.json` or `catalog/service.py`.**
- Treat `CatalogService` as a third-party service you did not write and cannot patch: verify its actual runtime behaviour against its docstrings/signatures, work around any quirks in your own layer, and report any bugs or data issues you discover in your write-up.
- **Runtime:** Python 3.10+ (zero third-party dependencies in the starter data layer; add agent dependencies to your own `requirements.txt`).

---

## 2. File Structure

| File | Purpose |
|---|---|
| `README.md` | Starter kit instructions, API usage examples, product schema, and rules. |
| `catalog/__init__.py` | Package entrypoint exporting `CatalogService` and `ProductNotFound`. |
| `catalog/service.py` | Data-access layer: JSON loading, naive keyword index (`_KeywordIndex`), and `CatalogService` API. |
| `data/products.json` | 63 product records across 10 categories (industrial hardware, electricals, PPE, plumbing, etc.). |
| `eval/queries.json` | 20 `query` → `expected_id` pairs used to evaluate search/retrieval quality. |
| `.gitignore` | Ignores `__pycache__/`, `*.pyc`, `.pytest_cache/`, and `.env`. |
| `.gitattributes` | Enforces LF line endings (`* text=auto eol=lf`, `*.json text eol=lf`). |

*(Note: this workspace folder does not contain a `.git` repository.)*

---

## 3. Code Walkthrough: `catalog/`

### `catalog/__init__.py`
Exposes the public surface of the `catalog` package:
```python
from catalog.service import CatalogService, ProductNotFound
__all__ = ["CatalogService", "ProductNotFound"]
```

### `catalog/service.py`
The module defines three main components: tokenization/indexing (`_tokenize`, `_KeywordIndex`), exception (`ProductNotFound`), and the service class (`CatalogService`).

#### A. Tokenization & `_KeywordIndex` (lines 25–75)
- **Regex tokenizer:** `_TOKEN = re.compile(r"[a-z0-9.]+")`, applied to `text.lower()`.
  - Splits on spaces, hyphens (`-`), en-dashes (`–`), slashes (`/`), commas, etc.
  - **Preserves dots (`.`) inside tokens.**
- **Indexed fields at `__init__`:**
  - `self._tokens[id]`: `set` of unique tokens from `f'{r["name"]} {r["code"]} {r["description"]}'`. Notice `category` is **not** indexed, and using a `set` removes term frequency.
  - `self._haystack[id]`: `f'{r["name"]} {r["code"]}'.lower()` (used only for exact substring/prefix bonuses; `description` is excluded).
- **`lookup(query)` scoring logic:**
  1. Strips and lowercases `query`. Returns `[]` if empty or if `_tokenize(q)` yields no tokens.
  2. For each product row, computes `overlap = len(q_tokens & self._tokens[rid])`. Rows with `overlap == 0` are skipped.
  3. Base score: `overlap / len(q_tokens)` (in `(0.0, 1.0]`).
  4. Substring bonus: `+1.0` if `q in self._haystack[rid]`.
  5. Prefix bonus: `+0.5` if `self._haystack[rid].startswith(q)`.
  6. Sorts results by `(-score, id)` (descending score, then ascending lexicographical `id` tie-breaker).

#### B. `CatalogService` & `ProductNotFound` (lines 28–30, 78–174)
- `ProductNotFound(KeyError)`: raised by `get_product(product_id)` when `product_id` is absent from `self._by_id`.
- `__init__(products_path=None, *, page_mode="strict")`:
  - Loads JSON from `products_path` or `DEFAULT_DATA_PATH` (`data/products.json`).
  - Builds `self._rows`, `self._by_id`, and `self._index = _KeywordIndex(self._rows)`.
- `search(query, *, category=None, limit=10, offset=0)`:
  - Intended to search catalog rows optionally filtered by `category` and paginated with `limit`/`offset`.
- `search_async(...)`:
  - Awaits `asyncio.sleep(0)` and delegates synchronously to `self.search(...)`.
- `get_product(product_id)`:
  - Returns the product dict by `id` or raises `ProductNotFound(product_id)`.
- `list_categories()`:
  - Returns `sorted({r["category"] for r in self._rows})`.
- `all_products()`:
  - Returns `list(self._rows)` (shallow copy of all 63 dicts in file order).
- `_paginate(rows, *, limit, offset)`:
  - If `limit <= 0`: returns `[]`.
  - If `page_mode == "strict"` (default): returns `rows[offset:offset + limit]`.
  - If `page_mode == "legacy"`: computes `pages = max(1, math.ceil(len(rows) / limit))`, `page = min(offset // limit, pages - 1)`, `start = page * limit`, and returns `rows[start:start + limit]`.

#### C. Verified Bugs & Quirks in `catalog/service.py`
1. **`category` filtering in `search()` is broken (lines 120–129):**
   ```python
   rows = self._rows
   if category:
       rows = [r for r in rows if r["category"] == category]
   logger.debug("catalog.search query=%r category=%r candidates=%d", query, category, len(rows))
   hits = self._index.lookup(query)
   ```
   `rows` is filtered only for the debug log—`_index.lookup(query)` still searches all 63 rows and ignores `category`. Calling `svc.search("cable", category="Plumbing")` returns 10 results instead of 0.
2. **`page_mode="legacy"` pagination loops the last page & snaps offsets (lines 169–173):**
   Because `page = min(offset // limit, pages - 1)`, passing an `offset` past the end of `hits` clamps to the last page instead of returning `[]` (e.g., for `"cable"`, `offset=100, limit=5` returns `['P-0015', 'P-0016', 'P-0022']` in `"legacy"` mode vs `[]` in `"strict"` mode). Non-multiple offsets also get floored to the page boundary (`offset // limit`).
3. **Tokenizer edge cases (`[a-z0-9.]+`):**
   - Keeps trailing sentence periods glued to words in descriptions (e.g., `"calibrated."`, `"shank."`, `"box."`, `"aerosol."`), preventing exact token matches with `"calibrated"`, `"shank"`, `"box"`, `"aerosol"`.
   - Keeps decimal points attached to units (e.g., `"6.0mm"` does not match `"6mm"`, `"1.5mm"` does not match `"1.5"`).
   - Splits hyphenated/slashed SKUs/brands into separate tokens (`"WD-40/400ML"` → `["wd", "40", "400ml"]`), so `"wd40"` yields 0 matches.
4. **Tie-breaker favours legacy numeric IDs:**
   Sorting by `(-score, id)` places `"0090012"` / `"0090013"` alphabetically ahead of `"P-0001"` on tied scores.

---

## 4. Dataset Analysis: `data/products.json`

### Schema & Aggregate Stats
Every one of the **63** objects has the exact same 9 keys:

| Field | Type | Observed Values / Range |
|---|---|---|
| `id` | `str` | `"P-0001"`–`"P-0061"`, plus `"0090012"`, `"0090013"` |
| `code` | `str` | Merchandising SKU / legacy code (see anomalies below) |
| `name` | `str` | Display name |
| `category` | `str` | 10 distinct category strings |
| `description` | `str` | Free text, length ranges from 40 chars (`P-0059`) to 3,635 chars (`P-0061`) |
| `price` | `float \| null` | `0.05` to `620.0`, or `null` (2 items) |
| `currency` | `str` | `"MYR"` for all 63 items |
| `uom` | `str` | `PCS` (47), `MTR` (9), `SET` (3), `BOX` (2), `PRS` (1), `ROL` (1) |
| `stock` | `int \| null` | `0` to `12000`, `0` (1 item), `null` (1 item) |

### Categories (10 total)
| Category | Count | ID Range / Rows |
|---|---|---|
| `Cables & Wiring` | 13 | `P-0010`–`P-0022` |
| `Fasteners` | 9 | `P-0001`–`P-0009` |
| `Circuit Protection` | 7 | `P-0023`–`P-0029` |
| `Hand Tools` | 7 | `P-0037`–`P-0043` |
| `Safety Equipment` | 6 | `P-0048`–`P-0053` |
| `Electrical` | 5 | `P-0030`–`P-0033`, `0090012` |
| `Electricals` | 4 | `P-0034`–`P-0036`, `0090013` |
| `Power Tools` | 4 | `P-0044`–`P-0047` |
| `Adhesives & Sealants` | 4 | `P-0054`–`P-0057` |
| `Plumbing` | 4 | `P-0058`–`P-0061` |

### Data Quality Findings & Edge Cases in `data/products.json`
1. **Split category names (`Electrical` vs `Electricals`):**
   Both singular (`Electrical`, 5 items) and plural (`Electricals`, 4 items) exist. Category-based filtering or browsing needs to account for both.
2. **Trailing whitespace in `code`:**
   `P-0011` (`PVC Cable 2.5mm`) has `"code": "CBL-PVC-25 "` (trailing space). Exact `code == query` lookups without `.strip()` will fail.
3. **Non-ASCII en-dash (`–`) in `code`:**
   `P-0024` (`MCB 63A Curve C`) has `"code": "MCB–63A–C"` using Unicode U+2013 en-dashes rather than ASCII `-` (unlike `P-0023` `"MCB-63A-C"`). This is the only non-ASCII field in the entire dataset.
4. **Case-colliding SKUs across distinct products:**
   `P-0030` (`Switched Socket 2 Gang 13A`, `price: 14.5`) has `"code": "SW-2G-13A"`, while `P-0031` (`Switched Socket 2 Gang 13A Metal Clad`, `price: 19.8`) has `"code": "sw-2g-13a"`. Normalizing codes by case without checking `name`/`id` would conflate two different SKUs.
5. **Swapped `code` and `name`:**
   `P-0055` has `"code": "Multi Purpose Lubricant Spray"` and `"name": "WD-40/400ML"`—the product description/type is in `code` and the brand/size SKU is in `name`.
6. **Legacy placeholder row colliding with real product (`P-0042` vs `P-0043`):**
   - `P-0042`: `code="HT-TQW-BRAND"`, `name="TORQMAX"`, `description="Brand listing carried over from the legacy catalogue. No specification recorded."`, `price=265.0`, `stock=40`.
   - `P-0043`: `code="TORQMAX"`, `name="Torque Wrench 1/2 inch Drive 40-210Nm"`, `description="Click-type torque wrench, half inch drive, 40 to 210 Nm, calibrated."`, `price=265.0`, `stock=40`.
   In `eval/queries.json`, querying `"TORQMAX"` expects **`P-0043`**, not the stub `P-0042`. However, `CatalogService.search("TORQMAX")` ranks `P-0042` #1 because its `name` starts with `"TORQMAX"` (`+0.5` `startswith` bonus).
7. **Legacy numeric IDs (`0090012`, `0090013`):**
   The last two records (`LGC-BUSBAR-100` and `LGC-ENCL-IP65`) use 7-digit zero-padded IDs instead of `P-XXXX` and note `"Legacy catalogue row."` in their descriptions.
8. **Null prices (`price: null`):**
   - `P-0053` (`Safety Boots Size 7`, `stock: 75`, `"Price under review with supplier."`).
   - `0090012` (`Copper Busbar 100A`, `stock: 40`).
   Any quoting/checkout/totaling logic must guard against `None` prices.
9. **Out-of-stock & discontinued items (`stock: 0` and `stock: null`):**
   - `P-0028` (`Distribution Board 8 Way SPN`) has `stock: 0`.
   - `P-0008` (`Self Tapping Screw 4 x 30mm`) has `stock: null` and description `"Discontinued line. Pan head self-tapping screw, Phillips drive."`.
10. **Cross-product mention causing keyword false positives:**
    `P-0028` (`Distribution Board 8 Way SPN`) includes `"populate with MCB 63A Curve C or lower-rated devices"` in its description, so queries for `"MCB 63A Curve C"` also match the distribution board.
11. **Duplicate display names requiring disambiguation:**
    `P-0017` (`CBL-GLD-PG16`, Nylon, `price: 1.3`) and `P-0018` (`CBL-GLD-PG16-BR`, Brass, `price: 1.55`) both have `"name": "Cable Gland PG16"`.
12. **Duplicated description text (`P-0061`):**
    `P-0061` (`Gate Valve 50mm`) is 3,635 characters long because the entire paragraph from `"Body material grey cast iron GG25..."` through `"Country of origin Malaysia. "` appears verbatim twice inside `description`.
13. **Pack-size / UOM ambiguity:**
    Some `PCS`-priced items mention multi-unit packaging in descriptions (e.g., `P-0019` Cable Tie 200mm has `uom: "PCS"`, `price: 0.05`, description `"Bag of 100."`; `P-0020` Cable Trunking has `uom: "MTR"`, `price: 4.5`, description `"2 metre length."`; `P-0015` Cat6 Cable is `uom: "BOX"`, `price: 420.0`, `"305 metre pull box."`; `P-0050` Nitrile Gloves is `uom: "BOX"`, `price: 35.0`, `"box of 100"`).

---

## 5. Evaluation Dataset (`eval/queries.json`) & Baseline Results

`eval/queries.json` contains **20** test queries mapped to their ground-truth `expected_id`.

Running all 20 queries directly through `CatalogService().search(query, limit=63)` gives:
- **Top-1 accuracy:** `10 / 20` (50%)
- **Top-5 recall:** `12 / 20` (60%)
- **Overall recall (anywhere in results):** `14 / 20` (70%)

### Per-Query Baseline Breakdown

| # | Query | Expected ID | Expected Product | Baseline Rank | Baseline Top 3 | Notes / Challenge |
|---|---|---|---|---|---|---|
| 1 | `hex bolt m12 50` | `P-0001` | Hex Bolt M12 x 50mm | **1** | `P-0001, P-0002, P-0003` | Exact token match (`50mm` vs `50` partial). |
| 2 | `FST-HB-M12X50` | `P-0001` | Hex Bolt M12 x 50mm | **1** | `P-0001, P-0002, P-0003` | Exact SKU lookup. |
| 3 | `18 watt led panel` | `P-0032` | LED Panel Light 18W | **1** | `P-0032, P-0033, P-0014` | Matches `"18 watt"` in description. |
| 4 | `heavy duty galvanised hex bolt m12` | `P-0002` | Hex Bolt M12 x 50mm HD | **1** | `P-0002, P-0001, P-0009` | Matches `"heavy"`, `"duty"`, `"galvanised"` in description. |
| 5 | `CBL-PVC-25` | `P-0011` | PVC Cable 2.5mm | **1** | `P-0011, P-0012, P-0020` | `P-0011` code has trailing space (`"CBL-PVC-25 "`). |
| 6 | `mcb 63 amp c curve` | `P-0024` | MCB 63A Curve C | **1** | `P-0024, P-0023, P-0025` | `P-0024` code uses en-dashes (`MCB–63A–C`). |
| 7 | `armoured cable 6mm` | `P-0022` | Armoured Cable 6.0mm | **2** | `P-0013, P-0022, P-0010` | `"6mm"` fails to match `"6.0mm"`, so `P-0013` (`4.0mm`) wins tie-break by ID. |
| 8 | `brass cable gland pg16` | `P-0018` | Cable Gland PG16 | **1** | `P-0018, P-0017, P-0010` | Differentiates `P-0018` (brass) from `P-0017` (nylon) via description. |
| 9 | `TORQMAX` | `P-0043` | Torque Wrench 1/2 inch Drive 40-210Nm | **2** | `P-0042, P-0043` | Legacy stub `P-0042` (`name="TORQMAX"`) beats `P-0043` (`code="TORQMAX"`). |
| 10 | `wd40` | `P-0055` | WD-40/400ML | **None** | `[]` | Tokenization splits `WD-40/400ML` into `wd`, `40`, `400ml`; `wd40` misses. |
| 11 | `elcb` | `P-0026` | RCCB 40A 30mA | **None** | `[]` | Domain synonym (`ELCB` vs `RCCB`). |
| 12 | `hard hat with vents` | `P-0049` | Safety Helmet Vented | **10** | `P-0016, P-0020, P-0028` | Only stopword `"with"` overlaps; `"hard hat"`/`"vents"` miss `"Safety Helmet"`/`"Vented"`. |
| 13 | `rust loosener can` | `P-0055` | WD-40/400ML | **None** | `P-0061` | Pure semantic/use-case query (`can` matches `P-0061` only). |
| 14 | `disposable hand protection` | `P-0050` | Nitrile Gloves Box 100 | **None** | `P-0029` | Pure semantic query (`protection` matches `P-0029` only). |
| 15 | `fluorescent worker jacket` | `P-0052` | High Visibility Vest | **None** | `[]` | Synonym/semantic query (`High Visibility Vest`). |
| 16 | `spike arrestor for switchboard` | `P-0029` | Surge Protection Device Type 2 40kA | **7** | `P-0002, P-0007, P-0009` | Only stopword `"for"` overlaps (`arrestor` vs `arrester`, `spike` vs `surge`). |
| 17 | `dynabolt` | `P-0007` | Anchor Bolt 10 x 100mm | **None** | `[]` | Brand/colloquial term (`dynabolt` vs `Anchor Bolt` / `expansion anchor`). |
| 18 | `tape measure 5m` | `P-0041` | Measuring Tape 5m | **1** | `P-0041, P-0052, P-0057` | Reordered keywords (`tape`, `5m` overlap). |
| 19 | `8 way distribution board` | `P-0028` | Distribution Board 8 Way SPN | **1** | `P-0028, P-0004, P-0029` | Expected item has `stock: 0`. |
| 20 | `steel toe boots size 7` | `P-0053` | Safety Boots Size 7 | **1** | `P-0053, P-0013, P-0022` | Expected item has `price: null`. |

---

## 6. Key Takeaways for Building the Agent Layer

Because `CatalogService` and `data/products.json` are fixed, any agent/search layer built on top of `CatalogService` should account for:

1. **Retrieval & Normalization:**
   - Do **not** rely on `CatalogService.search(..., category=...)` for category filtering—apply category filtering in your own layer (and handle `Electrical` vs `Electricals`).
   - Normalize SKUs and units before lexical matching: strip whitespace, normalize Unicode dashes (`–` → `-`), handle hyphen/slash removal (`wd40` ↔ `WD-40`), and normalize numeric formats (`6mm` ↔ `6.0mm`).
   - Combine lexical/BM25/fuzzy matching with **semantic search (embeddings or LLM query expansion/reranking)** to bridge domain synonyms (`elcb` → `RCCB`, `dynabolt` → `Anchor Bolt`, `hard hat` → `Safety Helmet`, `spike arrestor` → `Surge Protection Device`, `rust loosener can` → `WD-40/400ML`).
2. **Scoring, Filtering & Disambiguation:**
   - Demote or filter legacy brand-only placeholders (`P-0042` `"No specification recorded."`) and discontinued items (`P-0008`).
   - Boost `code`/`name` matches over incidental `description` mentions (e.g., `P-0028` mentioning `MCB 63A Curve C`).
   - Detect ambiguous queries/products (e.g., `Cable Gland PG16` nylon vs brass; `Switched Socket 2 Gang 13A` standard vs metal clad; `Hex Bolt M12 x 50mm` zinc-plated vs HD galvanised) and ask clarifying questions or present options clearly.
   - Surface operational caveats accurately when answering users: `stock: 0` (`P-0028`), `stock: null` / discontinued (`P-0008`), `price: null` (`P-0053`, `0090012`), and UOM/pack details.
