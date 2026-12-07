# PLAN.md — Product Catalog Research Agent (Sudu AI pre-task)

> Hand this file to the coding agent. Build exactly what is here, in the order given. Where this file says **VERIFY**, check against the pinned library versions before relying on it. Where it says **CONFIRM**, ask the human.

---

## 0. Goal and grading lens

Build ONE agent with `create_agent` (from `langchain.agents`) that searches a 63-product catalog, handles ambiguous queries via a tool-owned clarification flow, and maintains a shortlist across turns.

The reviewers grade **judgment, not volume**: honest eval numbers (with failing query names), bugs found in `CatalogService`, an explainable scoring formula, and an honest answer about holes. Prefer a finished small thing over an unfinished large one. Time budget: about one working day.

## 1. Hard constraints (do not violate)

- Pin exactly: `langchain==1.0.4`, `langgraph==1.0.3`.
- Use `create_agent` from `langchain.agents`. **Do NOT use `create_react_agent`** from `langgraph.prebuilt` (no middleware parameter).
- Do NOT edit `data/products.json` or `catalog/service.py`. Treat `CatalogService` as a third-party API that cannot be patched.
- Required agent features: system prompt governing tool selection and response behaviour; four tools; state with at least one custom reducer; at least one middleware wrapping the model call; at least one genuinely async tool.
- Tools use `InjectedState` where they read state. Tools return `Dict[str, Any]` or a LangGraph `Command`.
- **Every tool result must serialize to <= 2,000 characters.** Enforce with a final guard.
- Code in separate modules: state, tools, agent, services.
- Deliverables: repo (keep it **private**; CONFIRM wording), `requirements.txt`, README with setup/run, 1-2 page write-up, demo (3 transcripts or recordings).
- AI assistance is allowed, but the write-up must reflect the human's own understanding. Leave clearly marked placeholders for the human to fill in with real numbers and reasoning.

## 2. Starter kit facts (from repo analysis)

Files: `data/products.json` (63 products, 10 categories), `catalog/service.py`, `eval/queries.json` (20 `query -> expected_id` pairs), README. `CatalogService` exposes `search`, `search_async`, `get_product`, `list_categories`, `all_products`; `get_product` raises `ProductNotFound`.

Product schema (9 keys): `id, code, name, category, description, price (float|null), currency, uom, stock (int|null)`.

Baseline `CatalogService.search` scores **10/20 top-1**.

### 2.1 Bugs / quirks in `CatalogService` (verify each with a script; these feed write-up Q2)

| # | Finding | How to prove |
|---|---|---|
| 1 | `category=` filter is a no-op: `rows` is filtered only for a debug log, `lookup()` searches all rows | `search("cable", category="Plumbing")` should return 0 but returns ~10 |
| 2 | `page_mode="legacy"` clamps offsets past the end to the last page and floors non-multiple offsets | `search("cable", limit=5, offset=100)` in legacy vs strict |
| 3 | Tokenizer `[a-z0-9.]+`: trailing periods stick to words; `6mm` != `6.0mm`; `WD-40/400ML` -> `wd`,`40`,`400ml` so `wd40` finds nothing | direct probes |
| 4 | Ties sorted by id string, so legacy ids `0090012`/`0090013` sort before `P-xxxx` | inspect tie cases |
| 5 | `search_async` is `await asyncio.sleep(0)` + sync `search` (not truly async) | read source; compare behaviour |
| 6 | Description indexed but `category` is not; token sets lose term frequency | read source |

Items 1-2 are clear bugs; 3-6 are design weaknesses. Say which is which. Also write a script that checks `search` vs `search_async` return identical results, every id round-trips through `get_product`, and `list_categories` matches `all_products`.

### 2.2 Data traps (handle in MY layer, never by editing data)

| Issue | Handling |
|---|---|
| `Electrical` vs `Electricals` category split | normalize category names before filtering |
| `P-0011` code `"CBL-PVC-25 "` trailing space | strip all codes |
| `P-0024` code uses en-dashes (`MCB–63A–C`) | normalize unicode dashes to `-` |
| `P-0030` code `SW-2G-13A` vs `P-0031` code `sw-2g-13a` are DIFFERENT products | case-insensitive matching is fine; **never dedupe/merge on lowercased code** |
| `P-0055` has `code` and `name` swapped (`name="WD-40/400ML"`) | index code and name symmetrically |
| `P-0042` is a stub (`name="TORQMAX"`, "No specification recorded.") that outranks real `P-0043` (`code="TORQMAX"`) | penalize placeholder rows; this is eval query 9 |
| `P-0061` description is 3,635 chars (paragraph duplicated) | never emit full description; truncate |
| `P-0017`/`P-0018` share name "Cable Gland PG16" (nylon vs brass) | disambiguate by code and material in clarification output |
| null prices (`P-0053`, `0090012`), `stock: 0` (`P-0028`), `stock: null` + discontinued (`P-0008`) | null-safe formatting; surface as caveats |
| `P-0028` description mentions "MCB 63A Curve C" | weight name/code matches above description matches |
| UOM / pack ambiguity (`BOX` of 100, `MTR`, `ROL`) | always include `uom` in tool output |
| Legacy ids `0090012`, `0090013` | treat ids as opaque strings |

## 3. Architecture

```
User message
   |
   v
create_agent  (Qwen3 SLM via Ollama; system prompt governs tool choice)
   |
   v
search_products  (async tool)
   1. normalize query (strip, unicode dashes, 6mm<->6.0mm, wd40<->WD-40)
   2. Stage 1 candidates: keyword + local embeddings (CPU) -> top ~20 (exact matches scored via exact_bonus, never blind short-circuit)
   3. Kev reranks candidates (choice question + "none"); OPTIONAL, falls back if server unreachable
   4. formula: w_kw*kw + w_sem*sem + w_kev*kev + exact_bonus + agreement_bonus - placeholder_penalty
   5. threshold + margin over runner-up -> auto-select | needs_clarification (top 5) | no results
   |
   v
wrap_model_call middleware  (after a needs_clarification tool result, enforce
                             "present the tool's choices verbatim; invent no follow-up questions")
   |
   v
Reply
```

Design rules:
- **Kev is a reranker/decision step inside `search_products`, never the agent LLM.** Kev (jaredpalmer/kev, Apache-2.0, built on Qwen3.5/3.8) is a decision model: it answers `noul` (yes/no), `choice` (1-255 options), `score` questions with calibrated probabilities. It cannot generate text or call tools.
- **The system must work with Kev OFF.** Reviewers must be able to run the repo without a Kev server. If Kev is unreachable, silently fall back to keyword + embeddings.
- **Retrieve, then rerank.** At 63 products Kev may see everything; at 1,000+ it must only see Stage 1 candidates (Kev's 255-option cap; validated context about 8k tokens). Keep Stage 1 a swappable module.
- Do not hard-code answers to eval queries. If a synonym/alias map is added, label it as such and disclose it in the write-up.

## 4. Models and runtime config

Local models via Ollama, selected by environment variables (`AGENT_MODEL`, `AGENT_BASE_URL`, optional API-model fallback behind the same interface).

The human currently runs (measured on their RTX 3050 machine):
- `qwen3:1.7b` (Q4_K_M, 1.3 GB, 40K context): TTFT p50 6.3 s, end-to-end p50 20.9 s, about 16.7 tok/s, **thinking mode on**. Flagged "safe" for the GPU.
- `qwen3:4b` (Q4_K_M, 2.3 GB, 256K context): never run; flagged "marginal" for the GPU.

Guidance:
- **Turn thinking OFF for the agent** (speed). **VERIFY** the mechanism in `langchain-ollama` (a `reasoning` parameter on `ChatOllama`, or Qwen3's `/no_think` soft switch).
- The 1.7B model will be flaky at tool calling (skipping tools, inventing ids, asking its own follow-ups). Mitigate in code, not just in the prompt: validate ids in tools, enforce clarification behaviour in middleware, keep the system prompt short and imperative. Test the three demo flows EARLY on 1.7B; if unreliable, try `qwen3:4b`, then an API model fallback.
- Keep LLM calls per turn low (one to choose a tool, one for the reply). A 63-row search takes milliseconds; LLM generation dominates latency.
- Embeddings: `bge-small-en-v1.5` or `all-MiniLM-L6-v2` via sentence-transformers, **on CPU**, precomputed once at startup and cached. Do not spend GPU VRAM on them.
- Kev: Kev-0.8B is the only size realistic on a 3050 (README: any 4 GB GPU). Running the agent LLM and Kev together on limited VRAM is tight; allow Kev on CPU or off. Kev requires Python 3.12/3.13 and `uv`, so run it as a **separate optional server** (`uv run --extra serve python -m kev.serve --run jaredpalmer/kev-0.8b --port 8009`) and talk to it over HTTP (`POST /v1/systemone`) with `httpx.AsyncClient`. **Do not import Kev into the main environment.**

## 5. Module specs

Suggested layout:

```
product-catalog-agent/
  catalog/ data/ eval/queries.json      # from starter kit, untouched
  state/        agent_state.py          # AgentState + add_shortlist_items
  services/     catalog_adapter.py      # wraps CatalogService, normalization, own index
                normalize.py
                scorer.py               # hybrid formula
                embeddings.py
                kev_client.py           # optional reranker with fallback
  tools/        search.py details.py shortlist.py guard.py
  agent/        build_agent.py prompts.py middleware.py
  eval/         run_eval.py
  scripts/      probe_catalog_service.py
  tests/        test_reducer.py test_normalize.py test_tools.py
  demo/         transcripts
  README.md WRITEUP.md requirements.txt PLAN.md
```

### 5.1 State (`state/agent_state.py`)

```python
class AgentState(TypedDict):   # VERIFY: with create_agent, custom state_schema must extend the library's AgentState TypedDict
    messages: Annotated[list, add_messages]
    selected_product: Optional[Dict[str, Any]]
    shortlist: Annotated[Optional[List[Dict]], add_shortlist_items]
    # recommended extra: seen_product_ids (ids returned by search) for id validation
```

`add_shortlist_items(existing, new)` must:
- handle `existing is None` (initial state) and `new is None`;
- append new items;
- **sum `quantity`** when an item with the same `id` already exists;
- support a **replace signal** (e.g. a sentinel dict `{"__replace__": [...]}` or a dedicated wrapper type) that clears and resets the list;
- never mutate its inputs; be deterministic and order-stable.

Quantity validation belongs in the tool (reducer stays dumb). Write unit tests for: None+items, same-id merge, different ids, replace, replace with empty list, input immutability.

### 5.2 Tools (`tools/`)

Four confirmed tools (from the Section-2 specification):

| Tool | Behaviour |
|---|---|
| `search_products(query, category=None)` | **async**. Hybrid search per section 6. Returns `{status: "selected"\|"needs_clarification"\|"not_found", ...}` with scored results and confidence. On `selected`, updates `selected_product` and `seen_product_ids` via `Command`. On `needs_clarification`, returns top 5 choices (id, code, name, short distinguishing detail, confidence) AND updates `seen_product_ids` via `Command`. On none, returns a friendly message with suggestions (categories, rephrasing). |
| `get_product_details(product_id)` | Looks up via the adapter. `ProductNotFound` -> graceful error dict. Returns trimmed record (`id, code, name, category, price, currency, uom, stock, description` + caveats) within 2,000 chars. Updates `seen_product_ids` via `Command` (or reads/records valid seen ids). |
| `add_to_shortlist(product_id, quantity, replace=False)` | Validates quantity (int, >= 1; reject 0, negatives, floats, bools, absurdly large) and **validates the id** (see 5.4). Snapshots `id, code, name, price, currency, uom, quantity` into the shortlist item so `get_shortlist` needs no catalog lookup. Supports `replace=True` to trigger the reducer's replace signal. Updates `shortlist` via `Command`. |
| `get_shortlist()` | Reads state with `InjectedState` (**never** queries the catalog); returns merged items with quantities and a running total that is **null-price safe** (plus unpriced item warnings). |

Rules:
- Use `InjectedState` to read state; use `Command(update={...})` returning a `ToolMessage` with `InjectedToolCallId` when updating state. **VERIFY** exact imports for langgraph 1.0.3 / langchain 1.0.4.
- **Trimming for the 2,000-char cap:** keep `id, code, name, category, price, currency, uom, stock` plus a description truncated to about 150 chars; drop the description entirely in shortlist views. Pass every result through `guard.py`, which truncates further and sets a `truncated: true` flag if still over 2,000 chars. Document what is dropped and why (write-up).
- Include operational caveats in outputs: `stock == 0` -> "out of stock"; `stock is None` or "discontinued" in description -> "availability unknown/discontinued"; `price is None` -> "price on request".
- The clarification flow: when `search_products` returns `needs_clarification`, **the tool owns the question**. The agent presents the returned choices, the user picks, the agent calls `get_product_details`. The agent must not invent extra follow-up questions.

### 5.3 Middleware (`agent/middleware.py`)

At least one middleware that wraps the model call (**VERIFY** `wrap_model_call` / `AgentMiddleware` API in langchain 1.0.4). Suggested job: inspect the last message; if it is a `ToolMessage` from `search_products` with `status == "needs_clarification"`, swap in a stricter system-prompt addendum ("List these options exactly as returned, ask the user to choose one, ask nothing else"). May also trim/limit message history for the small model. Optional: route the final reply turn to a different model; do not require a second model (VRAM).

### 5.4 Invented `product_id` (write-up Q4)

Default behaviour of a plain tool: nothing stops the model from calling `add_to_shortlist` with an invented id. Implement and document defence in depth:
1. `add_to_shortlist` verifies the id exists via the adapter (`ProductNotFound` -> graceful error).
2. Track ids returned by search/details in state (`seen_product_ids`); reject ids never surfaced in this conversation.
Be honest in the write-up about what remains possible (e.g. a real id the user never saw; model picking the wrong real id).

### 5.5 System prompt (`agent/prompts.py`)

Short and imperative. Must cover: when to call each tool; always search before details/add; never invent ids or products; after `needs_clarification` present exactly the tool's choices and stop; do not ask own follow-ups; report errors plainly; always mention stock/price caveats; keep replies brief.

## 6. Hybrid search and scoring (`services/scorer.py`)

Legs:
1. **Keyword:** substring/regex on normalized `name` and `code` (and squashed forms, e.g. `wd40` vs `WD-40/400ML`); description matches count less; number/unit normalization (`6mm` ~ `6.0mm`).
2. **Semantic:** embedding cosine similarity over `name + code + category + short description`.
3. **Kev (optional):** `choice` question over candidates plus a `none` option; use option ids/codes as labels (names collide, e.g. `P-0017`/`P-0018`) and `name + description` as option descriptions; use the returned probability.

Initial formula (starting guesses; tune with the eval, do not present as derived):

```
score = w_kw*kw + w_sem*sem + w_kev*kev
        + exact_bonus   (query equals normalized code or name)
        + agreement_bonus (keyword and semantic/Kev both rank the product in their top-k)
        - placeholder_penalty (stub/legacy rows with "No specification recorded")
```

Decision rule: **auto-select** only if `score >= T_high` AND `score - runner_up >= margin`; else if any results -> `needs_clarification` with top 5; else `not_found`. Consider adaptive weights: SKU-like queries (digits/hyphens/code match) lean keyword; natural-language queries lean semantic/Kev. Keep every weight/threshold in one config object so the tuning change is a one-line diff.

Be ready to explain when auto-select goes wrong: near-twin products (Cable Gland nylon/brass, Switched Socket standard/metal-clad, Hex Bolt zinc/HD), a stub outranking the real product, and confident-but-wrong keyword hits on incidental description text.

Known-hard eval queries (no lexical overlap): `elcb`, `dynabolt`, `hard hat with vents`, `fluorescent worker jacket`, `rust loosener can`, `disposable hand protection`, `spike arrestor for switchboard`. Do not expect all to pass; report honestly which fail and why.

## 7. Eval (`eval/run_eval.py`)

- Run `search_products` (the retrieval core, no LLM) over all 20 queries in `eval/queries.json`.
- Report top-1 accuracy (both rank-1 candidate accuracy and auto-select decision accuracy) for: (a) the plain `CatalogService.search` baseline (expected 10/20), (b) my pipeline BEFORE one tuning change, (c) AFTER it.
- **Print the names of failing queries for every run**, plus expected vs got. Two runs with equal totals can fail different queries; show a per-query diff between runs.
- Candidate tuning change: Kev on vs off (or a weight/threshold change). Change exactly one thing.
- Also report recall@k of Stage 1 separately, so retrieval misses are distinguishable from ranking misses.

## 8. Demo (`demo/`)

Three short transcripts (or recordings):
1. Ambiguous search -> clarification choices -> user picks -> details.
2. State across turns: add items over several messages, then view shortlist with merged quantities.
3. One handled error (unknown product or invalid quantity).

Optional bonus (pick at most one, only if time remains): batch operations ("add 5 of A and 3 of B" in one turn) or a `load_category_info` tool for progressive disclosure.

## 9. Write-up scaffold (`WRITEUP.md`, 1-2 pages, no diagram)

Leave placeholders for the human to complete in their own words:
1. **Scoring formula** — weights, thresholds, why, trade-off, when auto-select goes wrong. `[HUMAN: fill]`
2. **What I verified about `CatalogService`** — table from section 2.1 with how each was found. `[HUMAN: confirm each by running the probe script]`
3. **Eval numbers** — before/after plus failing query names. `[HUMAN: paste real output]`
4. **Invented product_id hole** — what stops it (section 5.4) and what does not. `[HUMAN: fill]`
5. **One improvement** — e.g. scaling to 1,000-10,000+ products: retrieve-then-rerank with a vector index and inverted index, Kev only on the top 20-50 candidates (255-option cap, ~8k-token validated context), measure Stage 1 recall@k separately, never use `CatalogService.search` as the backend at scale. `[HUMAN: fill]`

Do not invent numbers. Every number in the write-up must come from a real run.

## 10. Build order and acceptance criteria

| # | Phase | Done when |
|---|---|---|
| 1 | `scripts/probe_catalog_service.py` | Each bug in 2.1 reproduced with printed evidence; sync vs async, id round-trip, category checks pass/fail reported |
| 2 | State + reducer + tests | All reducer tests pass |
| 3 | Normalization + keyword + embeddings + scorer + `eval/run_eval.py` | Baseline and pipeline numbers printed with failing query names |
| 4 | **Kev spike** (optional) | Kev-0.8B run on the 20 queries; keep only if it helps; fallback path tested with the server off |
| 5 | Tools + middleware + agent on `qwen3:1.7b` (thinking off) | All three demo flows work; `needs_clarification` shows tool's choices only |
| 6 | One tuning change | Before/after eval recorded with failing query diff |
| 7 | README, `requirements.txt`, demos, write-up draft | A fresh clone runs end-to-end following the README without Kev |

## 11. Risks

- Small local model unreliable at tool calling: keep the API-model fallback behind config; enforce rules in code.
- Kev-0.8B is the weakest Kev; it may hurt as well as help. Decide from the eval, not from assumption.
- 3050 VRAM is tight; embeddings on CPU; Kev optional.
- Over-tuning to 20 queries: change one thing, disclose any alias map.
- Repo visibility: keep private (**CONFIRM**; task wording was truncated).

## 12. Open items for the human

1. ~~CONFIRM the four tool names/signatures~~ — **Confirmed:** `search_products`, `get_product_details`, `add_to_shortlist`, `get_shortlist`.
2. **CONFIRM** private-repo requirement and submission steps (upload via the assessment link; GitHub link plus demo).
3. **CONFIRM** GPU VRAM (4, 6 or 8 GB) to decide whether `qwen3:4b` and Kev-0.8B can run together.
