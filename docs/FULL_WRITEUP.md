# Full Write-up: Product Catalog Research Agent

## Table of Contents
1. [Project Overview and Setup](#1-project-overview-and-setup)
2. [Scoring Formula](#2-scoring-formula)
3. [CatalogService Verification](#3-catalogservice-verification)
4. [Recommendations and Analysis](#4-recommendations-and-analysis)
5. [Eval Numbers (20 Queries)](#5-eval-numbers-20-queries)
6. [Kev on or Off, Local or Cloud](#6-kev-on-or-off-local-or-cloud)
7. [Invented product_id and Quantities](#7-invented-product-id-and-quantities)
8. [One Thing to Improve](#8-one-thing-to-improve)
9. [Experiments After the Brief](#9-experiments-after-the-brief)
Appendix A: Environment & Library APIs
Appendix B: Recommended Next Steps

---

## 1. Project Overview and Setup

**Setup:** `create_agent` + `qwen3:4b-instruct-2507` on Ollama (RTX 5050 laptop, 8 GB), or any OpenAI-compatible cloud model; embeddings `bge-small-en-v1.5` on CPU; optional Kev-0.8B as a reranker or as the whole search. Every number below comes from `eval/run_eval.py`, `eval/run_agent_eval.py`, `scripts/benchmark_model.py`, `scripts/probe_catalog_service.py` or `demo/run_demos.py`.

### How I got here

I built the first version (state, tools, hybrid search, middleware, eval), and it scored 16/20 on the eval. Before writing this up I ran an AI-assisted review of the whole repo. It gave me a list of problems ranked by severity and an order to fix them in: the 2,000-char cap first, then the missing demo and write-up, then the holes this document has to be honest about, then cleanup. I worked through that list. When I tried the CLI myself, replies were slow and the model's reasoning was leaking into them. The cause: `qwen3:4b` on Ollama is now the 2507 *thinking* build, which ignores `think=false` (381 tokens / 6.0 s against 27 tokens / 0.42 s for the same tool call on `qwen3:4b-instruct-2507`, which I switched to). Ollama's default 4,096-token context was also silently dropping the system prompt in longer chats, so I raised it to 8,192. I rebuilt the CLI to show every tool call and where the time goes, which surfaced the problems in Q4 that unit tests couldn't catch. Smaller fixes (Kev client sending the wrong request format, invented categories turning searches into `not_found`, tests bypassing the tool schema) are in the commit history.

I also incorporated the session log notes from the original `write-up.md`, which documented the user's initial prompt to capture all messages and recommendations into `@[write-up.md]`, the hardware note about the RTX 3050 (4GB VRAM) limitations, and the tool specifications from the Section-2 image (`search_products`, `get_product_details`, `add_to_shortlist`, `get_shortlist`).

### Hardware note

My laptop has an RTX 3050 (4GB VRAM) which cannot run the full evals involving the Qwen3 1.7B model + Kev reranker simultaneously. I am testing with another laptop (friend's machine) with better GPU resources. Two scripts are provided:
- `scripts/setup_for_eval.py` — prepares the environment (installs deps, pulls qwen3:1.7b model) on any machine, notes VRAM limitations
- `scripts/run_friend_eval.py` — runs the full hybrid eval benchmark (baseline + before/after tuning) on a machine with sufficient VRAM, or on a friend's laptop

---

## 2. The Scoring Formula

```
score = w_kw·kw + w_sem·sem (+ w_kev·kev if Kev answered; weights re-normalized to sum 1)
        + 0.35 if exact   (query == code, name or product ID after normalization)
        + 0.12 if both    (product in the top 5 of both the keyword and the semantic leg)
        − 0.30 if stub    ("No specification recorded" rows such as P-0042)
```

- **kw**: share of query tokens found in name+code, or 0.55 × the share found only in the description (so P-0028's description mentioning "MCB 63A Curve C" can't beat the real MCB). Plus a phrase boost when the query is a substring of the name/code (+0.25), or of its squashed form (+0.45, which makes `wd40` find `WD-40/400ML`). Set to 1.0 on an exact match.
- **sem**: cosine similarity from bge-small over `name | code | category | description`.
- Shipped weights: **w_kw 0.35, w_sem 0.65**, w_kev 0.30 when Kev is on.

### Decision thresholds

Auto-select only if score ≥ **0.72** *and* it leads the runner-up by ≥ **0.10** *and* the top two don't share a display name (unless the query is the exact code). Otherwise, anything ≥ 0.28 goes back as `needs_clarification` (top 5). Below that it's `not_found`, with the category list as suggestions.

### Why these numbers

I chose them to buy precision. A wrong auto-select silently puts the wrong product in someone's shortlist. An extra clarification costs one turn. In both eval runs every auto-select was correct (10/10). The price is that half the eval queries need a clarification turn, including six whose rank-1 result was already right. The thresholds are hand-picked on 20 queries, and "confidence" is a clipped score, not a calibrated probability.

### When auto-select goes wrong

(a) Near-twins. With Kev on, "Cable Gland PG16" auto-selected the nylon P-0017 at confidence 1.00, although P-0018 (brass) has the same name. Kev-0.8B just preferred one. That case is why the same-name rule exists. Twins with *different* names (Hex Bolt M12×50 zinc vs HD) can still auto-select.

(b) The stub P-0042 outranked the real TORQMAX until I added the penalty.

(c) A vague query whose semantic neighbour happens to stand alone, e.g. a safety-goggles hit for "hard hat with vents". It doesn't reach 0.72 today, but nothing stops a future catalog row from getting there.

### 2,000-char cap

I always keep id, code, name, price, currency, uom, stock and caveats. I drop description text first, because it's the only unbounded field and the least useful for picking. It's de-duplicated (P-0061 repeats its paragraph, 3,635 chars), then cut to 900 chars in details, 80 per clarification choice, and left out of the shortlist entirely. `tools/guard.py` trims further if needed and sets `truncated: true`. The review caught a bug: the guard measured compact JSON, but ToolNode sends dicts with spaces, so a 13-item shortlist went out at 2,129 chars. It now measures exactly what is sent.

---

## 3. What I verified about `CatalogService`

Checked with `scripts/probe_catalog_service.py` after reading the source.

| Finding | Kind | Evidence |
|---|---|---|
| `category=` is ignored: the filtered `rows` only feed a debug log, and `lookup()` searches everything | **bug** | `search("cable", category="Plumbing")` → 13 rows, all *Cables & Wiring* |
| `page_mode="legacy"` clamps out-of-range offsets to the last page and floors unaligned offsets | **bug** | `offset=100, limit=5` → strict `[]`, legacy `['P-0015','P-0016','P-0022']`; legacy `offset=3` == `offset=0` |
| Tokenizer `[a-z0-9.]+` keeps trailing periods and decimals and splits on `-`/`/` | weakness | `search("wd40")` → 0 hits; `search("calibrated")` → 0 hits; `armoured cable 6mm` ranks 4.0mm above 6.0mm |
| Ties sort by id string, so legacy `0090012` comes before `P-…` | weakness | `search("copper")` → Copper Busbar `0090012` first |
| `search_async` is `await asyncio.sleep(0)` + the sync call, so it blocks the loop | weakness | source; fine at 63 rows, not at scale |
| `category` is not indexed; token sets drop term frequency | weakness | source |

These held: `search == search_async`, all 63 ids round-trip through `get_product`, a missing id raises `ProductNotFound`, and `list_categories()` matches `all_products()`. Data issues handled in my layer: `Electrical`/`Electricals`, a trailing space (P-0011) and en-dashes (P-0024) in codes, swapped code/name (P-0055), case-colliding codes on *different* products (P-0030/P-0031, never merged), null prices, stock 0, and a discontinued line with null stock. Because of the category bug and the tokenizer, I don't call `CatalogService.search` at all. I build my own index from `all_products()` and only use `get_product` for lookups.

---

## 4. Recommendations and Analysis (Merged from write-up.md)

### 4.1 Exact Tool Name Confirmed (`get_shortlist`, not `view_shortlist`)

- `PLAN.md` §5.2 previously guessed `view_shortlist`. It must be renamed to **`get_shortlist`**.
- The task brief §2 has been updated with the exact four-tool specification.

### 4.2 State Design Implication for `get_shortlist`

Because `get_shortlist` **must read agent state, not the product catalog**, every entry stored in `AgentState["shortlist"]` by `add_to_shortlist` needs to snapshot `price`, `currency`, `uom`, `name`, `code`, `id`, and `quantity` at add-time. That allows `get_shortlist` to compute the running total (`sum(item["price"] * item["quantity"])`) purely from `InjectedState` while remaining null-price-safe (e.g. for `P-0053` and `0090012` where `price` is `None`, exclude from numeric subtotal and flag `unpriced_items` / `"price on request"`).

### 4.3 Confidence Scores in `search_products` Output

The spec explicitly states: *"Returns scored results with a confidence."* Ensure every candidate returned by `search_products` (both on auto-select and `needs_clarification`) includes its normalized score / confidence field (within the 2,000-char serialization budget).

### 4.4 Carry Over Earlier `PLAN.md` Fixes

- Do **not** hard short-circuit exact code/name matches before scoring (`P-0030` `"SW-2G-13A"` vs `P-0031` `"sw-2g-13a"`, and `P-0042` vs `P-0043` `"TORQMAX"`). Feed exact match into the scorer (`exact_bonus` minus `placeholder_penalty`) so collisions still go through margin/clarification checks.
- Update `seen_product_ids` on **both** `selected` and `needs_clarification` (and in `get_product_details` if returning `Command` or updating state) so users can add a clarified choice directly without hitting an invented-ID false rejection.
- Add an optional `replace: bool = False` (or clear/reset support) on `add_to_shortlist` so the reducer's `replace` signal is reachable via the tool as well as unit tests.
- Keep Kev-0.8B strictly optional (build the 2-leg `keyword + CPU embeddings` scorer first to respect the 1-day timebox).

### 4.5 Recommended Next Steps

1. **Update `PLAN.md`** to rename `view_shortlist` → `get_shortlist`, snapshot `price`/`currency`/`uom` in shortlist state, include confidence scores in `search_products`, update `seen_product_ids` on `needs_clarification`, and remove the blind exact-match short-circuit.
2. **Verify Environment & Library APIs** (`langchain==1.0.4`, `langgraph==1.0.3`): check `create_agent`, `AgentState`, `AgentMiddleware.wrap_model_call`, `InjectedState`, `InjectedToolCallId`, and `Command` imports in a quick smoke test.
3. **Build Phase 1 (`scripts/probe_catalog_service.py`)**: programmatically verify all `CatalogService` methods and reproduce the bugs/quirks for Write-up Question 2.
4. **Build Phase 2 (`state/agent_state.py` + `tests/test_reducer.py`)**: implement `AgentState`, `add_shortlist_items` (append, merge/sum quantities, replace signal, immutability), and unit tests.
5. **Build Phase 3 (`services/` + `eval/run_eval.py`)**: normalization, keyword + semantic scorer, and 20-query eval harness (logging failing query names before/after one tuning change).
6. **Build tools/` (`guard.py`, `search.py`, `details.py`, `shortlist.py`) + `tests/test_tools.py`**: tool implementations and tests.
7. **Build agent/` (`prompts.py`, `middleware.py`, `build_agent.py`)**: prompt engineering, middleware, and agent construction.
8. **Build demo/ scripts & real captured transcripts, `requirements.txt`, `README.md`, and final `WRITEUP.md` scaffold populated with real verified numbers.

---

## 5. Eval Numbers (20 Queries)

Each query ends as **auto-select**, **clarify** (top 5 returned) or **not found**. Latency is the search call alone, over the 20 queries, with Kev warmed up first.

| Run | Top-1 | Recall@5 | Auto-select (correct) | Clarify | Not found | Search p50 / max |
|---|---|---|---|---|---|---|
| `CatalogService.search` baseline | 10/20 | 12/20 | — | — | 4 | 0.02 / 0.05 ms |
| BEFORE: w_kw 0.65 / w_sem 0.35 | 13/20 | 13/20 | 10 (10) | 5 | 5 | 7.3 / 10.9 ms |
| **AFTER: w_kw 0.35 / w_sem 0.65** (the one change) | **16/20** | **18/20** | 10 (10) | 10 | 0 | 8.1 / 9.7 ms |
| BEFORE + Kev-0.8B (extra run) | 14/20 | 15/20 | 12 (12) | 4 | 4 | 152 / 183 ms |
| AFTER + Kev-0.8B (extra run) | 16/20 | 18/20 | 12 (12) | 8 | 0 | 152 / 167 ms |

### Where the time goes in one turn (medians, RTX 5050 8 GB, models already loaded)

| Step | Time |
|---|---|
| Semantic leg (bge-small embedding of the query, CPU) | 5.5 ms |
| Keyword leg (63 products) | 1.0 ms |
| Kev-0.8B rerank of the top 10 (when on) | 154 ms (cold start: 18 s) |
| One model call, `qwen3:4b-instruct-2507` (67 tok/s, 0.7 s p50 reply) | 0.3–2 s |
| Full demo turn: 2 model calls + tools | 1.0–6.4 s |
| Same tool call on plain `qwen3:4b` (thinking build) | 6.0 s; worst prompt 110 s / 5,005 tokens |

Search is well under 1% of a turn. The model is the whole latency budget, which is why switching to the non-thinking build mattered and Kev's 150 ms didn't.

### Failure analysis

- **Baseline fails:** armoured cable 6mm, TORQMAX, wd40, elcb, hard hat with vents, rust loosener can, disposable hand protection, fluorescent worker jacket, spike arrestor for switchboard, dynabolt.
- **BEFORE fails:** elcb, hard hat with vents, rust loosener can, disposable hand protection, fluorescent worker jacket, spike arrestor for switchboard, dynabolt.
- **AFTER fails:** hard hat with vents (expected at rank 2, behind Safety Goggles), disposable hand protection (rank 2, behind the *Surge Protection* Device on the word "protection"), rust loosener can (rank 31; P-0055's name is just "WD-40/400ML"), dynabolt (rank 24; a brand name the embedding doesn't know).

What the change did: elcb, fluorescent worker jacket and spike arrestor went from `not_found` to correct. With more weight on the semantic score they cleared the 0.28 floor. All three gains are correct rank-1 inside a clarification, not auto-selects. I didn't add a synonym map (dynabolt→anchor bolt and so on), because that would be fitting the 20 queries. Kev changed no top-1 result. It auto-selected the two hex-bolt queries the plain pipeline asked about, and it added ~150 ms per search (p50 8 ms → 152 ms). It's off by default.

---

## 6. Kev on or off, local or cloud

Both are switches: `SEARCH_MODE=hybrid|rerank|kev` and `AGENT_PROVIDER=local|cloud`, or `/search hybrid|rerank|kev` and `/model local|cloud` inside the CLI, mid-conversation, keeping the shortlist.

### Kev is off by default

What I measured with it on (stock `kev:0.8b-q8_0`):

- **Gains.** Top-1 doesn't change (16/20, same four failures). It gives 2 more correct auto-selects (the hex-bolt queries), which saves a clarification round on those.
- **Speed.** Search goes from 8 ms to 152 ms. That step is 19× slower, but it's ~5% of a 3 s turn. There's an 18 s cold start whenever Ollama has unloaded Kev after idling.
- **Memory.** Kev takes 2.6 GB. The chat model plus Kev use 7.6 of 8.1 GB of VRAM. When a third model was still loaded, Kev got pushed out and took 6.6 s per search.
- **Risk.** It made the one confident wrong auto-select I've seen (the twin glands, Q1).

Two extra auto-selects on 20 queries don't outweigh one confident wrong one, so I measured it and left it off. A 4B Kev might change that, but it won't fit beside the chat model on 8 GB.

### Local is the default, cloud is an option

Local runs with no API key, so anyone can reproduce the demos offline. The cloud path plugs any OpenAI-compatible API (Groq by default) into the same `create_agent`, tools and middleware; only the chat model changes. I added it because the 4B local model is the weakest link (Q4). A larger model is the direct test of whether those failures come from the model or from my agent. On both eval sets the 120B cloud model reaches the same products as the 4B local one, with the same misses.

---

## 7. What stops an invented `product_id`?

In code, two checks in `add_to_shortlist` *and* `get_product_details`:

1. The id must exist (`ProductNotFound` → `product_not_found`).
2. The id must be **grounded**: either a tool returned it in this conversation (`seen_product_ids`, kept by its own reducer) or the user typed it (`id_is_grounded`). Otherwise → `unverified_product_id`.

The review found my first version could be bypassed. `get_product_details` accepted any real id and marked it as seen, and the error from `add_to_shortlist` literally told the model to "call get_product_details first". An invented id was one extra call away from being accepted. Both tools now apply the same check.

### What still gets through

A *real, surfaced* but wrong id. A clarification surfaces five ids, and the model can add option 3 when the user said 2. Ids the user types are trusted as-is.

### The bigger hole wasn't ids, it was actions

Once the CLI showed tool calls, I could see the 4B model replying "Added 3 units ✅" or "P-0002 not found" **without calling any tool**. The state stayed correct; the reply didn't. Ollama ignores `tool_choice`, so I can't force a call. Instead, the middleware retries once when the first model call of a turn skips tools. The reminder goes right after the user's message, because the same text at the end of the system prompt was ignored. When the user answers a clarification, the middleware also spells out option → id, so "2" reliably becomes `get_product_details("P-0018")`. The demos now run on real tool calls, but it's not airtight: I once saw it call `get_product_details` and then claim an add it never made.

### Invented quantities: the same problem, one level down

While using the CLI I picked two options with "can I get 5 and 3". The model fetched both products' details (correct), then **added both to the shortlist with quantity 1**. I had never asked to add anything and never gave a quantity. Every number in its reply was real, so this wasn't a hallucinated fact. It was an action and a quantity nobody asked for. `quantity` defaulted to 1, so the model filled it in silently.

I tried the prompt first: a rule to only add when asked and to ask for a missing quantity, plus making `quantity` a required argument. A live re-test showed that isn't enough. On "add P-0001" the model just passed `quantity=1` itself. So it's enforced in code, the same way as ids: `quantity_is_grounded` only accepts a quantity that appears in the user's **latest message**, as a standalone number or a number word ("5", "five", "a dozen"). Digits inside ids and specs don't count ("P-0001" is not 1, "M12" is not 12). Otherwise the tool returns `quantity_not_given`, and the model asks "How many would you like?".

Using it later I hit the rule being too strict. I'd asked for 6 bolts and picked one from the choices, the agent asked "Would you like to add 6 of these?", and I said "yes". The add was refused, because "yes" has no number in it. So a plain yes ("yes", "ok", "sure", "go ahead") now also accepts a number from the **question** the agent just asked. Only the question counts: in "stock 610. Would you like to add 6?", "yes" approves 6, never 610. The hidden note is now marked internal, and it says picking is not adding.

### Sample re-test table

| User says | Before | After |
|---|---|---|
| "add P-0001 to my shortlist" | added 1 (made up) | tried 1 → `quantity_not_given` → asked "How many?" → "5" → added 5 |
| "options 5 and 3" | (not tested) | details for both, nothing added |
| "add them" (no number) | — | tried 5 (its own guess) → rejected → asked how many |
| "3 of each" | added the same product twice (6) | 3 × P-0004 and 3 × P-0009, correct |
| "can I get 5 and 3" (my CLI session) | details, then added 1 of each | asks whether 5 and 3 are options or quantities; nothing added |

Testing this also exposed a **crash**. When the model fetched both products in one step, the two parallel `get_product_details` calls both wrote `selected_product`, and LangGraph aborted the turn with `InvalidUpdateError`. A last-write-wins reducer fixed it, and there's a test with a scripted model that makes the parallel calls.

### What still gets through

A number in the latest message that means something else. In "add 5 and 3", meaning options, the model could add 5 units of one of them. And a "yes" approves whatever number the agent put in its question, so if the model offers a made-up quantity and the user agrees without reading, it goes through; at least the user saw it. Otherwise only the latest message counts, so a quantity given two messages back is refused and the user is asked again. Number words stop at ten plus "dozen", and "a"/"an" count as 1.

---

## 8. One thing I'd improve with more time

Stop letting the model narrate state changes. Today the reply after an add is free text that *usually* matches the tool result. I'd render confirmations and the shortlist straight from agent state (the CLI's `/shortlist` already does this). And I'd add a post-model check that rejects a reply claiming an action with no matching `ToolMessage` in the turn. That turns "the model said it" into "the state says it", which matters more here than another point of top-1.

---

## 9. What I tried after that, and why

These came after answering the brief. None of them changed the search scoring above.

### 9.1 Which chat model

I wanted to know if the plain `qwen3:4b` was really unusable, so I made it the default and benchmarked it against the instruct build and a cloud model (`scripts/benchmark_model.py`, which now also runs against the cloud API):

| Model | Reply p50 | Worst reply | Tool call | Tool calling |
|---|---|---|---|---|
| `qwen3:4b` (thinking build) | 5.99 s | 87.1 s (5,005 tokens) | 15.85 s | pass |
| `qwen3:4b-instruct-2507` | 0.81 s | 1.39 s | 0.54 s | pass |
| `openai/gpt-oss-120b` on Groq | 0.80 s | 0.92 s | 0.45 s | pass |

All three work; the thinking build is 7× slower per reply and sometimes runs away. I switched the default back to the instruct build. (Groq had also retired `llama-3.3-70b-versatile`, my first cloud default, so the cloud default is now `openai/gpt-oss-120b`.)

### 9.2 Kev as the whole search

Kev is a decision model: it scores a fixed set of options. As a reranker it only sees the hybrid top 10, so I tried giving it the whole catalog and letting it decide alone. The stock Ollama build stops at 512 tokens and the catalog is ~3,000, so I made `kev-full` (same weights, bigger batch). First try, with "none of these" as an option: 11/20 top-1, because Kev often preferred "none" when the right product was its top product pick. As a proper search mode, ranking products only and asking when unsure, it gets **14/20 top-1, 17/20 recall@5, 9/9 correct auto-selects, ~600 ms per search**: below the tuned hybrid search (16/20, 6 ms) on this set. One honest caveat: its pick-or-ask cutoffs (≥ 0.25, lead ≥ 0.15) were set by looking at its confidence on these same 20 queries, which is the kind of fitting I avoided for the synonym map. I accepted that for an experimental mode, and checked it on a set I wrote afterwards (below), where it made no wrong auto-selects either.

### 9.3 Search mode as a switch

`SEARCH_MODE=hybrid|rerank|kev` (default `hybrid`) is independent of `AGENT_PROVIDER=local|cloud`, so any combination works, e.g. the cloud model talking to the user while Kev runs locally inside search. If Kev is down, `kev` mode falls back to hybrid.

### 9.4 A harder eval set of my own

20 queries is a small sample, and I tuned on it. So I wrote 30 more (`eval/queries_hard.json`) in five kinds: trade terms with no word in common with the product ("rawl bolt"), Malay (the catalog prices in MYR: "kipas siling", "pili air"), unit conversions ("100mm grinder"), negation ("m12 bolt, not the galvanised one") and heavy typos. My first draft was too easy: the starter-kit search got 21/30 on it, because the queries reused catalog words. I rewrote it before running anything else, and nothing was tuned on it.

| Search method | Top-1 | Recall@5 | Auto-selected (correct) |
|---|---|---|---|
| `CatalogService.search` | 17/30 | 23/30 | — |
| Hybrid, before tuning | 16/30 | 24/30 | 4 (4) |
| **Hybrid, after tuning** | **18/30** | **28/30** | 8 (8) |
| Hybrid after tuning + Kev reranker | 20/30 | 28/30 | 9 (9) |
| Kev standalone | 22/30 | 25/30 | 4 (4) |

What it told me: the tuning carries over mostly as recall (the right product is in the choices 28/30 times) and only +2 on top-1. The hybrid misses are mostly near-twins at rank 2, and it can't read negation ("not the galvanised one" ranks the galvanised bolt first). Kev standalone wins this set (22/30, all four negations right) after losing the starter-kit one, so neither approach wins everywhere. No mode auto-selected a wrong product on either set. Malay and unit conversions fail almost everywhere. I'm leaving them as future work, because a Malay word list or synonym map written while looking at these 30 queries would only teach to this test.

### 9.5 Local vs cloud, end to end

The search eval never touches the chat model, so it can't compare local and cloud. I wrote `eval/run_agent_eval.py`, which types each query into the whole agent in a fresh conversation and checks where it ended up: picked the right product, asked with the right product among the choices, picked a wrong one, or never searched.

| | Local `qwen3:4b-instruct` | Cloud `gpt-oss-120b` (Groq) |
|---|---|---|
| Starter-kit set: reached the right product | 18/20 | 15/17 (3 not scored, see below) |
| Hard set: reached the right product | 28/30 | 28/30 |
| Picked a wrong product (either set) | 0 | 0 |
| Turn time p50 (starter-kit / hard) | 3.5 s / 4.9 s | 8.4 s / 10.5 s |

Both models miss the same queries (rust loosener can, dynabolt; kipas siling, pili air), and in each case the agent searched and the right product wasn't among the choices search returned. So the remaining misses are search's, not the chat model's: a 30× bigger model doesn't fix them. Local was faster because Groq's free tier allows 8,000 tokens a minute; in the single-call benchmark they're equal.

The agent eval found one real bug, which I fixed. The cloud model sometimes passed the product *code* `CBL-PVC-25` to `get_product_details` as if it were an ID, got "not found", and in one of three tries told the user the product doesn't exist. `get_product_details` now accepts a code when exactly one product has it (codes clash once normalised for P-0030/P-0031 and P-0023/P-0024, and those still return "not found"). I treated this differently from the hard-set misses: it's a wrong answer any user typing a code could get, and the fix changes no search ranking, so it isn't fitting the eval. The same runs showed a cloud request could hang with no timeout; cloud calls now time out after 60 s.

Running these evals used up Groq's free daily cap (200,000 tokens) partway through the final cloud run of the starter-kit set, so 3 of its 20 queries weren't scored. All three were picked correctly in the two earlier full cloud runs of that set.

### Future work from all of this

Malay terms, unit conversions and negation ("not the galvanised one") fail in search for every mode and both models. Each needs a real fix (a Malay word list, unit-aware matching, handling "not" in the query) checked on queries I haven't seen yet, not on these 30.

---

## Appendix A: Environment & Library APIs

(`langchain==1.0.4`, `langgraph==1.0.3`): check `create_agent`, `AgentMiddleware`, `AgentState`, `InjectedState`, `Command` imports in a quick smoke test.

---

## Appendix B: Recommended Next Steps (from write-up.md)

1. **Update `PLAN.md`** to rename `view_shortlist` → `get_shortlist`, snapshot `price`/`currency`/`uom` in shortlist state, include confidence scores in `search_products`, update `seen_product_ids` on `needs_clarification`, and remove the blind exact-match short-circuit.
2. **Verify Environment & Library APIs** (`langchain==1.0.4`, `langgraph==1.0.3`): check `create_agent`, `AgentState`, `AgentMiddleware.wrap_model_call`, `InjectedState`, `InjectedToolCallId`, and `Command` imports in a quick smoke test.
3. **Build Phase 1 (`scripts/probe_catalog_service.py`)**: programmatically verify all `CatalogService` methods and reproduce the bugs/quirks for Write-up Question 2.
4. **Build Phase 2 (`state/agent_state.py` + `tests/test_reducer.py`)**: implement `AgentState`, `add_shortlist_items` (append, merge/sum quantities, replace signal, immutability), and unit tests.
5. **Build Phase 3 (`services/` + `eval/run_eval.py`)**: normalization, keyword + semantic scorer, and 20-query eval harness (logging failing query names before/after one tuning change).

---