# Write-up: Product Catalog Research Agent

Setup: `create_agent` + `qwen3:4b-instruct-2507` on Ollama (RTX 5050 laptop, 8 GB), embeddings
`bge-small-en-v1.5` on CPU, optional Kev-0.8B reranker. Every number below comes from
`eval/run_eval.py`, `scripts/probe_catalog_service.py` or `demo/run_demos.py`.

## How I got here

I built the first version (state, tools, hybrid search, middleware, eval), and it scored 16/20
on the eval. Before writing this up I ran an AI-assisted review of the whole repo. It gave me a
list of problems ranked by severity and an order to fix them in: the 2,000-char cap first, then
the missing demo and write-up, then the holes this document has to be honest about, then cleanup.
I worked through that list. When I tried the CLI myself, replies were slow and the model's
reasoning was leaking into them. The cause: `qwen3:4b` on Ollama is now the 2507 *thinking*
build, which ignores `think=false` (381 tokens / 6.0 s against 27 tokens / 0.42 s for the same
tool call on `qwen3:4b-instruct-2507`, which I switched to). Ollama's default 4,096-token context
was also silently dropping the system prompt in longer chats, so I raised it to 8,192. I rebuilt
the CLI to show every tool call and where the time goes, which surfaced the problems in Q4 that
unit tests couldn't catch. Smaller fixes (Kev client sending the wrong request format, invented
categories turning searches into `not_found`, tests bypassing the tool schema) are in the commit
history.

## 1. The scoring formula

```
score = w_kw·kw + w_sem·sem (+ w_kev·kev if Kev answered; weights re-normalized to sum 1)
        + 0.35 if exact   (query == code, name or product ID after normalization)
        + 0.12 if both    (product in the top 5 of both the keyword and the semantic leg)
        − 0.30 if stub    ("No specification recorded" rows such as P-0042)
```

- **kw**: share of query tokens found in name+code, or 0.55 × the share found only in the
  description (so P-0028's description mentioning "MCB 63A Curve C" can't beat the real MCB).
  Plus a phrase boost when the query is a substring of the name/code (+0.25), or of its squashed
  form (+0.45, which makes `wd40` find `WD-40/400ML`). Set to 1.0 on an exact match.
- **sem**: cosine similarity from bge-small over `name | code | category | description`.
- Shipped weights: **w_kw 0.35, w_sem 0.65**, w_kev 0.30 when Kev is on.

**Decision.** Auto-select only if score ≥ **0.72** *and* it leads the runner-up by ≥ **0.10**
*and* the top two don't share a display name (unless the query is the exact code). Otherwise,
anything ≥ 0.28 goes back as `needs_clarification` (top 5). Below that it's `not_found`, with the
category list as suggestions.

**Why these numbers, and the trade-off.** I chose them to buy precision. A wrong auto-select
silently puts the wrong product in someone's shortlist. An extra clarification costs one turn. In
both eval runs every auto-select was correct (10/10). The price is that half the eval queries
need a clarification turn, including six whose rank-1 result was already right. The thresholds
are hand-picked on 20 queries, and "confidence" is a clipped score, not a calibrated probability.

**When auto-select goes wrong.** (a) Near-twins. With Kev on, "Cable Gland PG16" auto-selected the
nylon P-0017 at confidence 1.00, although P-0018 (brass) has the same name. Kev-0.8B just
preferred one. That case is why the same-name rule exists. Twins with *different* names (Hex Bolt
M12×50 zinc vs HD) can still auto-select. (b) The stub P-0042 outranked the real TORQMAX until I
added the penalty. (c) A vague query whose semantic neighbour happens to stand alone, e.g. a
safety-goggles hit for "hard hat with vents". It doesn't reach 0.72 today, but nothing stops a
future catalog row from getting there.

**2,000-char cap.** I always keep id, code, name, price, currency, uom, stock and caveats: they're
what you decide on. I drop description text first, because it's the only unbounded field and the
least useful for picking. It's de-duplicated (P-0061 repeats its paragraph, 3,635 chars), then cut
to 900 chars in details, 80 per clarification choice, and left out of the shortlist entirely.
`tools/guard.py` trims further if needed and sets `truncated: true`. The review caught a bug: the
guard measured compact JSON, but ToolNode sends dicts with spaces, so a 13-item shortlist went out
at 2,129 chars. It now measures exactly what is sent.

## 2. What I verified about `CatalogService`

Checked with `scripts/probe_catalog_service.py` after reading the source.

| Finding | Kind | Evidence |
|---|---|---|
| `category=` is ignored: the filtered `rows` only feed a debug log, and `lookup()` searches everything | **bug** | `search("cable", category="Plumbing")` → 13 rows, all *Cables & Wiring* |
| `page_mode="legacy"` clamps out-of-range offsets to the last page and floors unaligned offsets | **bug** | `offset=100, limit=5` → strict `[]`, legacy `['P-0015','P-0016','P-0022']`; legacy `offset=3` == `offset=0` |
| Tokenizer `[a-z0-9.]+` keeps trailing periods and decimals and splits on `-`/`/` | weakness | `search("wd40")` → 0 hits; `search("calibrated")` → 0 hits; `armoured cable 6mm` ranks 4.0mm above 6.0mm |
| Ties sort by id string, so legacy `0090012` comes before `P-…` | weakness | `search("copper")` → Copper Busbar `0090012` first |
| `search_async` is `await asyncio.sleep(0)` + the sync call, so it blocks the loop | weakness | source; fine at 63 rows, not at scale |
| `category` is not indexed; token sets drop term frequency | weakness | source |

These held: `search == search_async`, all 63 ids round-trip through `get_product`, a missing id
raises `ProductNotFound`, and `list_categories()` matches `all_products()`. Data issues handled in
my layer: `Electrical`/`Electricals`, a trailing space (P-0011) and en-dashes (P-0024) in codes,
swapped code/name (P-0055), case-colliding codes on *different* products (P-0030/P-0031, never
merged), null prices, stock 0, and a discontinued line with null stock. Because of the category bug and the
tokenizer, I don't call `CatalogService.search` at all. I build my own index from
`all_products()` and only use `get_product` for lookups.

## 3. Eval numbers (top-1 on the 20 queries)

Each query ends as **auto-select**, **clarify** (top 5 returned) or **not found**. Latency is
the search call alone, over the 20 queries, with Kev warmed up first.

| Run | Top-1 | Recall@5 | Auto-select (correct) | Clarify | Not found | Search p50 / max |
|---|---|---|---|---|---|---|
| `CatalogService.search` baseline | 10/20 | 12/20 | — | — | 4 | 0.02 / 0.05 ms |
| BEFORE: w_kw 0.65 / w_sem 0.35 | 13/20 | 13/20 | 10 (10) | 5 | 5 | 7.3 / 10.9 ms |
| **AFTER: w_kw 0.35 / w_sem 0.65** (the one change) | **16/20** | **18/20** | 10 (10) | 10 | 0 | 8.1 / 9.7 ms |
| BEFORE + Kev-0.8B (extra run) | 14/20 | 15/20 | 12 (12) | 4 | 4 | 152 / 183 ms |
| AFTER + Kev-0.8B (extra run) | 16/20 | 18/20 | 12 (12) | 8 | 0 | 152 / 167 ms |

**Where the time goes in one turn** (medians, RTX 5050 8 GB, models already loaded):

| Step | Time |
|---|---|
| Semantic leg (bge-small embedding of the query, CPU) | 5.5 ms |
| Keyword leg (63 products) | 1.0 ms |
| Kev-0.8B rerank of the top 10 (when on) | 154 ms (cold start: 18 s) |
| One model call, `qwen3:4b-instruct-2507` (67 tok/s, 0.7 s p50 reply) | 0.3–2 s |
| Full demo turn: 2 model calls + tools | 1.0–6.4 s |
| Same tool call on plain `qwen3:4b` (thinking build) | 6.0 s; worst prompt 110 s / 5,005 tokens |

Search is well under 1% of a turn. The model is the whole latency budget, which is why switching
to the non-thinking build mattered and Kev's 150 ms didn't.

- **Baseline fails:** armoured cable 6mm, TORQMAX, wd40, elcb, hard hat with vents, rust loosener
  can, disposable hand protection, fluorescent worker jacket, spike arrestor for switchboard,
  dynabolt.
- **BEFORE fails:** elcb, hard hat with vents, rust loosener can, disposable hand protection,
  fluorescent worker jacket, spike arrestor for switchboard, dynabolt.
- **AFTER fails:** hard hat with vents (expected at rank 2, behind Safety Goggles), disposable
  hand protection (rank 2, behind the *Surge Protection* Device on the word "protection"), rust
  loosener can (rank 31; P-0055's name is just "WD-40/400ML"), dynabolt (rank 24; a brand name the
  embedding doesn't know).

What the change did: elcb, fluorescent worker jacket and spike arrestor went from `not_found` to
correct. With more weight on the semantic score they cleared the 0.28 floor. All three gains are
correct rank-1 inside a clarification, not auto-selects. I didn't add a synonym map
(dynabolt→anchor bolt and so on), because that would be fitting the 20 queries. Kev changed no
top-1 result. It auto-selected the two hex-bolt queries the plain pipeline asked about, and it
added ~150 ms per search (p50 8 ms → 152 ms). It's off by default.

## Kev on or off, local or cloud

Both are switches: `SEARCH_MODE=hybrid|rerank|kev` and `AGENT_PROVIDER=local|cloud`, or
`/search hybrid|rerank|kev` and `/model local|cloud` inside the CLI, mid-conversation, keeping the
shortlist.

**Kev is off by default.** What I measured with it on:
- **Gains.** Top-1 doesn't change (16/20, same four failures). It gives 2 more correct
  auto-selects (the hex-bolt queries), which saves a clarification round on those.
- **Speed.** Search goes from 8 ms to 152 ms. That step is 19× slower, but it's ~5% of a 3 s turn.
  There's an 18 s cold start whenever Ollama has unloaded Kev after idling.
- **Memory.** Kev takes 2.6 GB. The chat model plus Kev use 7.6 of 8.1 GB of VRAM. When a third
  model was still loaded, Kev got pushed out and took 6.6 s per search.
- **Risk.** It made the one confident wrong auto-select I've seen (the twin glands, Q1).

Two extra auto-selects on 20 queries don't outweigh one confident wrong one, so I measured it and
left it off. A 4B Kev might change that, but it won't fit beside the chat model on 8 GB.

**Local is the default, cloud is an option.** Local runs with no API key, so anyone can reproduce
the demos offline. The cloud path plugs any OpenAI-compatible API (Groq by default) into the same
`create_agent`, tools and middleware; only the chat model changes. I added it because the 4B local
model is the weakest link (Q4). A larger model is the direct test of whether those failures come
from the model or from my agent. **[pending: cloud demo timings and tool-call behaviour from
`AGENT_PROVIDER=cloud python demo/run_demos.py`]**

## 4. What stops an invented `product_id`?

In code, two checks in `add_to_shortlist` *and* `get_product_details`:
1. The id must exist (`ProductNotFound` → `product_not_found`).
2. The id must be **grounded**: either a tool returned it in this conversation
   (`seen_product_ids`, kept by its own reducer) or the user typed it (`id_is_grounded`).
   Otherwise → `unverified_product_id`.

The review found my first version could be bypassed. `get_product_details` accepted any real id
and marked it as seen, and the error from `add_to_shortlist` literally told the model to "call
get_product_details first". An invented id was one extra call away from being accepted. Both
tools now apply the same check.

**What still gets through:** a *real, surfaced* but wrong id. A clarification surfaces five ids,
and the model can add option 3 when the user said 2. Ids the user types are trusted as-is.

**The bigger hole wasn't ids, it was actions.** Once the CLI showed tool calls, I could see the
4B model replying "Added 3 units ✅" or "P-0002 not found" **without calling any tool**. The state
stayed correct; the reply didn't. Ollama ignores `tool_choice`, so I can't force a call. Instead,
the middleware retries once when the first model call of a turn skips tools. The reminder goes
right after the user's message, because the same text at the end of the system prompt was
ignored. When the user answers a clarification, the middleware also spells out option → id, so
"2" reliably becomes `get_product_details("P-0018")`. The demos now run on real tool calls, but
it's not airtight: I once saw it call `get_product_details` and then claim an add it never made.

**Invented quantities: the same problem, one level down.** While using the CLI I picked two
options with "can I get 5 and 3". The model fetched both products' details (correct), then **added
both to the shortlist with quantity 1**. I had never asked to add anything and never gave a quantity.
Every number in its reply was real, so this wasn't a hallucinated fact. It was an action and a
quantity nobody asked for. `quantity` defaulted to 1, so the model filled it in silently. The same
reply also quoted the middleware's hidden option → id note word for word, because I had phrased it
like dialogue.

I tried the prompt first: a rule to only add when asked and to ask for a missing quantity, plus making
`quantity` a required argument. A live re-test showed that isn't enough. On "add P-0001" the model
just passed `quantity=1` itself. So it's enforced in code, the same way as ids:
`quantity_is_grounded` only accepts a quantity that appears in the user's **latest message**, as a
standalone number or a number word ("5", "five", "a dozen"). Digits inside ids and specs don't
count ("P-0001" is not 1, "M12" is not 12). Otherwise the tool returns `quantity_not_given`, and the
model asks "How many would you like?". The hidden note is now marked internal, and it says picking
is not adding.

Re-running my conversation and three variants against the live model (`demo/run_demos.py` Demo 3 shows the rejection):

| User says | Before | After |
|---|---|---|
| "add P-0001 to my shortlist" | added 1 (made up) | tried 1 → `quantity_not_given` → asked "How many?" → "5" → added 5 |
| "options 5 and 3" | (not tested) | details for both, nothing added |
| "add them" (no number) | — | tried 5 (its own guess) → rejected → asked how many |
| "3 of each" | added the same product twice (6) | 3 × P-0004 and 3 × P-0009, correct |
| "can I get 5 and 3" (my CLI session) | details, then added 1 of each | asks whether 5 and 3 are options or quantities; nothing added |

Testing this also exposed a **crash**. When the model fetched both products in one step, the two
parallel `get_product_details` calls both wrote `selected_product`, and LangGraph aborted the turn
with `InvalidUpdateError`. A last-write-wins reducer fixed it, and there's a test with a scripted
model that makes the parallel calls.

**What still gets through:** a number in the latest message that means something else. In
"add 5 and 3", meaning options, the model could add 5 units of one of them. Only the latest message
counts, so a quantity given two messages back is refused and the user is asked again. Number words
stop at ten plus "dozen", and "a"/"an" count as 1.

## 5. One thing I'd improve with more time

Stop letting the model narrate state changes. Today the reply after an add is free text that
*usually* matches the tool result. I'd render confirmations and the shortlist straight from agent
state (the CLI's `/shortlist` already does this). And I'd add a post-model check that rejects a
reply claiming an action with no matching `ToolMessage` in the turn. That turns "the model said
it" into "the state says it", which matters more here than another point of top-1.
