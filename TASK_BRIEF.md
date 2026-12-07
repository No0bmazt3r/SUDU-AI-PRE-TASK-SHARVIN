# Pre-Task Brief: Product Catalog Research Agent

## Submission Details

- **Submission Method:** Assessment Link (included in email) or [https://hr.sudu.ai/pretask-submission](https://hr.sudu.ai/pretask-submission)
- **Deadline:** 3 days after receiving this pre-task
- **Attachments / Deliverables:**
  - Upload your work to GitHub & provide the link *(note: keep private / avoid spoiling a public solution for other candidates)*
  - Demo video (if applicable)

### Required GitHub Repository Contents
- Your code, with separate modules for `state`, `tools`, `agent`, and `services`
- `requirements.txt`
- A `README` with setup and run instructions
- Your write-up
- Your demo

---

## Objective & Context

This is the practical exercise used in place of a live coding round.

- **Timebox:** Aim for one working day. If you go over, stop and write up what you would have done next. A finished small thing is preferred over an unfinished large one.
- **Why this task:** It mirrors real-world agent work dealing with messy inputs rather than clean API calls—judgment matters more than output volume.
- **AI assistance:** Fine to use whatever tools you normally use, as long as the write-up reflects your own understanding.

### Provided Starter Kit
- Repo: `https://github.com/aseriousco/product-catalog-kit`
- `data/products.json` — 63 products, 10 categories (**do not edit**)
- `catalog/service.py` — the catalog backend (**do not edit**)
- `eval/queries.json` — 20 fixed `query -> expected product` pairs
- `CatalogService` exposes `search`, `search_async`, `get_product`, `list_categories`, and `all_products` (signatures are in the kit's `README.md`).
- Treat `CatalogService` as a third-party API you did not write and cannot patch. Verify that it does what its signature says before building on it (Question 2 of the write-up asks what you verified and how).

---

## Requirements

### 1. The Agent
Build one agent using `create_agent` from `langchain.agents`.

- **Pinned package versions:**
  - `langchain==1.0.4`
  - `langgraph==1.0.3`
- **Important:** Do **not** substitute `create_react_agent` from `langgraph.prebuilt` — it takes `pre_model_hook`/`post_model_hook` and has no `middleware` parameter, so it cannot satisfy the middleware requirement.
- Your agent needs:
  - A system prompt that governs tool selection and response behaviour
  - The four tools in Section 2
  - State with at least one custom reducer
  - At least one middleware wrapping the model call
  - At least one tool that is genuinely async

### 2. Tools

Confirmed tool specifications (from the Section-2 image):

| Tool | Purpose | Required Behaviour |
|---|---|---|
| `search_products` | Find products by name or description | Returns scored results with a confidence. Automatically selects a single high-confidence match. When several ambiguous matches are found, returns the choices for the user to pick from. |
| `get_product_details` | Full detail for one product | Takes a `product_id`. Returns `price`, `stock`, `description` (plus key identifiers, subject to the 2,000-char cap). |
| `add_to_shortlist` | Add a product to the shortlist | Must go through a custom state reducer (`add_shortlist_items`), merge shortlist entries by product ID, and sum quantities when an existing product is added again. |
| `get_shortlist` | Show the shortlist with a running total | Reads agent state (`InjectedState`), **not** the product catalog. |

- Use `InjectedState` where a tool needs to read state.
- Tools return either `Dict[str, Any]` or a LangGraph `Command`.
- **Character limit:** Every tool result must fit in **2,000 characters**. Some catalog rows exceed that on their own (`P-0061` is 3,635+ chars in description alone). Decide what to drop, and explain why in the write-up.

### 3. Hybrid Search
`search_products` must combine two strategies and merge them into one ranking:
1. **Semantic** — embeddings, or a local approach such as TF-IDF or `sentence-transformers` (your choice).
2. **Keyword** — substring or regex matching on names and codes.

- Design your own scoring formula accounting for:
  - Relative weight of semantic vs. keyword
  - Bonus for an exact match
  - Bonus when both strategies find the same product
  - Confidence threshold that decides auto-select vs. asking the user
- **Return behaviour:**
  - **One high-confidence result** → auto-select and update state
  - **Several results below threshold** → return the top 5 with `status: "needs_clarification"`
  - **No results** → a friendly message suggesting alternatives

### 4. State, Reducer, and the Clarification Flow
```python
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    selected_product: Optional[Dict[str, Any]]
    shortlist: Annotated[Optional[List[Dict]], add_shortlist_items]
```

- `add_shortlist_items` must:
  1. Append new items
  2. Sum quantities when an item with the same `id` is already present
  3. Support a `replace` signal that clears and resets the list
- **Clarification flow:**
  - When `search_products` returns `needs_clarification`, **the tool owns the question**.
  - The agent presents the choices the tool returned, the user picks one, and the agent calls `get_product_details`.
  - The agent must **not** invent follow-up questions of its own on top of what the tool asked.
- **Error handling:** Handle at least two error cases gracefully (e.g., *product not found* and *invalid quantity*).

### 5. Measure It
- Run `search_products` against all 20 pairs in `eval/queries.json`.
- Report **top-1 accuracy** before and after **one tuning change** to your scoring formula (a weight, a threshold, anything).
- **Report the names of the queries that fail**, not just the totals (two runs scoring `12/20` can fail completely different queries).
- Reference baseline: the plain keyword ranking inside `CatalogService` scores `10/20`. You are not required to beat it, only to know whether you did.

### 6. Write-Up
**Length:** 1 to 2 pages. **No architecture diagram.**

Must answer these 5 questions:
1. How your scoring formula works — the weights and thresholds you chose, why, and the trade-off you accepted. When would auto-select go wrong?
2. What you verified about `CatalogService` before building on it, and how. If you found something wrong with it, say what, and how you found it.
3. Your eval numbers — before and after, with the failing query names.
4. What stops the agent from calling `add_to_shortlist` with a `product_id` it invented rather than one that search actually returned? If nothing stops it, say so.
5. One thing you would improve with more time.

### 7. Demo
Three short recordings or transcripts:
1. **Ambiguous search:** multiple matches → clarification → selection
2. **State across turns:** add items over several messages, then view the shortlist with quantities merged
3. **Error case:** one error case handled gracefully

### Bonus *(pick at most one)*
- **Progressive disclosure** — the agent starts with a short catalog summary and loads full category detail on demand through a `load_category_info` tool
- **Batch operations** — `"add 5 of A and 3 of B"` in one turn, with the reducer merging quantities correctly

---

## About the Company / Role (from Brief)

### Why Join Us?
- Work on real-world AI agent systems, not mock projects
- Develop real-world ERP, WMS & MES systems used by manufacturers
- Opportunity to convert to a full-time role based on performance
- Fast learning environment with real ownership and impact

### Vision
> “To create an autonomous enterprise system that takes over routine, repetitive work — giving humans the freedom to innovate, serve customers, and create meaningful value.”
