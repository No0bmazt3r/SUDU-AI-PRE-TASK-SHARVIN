# Product Catalog Research Agent

A product-search, clarification and shortlist agent built with `create_agent` from
`langchain.agents` (`langchain==1.0.4`, `langgraph==1.0.3`) on top of the read-only
`CatalogService` starter kit. Runs fully local on Ollama, or on any OpenAI-compatible cloud API.

- Write-up: [`docs/WRITEUP.md`](docs/WRITEUP.md)
- Demo transcripts: [`docs/transcripts.md`](docs/transcripts.md)
- Task brief, build plan and starter-kit analysis: [`docs/`](docs/)

`catalog/service.py`, `data/products.json` and `eval/queries.json` are byte-identical to the
starter kit (commit `99705fa`). All workarounds live in my own layer.

## 1. Setup

Run the setup script for your OS from the repo root:

| OS | Command |
|---|---|
| Linux / macOS | `./setup.sh` |
| Windows | `setup.bat` |

The script:

1. Installs Python (3.10+, tested on 3.12) and [Ollama](https://ollama.com) if they're missing:
   `apt`/`dnf`/`brew` and Ollama's official installer on Linux / macOS (asks for your `sudo`
   password), `winget` on Windows. On Windows it then asks you to open a new terminal and run
   `setup.bat` again, because the current window can't see the new programs yet.
2. Starts the Ollama server if it isn't running.
3. Creates `.venv`, installs `requirements.txt` and copies `.env.example` to `.env` (if you don't
   have one yet).
4. Pulls the chat model and Kev, and creates `kev-full` (section 2).

Then activate the venv:

```bash
source .venv/bin/activate      # Linux / macOS
.venv\Scripts\activate         # Windows
```

All commands below assume the venv is active and you are in the repo root.

## 2. Pull the models

The setup script already does this. By hand:

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M   # chat model, 2.5 GB (for AGENT_PROVIDER=local)
ollama pull kev:0.8b-q8_0                   # Kev, 812 MB (for SEARCH_MODE=rerank or kev)
```

Then create `kev-full`, the same Kev weights with a bigger batch (no download). The stock Kev build
on Ollama only takes 512 tokens per question, and Kev standalone sends it the whole catalog
(~3,000 tokens). The setup script writes this file for you; it's git-ignored.

```bash
printf 'FROM kev:0.8b-q8_0\nPARAMETER num_batch 4096\nPARAMETER num_ctx 4096\n' > kev.Modelfile
ollama create kev-full -f kev.Modelfile
```

Use the **instruct** build. Plain `qwen3:4b` is the thinking build: it reasons before every reply,
even with `think=false`, so a reply takes ~6 s instead of ~0.8 s (see the benchmark results below).
It still works if you set `AGENT_MODEL=qwen3:4b`, just slower.

The `bge-small-en-v1.5` embedding model (~70 MB) downloads into `.cache/` on first run. Without
internet the search falls back to TF-IDF (the eval then prints `Embedding backend: tfidf_fallback`).

## 3. Configure `.env`

Every script reads `.env` from the repo root. Shell variables override it.

Two switches decide how the agent runs, and they combine freely:

| `AGENT_PROVIDER` | Chat model |
|---|---|
| `local` | `AGENT_MODEL` on Ollama (default `qwen3:4b-instruct-2507-q4_K_M`) |
| `cloud` | `CLOUD_MODEL` on any OpenAI-compatible API (default `openai/gpt-oss-120b` on Groq), needs `CLOUD_API_KEY` |

| `SEARCH_MODE` | How `search_products` finds products |
|---|---|
| `hybrid` (default) | keyword + semantic search, no Kev |
| `rerank` | hybrid search, then Kev scores the top 10 and its score is blended in (30% weight) |
| `kev` | Kev alone: it gets the query and every product as options and picks one. No keyword or semantic stage. If Kev is down, search falls back to hybrid |

Kev is a decision model: it doesn't write text, it scores a fixed set of options. So
`AGENT_PROVIDER=cloud` with `SEARCH_MODE=rerank` means the cloud model talks to the user while Kev
runs locally inside search.

All settings:

| Var | Default | What it does |
|---|---|---|
| `AGENT_PROVIDER` | `local` | `local` = Ollama, `cloud` = OpenAI-compatible API |
| `SEARCH_MODE` | `hybrid` | `hybrid`, `rerank` or `kev` (see above) |
| `AGENT_MODEL` | `qwen3:4b-instruct-2507-q4_K_M` | local Ollama model |
| `AGENT_BASE_URL` | `http://127.0.0.1:11434` | Ollama URL |
| `AGENT_NUM_CTX` | `8192` | context window (Ollama's 4096 default drops the system prompt) |
| `CLOUD_BASE_URL` | `https://api.groq.com/openai/v1` | or `https://api.openai.com/v1`, `https://openrouter.ai/api/v1` |
| `CLOUD_MODEL` | `openai/gpt-oss-120b` | any tool-calling model your provider lists |
| `CLOUD_API_KEY` | | falls back to `GROQ_API_KEY`, then `OPENAI_API_KEY` |
| `KEV_MODEL` / `KEV_BASE_URL` | `kev-full` / Ollama | Kev model and server |

## 4. Run the tests

```bash
python -m pytest -q       # 25 tests, no Ollama or API key needed
```

## 5. Try the CLI

```bash
python main.py
```

Then type questions like these, one per line:

```
I need a Cable Gland PG16
the brass one, add 20 to my shortlist
Do you have hex bolt M12 x 50mm? add 10
what is the stock of P-0004?
/shortlist
```

You can switch model or search mode mid-chat without losing the conversation: `/model local`,
`/model cloud`, `/search hybrid`, `/search rerank`, `/search kev`. `/help` lists every command,
`/quit` exits.

Example session:

```
You › I need a Cable Gland PG16
  ⚙ search_products(query='Cable Gland PG16')   model 866ms · 816→26 tok
  ↳ needs clarification · 5 choices   tool 28ms (semantic 15ms · keyword 3ms · kev off)
 #   ID       Code              Product                             Price   Stock   Conf.
──────────────────────────────────────────────────────────────────────────────────────────
 1   P-0017   CBL-GLD-PG16      Cable Gland PG16                1.30 /PCS     700    1.00
 2   P-0018   CBL-GLD-PG16-BR   Cable Gland PG16                1.55 /PCS     350    1.00
 ...
╭─ Agent ──────────────────────────────────────────────────────────────────╮
│ Multiple matching products were found. Which one would you like? ...     │
╰──────────────────────────────────────────────────────────────────────────╯
───────────────────── turn 6.65s · model 2 call(s) 6.62s · tools 15ms · tokens 2,358→294

You › /shortlist
                      Shortlist · 2 items
╭─────┬────────┬─────────────────────┬────────────┬────────────╮
│ Qty │ ID     │ Product             │ Unit price │ Line total │
├─────┼────────┼─────────────────────┼────────────┼────────────┤
│  10 │ P-0003 │ Hex Bolt M10 x 40mm │  1.40 /PCS │      14.00 │
│ 300 │ P-0004 │ Hex Nut M12         │  0.35 /PCS │     105.00 │
├─────┼────────┼─────────────────────┼────────────┼────────────┤
│ 310 │        │ Total               │            │ MYR 119.00 │
╰─────┴────────┴─────────────────────┴────────────┴────────────╯
```

- `⚙` a tool call the model made, and how long that model call took
- `↳` / `✗` the tool's result or error; searches break down into semantic / keyword / Kev time,
  and clarifications show the scored choices
- a yellow **draft** panel means the model answered without calling a tool, so the middleware
  asked again; an Agent panel with no `⚙` line above it did **not** touch the catalog or shortlist

Commands (answered locally, no model call): `/tools`, `/shortlist` (straight from agent
state), `/state`, `/raw` (show the exact tool JSON), `/model local|cloud`, `/search hybrid|rerank|kev`,
`/reset`, `/quit`. Up/down arrows recall earlier inputs.

## 6. Run the search eval

The eval scores the search layer only (no chat model, no API key): for each query in
`eval/queries.json`, did search put the expected product first? It runs whatever `SEARCH_MODE` is
set to in `.env`, and always starts with the starter kit's `CatalogService.search` as the
baseline.

```bash
python eval/run_eval.py                       # mode from .env
SEARCH_MODE=rerank python eval/run_eval.py    # or override it for one run (Linux / macOS)
```

| `SEARCH_MODE` | What the eval prints |
|---|---|
| `hybrid` | baseline, hybrid **before** tuning, hybrid **after** tuning, per-query diff |
| `rerank` | the same, with the Kev reranker on |
| `kev` | baseline, Kev standalone |

**Before / after tuning, in plain terms.** Hybrid search judges every product two ways:

- **Keyword match:** does the product's name or code contain the words you typed?
- **Meaning match:** does the product *mean* the same thing, even with different words? (e.g.
  "fluorescent worker jacket" vs "High Visibility Vest")

It then adds the two up, and the weights decide how much each one counts.

- **Before tuning** (my first version): 65% keyword, 35% meaning. It trusted exact words, so
  anything typed in different words than the catalog uses scored too low and came back "not found".
- **After tuning** (what the agent uses): 35% keyword, 65% meaning. Nothing else changed.

That one change took search from 13/20 to 16/20 right first, and from 13/20 to 18/20 with the right
product in the top 5. Exact codes still work: an exact code or name match gets its own bonus on top.
The weights live in `ScoringConfig` in `services/scorer.py`. Kev standalone doesn't use them, so in
`kev` mode the eval has a single run.

How to read the output:

- **Top-1 accuracy:** the expected product came first
- **Recall@5:** the expected product was in the top 5 (the choices shown when the agent asks)
- **Auto-selected:** how often search picked one product without asking, and how many of those
  picks were right. A wrong auto-select is the worst failure, so this should be all correct
- **Failing queries:** what came first instead, and where the expected product ranked

### Using your own eval set

1. Make a JSON file with a list of `query` / `expected_id` pairs. Every `expected_id` must be a
   product id in `data/products.json`:

   ```json
   [
     {"query": "hex bolt m12 50", "expected_id": "P-0001"},
     {"query": "wd40", "expected_id": "P-0055"}
   ]
   ```

2. Pass its path as the first argument:

   ```bash
   python eval/run_eval.py path/to/my_queries.json
   ```

   The first line of the output (`Eval set: ...`) confirms which file was used. With no argument
   it falls back to `eval/queries.json`.

## 7. Run the demos and the model benchmark

```bash
python demo/run_demos.py               # 3 demo flows -> docs/transcripts.md (cloud: docs/transcripts_cloud.md)
python scripts/benchmark_model.py      # latency, tokens/s and tool-calling check (local or cloud, per AGENT_PROVIDER)
python scripts/probe_catalog_service.py  # reproduces the CatalogService bugs from the write-up
```

## Layout

| Path | What's in it |
|---|---|
| `state/agent_state.py` | `CatalogAgentState`, the `add_shortlist_items` reducer (append, merge by id, sum quantities, `__replace__`), `seen_product_ids` reducer, `id_is_grounded` |
| `services/normalize.py` | dash/whitespace/case, `6mm`↔`6.0mm`, `wd40`↔`WD-40`, `Electrical`↔`Electricals` |
| `services/catalog_adapter.py` | category filter (the service's is a no-op), stub detection, stock/price caveats, description de-dup |
| `services/embeddings.py` | `BAAI/bge-small-en-v1.5` on CPU via fastembed, cached; TF-IDF fallback |
| `services/kev_client.py` | Kev decision-model client (System One protocol): reranker or standalone, per `SEARCH_MODE` |
| `services/scorer.py` | hybrid scoring, Kev standalone search, `ScoringConfig` (all weights/thresholds), decision rule, timings |
| `tools/` | async `search_products`, `get_product_details`, `add_to_shortlist`, `get_shortlist`, 2,000-char `guard` |
| `agent/` | system prompt, middleware (`wrap_model_call`), `create_agent` assembly |
| `eval/run_eval.py` | search eval for the current `SEARCH_MODE`: baseline, before/after tuning, per-query diff |
| `scripts/probe_catalog_service.py` | reproduces the `CatalogService` bugs and data issues |
| `scripts/benchmark_model.py` | latency / tokens-per-second / tool-calling check for the local or cloud model |
| `demo/run_demos.py` | runs the 3 demo scenarios live and writes `docs/transcripts.md` |
| `main.py` | interactive CLI (Rich) |
| `envfile.py` | loads `.env` (stdlib, no python-dotenv) |
| `setup.sh` / `setup.bat` | one-shot setup for Linux / macOS and Windows |
| `docs/` | write-up, demo transcripts, task brief, build plan, starter-kit analysis |

## Benchmark results

All runs on an RTX 5050 Laptop GPU (8 GB), 16-core CPU, Ollama 0.40.16, 2026-12-07.
Analysis is in [`docs/WRITEUP.md`](docs/WRITEUP.md) §3. Full outputs follow the summary.

### Summary

**Search eval** (`eval/queries.json`, 20 queries). "Auto-selected" is how often search picked
one product without asking the user, and how many of those picks were right.

| Search method | Top-1 | Recall@5 | Auto-selected | Search p50 |
|---|---|---|---|---|
| `CatalogService.search` (starter kit) | 10/20 | 12/20 | — | 0.02 ms |
| Hybrid, before tuning (`hybrid`) | 13/20 | 13/20 | 10/10 correct | 6.4 ms |
| **Hybrid, after tuning (`hybrid`, the default)** | **16/20** | **18/20** | **10/10 correct** | **6.2 ms** |
| Hybrid before tuning + Kev reranker (`rerank`) | 14/20 | 15/20 | 12/12 correct | 120.3 ms |
| Hybrid after tuning + Kev reranker (`rerank`) | 16/20 | 18/20 | 12/12 correct | 120.6 ms |
| Kev standalone (`kev`, all 63 products) | 14/20 | 17/20 | 9/9 correct | 596.0 ms |

Kev standalone never auto-selects wrongly, but it gets fewer right first than the tuned hybrid
search and is ~100x slower. It misses abbreviations and trade names (`elcb`, `dynabolt`,
`rust loosener can`) that the semantic search catches, so it works better as a reranker.
Its auto-select thresholds (`kev_t_high`, `kev_margin` in `ScoringConfig`) were set on these
same 20 queries; check them on a bigger eval set before relying on them.

**Chat model** (`python scripts/benchmark_model.py`):

| Model | Reply p50 | Worst reply | Tool call | Throughput |
|---|---|---|---|---|
| `qwen3:4b` local | 5.99 s | 87.1 s (5,005 tokens) | 15.85 s | 61.8 tok/s |
| `qwen3:4b-instruct-2507-q4_K_M` local (default) | 0.81 s | 1.39 s | 0.54 s | 61.6 tok/s |
| `openai/gpt-oss-120b` on Groq (cloud) | 0.80 s | 0.92 s | 0.45 s | 152.9 tok/s* |

\* Cloud throughput is measured over the whole request, network time included. Local throughput is
Ollama's pure generation time.

### Search eval, `SEARCH_MODE=hybrid`

The tuning change is the BEFORE → AFTER weight swap; everything else in `ScoringConfig` is identical.

```
Eval set: /home/meranisa/projects/SUDU-AI-PRE-TASK-SHARVIN/eval/queries.json

=== CatalogService.search (baseline) ===
Top-1 accuracy : 10/20
Recall@5       : 12/20
Failing queries (10):
  - 'armoured cable 6mm'                   expected=P-0022 got=P-0013
  - 'TORQMAX'                              expected=P-0043 got=P-0042
  - 'wd40'                                 expected=P-0055 got=None
  - 'elcb'                                 expected=P-0026 got=None
  - 'hard hat with vents'                  expected=P-0049 got=P-0016
  - 'rust loosener can'                    expected=P-0055 got=P-0061
  - 'disposable hand protection'           expected=P-0050 got=P-0029
  - 'fluorescent worker jacket'            expected=P-0052 got=None
  - 'spike arrestor for switchboard'       expected=P-0029 got=P-0002
  - 'dynabolt'                             expected=P-0007 got=None

Embedding backend: fastembed
Search mode      : hybrid

=== Hybrid BEFORE tuning (w_kw=0.65, w_sem=0.35) ===
Top-1 accuracy : 13/20
Recall@5       : 13/20
Auto-selected  : 10/10 correct (10/20 queries auto-selected)
Search latency : p50 6.4ms, max 10.5ms
Failing queries (7):
  - 'elcb'                                 expected=P-0026 got=None | status=not_found score=0.0 exp_rank=None
  - 'hard hat with vents'                  expected=P-0049 got=P-0051 | status=needs_clarification score=0.4519 exp_rank=None
  - 'rust loosener can'                    expected=P-0055 got=None | status=not_found score=0.0 exp_rank=None
  - 'disposable hand protection'           expected=P-0050 got=P-0029 | status=needs_clarification score=0.4166 exp_rank=None
  - 'fluorescent worker jacket'            expected=P-0052 got=None | status=not_found score=0.0 exp_rank=None
  - 'spike arrestor for switchboard'       expected=P-0029 got=None | status=not_found score=0.0 exp_rank=None
  - 'dynabolt'                             expected=P-0007 got=None | status=not_found score=0.0 exp_rank=None

=== Hybrid AFTER tuning  (w_kw=0.35, w_sem=0.65) ===
Top-1 accuracy : 16/20
Recall@5       : 18/20
Auto-selected  : 10/10 correct (10/20 queries auto-selected)
Search latency : p50 6.2ms, max 7.8ms
Failing queries (4):
  - 'hard hat with vents'                  expected=P-0049 got=P-0051 | status=needs_clarification score=0.5793 exp_rank=2
  - 'rust loosener can'                    expected=P-0055 got=P-0037 | status=needs_clarification score=0.3975 exp_rank=31
  - 'disposable hand protection'           expected=P-0050 got=P-0029 | status=needs_clarification score=0.4879 exp_rank=2
  - 'dynabolt'                             expected=P-0007 got=P-0009 | status=needs_clarification score=0.4119 exp_rank=24

=== Per-query diff (BEFORE -> AFTER) ===
  'elcb'                                 BEFORE=(None, ok=False, not_found) -> AFTER=(P-0026, ok=True, needs_clarification)
  'rust loosener can'                    BEFORE=(None, ok=False, not_found) -> AFTER=(P-0037, ok=False, needs_clarification)
  'fluorescent worker jacket'            BEFORE=(None, ok=False, not_found) -> AFTER=(P-0052, ok=True, needs_clarification)
  'spike arrestor for switchboard'       BEFORE=(None, ok=False, not_found) -> AFTER=(P-0029, ok=True, needs_clarification)
  'dynabolt'                             BEFORE=(None, ok=False, not_found) -> AFTER=(P-0009, ok=False, needs_clarification)
```

### Search eval, `SEARCH_MODE=rerank`

```
Embedding backend: fastembed
Search mode      : rerank (kev-full)

=== Hybrid BEFORE tuning (w_kw=0.65, w_sem=0.35) + Kev reranker ===
Top-1 accuracy : 14/20
Recall@5       : 15/20
Auto-selected  : 12/12 correct (12/20 queries auto-selected)
Search latency : p50 120.3ms, max 155.0ms
Failing queries (6):
  - 'elcb'                                 expected=P-0026 got=None | status=not_found score=0.0 exp_rank=None
  - 'hard hat with vents'                  expected=P-0049 got=P-0051 | status=needs_clarification score=0.3819 exp_rank=2
  - 'rust loosener can'                    expected=P-0055 got=None | status=not_found score=0.0 exp_rank=None
  - 'disposable hand protection'           expected=P-0050 got=P-0029 | status=needs_clarification score=0.3231 exp_rank=None
  - 'fluorescent worker jacket'            expected=P-0052 got=None | status=not_found score=0.0 exp_rank=None
  - 'dynabolt'                             expected=P-0007 got=None | status=not_found score=0.0 exp_rank=None

=== Hybrid AFTER tuning  (w_kw=0.35, w_sem=0.65) + Kev reranker ===
Top-1 accuracy : 16/20
Recall@5       : 18/20
Auto-selected  : 12/12 correct (12/20 queries auto-selected)
Search latency : p50 120.6ms, max 136.6ms
Failing queries (4):
  - 'hard hat with vents'                  expected=P-0049 got=P-0051 | status=needs_clarification score=0.4844 exp_rank=2
  - 'rust loosener can'                    expected=P-0055 got=P-0037 | status=needs_clarification score=0.3167 exp_rank=None
  - 'disposable hand protection'           expected=P-0050 got=P-0029 | status=needs_clarification score=0.378 exp_rank=2
  - 'dynabolt'                             expected=P-0007 got=P-0002 | status=needs_clarification score=0.3544 exp_rank=None

=== Per-query diff (BEFORE -> AFTER) ===
  'elcb'                                 BEFORE=(None, ok=False, not_found) -> AFTER=(P-0026, ok=True, needs_clarification)
  'rust loosener can'                    BEFORE=(None, ok=False, not_found) -> AFTER=(P-0037, ok=False, needs_clarification)
  'fluorescent worker jacket'            BEFORE=(None, ok=False, not_found) -> AFTER=(P-0052, ok=True, needs_clarification)
  'dynabolt'                             BEFORE=(None, ok=False, not_found) -> AFTER=(P-0002, ok=False, needs_clarification)
```

### Search eval, `SEARCH_MODE=kev`

```
Embedding backend: fastembed
Search mode      : kev (kev-full)

=== Kev standalone (all products as options) ===
Top-1 accuracy : 14/20
Recall@5       : 17/20
Auto-selected  : 9/9 correct (9/20 queries auto-selected)
Search latency : p50 596.0ms, max 639.8ms
Failing queries (6):
  - 'brass cable gland pg16'               expected=P-0018 got=P-0017 | status=needs_clarification score=0.4756 exp_rank=2
  - 'TORQMAX'                              expected=P-0043 got=P-0042 | status=needs_clarification score=0.2121 exp_rank=2
  - 'elcb'                                 expected=P-0026 got=P-0002 | status=needs_clarification score=0.0646 exp_rank=23
  - 'rust loosener can'                    expected=P-0055 got=P-0042 | status=needs_clarification score=0.0771 exp_rank=24
  - 'fluorescent worker jacket'            expected=P-0052 got=P-0042 | status=needs_clarification score=0.057 exp_rank=5
  - 'dynabolt'                             expected=P-0007 got=P-0002 | status=needs_clarification score=0.0686 exp_rank=9
```

### Search time per stage (median over the 20 eval queries)

| `SEARCH_MODE` | semantic | keyword | Kev | total |
|---|---|---|---|---|
| `hybrid` | 5.1 ms | 0.9 ms | — | 6.8 ms |
| `rerank` | 7.5 ms | 1.2 ms | 140.1 ms | 151.0 ms |
| `kev` | — | — | 628.0 ms | 628.0 ms |

`CatalogService.search` (baseline) takes 0.02 ms p50: it's a plain token-set lookup.

### Chat model, full output (`python scripts/benchmark_model.py`)

Run on 2026-12-07 on the same machine. To reproduce a row, set `AGENT_PROVIDER` / `AGENT_MODEL` /
`CLOUD_MODEL` in `.env` and run the script.

All three pass the tool-calling check. Plain `qwen3:4b` reasons before every reply even with
`think=false` (341–5,005 tokens per reply vs 37–79 for the instruct build). Its "TTFT" is the
first *reasoning* token, not the first useful one.

`qwen3:4b-instruct-2507-q4_K_M` (local, the default):

```
=== Hardware & Ollama Environment ===
Host         : Yuki (Linux x86_64)
CPU cores    : 16
GPU          : NVIDIA GeForce RTX 5050 Laptop GPU, 8151 MiB, 2870 MiB
Ollama URL   : http://127.0.0.1:11434
Model        : qwen3:4b-instruct-2507-q4_K_M (thinking=False)
Pulled models: ['qwen3:4b-instruct-2507-q4_K_M', 'kev:0.8b-q8_0', 'qwen3:4b', 'qwen3:1.7b', 'qwen3-embedding:0.6b', 'embeddinggemma:latest', 'gemma3:1b', 'phi3:mini']

=== Warm-up Call ===
Warm-up: total=7.384s, ttft=7.36s

=== Latency & Throughput Benchmark (3 prompts) ===
  Prompt 1: ttft=0.060s | total=0.605s | tokens=37 | speed=67.98 tok/s
  Prompt 2: ttft=0.065s | total=0.814s | tokens=41 | speed=54.71 tok/s
  Prompt 3: ttft=0.123s | total=1.393s | tokens=79 | speed=62.20 tok/s

=== Tool-Calling Sanity Check ===
Tool calling : PASS — called search_products({'query': 'Hex Bolt M12 x 50mm'}) in 0.54s

=== Benchmark Summary ===
TTFT p50     : 0.065 s
End-to-end p50: 0.814 s
Throughput   : 61.63 tok/s
Saved JSON   : /home/meranisa/projects/SUDU-AI-PRE-TASK-SHARVIN/.cache/last_model_benchmark.json
```

`qwen3:4b` (local, `AGENT_MODEL=qwen3:4b`):

```
=== Hardware & Ollama Environment ===
Host         : Yuki (Linux x86_64)
CPU cores    : 16
GPU          : NVIDIA GeForce RTX 5050 Laptop GPU, 8151 MiB, 3542 MiB
Ollama URL   : http://127.0.0.1:11434
Model        : qwen3:4b (thinking=False)
Pulled models: ['qwen3:4b-instruct-2507-q4_K_M', 'kev:0.8b-q8_0', 'qwen3:4b', 'qwen3:1.7b', 'qwen3-embedding:0.6b', 'embeddinggemma:latest', 'gemma3:1b', 'phi3:mini']

=== Warm-up Call ===
Warm-up: total=13.79s, ttft=12.403s

=== Latency & Throughput Benchmark (3 prompts) ===
  Prompt 1: ttft=0.090s | total=5.910s | tokens=378 | speed=64.96 tok/s
  Prompt 2: ttft=0.270s | total=87.090s | tokens=5005 | speed=57.65 tok/s
  Prompt 3: ttft=0.570s | total=5.992s | tokens=341 | speed=62.88 tok/s

=== Tool-Calling Sanity Check ===
Tool calling : PASS — called search_products({'query': 'Hex Bolt M12 x 50mm'}) in 15.85s

=== Benchmark Summary ===
TTFT p50     : 0.27 s
End-to-end p50: 5.992 s
Throughput   : 61.83 tok/s
Saved JSON   : /home/meranisa/projects/SUDU-AI-PRE-TASK-SHARVIN/.cache/last_model_benchmark.json
```

`openai/gpt-oss-120b` (cloud, `AGENT_PROVIDER=cloud`):

```
=== Hardware & Cloud Environment ===
Host         : Yuki (Linux x86_64)
CPU cores    : 16
GPU          : NVIDIA GeForce RTX 5050 Laptop GPU, 8151 MiB, 2873 MiB
API URL   : https://api.groq.com/openai/v1
Model        : openai/gpt-oss-120b (thinking=False)

=== Warm-up Call ===
Warm-up: total=0.765s, ttft=0.76s

=== Latency & Throughput Benchmark (3 prompts) ===
  Prompt 1: ttft=0.617s | total=0.684s | tokens=76 | speed=111.13 tok/s
  Prompt 2: ttft=0.798s | total=0.915s | tokens=187 | speed=204.42 tok/s
  Prompt 3: ttft=0.660s | total=0.797s | tokens=114 | speed=143.06 tok/s

=== Tool-Calling Sanity Check ===
Tool calling : PASS — called search_products({'query': 'Hex Bolt M12 x 50mm'}) in 0.45s

=== Benchmark Summary ===
TTFT p50     : 0.66 s
End-to-end p50: 0.797 s
Throughput   : 152.87 tok/s
Saved JSON   : /home/meranisa/projects/SUDU-AI-PRE-TASK-SHARVIN/.cache/last_model_benchmark.json
```
