# Product Catalog Research Agent

A product-search, clarification and shortlist agent built with `create_agent` from
`langchain.agents` (`langchain==1.0.4`, `langgraph==1.0.3`) on top of the read-only
`CatalogService` starter kit. Runs fully local on Ollama.

- Write-up: [`docs/WRITEUP.md`](docs/WRITEUP.md)
- Demo transcripts: [`docs/transcripts.md`](docs/transcripts.md)
- Task brief, build plan and starter-kit analysis: [`docs/`](docs/)

`catalog/service.py`, `data/products.json` and `eval/queries.json` are byte-identical to the
starter kit (commit `99705fa`). All workarounds live in my own layer.

## Layout

| Path | What's in it |
|---|---|
| `state/agent_state.py` | `CatalogAgentState`, the `add_shortlist_items` reducer (append, merge by id, sum quantities, `__replace__`), `seen_product_ids` reducer, `id_is_grounded` |
| `services/normalize.py` | dash/whitespace/case, `6mm`↔`6.0mm`, `wd40`↔`WD-40`, `Electrical`↔`Electricals` |
| `services/catalog_adapter.py` | category filter (the service's is a no-op), stub detection, stock/price caveats, description de-dup |
| `services/embeddings.py` | `BAAI/bge-small-en-v1.5` on CPU via fastembed, cached; TF-IDF fallback |
| `services/kev_client.py` | optional Kev decision-model reranker (System One protocol), off by default |
| `services/scorer.py` | hybrid scoring, `ScoringConfig` (all weights/thresholds), decision rule, timings |
| `tools/` | async `search_products`, `get_product_details`, `add_to_shortlist`, `get_shortlist`, 2,000-char `guard` |
| `agent/` | system prompt, middleware (`wrap_model_call`), `create_agent` assembly |
| `eval/run_eval.py` | baseline vs before/after tuning, failing query names, per-query diff |
| `scripts/probe_catalog_service.py` | reproduces the `CatalogService` bugs and data issues |
| `scripts/benchmark_model.py` | latency / tokens-per-second / tool-calling check for an Ollama model |
| `demo/run_demos.py` | runs the 3 demo scenarios live and writes `docs/transcripts.md` |
| `main.py` | interactive CLI (Rich) |
| `envfile.py` | loads `.env` (stdlib, no python-dotenv) |
| `docs/` | write-up, demo transcripts, task brief, build plan, starter-kit analysis |

## Setup

Python 3.10+ (tested on 3.12) and [Ollama](https://ollama.com).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

ollama pull qwen3:4b-instruct-2507-q4_K_M   # chat model (2.5 GB)
ollama pull kev:0.8b-q8_0                   # optional reranker (812 MB)
```

The first run downloads the `bge-small-en-v1.5` embedding model (~70 MB) into `.cache/`.
Without internet it falls back to TF-IDF and the eval prints `Embedding backend: tfidf_fallback`
(the numbers in the write-up are with fastembed).

**Use the instruct model.** Plain `qwen3:4b` on Ollama is the 2507 *thinking* build: it
ignores `think=false` and puts ~400 tokens of reasoning into every reply (6.0 s vs 0.42 s
for the same tool call on my machine).

### Configuration (`.env`)

```bash
cp .env.example .env    # then edit .env
```

Every entrypoint reads `.env` at the repo root (`envfile.py`, no extra dependency).
Variables set in your shell override the file, so one-off runs like `KEV_ENABLED=1 python main.py`
still work. `.env` is git-ignored; put API keys there or in your shell, never in `.env.example`.


| Var | Default | |
|---|---|---|
| `AGENT_PROVIDER` | `local` | `local` = Ollama on this machine, `cloud` = any OpenAI-compatible API |
| `AGENT_MODEL` | `qwen3:4b-instruct-2507-q4_K_M` | local model (any Ollama model with tool calling) |
| `AGENT_BASE_URL` | `http://127.0.0.1:11434` | local Ollama URL |
| `AGENT_NUM_CTX` | `8192` | Ollama's default 4096 silently drops the system prompt in longer chats |
| `CLOUD_MODEL` | `llama-3.3-70b-versatile` | cloud model; use any tool-calling model your provider lists |
| `CLOUD_BASE_URL` | `https://api.groq.com/openai/v1` | e.g. `https://api.openai.com/v1`, `https://openrouter.ai/api/v1` |
| `CLOUD_API_KEY` | falls back to `GROQ_API_KEY`, then `OPENAI_API_KEY` | |
| `KEV_ENABLED` | `0` | `1` turns on the Kev reranker |
| `KEV_MODEL` / `KEV_BASE_URL` | `kev:0.8b-q8_0` / Ollama | also works against `kev.serve` on port 8009 |

Examples:

```bash
python main.py                                  # local model, Kev off (the defaults)
KEV_ENABLED=1 python main.py                    # local model, Kev on
AGENT_PROVIDER=cloud python main.py             # cloud model (needs an API key)
AGENT_PROVIDER=cloud python demo/run_demos.py   # cloud demos -> docs/transcripts_cloud.md
```

Inside the CLI you can also switch without restarting; the conversation and shortlist are kept:
`/model local`, `/model cloud`, `/kev on`, `/kev off`.

## Run

```bash
python scripts/probe_catalog_service.py   # what I verified about CatalogService
pytest -q                                 # 20 tests, no Ollama needed
python eval/run_eval.py                   # search eval, no LLM needed (KEV_ENABLED=1 to include Kev)
python demo/run_demos.py                  # 3 demo flows -> docs/transcripts.md
python main.py                            # interactive CLI
```

### The CLI

Built with [Rich](https://github.com/Textualize/rich). Replies stream into a live panel, and every turn
shows what the agent actually did and where the time went:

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
state), `/state`, `/raw` (show the exact tool JSON), `/model local|cloud`, `/kev on|off`,
`/reset`, `/quit`. Up/down arrows recall earlier inputs.

## Benchmarks (full output)

All runs on an RTX 5050 Laptop GPU (8 GB), 16-core CPU, Ollama 0.40.16, 2026-12-07.
Summary tables and analysis are in [`docs/WRITEUP.md`](docs/WRITEUP.md) §3.

### Search eval, Kev off (`python eval/run_eval.py`)

The tuning change is the BEFORE → AFTER weight swap; everything else in `ScoringConfig` is identical.

```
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
Kev reranker     : off (set KEV_ENABLED=1)

=== HybridSearchEngine BEFORE (w_kw=0.65, w_sem=0.35) ===
Top-1 accuracy : 13/20
Recall@5       : 13/20
Auto-selected  : 10/10 correct (10/20 queries auto-selected)
Search latency : p50 7.3ms, max 10.9ms
Failing queries (7):
  - 'elcb'                                 expected=P-0026 got=None | status=not_found score=0.0 exp_rank=None
  - 'hard hat with vents'                  expected=P-0049 got=P-0051 | status=needs_clarification score=0.4519 exp_rank=None
  - 'rust loosener can'                    expected=P-0055 got=None | status=not_found score=0.0 exp_rank=None
  - 'disposable hand protection'           expected=P-0050 got=P-0029 | status=needs_clarification score=0.4166 exp_rank=None
  - 'fluorescent worker jacket'            expected=P-0052 got=None | status=not_found score=0.0 exp_rank=None
  - 'spike arrestor for switchboard'       expected=P-0029 got=None | status=not_found score=0.0 exp_rank=None
  - 'dynabolt'                             expected=P-0007 got=None | status=not_found score=0.0 exp_rank=None

=== HybridSearchEngine AFTER  (w_kw=0.35, w_sem=0.65) ===
Top-1 accuracy : 16/20
Recall@5       : 18/20
Auto-selected  : 10/10 correct (10/20 queries auto-selected)
Search latency : p50 8.1ms, max 9.7ms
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

### Search eval, Kev on (`KEV_ENABLED=1 python eval/run_eval.py`)

Baseline section is identical to the run above and omitted.

```
Kev reranker     : ON (kev:0.8b-q8_0)

=== HybridSearchEngine BEFORE (w_kw=0.65, w_sem=0.35) ===
Top-1 accuracy : 14/20
Recall@5       : 15/20
Auto-selected  : 12/12 correct (12/20 queries auto-selected)
Search latency : p50 152.3ms, max 183.1ms
Failing queries (6):
  - 'elcb'                                 expected=P-0026 got=None | status=not_found score=0.0 exp_rank=None
  - 'hard hat with vents'                  expected=P-0049 got=P-0051 | status=needs_clarification score=0.3819 exp_rank=2
  - 'rust loosener can'                    expected=P-0055 got=None | status=not_found score=0.0 exp_rank=None
  - 'disposable hand protection'           expected=P-0050 got=P-0029 | status=needs_clarification score=0.3231 exp_rank=None
  - 'fluorescent worker jacket'            expected=P-0052 got=None | status=not_found score=0.0 exp_rank=None
  - 'dynabolt'                             expected=P-0007 got=None | status=not_found score=0.0 exp_rank=None

=== HybridSearchEngine AFTER  (w_kw=0.35, w_sem=0.65) ===
Top-1 accuracy : 16/20
Recall@5       : 18/20
Auto-selected  : 12/12 correct (12/20 queries auto-selected)
Search latency : p50 151.5ms, max 167.1ms
Failing queries (4):
  - 'hard hat with vents'                  expected=P-0049 got=P-0051 | status=needs_clarification score=0.4844 exp_rank=2
  - 'rust loosener can'                    expected=P-0055 got=P-0037 | status=needs_clarification score=0.3167 exp_rank=None
  - 'disposable hand protection'           expected=P-0050 got=P-0029 | status=needs_clarification score=0.378 exp_rank=2
  - 'dynabolt'                             expected=P-0007 got=P-0002 | status=needs_clarification score=0.3546 exp_rank=None

=== Per-query diff (BEFORE -> AFTER) ===
  'elcb'                                 BEFORE=(None, ok=False, not_found) -> AFTER=(P-0026, ok=True, needs_clarification)
  'rust loosener can'                    BEFORE=(None, ok=False, not_found) -> AFTER=(P-0037, ok=False, needs_clarification)
  'fluorescent worker jacket'            BEFORE=(None, ok=False, not_found) -> AFTER=(P-0052, ok=True, needs_clarification)
  'dynabolt'                             BEFORE=(None, ok=False, not_found) -> AFTER=(P-0002, ok=False, needs_clarification)
```

### Search time per stage (median over the 20 eval queries)

| | semantic | keyword | Kev | total |
|---|---|---|---|---|
| Kev off | 5.5 ms | 1.0 ms | — | 7.4 ms |
| Kev on (warm) | 6.9 ms | 1.0 ms | 153.6 ms | 161.8 ms |

`CatalogService.search` (baseline) takes 0.02 ms p50: it's a plain token-set lookup.

### Chat model (`AGENT_MODEL=<model> python scripts/benchmark_model.py`)

`qwen3:4b-instruct-2507-q4_K_M` (the default). The 24.9 s warm-up is loading the model into VRAM.

```
=== Hardware & Ollama Environment ===
CPU cores    : 16
GPU          : NVIDIA GeForce RTX 5050 Laptop GPU, 8151 MiB, 388 MiB
Ollama URL   : http://127.0.0.1:11434
Model        : qwen3:4b-instruct-2507-q4_K_M (thinking=False)
Pulled models: ['qwen3:4b-instruct-2507-q4_K_M', 'kev:0.8b-q8_0', 'qwen3:4b', 'qwen3:1.7b', 'qwen3-embedding:0.6b', 'embeddinggemma:latest', 'gemma3:1b', 'phi3:mini']

=== Warm-up Call ===
Warm-up: total=24.859s, ttft=24.827s

=== Latency & Throughput Benchmark (3 prompts) ===
  Prompt 1: ttft=0.051s | total=0.570s | tokens=37 | speed=71.22 tok/s
  Prompt 2: ttft=0.065s | total=0.715s | tokens=41 | speed=63.09 tok/s
  Prompt 3: ttft=0.076s | total=1.248s | tokens=79 | speed=67.44 tok/s

=== Tool-Calling Sanity Check ===
Tool calling : PASS — called search_products({'query': 'Hex Bolt M12 x 50mm'}) in 0.52s

=== Benchmark Summary ===
TTFT p50     : 0.065 s
End-to-end p50: 0.715 s
Throughput   : 67.25 tok/s
Saved JSON   : .cache/last_model_benchmark.json
```

Plain `qwen3:4b` (the 2507 *thinking* build) with `think=false`, for comparison. It thinks anyway,
so every reply carries hundreds of reasoning tokens; prompt 2 ran away to 5,005 tokens / 110 s.
"TTFT" here is the first *reasoning* token, not the first useful one.

```
=== Hardware & Ollama Environment ===
CPU cores    : 16
GPU          : NVIDIA GeForce RTX 5050 Laptop GPU, 8151 MiB, 711 MiB
Ollama URL   : http://127.0.0.1:11434
Model        : qwen3:4b (thinking=False)
Pulled models: ['qwen3:4b-instruct-2507-q4_K_M', 'kev:0.8b-q8_0', 'qwen3:4b', 'qwen3:1.7b', 'qwen3-embedding:0.6b', 'embeddinggemma:latest', 'gemma3:1b', 'phi3:mini']

=== Warm-up Call ===
Warm-up: total=13.661s, ttft=12.143s

=== Latency & Throughput Benchmark (3 prompts) ===
  Prompt 1: ttft=0.068s | total=6.543s | tokens=378 | speed=58.38 tok/s
  Prompt 2: ttft=0.132s | total=109.981s | tokens=5005 | speed=45.56 tok/s
  Prompt 3: ttft=0.465s | total=8.216s | tokens=341 | speed=43.99 tok/s

=== Tool-Calling Sanity Check ===
Tool calling : PASS — called search_products({'query': 'Hex Bolt M12 x 50mm'}) in 6.03s

=== Benchmark Summary ===
TTFT p50     : 0.132 s
End-to-end p50: 8.216 s
Throughput   : 49.31 tok/s
Saved JSON   : .cache/last_model_benchmark.json
```
