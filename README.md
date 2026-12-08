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
2. Uses the local Ollama endpoint at `127.0.0.1:11434` and starts the server if it isn't
   responding there, regardless of any custom `OLLAMA_HOST` inherited by the shell.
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

## 6. Run the evals

There are two evals and two query sets:

| | Tests | Chat model used? | Local vs cloud |
|---|---|---|---|
| `eval/run_eval.py` (search eval) | the `search_products` ranking alone | no | same result, so one run |
| `eval/run_agent_eval.py` (agent eval) | the whole agent, as if you typed the query into the CLI | yes | separate runs, side by side |

| Query set | What it is |
|---|---|
| `eval/queries.json` | the starter kit's 20 queries (unchanged) |
| `eval/queries_hard.json` | my own 30 harder queries: trade terms, Malay, unit conversions, negation, heavy typos. Written before running anything on it, and nothing was tuned on it |

### Search eval

For each query: did search put the expected product first? It runs whatever `SEARCH_MODE` is
set to in `.env`, and always starts with the starter kit's `CatalogService.search` as the
baseline. No chat model, no API key.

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
- **Per query:** every query marked PASS or FAIL, with the product that came first and whether
  search picked it (`selected`) or asked (`needs_clarification`). A FAIL also shows where the expected
  product ranked

### Agent eval (local vs cloud)

Each query goes to the full agent in a fresh conversation, like typing it into the CLI. The eval
then checks where the agent ended up:

| Outcome | Meaning |
|---|---|
| picked the right product | search auto-selected the expected product |
| asked, right product among the choices | the agent asked "which one?" and the expected product was an option |
| picked the WRONG product | auto-selected something else (the worst case) |
| asked, right product not among the choices | asked, but the expected product wasn't offered |
| said not found / never searched | no product reached |

```bash
python eval/run_agent_eval.py                                   # local and cloud, side by side
python eval/run_agent_eval.py --provider local                  # one provider
python eval/run_agent_eval.py --queries eval/queries_hard.json  # the hard set
```

Cloud is skipped with a message if there's no API key. On Groq's free tier, cloud turns can be
slow because of rate limits.

### Using your own eval set

1. Make a JSON file with a list of `query` / `expected_id` pairs. Every `expected_id` must be a
   product id in `data/products.json`:

   ```json
   [
     {"query": "hex bolt m12 50", "expected_id": "P-0001"},
     {"query": "wd40", "expected_id": "P-0055"}
   ]
   ```

2. Pass its path to either eval:

   ```bash
   python eval/run_eval.py path/to/my_queries.json
   python eval/run_agent_eval.py --queries path/to/my_queries.json
   ```

   The first line of the output (`Eval set: ...`) confirms which file was used. Without it, both
   use `eval/queries.json`. An extra field like `"type"` (as in `eval/queries_hard.json`) is
   ignored.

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
| `eval/run_agent_eval.py` | agent eval: each query through the whole agent, local vs cloud |
| `eval/queries_hard.json` | my 30 harder queries (trade terms, Malay, units, negation, typos) |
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

The search eval doesn't use the chat model, so its results are the same for local and cloud.
Local vs cloud only shows up in the agent eval and the chat model benchmark further down.
"Auto-selected" is how often search picked one product without asking the user, and how many of
those picks were right.

#### Search eval: starter-kit set (`eval/queries.json`, 20 queries)

| Search method | Top-1 | Recall@5 | Auto-selected | Search p50 |
|---|---|---|---|---|
| `CatalogService.search` (starter kit) | 10/20 | 12/20 | — | 0.02 ms |
| Hybrid, before tuning (`hybrid`) | 13/20 | 13/20 | 10/10 correct | 6.9 ms |
| **Hybrid, after tuning (`hybrid`, the default)** | **16/20** | **18/20** | **10/10 correct** | **7.2 ms** |
| Hybrid before tuning + Kev reranker (`rerank`) | 14/20 | 15/20 | 12/12 correct | 141.5 ms |
| Hybrid after tuning + Kev reranker (`rerank`) | 16/20 | 18/20 | 12/12 correct | 136.7 ms |
| Kev standalone (`kev`, all 63 products) | 14/20 | 17/20 | 9/9 correct | 589.4 ms |

Kev standalone never auto-selects wrongly, but it gets fewer right first than the tuned hybrid
search and is ~80x slower. It misses abbreviations and trade names (`elcb`, `dynabolt`,
`rust loosener can`) that the semantic search catches, so it works better as a reranker.
Its auto-select thresholds (`kev_t_high`, `kev_margin` in `ScoringConfig`) were set on these
same 20 queries; check them on a bigger eval set before relying on them.

#### Search eval: my hard set (`eval/queries_hard.json`, 30 queries)

| Search method | Top-1 | Recall@5 | Auto-selected | Search p50 |
|---|---|---|---|---|
| `CatalogService.search` (starter kit) | 17/30 | 23/30 | — | — |
| Hybrid, before tuning (`hybrid`) | 16/30 | 24/30 | 4/4 correct | 6.0 ms |
| **Hybrid, after tuning (`hybrid`, the default)** | **18/30** | **28/30** | **8/8 correct** | **6.3 ms** |
| Hybrid before tuning + Kev reranker (`rerank`) | 17/30 | 24/30 | 6/6 correct | 127.9 ms |
| Hybrid after tuning + Kev reranker (`rerank`) | 20/30 | 28/30 | 9/9 correct | 121.4 ms |
| Kev standalone (`kev`, all 63 products) | 22/30 | 25/30 | 4/4 correct | 583.9 ms |

Top-1 by kind of query:

| Search method | Trade terms (10) | Malay (7) | Unit conversion (3) | Negation (4) | Heavy typos (6) |
|---|---|---|---|---|---|
| `CatalogService.search` | 7 | 3 | 2 | 2 | 3 |
| Hybrid, before tuning | 6 | 2 | 1 | 2 | 5 |
| Hybrid, after tuning | 6 | 3 | 1 | 2 | 6 |
| Hybrid after tuning + Kev reranker | 6 | 4 | 1 | 3 | 6 |
| Kev standalone | 7 | 4 | 2 | 4 | 5 |

- **Nothing auto-selected a wrong product**, in any mode, on either set.
- **The tuning still helps, but less.** On the hard set it lifts top-1 by only 2 (16 → 18), but
  recall@5 by 4 (24 → 28): the right product is usually in the choices, just not first.
- **The hybrid search's misses are mostly rank 2**, behind a near-twin: "m12 bolt, not the
  galvanised one" ranks the galvanised bolt first, because keyword matching sees "galvanised" and
  doesn't understand "not".
- **Kev standalone does best here** (22/30 top-1, all 4 negation queries right), the opposite of
  the starter-kit set. Neither mode wins everywhere.
- **Malay and unit conversions mostly fail** for every mode. Fixing them (a Malay word list, unit
  conversion) is future work: doing it now, while looking at these 30 queries, would just be
  fitting the test set.

#### Agent eval: local vs cloud (`python eval/run_agent_eval.py`)

Each query goes through the whole agent, as if typed into the CLI. `SEARCH_MODE=hybrid`.

Starter-kit set (`eval/queries.json`, 20 queries):

| | Local: `qwen3:4b-instruct-2507` | Cloud: `openai/gpt-oss-120b` (Groq) |
|---|---|---|
| Picked the right product | 10/20 | 7/17\* |
| Asked, right product among the choices | 8/20 | 8/17\* |
| **Reached the right product** | **18/20** | **15/17\*** |
| Picked a wrong product | 0 | 0 |
| Never searched or looked up | 0 | 0 |
| Turn time p50 | 3.46 s | 8.36 s |
| Model calls / tokens per query | 2.0 / 2,686 | 1.9 / 2,397 |
| Not reached | rust loosener can, dynabolt | rust loosener can, dynabolt |

\* Only 17 of 20 scored: the last three (`tape measure 5m`, `8 way distribution board`,
`steel toe boots size 7`) hit Groq's free-tier daily cap of 200,000 tokens. All three were picked
correctly in the two earlier full cloud runs of this set.

My hard set (`eval/queries_hard.json`, 30 queries):

| | Local: `qwen3:4b-instruct-2507` | Cloud: `openai/gpt-oss-120b` (Groq) |
|---|---|---|
| Picked the right product | 8/30 | 9/30 |
| Asked, right product among the choices | 20/30 | 19/30 |
| **Reached the right product** | **28/30** | **28/30** |
| Picked a wrong product | 0 | 0 |
| Never searched | 0 | 0 |
| Turn time p50 | 4.89 s | 10.48 s |
| Model calls / tokens per query | 2.0 / 2,806 | 2.3 / 2,925 |
| Not reached | kipas siling, pili air | kipas siling, pili air |

- **Both models end up in the same place.** Same misses, no wrong picks. The 120B cloud model
  doesn't find anything the 4B local model misses: the misses come from search, not the chat model.
- **Local is faster here** (3.5–4.9 s vs 8.4–10.5 s per turn): Groq's free tier queues requests at
  8,000 tokens a minute. In the single-call benchmark below they're equal (0.8 s).
- **The agent eval found one real bug.** The cloud model sometimes passed a product *code*
  (`CBL-PVC-25`) to `get_product_details` as if it were an ID, got "not found" and told the user the
  product doesn't exist. `get_product_details` now accepts a code when exactly one product has it,
  and that query now succeeds.
- Cloud calls now time out after 60 s, so one stuck request can't hang a turn indefinitely.

#### Chat model benchmark (`python scripts/benchmark_model.py`)

| Model | Reply p50 | Worst reply | Tool call | Throughput |
|---|---|---|---|---|
| `qwen3:4b` local | 5.99 s | 87.1 s (5,005 tokens) | 15.85 s | 61.8 tok/s |
| `qwen3:4b-instruct-2507-q4_K_M` local (default) | 0.81 s | 1.39 s | 0.54 s | 61.6 tok/s |
| `openai/gpt-oss-120b` on Groq (cloud) | 0.80 s | 0.92 s | 0.45 s | 152.9 tok/s* |

\* Cloud throughput is measured over the whole request, network time included. Local throughput is
Ollama's pure generation time.

### Starter-kit set, search eval, `SEARCH_MODE=hybrid` (`python eval/run_eval.py`)

Each query is listed as PASS or FAIL: what came first, whether search picked it or asked, and for a FAIL where the expected product ranked. The tuning change is the BEFORE → AFTER weight swap.

```
=== CatalogService.search (baseline) ===
Top-1 accuracy : 10/20
Recall@5       : 12/20
Per query (10 pass, 10 fail):
  PASS  'hex bolt m12 50'                      -> P-0001 Hex Bolt M12 x 50mm     
  PASS  'FST-HB-M12X50'                        -> P-0001 Hex Bolt M12 x 50mm     
  PASS  '18 watt led panel'                    -> P-0032 LED Panel Light 18W     
  PASS  'heavy duty galvanised hex bolt m12'   -> P-0002 Hex Bolt M12 x 50mm HD  
  PASS  'CBL-PVC-25'                           -> P-0011 PVC Cable 2.5mm         
  PASS  'mcb 63 amp c curve'                   -> P-0024 MCB 63A Curve C         
  FAIL  'armoured cable 6mm'                   -> P-0013 Armoured Cable 4.0mm      (expected P-0022, at rank 2)
  PASS  'brass cable gland pg16'               -> P-0018 Cable Gland PG16        
  FAIL  'TORQMAX'                              -> P-0042 TORQMAX                   (expected P-0043, at rank 2)
  FAIL  'wd40'                                 -> nothing                          (expected P-0055, not in results)
  FAIL  'elcb'                                 -> nothing                          (expected P-0026, not in results)
  FAIL  'hard hat with vents'                  -> P-0016 Coaxial Cable RG6         (expected P-0049, at rank 10)
  FAIL  'rust loosener can'                    -> P-0061 Gate Valve 50mm           (expected P-0055, not in results)
  FAIL  'disposable hand protection'           -> P-0029 Surge Protection Devic    (expected P-0050, not in results)
  FAIL  'fluorescent worker jacket'            -> nothing                          (expected P-0052, not in results)
  FAIL  'spike arrestor for switchboard'       -> P-0002 Hex Bolt M12 x 50mm HD    (expected P-0029, at rank 7)
  FAIL  'dynabolt'                             -> nothing                          (expected P-0007, not in results)
  PASS  'tape measure 5m'                      -> P-0041 Measuring Tape 5m       
  PASS  '8 way distribution board'             -> P-0028 Distribution Board 8 W  
  PASS  'steel toe boots size 7'               -> P-0053 Safety Boots Size 7     

Embedding backend: fastembed
Search mode      : hybrid

=== Hybrid BEFORE tuning (w_kw=0.65, w_sem=0.35) ===
Top-1 accuracy : 13/20
Recall@5       : 13/20
Auto-selected  : 10/10 correct (10/20 queries auto-selected)
Search latency : p50 6.9ms, max 10.1ms
Per query (13 pass, 7 fail):
  PASS  'hex bolt m12 50'                      -> P-0001 Hex Bolt M12 x 50mm      needs_clarification  score 1.06
  PASS  'FST-HB-M12X50'                        -> P-0001 Hex Bolt M12 x 50mm      selected             score 1.38
  PASS  '18 watt led panel'                    -> P-0032 LED Panel Light 18W      selected             score 0.90
  PASS  'heavy duty galvanised hex bolt m12'   -> P-0002 Hex Bolt M12 x 50mm HD   needs_clarification  score 0.82
  PASS  'CBL-PVC-25'                           -> P-0011 PVC Cable 2.5mm          selected             score 1.40
  PASS  'mcb 63 amp c curve'                   -> P-0024 MCB 63A Curve C          selected             score 0.94
  PASS  'armoured cable 6mm'                   -> P-0022 Armoured Cable 6.0mm     selected             score 1.06
  PASS  'brass cable gland pg16'               -> P-0018 Cable Gland PG16         needs_clarification  score 0.96
  PASS  'TORQMAX'                              -> P-0043 Torque Wrench 1/2 inch   selected             score 1.36
  PASS  'wd40'                                 -> P-0055 WD-40/400ML              selected             score 1.03
  FAIL  'elcb'                                 -> nothing                         not_found            score 0.00  (expected P-0026, not in results)
  FAIL  'hard hat with vents'                  -> P-0051 Safety Goggles Clear     needs_clarification  score 0.45  (expected P-0049, not in results)
  FAIL  'rust loosener can'                    -> nothing                         not_found            score 0.00  (expected P-0055, not in results)
  FAIL  'disposable hand protection'           -> P-0029 Surge Protection Devic   needs_clarification  score 0.42  (expected P-0050, not in results)
  FAIL  'fluorescent worker jacket'            -> nothing                         not_found            score 0.00  (expected P-0052, not in results)
  FAIL  'spike arrestor for switchboard'       -> nothing                         not_found            score 0.00  (expected P-0029, not in results)
  FAIL  'dynabolt'                             -> nothing                         not_found            score 0.00  (expected P-0007, not in results)
  PASS  'tape measure 5m'                      -> P-0041 Measuring Tape 5m        selected             score 0.94
  PASS  '8 way distribution board'             -> P-0028 Distribution Board 8 W   selected             score 1.07
  PASS  'steel toe boots size 7'               -> P-0053 Safety Boots Size 7      selected             score 0.78

=== Hybrid AFTER tuning  (w_kw=0.35, w_sem=0.65) ===
Top-1 accuracy : 16/20
Recall@5       : 18/20
Auto-selected  : 10/10 correct (10/20 queries auto-selected)
Search latency : p50 7.2ms, max 8.5ms
Per query (16 pass, 4 fail):
  PASS  'hex bolt m12 50'                      -> P-0001 Hex Bolt M12 x 50mm      needs_clarification  score 1.02
  PASS  'FST-HB-M12X50'                        -> P-0001 Hex Bolt M12 x 50mm      selected             score 1.30
  PASS  '18 watt led panel'                    -> P-0032 LED Panel Light 18W      selected             score 0.92
  PASS  'heavy duty galvanised hex bolt m12'   -> P-0002 Hex Bolt M12 x 50mm HD   needs_clarification  score 0.88
  PASS  'CBL-PVC-25'                           -> P-0011 PVC Cable 2.5mm          selected             score 1.33
  PASS  'mcb 63 amp c curve'                   -> P-0024 MCB 63A Curve C          selected             score 0.95
  PASS  'armoured cable 6mm'                   -> P-0022 Armoured Cable 6.0mm     selected             score 1.02
  PASS  'brass cable gland pg16'               -> P-0018 Cable Gland PG16         needs_clarification  score 0.97
  PASS  'TORQMAX'                              -> P-0043 Torque Wrench 1/2 inch   selected             score 1.26
  PASS  'wd40'                                 -> P-0055 WD-40/400ML              selected             score 0.94
  PASS  'elcb'                                 -> P-0026 RCCB 40A 30mA            needs_clarification  score 0.40
  FAIL  'hard hat with vents'                  -> P-0051 Safety Goggles Clear     needs_clarification  score 0.58  (expected P-0049, at rank 2)
  FAIL  'rust loosener can'                    -> P-0037 Spanner 12mm             needs_clarification  score 0.40  (expected P-0055, at rank 31)
  FAIL  'disposable hand protection'           -> P-0029 Surge Protection Devic   needs_clarification  score 0.49  (expected P-0050, at rank 2)
  PASS  'fluorescent worker jacket'            -> P-0052 High Visibility Vest     needs_clarification  score 0.40
  PASS  'spike arrestor for switchboard'       -> P-0029 Surge Protection Devic   needs_clarification  score 0.42
  FAIL  'dynabolt'                             -> P-0009 Hex Bolt M16 x 80mm      needs_clarification  score 0.41  (expected P-0007, at rank 24)
  PASS  'tape measure 5m'                      -> P-0041 Measuring Tape 5m        selected             score 0.96
  PASS  '8 way distribution board'             -> P-0028 Distribution Board 8 W   selected             score 1.02
  PASS  'steel toe boots size 7'               -> P-0053 Safety Boots Size 7      selected             score 0.84

=== Per-query diff (BEFORE -> AFTER) ===
  'elcb'                                 BEFORE=(None, ok=False, not_found) -> AFTER=(P-0026, ok=True, needs_clarification)
  'rust loosener can'                    BEFORE=(None, ok=False, not_found) -> AFTER=(P-0037, ok=False, needs_clarification)
  'fluorescent worker jacket'            BEFORE=(None, ok=False, not_found) -> AFTER=(P-0052, ok=True, needs_clarification)
  'spike arrestor for switchboard'       BEFORE=(None, ok=False, not_found) -> AFTER=(P-0029, ok=True, needs_clarification)
  'dynabolt'                             BEFORE=(None, ok=False, not_found) -> AFTER=(P-0009, ok=False, needs_clarification)
```

### Starter-kit set, search eval, `SEARCH_MODE=rerank`

Baseline section is the same as above and left out.

```
Embedding backend: fastembed
Search mode      : rerank (kev-full)

=== Hybrid BEFORE tuning (w_kw=0.65, w_sem=0.35) + Kev reranker ===
Top-1 accuracy : 14/20
Recall@5       : 15/20
Auto-selected  : 12/12 correct (12/20 queries auto-selected)
Search latency : p50 141.5ms, max 633.9ms
Per query (14 pass, 6 fail):
  PASS  'hex bolt m12 50'                      -> P-0001 Hex Bolt M12 x 50mm      selected             score 0.99
  PASS  'FST-HB-M12X50'                        -> P-0001 Hex Bolt M12 x 50mm      selected             score 1.23
  PASS  '18 watt led panel'                    -> P-0032 LED Panel Light 18W      selected             score 0.86
  PASS  'heavy duty galvanised hex bolt m12'   -> P-0002 Hex Bolt M12 x 50mm HD   selected             score 0.79
  PASS  'CBL-PVC-25'                           -> P-0011 PVC Cable 2.5mm          selected             score 1.29
  PASS  'mcb 63 amp c curve'                   -> P-0024 MCB 63A Curve C          selected             score 0.88
  PASS  'armoured cable 6mm'                   -> P-0022 Armoured Cable 6.0mm     selected             score 0.99
  PASS  'brass cable gland pg16'               -> P-0018 Cable Gland PG16         needs_clarification  score 0.93
  PASS  'TORQMAX'                              -> P-0043 Torque Wrench 1/2 inch   selected             score 1.21
  PASS  'wd40'                                 -> P-0055 WD-40/400ML              selected             score 0.97
  FAIL  'elcb'                                 -> nothing                         not_found            score 0.00  (expected P-0026, not in results)
  FAIL  'hard hat with vents'                  -> P-0051 Safety Goggles Clear     needs_clarification  score 0.38  (expected P-0049, at rank 2)
  FAIL  'rust loosener can'                    -> nothing                         not_found            score 0.00  (expected P-0055, not in results)
  FAIL  'disposable hand protection'           -> P-0029 Surge Protection Devic   needs_clarification  score 0.32  (expected P-0050, not in results)
  FAIL  'fluorescent worker jacket'            -> nothing                         not_found            score 0.00  (expected P-0052, not in results)
  PASS  'spike arrestor for switchboard'       -> P-0029 Surge Protection Devic   needs_clarification  score 0.30
  FAIL  'dynabolt'                             -> nothing                         not_found            score 0.00  (expected P-0007, not in results)
  PASS  'tape measure 5m'                      -> P-0041 Measuring Tape 5m        selected             score 0.92
  PASS  '8 way distribution board'             -> P-0028 Distribution Board 8 W   selected             score 0.92
  PASS  'steel toe boots size 7'               -> P-0053 Safety Boots Size 7      selected             score 0.78

=== Hybrid AFTER tuning  (w_kw=0.35, w_sem=0.65) + Kev reranker ===
Top-1 accuracy : 16/20
Recall@5       : 18/20
Auto-selected  : 12/12 correct (12/20 queries auto-selected)
Search latency : p50 136.7ms, max 236.0ms
Per query (16 pass, 4 fail):
  PASS  'hex bolt m12 50'                      -> P-0001 Hex Bolt M12 x 50mm      selected             score 0.95
  PASS  'FST-HB-M12X50'                        -> P-0001 Hex Bolt M12 x 50mm      selected             score 1.17
  PASS  '18 watt led panel'                    -> P-0032 LED Panel Light 18W      selected             score 0.88
  PASS  'heavy duty galvanised hex bolt m12'   -> P-0002 Hex Bolt M12 x 50mm HD   selected             score 0.84
  PASS  'CBL-PVC-25'                           -> P-0011 PVC Cable 2.5mm          selected             score 1.24
  PASS  'mcb 63 amp c curve'                   -> P-0024 MCB 63A Curve C          selected             score 0.89
  PASS  'armoured cable 6mm'                   -> P-0022 Armoured Cable 6.0mm     selected             score 0.95
  PASS  'brass cable gland pg16'               -> P-0018 Cable Gland PG16         needs_clarification  score 0.94
  PASS  'TORQMAX'                              -> P-0043 Torque Wrench 1/2 inch   selected             score 1.13
  PASS  'wd40'                                 -> P-0055 WD-40/400ML              selected             score 0.90
  PASS  'elcb'                                 -> P-0026 RCCB 40A 30mA            needs_clarification  score 0.37
  FAIL  'hard hat with vents'                  -> P-0051 Safety Goggles Clear     needs_clarification  score 0.48  (expected P-0049, at rank 2)
  FAIL  'rust loosener can'                    -> P-0037 Spanner 12mm             needs_clarification  score 0.32  (expected P-0055, not in results)
  FAIL  'disposable hand protection'           -> P-0029 Surge Protection Devic   needs_clarification  score 0.38  (expected P-0050, at rank 2)
  PASS  'fluorescent worker jacket'            -> P-0052 High Visibility Vest     needs_clarification  score 0.38
  PASS  'spike arrestor for switchboard'       -> P-0029 Surge Protection Devic   needs_clarification  score 0.45
  FAIL  'dynabolt'                             -> P-0002 Hex Bolt M12 x 50mm HD   needs_clarification  score 0.35  (expected P-0007, not in results)
  PASS  'tape measure 5m'                      -> P-0041 Measuring Tape 5m        selected             score 0.94
  PASS  '8 way distribution board'             -> P-0028 Distribution Board 8 W   selected             score 0.88
  PASS  'steel toe boots size 7'               -> P-0053 Safety Boots Size 7      selected             score 0.82

=== Per-query diff (BEFORE -> AFTER) ===
  'elcb'                                 BEFORE=(None, ok=False, not_found) -> AFTER=(P-0026, ok=True, needs_clarification)
  'rust loosener can'                    BEFORE=(None, ok=False, not_found) -> AFTER=(P-0037, ok=False, needs_clarification)
  'fluorescent worker jacket'            BEFORE=(None, ok=False, not_found) -> AFTER=(P-0052, ok=True, needs_clarification)
  'dynabolt'                             BEFORE=(None, ok=False, not_found) -> AFTER=(P-0002, ok=False, needs_clarification)
```

### Starter-kit set, search eval, `SEARCH_MODE=kev`

Baseline section is the same as above and left out.

```
Embedding backend: fastembed
Search mode      : kev (kev-full)

=== Kev standalone (all products as options) ===
Top-1 accuracy : 14/20
Recall@5       : 17/20
Auto-selected  : 9/9 correct (9/20 queries auto-selected)
Search latency : p50 589.4ms, max 3521.8ms
Per query (14 pass, 6 fail):
  PASS  'hex bolt m12 50'                      -> P-0001 Hex Bolt M12 x 50mm      selected             score 0.46
  PASS  'FST-HB-M12X50'                        -> P-0001 Hex Bolt M12 x 50mm      selected             score 0.58
  PASS  '18 watt led panel'                    -> P-0032 LED Panel Light 18W      selected             score 0.65
  PASS  'heavy duty galvanised hex bolt m12'   -> P-0002 Hex Bolt M12 x 50mm HD   selected             score 0.29
  PASS  'CBL-PVC-25'                           -> P-0011 PVC Cable 2.5mm          selected             score 0.28
  PASS  'mcb 63 amp c curve'                   -> P-0024 MCB 63A Curve C          needs_clarification  score 0.37
  PASS  'armoured cable 6mm'                   -> P-0022 Armoured Cable 6.0mm     needs_clarification  score 0.16
  FAIL  'brass cable gland pg16'               -> P-0017 Cable Gland PG16         needs_clarification  score 0.48  (expected P-0018, at rank 2)
  FAIL  'TORQMAX'                              -> P-0042 TORQMAX                  needs_clarification  score 0.21  (expected P-0043, at rank 2)
  PASS  'wd40'                                 -> P-0055 WD-40/400ML              selected             score 0.33
  FAIL  'elcb'                                 -> P-0002 Hex Bolt M12 x 50mm HD   needs_clarification  score 0.06  (expected P-0026, at rank 23)
  PASS  'hard hat with vents'                  -> P-0049 Safety Helmet Vented     selected             score 0.26
  FAIL  'rust loosener can'                    -> P-0042 TORQMAX                  needs_clarification  score 0.08  (expected P-0055, at rank 24)
  PASS  'disposable hand protection'           -> P-0050 Nitrile Gloves Box 100   needs_clarification  score 0.06
  FAIL  'fluorescent worker jacket'            -> P-0042 TORQMAX                  needs_clarification  score 0.06  (expected P-0052, at rank 5)
  PASS  'spike arrestor for switchboard'       -> P-0029 Surge Protection Devic   needs_clarification  score 0.14
  FAIL  'dynabolt'                             -> P-0002 Hex Bolt M12 x 50mm HD   needs_clarification  score 0.07  (expected P-0007, at rank 9)
  PASS  'tape measure 5m'                      -> P-0041 Measuring Tape 5m        selected             score 0.46
  PASS  '8 way distribution board'             -> P-0028 Distribution Board 8 W   needs_clarification  score 0.14
  PASS  'steel toe boots size 7'               -> P-0053 Safety Boots Size 7      selected             score 0.52
```

### Hard set, search eval, `SEARCH_MODE=hybrid` (`python eval/run_eval.py eval/queries_hard.json`)

Each query is listed as PASS or FAIL: what came first, whether search picked it or asked, and for a FAIL where the expected product ranked. The tuning change is the BEFORE → AFTER weight swap.

```
=== CatalogService.search (baseline) ===
Top-1 accuracy : 17/30
Recall@5       : 23/30
Per query (17 pass, 13 fail):
  FAIL  'rawl bolt'                            -> P-0001 Hex Bolt M12 x 50mm       (expected P-0007, at rank 4)
  PASS  'lan cable 305m'                       -> P-0015 Cat6 Network Cable 305  
  FAIL  'tv aerial cable'                      -> P-0010 PVC Cable 1.5mm           (expected P-0016, at rank 7)
  PASS  'earth leakage breaker 40a'            -> P-0026 RCCB 40A 30mA           
  FAIL  'lightning protector for db'           -> P-0002 Hex Bolt M12 x 50mm HD    (expected P-0029, at rank 8)
  PASS  'consumer unit 8 way'                  -> P-0028 Distribution Board 8 W  
  PASS  'lineman pliers'                       -> P-0039 Combination Pliers 200  
  PASS  'cap head bolt m8'                     -> P-0006 Socket Screw M8 x 25mm  
  PASS  'safety shoes size 7'                  -> P-0053 Safety Boots Size 7     
  PASS  'reflective bib'                       -> P-0052 High Visibility Vest    
  PASS  'spanar 12mm'                          -> P-0037 Spanner 12mm            
  PASS  'paip pvc 25mm'                        -> P-0058 PVC Pipe 25mm x 3m      
  FAIL  'kipas siling'                         -> nothing                          (expected P-0034, not in results)
  FAIL  'sarung tangan nitril'                 -> nothing                          (expected P-0050, not in results)
  PASS  'pita pengukur 5m'                     -> P-0041 Measuring Tape 5m       
  FAIL  'gam epoksi'                           -> nothing                          (expected P-0056, not in results)
  FAIL  'pili air'                             -> nothing                          (expected P-0060, not in results)
  FAIL  '100mm grinder'                        -> P-0007 Anchor Bolt 10 x 100mm    (expected P-0045, at rank 3)
  PASS  '16 ft tape'                           -> P-0041 Measuring Tape 5m       
  PASS  '1400mm ceiling fan'                   -> P-0034 Ceiling Fan 56 inch     
  FAIL  'm12 bolt, not the galvanised one'     -> P-0002 Hex Bolt M12 x 50mm HD    (expected P-0001, at rank 2)
  PASS  'pg16 gland, the plastic one'          -> P-0017 Cable Gland PG16        
  PASS  '18v drill without battery'            -> P-0044 Cordless Drill 18V      
  FAIL  'led panel, the lower wattage one'     -> P-0028 Distribution Board 8 W    (expected P-0032, at rank 2)
  FAIL  'galvanized hexbolt m12'               -> P-0001 Hex Bolt M12 x 50mm       (expected P-0002, at rank 2)
  FAIL  'siliconee seelant'                    -> nothing                          (expected P-0054, not in results)
  PASS  'cicular saw'                          -> P-0046 Circular Saw 185mm      
  PASS  'anti-fog gogles'                      -> P-0051 Safety Goggles Clear    
  FAIL  'insulashun tape'                      -> P-0041 Measuring Tape 5m         (expected P-0057, at rank 3)
  PASS  'torqe wrench'                         -> P-0043 Torque Wrench 1/2 inch  

Embedding backend: fastembed
Search mode      : hybrid

=== Hybrid BEFORE tuning (w_kw=0.65, w_sem=0.35) ===
Top-1 accuracy : 16/30
Recall@5       : 24/30
Auto-selected  : 4/4 correct (4/30 queries auto-selected)
Search latency : p50 6.0ms, max 7.8ms
Per query (16 pass, 14 fail):
  FAIL  'rawl bolt'                            -> P-0003 Hex Bolt M10 x 40mm      needs_clarification  score 0.68  (expected P-0007, at rank 5)
  PASS  'lan cable 305m'                       -> P-0015 Cat6 Network Cable 305   selected             score 0.90
  FAIL  'tv aerial cable'                      -> P-0012 PVC Cable 2.5mm Twin E   needs_clarification  score 0.58  (expected P-0016, at rank 4)
  PASS  'earth leakage breaker 40a'            -> P-0026 RCCB 40A 30mA            needs_clarification  score 0.64
  FAIL  'lightning protector for db'           -> P-0028 Distribution Board 8 W   needs_clarification  score 0.43  (expected P-0029, not in results)
  PASS  'consumer unit 8 way'                  -> P-0028 Distribution Board 8 W   needs_clarification  score 0.69
  PASS  'lineman pliers'                       -> P-0039 Combination Pliers 200   needs_clarification  score 0.69
  PASS  'cap head bolt m8'                     -> P-0006 Socket Screw M8 x 25mm   needs_clarification  score 0.71
  PASS  'safety shoes size 7'                  -> P-0053 Safety Boots Size 7      selected             score 0.88
  FAIL  'reflective bib'                       -> P-0060 Bib Tap 1/2 inch         needs_clarification  score 0.66  (expected P-0052, at rank 2)
  PASS  'spanar 12mm'                          -> P-0037 Spanner 12mm             selected             score 0.88
  FAIL  'paip pvc 25mm'                        -> P-0059 PVC Elbow 25mm           needs_clarification  score 0.89  (expected P-0058, at rank 2)
  FAIL  'kipas siling'                         -> nothing                         not_found            score 0.00  (expected P-0034, not in results)
  FAIL  'sarung tangan nitril'                 -> nothing                         not_found            score 0.00  (expected P-0050, not in results)
  PASS  'pita pengukur 5m'                     -> P-0041 Measuring Tape 5m        selected             score 0.72
  FAIL  'gam epoksi'                           -> nothing                         not_found            score 0.00  (expected P-0056, not in results)
  FAIL  'pili air'                             -> nothing                         not_found            score 0.00  (expected P-0060, not in results)
  FAIL  '100mm grinder'                        -> P-0007 Anchor Bolt 10 x 100mm   needs_clarification  score 0.71  (expected P-0045, at rank 3)
  FAIL  '16 ft tape'                           -> P-0020 Cable Trunking 25 x 16   needs_clarification  score 0.59  (expected P-0041, at rank 2)
  PASS  '1400mm ceiling fan'                   -> P-0034 Ceiling Fan 56 inch      needs_clarification  score 0.63
  FAIL  'm12 bolt, not the galvanised one'     -> P-0002 Hex Bolt M12 x 50mm HD   needs_clarification  score 0.75  (expected P-0001, at rank 2)
  FAIL  'pg16 gland, the plastic one'          -> P-0018 Cable Gland PG16         needs_clarification  score 0.81  (expected P-0017, at rank 2)
  PASS  '18v drill without battery'            -> P-0044 Cordless Drill 18V       needs_clarification  score 0.83
  PASS  'led panel, the lower wattage one'     -> P-0032 LED Panel Light 18W      needs_clarification  score 0.67
  PASS  'galvanized hexbolt m12'               -> P-0002 Hex Bolt M12 x 50mm HD   needs_clarification  score 0.77
  FAIL  'siliconee seelant'                    -> nothing                         not_found            score 0.00  (expected P-0054, not in results)
  PASS  'cicular saw'                          -> P-0046 Circular Saw 185mm       needs_clarification  score 0.69
  PASS  'anti-fog gogles'                      -> P-0051 Safety Goggles Clear     needs_clarification  score 0.60
  PASS  'insulashun tape'                      -> P-0057 PVC Insulation Tape      needs_clarification  score 0.69
  PASS  'torqe wrench'                         -> P-0043 Torque Wrench 1/2 inch   needs_clarification  score 0.71

=== Hybrid AFTER tuning  (w_kw=0.35, w_sem=0.65) ===
Top-1 accuracy : 18/30
Recall@5       : 28/30
Auto-selected  : 8/8 correct (8/30 queries auto-selected)
Search latency : p50 6.3ms, max 7.9ms
Per query (18 pass, 12 fail):
  FAIL  'rawl bolt'                            -> P-0003 Hex Bolt M10 x 40mm      needs_clarification  score 0.74  (expected P-0007, at rank 5)
  PASS  'lan cable 305m'                       -> P-0015 Cat6 Network Cable 305   selected             score 0.88
  FAIL  'tv aerial cable'                      -> P-0012 PVC Cable 2.5mm Twin E   needs_clarification  score 0.68  (expected P-0016, at rank 4)
  PASS  'earth leakage breaker 40a'            -> P-0026 RCCB 40A 30mA            needs_clarification  score 0.73
  FAIL  'lightning protector for db'           -> P-0028 Distribution Board 8 W   needs_clarification  score 0.51  (expected P-0029, at rank 2)
  PASS  'consumer unit 8 way'                  -> P-0028 Distribution Board 8 W   selected             score 0.75
  PASS  'lineman pliers'                       -> P-0039 Combination Pliers 200   selected             score 0.75
  PASS  'cap head bolt m8'                     -> P-0006 Socket Screw M8 x 25mm   needs_clarification  score 0.79
  PASS  'safety shoes size 7'                  -> P-0053 Safety Boots Size 7      selected             score 0.90
  FAIL  'reflective bib'                       -> P-0060 Bib Tap 1/2 inch         needs_clarification  score 0.69  (expected P-0052, at rank 2)
  PASS  'spanar 12mm'                          -> P-0037 Spanner 12mm             selected             score 0.89
  FAIL  'paip pvc 25mm'                        -> P-0059 PVC Elbow 25mm           needs_clarification  score 0.87  (expected P-0058, at rank 2)
  FAIL  'kipas siling'                         -> P-0030 Switched Socket 2 Gang   needs_clarification  score 0.32  (expected P-0034, not in results)
  PASS  'sarung tangan nitril'                 -> P-0050 Nitrile Gloves Box 100   needs_clarification  score 0.40
  PASS  'pita pengukur 5m'                     -> P-0041 Measuring Tape 5m        selected             score 0.73
  FAIL  'gam epoksi'                           -> P-0061 Gate Valve 50mm          needs_clarification  score 0.34  (expected P-0056, at rank 4)
  FAIL  'pili air'                             -> P-0034 Ceiling Fan 56 inch      needs_clarification  score 0.35  (expected P-0060, at rank 23)
  FAIL  '100mm grinder'                        -> P-0040 Screwdriver PH2          needs_clarification  score 0.70  (expected P-0045, at rank 3)
  FAIL  '16 ft tape'                           -> P-0020 Cable Trunking 25 x 16   needs_clarification  score 0.70  (expected P-0041, at rank 2)
  PASS  '1400mm ceiling fan'                   -> P-0034 Ceiling Fan 56 inch      needs_clarification  score 0.72
  FAIL  'm12 bolt, not the galvanised one'     -> P-0002 Hex Bolt M12 x 50mm HD   needs_clarification  score 0.80  (expected P-0001, at rank 2)
  FAIL  'pg16 gland, the plastic one'          -> P-0018 Cable Gland PG16         needs_clarification  score 0.83  (expected P-0017, at rank 2)
  PASS  '18v drill without battery'            -> P-0044 Cordless Drill 18V       needs_clarification  score 0.87
  PASS  'led panel, the lower wattage one'     -> P-0032 LED Panel Light 18W      needs_clarification  score 0.79
  PASS  'galvanized hexbolt m12'               -> P-0002 Hex Bolt M12 x 50mm HD   needs_clarification  score 0.81
  PASS  'siliconee seelant'                    -> P-0054 Silicone Sealant 300ml   needs_clarification  score 0.39
  PASS  'cicular saw'                          -> P-0046 Circular Saw 185mm       selected             score 0.75
  PASS  'anti-fog gogles'                      -> P-0051 Safety Goggles Clear     needs_clarification  score 0.70
  PASS  'insulashun tape'                      -> P-0057 PVC Insulation Tape      needs_clarification  score 0.75
  PASS  'torqe wrench'                         -> P-0043 Torque Wrench 1/2 inch   selected             score 0.79

=== Per-query diff (BEFORE -> AFTER) ===
  'consumer unit 8 way'                  BEFORE=(P-0028, ok=True, needs_clarification) -> AFTER=(P-0028, ok=True, selected)
  'lineman pliers'                       BEFORE=(P-0039, ok=True, needs_clarification) -> AFTER=(P-0039, ok=True, selected)
  'kipas siling'                         BEFORE=(None, ok=False, not_found) -> AFTER=(P-0030, ok=False, needs_clarification)
  'sarung tangan nitril'                 BEFORE=(None, ok=False, not_found) -> AFTER=(P-0050, ok=True, needs_clarification)
  'gam epoksi'                           BEFORE=(None, ok=False, not_found) -> AFTER=(P-0061, ok=False, needs_clarification)
  'pili air'                             BEFORE=(None, ok=False, not_found) -> AFTER=(P-0034, ok=False, needs_clarification)
  '100mm grinder'                        BEFORE=(P-0007, ok=False, needs_clarification) -> AFTER=(P-0040, ok=False, needs_clarification)
  'siliconee seelant'                    BEFORE=(None, ok=False, not_found) -> AFTER=(P-0054, ok=True, needs_clarification)
  'cicular saw'                          BEFORE=(P-0046, ok=True, needs_clarification) -> AFTER=(P-0046, ok=True, selected)
  'torqe wrench'                         BEFORE=(P-0043, ok=True, needs_clarification) -> AFTER=(P-0043, ok=True, selected)
```

### Hard set, search eval, `SEARCH_MODE=rerank`

Baseline section is the same as above and left out.

```
Embedding backend: fastembed
Search mode      : rerank (kev-full)

=== Hybrid BEFORE tuning (w_kw=0.65, w_sem=0.35) + Kev reranker ===
Top-1 accuracy : 17/30
Recall@5       : 24/30
Auto-selected  : 6/6 correct (6/30 queries auto-selected)
Search latency : p50 127.9ms, max 597.7ms
Per query (17 pass, 13 fail):
  FAIL  'rawl bolt'                            -> P-0003 Hex Bolt M10 x 40mm      needs_clarification  score 0.60  (expected P-0007, at rank 5)
  PASS  'lan cable 305m'                       -> P-0015 Cat6 Network Cable 305   selected             score 0.83
  FAIL  'tv aerial cable'                      -> P-0012 PVC Cable 2.5mm Twin E   needs_clarification  score 0.49  (expected P-0016, at rank 4)
  PASS  'earth leakage breaker 40a'            -> P-0026 RCCB 40A 30mA            needs_clarification  score 0.66
  FAIL  'lightning protector for db'           -> P-0028 Distribution Board 8 W   needs_clarification  score 0.35  (expected P-0029, not in results)
  PASS  'consumer unit 8 way'                  -> P-0028 Distribution Board 8 W   needs_clarification  score 0.62
  PASS  'lineman pliers'                       -> P-0039 Combination Pliers 200   needs_clarification  score 0.66
  PASS  'cap head bolt m8'                     -> P-0006 Socket Screw M8 x 25mm   needs_clarification  score 0.66
  PASS  'safety shoes size 7'                  -> P-0053 Safety Boots Size 7      selected             score 0.83
  FAIL  'reflective bib'                       -> P-0060 Bib Tap 1/2 inch         needs_clarification  score 0.54  (expected P-0052, at rank 2)
  PASS  'spanar 12mm'                          -> P-0037 Spanner 12mm             selected             score 0.86
  FAIL  'paip pvc 25mm'                        -> P-0059 PVC Elbow 25mm           needs_clarification  score 0.79  (expected P-0058, at rank 2)
  FAIL  'kipas siling'                         -> nothing                         not_found            score 0.00  (expected P-0034, not in results)
  FAIL  'sarung tangan nitril'                 -> nothing                         not_found            score 0.00  (expected P-0050, not in results)
  PASS  'pita pengukur 5m'                     -> P-0041 Measuring Tape 5m        selected             score 0.77
  FAIL  'gam epoksi'                           -> nothing                         not_found            score 0.00  (expected P-0056, not in results)
  FAIL  'pili air'                             -> nothing                         not_found            score 0.00  (expected P-0060, not in results)
  FAIL  '100mm grinder'                        -> P-0007 Anchor Bolt 10 x 100mm   needs_clarification  score 0.55  (expected P-0045, at rank 3)
  FAIL  '16 ft tape'                           -> P-0020 Cable Trunking 25 x 16   needs_clarification  score 0.51  (expected P-0041, at rank 2)
  PASS  '1400mm ceiling fan'                   -> P-0034 Ceiling Fan 56 inch      needs_clarification  score 0.55
  PASS  'm12 bolt, not the galvanised one'     -> P-0001 Hex Bolt M12 x 50mm      needs_clarification  score 0.65
  FAIL  'pg16 gland, the plastic one'          -> P-0018 Cable Gland PG16         needs_clarification  score 0.71  (expected P-0017, at rank 2)
  PASS  '18v drill without battery'            -> P-0044 Cordless Drill 18V       selected             score 0.86
  PASS  'led panel, the lower wattage one'     -> P-0032 LED Panel Light 18W      needs_clarification  score 0.59
  PASS  'galvanized hexbolt m12'               -> P-0002 Hex Bolt M12 x 50mm HD   selected             score 0.76
  FAIL  'siliconee seelant'                    -> nothing                         not_found            score 0.00  (expected P-0054, not in results)
  PASS  'cicular saw'                          -> P-0046 Circular Saw 185mm       needs_clarification  score 0.64
  PASS  'anti-fog gogles'                      -> P-0051 Safety Goggles Clear     needs_clarification  score 0.67
  PASS  'insulashun tape'                      -> P-0057 PVC Insulation Tape      needs_clarification  score 0.62
  PASS  'torqe wrench'                         -> P-0043 Torque Wrench 1/2 inch   needs_clarification  score 0.65

=== Hybrid AFTER tuning  (w_kw=0.35, w_sem=0.65) + Kev reranker ===
Top-1 accuracy : 20/30
Recall@5       : 28/30
Auto-selected  : 9/9 correct (9/30 queries auto-selected)
Search latency : p50 121.4ms, max 140.3ms
Per query (20 pass, 10 fail):
  FAIL  'rawl bolt'                            -> P-0003 Hex Bolt M10 x 40mm      needs_clarification  score 0.64  (expected P-0007, at rank 5)
  PASS  'lan cable 305m'                       -> P-0015 Cat6 Network Cable 305   selected             score 0.82
  FAIL  'tv aerial cable'                      -> P-0012 PVC Cable 2.5mm Twin E   needs_clarification  score 0.57  (expected P-0016, at rank 4)
  PASS  'earth leakage breaker 40a'            -> P-0026 RCCB 40A 30mA            selected             score 0.74
  FAIL  'lightning protector for db'           -> P-0028 Distribution Board 8 W   needs_clarification  score 0.41  (expected P-0029, at rank 2)
  PASS  'consumer unit 8 way'                  -> P-0028 Distribution Board 8 W   needs_clarification  score 0.66
  PASS  'lineman pliers'                       -> P-0039 Combination Pliers 200   needs_clarification  score 0.71
  PASS  'cap head bolt m8'                     -> P-0006 Socket Screw M8 x 25mm   selected             score 0.72
  PASS  'safety shoes size 7'                  -> P-0053 Safety Boots Size 7      selected             score 0.84
  FAIL  'reflective bib'                       -> P-0060 Bib Tap 1/2 inch         needs_clarification  score 0.57  (expected P-0052, at rank 2)
  PASS  'spanar 12mm'                          -> P-0037 Spanner 12mm             selected             score 0.87
  FAIL  'paip pvc 25mm'                        -> P-0059 PVC Elbow 25mm           needs_clarification  score 0.77  (expected P-0058, at rank 2)
  FAIL  'kipas siling'                         -> P-0054 Silicone Sealant 300ml   needs_clarification  score 0.33  (expected P-0034, not in results)
  PASS  'sarung tangan nitril'                 -> P-0050 Nitrile Gloves Box 100   needs_clarification  score 0.39
  PASS  'pita pengukur 5m'                     -> P-0041 Measuring Tape 5m        selected             score 0.77
  PASS  'gam epoksi'                           -> P-0056 Two Part Epoxy Adhesiv   needs_clarification  score 0.32
  FAIL  'pili air'                             -> P-0034 Ceiling Fan 56 inch      needs_clarification  score 0.33  (expected P-0060, not in results)
  FAIL  '100mm grinder'                        -> P-0040 Screwdriver PH2          needs_clarification  score 0.60  (expected P-0045, at rank 3)
  FAIL  '16 ft tape'                           -> P-0020 Cable Trunking 25 x 16   needs_clarification  score 0.60  (expected P-0041, at rank 2)
  PASS  '1400mm ceiling fan'                   -> P-0034 Ceiling Fan 56 inch      needs_clarification  score 0.62
  PASS  'm12 bolt, not the galvanised one'     -> P-0001 Hex Bolt M12 x 50mm      needs_clarification  score 0.69
  FAIL  'pg16 gland, the plastic one'          -> P-0018 Cable Gland PG16         needs_clarification  score 0.72  (expected P-0017, at rank 2)
  PASS  '18v drill without battery'            -> P-0044 Cordless Drill 18V       selected             score 0.89
  PASS  'led panel, the lower wattage one'     -> P-0032 LED Panel Light 18W      needs_clarification  score 0.69
  PASS  'galvanized hexbolt m12'               -> P-0002 Hex Bolt M12 x 50mm HD   selected             score 0.79
  PASS  'siliconee seelant'                    -> P-0054 Silicone Sealant 300ml   needs_clarification  score 0.41
  PASS  'cicular saw'                          -> P-0046 Circular Saw 185mm       needs_clarification  score 0.69
  PASS  'anti-fog gogles'                      -> P-0051 Safety Goggles Clear     selected             score 0.74
  PASS  'insulashun tape'                      -> P-0057 PVC Insulation Tape      needs_clarification  score 0.67
  PASS  'torqe wrench'                         -> P-0043 Torque Wrench 1/2 inch   needs_clarification  score 0.72

=== Per-query diff (BEFORE -> AFTER) ===
  'earth leakage breaker 40a'            BEFORE=(P-0026, ok=True, needs_clarification) -> AFTER=(P-0026, ok=True, selected)
  'cap head bolt m8'                     BEFORE=(P-0006, ok=True, needs_clarification) -> AFTER=(P-0006, ok=True, selected)
  'kipas siling'                         BEFORE=(None, ok=False, not_found) -> AFTER=(P-0054, ok=False, needs_clarification)
  'sarung tangan nitril'                 BEFORE=(None, ok=False, not_found) -> AFTER=(P-0050, ok=True, needs_clarification)
  'gam epoksi'                           BEFORE=(None, ok=False, not_found) -> AFTER=(P-0056, ok=True, needs_clarification)
  'pili air'                             BEFORE=(None, ok=False, not_found) -> AFTER=(P-0034, ok=False, needs_clarification)
  '100mm grinder'                        BEFORE=(P-0007, ok=False, needs_clarification) -> AFTER=(P-0040, ok=False, needs_clarification)
  'siliconee seelant'                    BEFORE=(None, ok=False, not_found) -> AFTER=(P-0054, ok=True, needs_clarification)
  'anti-fog gogles'                      BEFORE=(P-0051, ok=True, needs_clarification) -> AFTER=(P-0051, ok=True, selected)
```

### Hard set, search eval, `SEARCH_MODE=kev`

Baseline section is the same as above and left out.

```
Embedding backend: fastembed
Search mode      : kev (kev-full)

=== Kev standalone (all products as options) ===
Top-1 accuracy : 22/30
Recall@5       : 25/30
Auto-selected  : 4/4 correct (4/30 queries auto-selected)
Search latency : p50 583.9ms, max 632.5ms
Per query (22 pass, 8 fail):
  FAIL  'rawl bolt'                            -> P-0001 Hex Bolt M12 x 50mm      needs_clarification  score 0.10  (expected P-0007, at rank 10)
  PASS  'lan cable 305m'                       -> P-0015 Cat6 Network Cable 305   needs_clarification  score 0.15
  PASS  'tv aerial cable'                      -> P-0016 Coaxial Cable RG6        needs_clarification  score 0.06
  FAIL  'earth leakage breaker 40a'            -> P-0023 MCB 63A                  needs_clarification  score 0.16  (expected P-0026, at rank 3)
  PASS  'lightning protector for db'           -> P-0029 Surge Protection Devic   needs_clarification  score 0.13
  PASS  'consumer unit 8 way'                  -> P-0028 Distribution Board 8 W   needs_clarification  score 0.08
  PASS  'lineman pliers'                       -> P-0039 Combination Pliers 200   needs_clarification  score 0.22
  PASS  'cap head bolt m8'                     -> P-0006 Socket Screw M8 x 25mm   needs_clarification  score 0.14
  PASS  'safety shoes size 7'                  -> P-0053 Safety Boots Size 7      selected             score 0.53
  FAIL  'reflective bib'                       -> P-0060 Bib Tap 1/2 inch         needs_clarification  score 0.06  (expected P-0052, at rank 8)
  PASS  'spanar 12mm'                          -> P-0037 Spanner 12mm             needs_clarification  score 0.12
  PASS  'paip pvc 25mm'                        -> P-0058 PVC Pipe 25mm x 3m       needs_clarification  score 0.23
  FAIL  'kipas siling'                         -> nothing                         not_found            score 0.00  (expected P-0034, not in results)
  PASS  'sarung tangan nitril'                 -> P-0050 Nitrile Gloves Box 100   needs_clarification  score 0.07
  PASS  'pita pengukur 5m'                     -> P-0041 Measuring Tape 5m        selected             score 0.34
  FAIL  'gam epoksi'                           -> nothing                         not_found            score 0.00  (expected P-0056, not in results)
  FAIL  'pili air'                             -> nothing                         not_found            score 0.00  (expected P-0060, not in results)
  PASS  '100mm grinder'                        -> P-0045 Angle Grinder 4 inch     needs_clarification  score 0.10
  FAIL  '16 ft tape'                           -> P-0009 Hex Bolt M16 x 80mm      needs_clarification  score 0.09  (expected P-0041, at rank 3)
  PASS  '1400mm ceiling fan'                   -> P-0034 Ceiling Fan 56 inch      needs_clarification  score 0.15
  PASS  'm12 bolt, not the galvanised one'     -> P-0001 Hex Bolt M12 x 50mm      needs_clarification  score 0.11
  PASS  'pg16 gland, the plastic one'          -> P-0017 Cable Gland PG16         needs_clarification  score 0.30
  PASS  '18v drill without battery'            -> P-0044 Cordless Drill 18V       selected             score 0.62
  PASS  'led panel, the lower wattage one'     -> P-0032 LED Panel Light 18W      needs_clarification  score 0.17
  PASS  'galvanized hexbolt m12'               -> P-0002 Hex Bolt M12 x 50mm HD   needs_clarification  score 0.23
  PASS  'siliconee seelant'                    -> P-0054 Silicone Sealant 300ml   selected             score 0.48
  PASS  'cicular saw'                          -> P-0046 Circular Saw 185mm       needs_clarification  score 0.20
  PASS  'anti-fog gogles'                      -> P-0051 Safety Goggles Clear     needs_clarification  score 0.11
  PASS  'insulashun tape'                      -> P-0057 PVC Insulation Tape      needs_clarification  score 0.16
  FAIL  'torqe wrench'                         -> P-0042 TORQMAX                  needs_clarification  score 0.23  (expected P-0043, at rank 2)
```

### Agent eval, full output (`python eval/run_agent_eval.py`)

Local, starter-kit set:

```
Eval set   : /home/meranisa/projects/SUDU-AI-PRE-TASK-SHARVIN/eval/queries.json (20 queries)
Search mode: hybrid

=== Agent eval: local (qwen3:4b-instruct-2507-q4_K_M) ===
  'hex bolt m12 50'                      asked, right product among the choices         5.3s
  'FST-HB-M12X50'                        picked the right product                       2.5s
  '18 watt led panel'                    picked the right product                       2.3s
  'heavy duty galvanised hex bolt m12'   asked, right product among the choices         4.9s
  'CBL-PVC-25'                           picked the right product                       2.8s
  'mcb 63 amp c curve'                   picked the right product                       2.6s
  'armoured cable 6mm'                   picked the right product                       2.4s
  'brass cable gland pg16'               asked, right product among the choices         7.1s
  'TORQMAX'                              picked the right product                       2.3s
  'wd40'                                 picked the right product                       1.9s
  'elcb'                                 asked, right product among the choices         4.8s
  'hard hat with vents'                  asked, right product among the choices         4.9s
  'rust loosener can'                    asked, right product not among the choices     5.3s
  'disposable hand protection'           asked, right product among the choices         5.2s
  'fluorescent worker jacket'            asked, right product among the choices         4.1s
  'spike arrestor for switchboard'       asked, right product among the choices         5.2s
  'dynabolt'                             asked, right product not among the choices     5.0s
  'tape measure 5m'                      picked the right product                       2.3s
  '8 way distribution board'             picked the right product                       1.3s
  'steel toe boots size 7'               picked the right product                       1.7s

Right product picked     : 10/20
Asked, right in choices  : 8/20
Reached right product    : 18/20
Wrong product picked     : 0/20
Searched at all          : 20/20
Turn time                : p50 3.46s, max 7.05s
Per query                : 2.0 model calls, 2,686 tokens
Not reached (2):
  - 'rust loosener can'                    expected=P-0055 asked_missed got=['P-0037', 'P-0060', 'P-0003', 'P-0059', 'P-0001'] searched=['rust loosener']
  - 'dynabolt'                             expected=P-0007 asked_missed got=['P-0009', 'P-0003', 'P-0001', 'P-0004', 'P-0002'] searched=['dynabolt']
```

Cloud, starter-kit set: 17 of 20 queries scored before Groq's daily token cap (see the summary). The
per-query lines are in the summary table above.

Local, hard set (`--queries eval/queries_hard.json`):

```
Eval set   : eval/queries_hard.json (30 queries)
Search mode: hybrid

=== Agent eval: local (qwen3:4b-instruct-2507-q4_K_M) ===
  'rawl bolt'                            asked, right product among the choices         5.1s
  'lan cable 305m'                       picked the right product                       2.8s
  'tv aerial cable'                      asked, right product among the choices         4.8s
  'earth leakage breaker 40a'            asked, right product among the choices         7.3s
  'lightning protector for db'           asked, right product among the choices         6.0s
  'consumer unit 8 way'                  picked the right product                       1.4s
  'lineman pliers'                       picked the right product                       2.4s
  'cap head bolt m8'                     asked, right product among the choices         4.8s
  'safety shoes size 7'                  asked, right product among the choices         4.4s
  'reflective bib'                       asked, right product among the choices         5.0s
  'spanar 12mm'                          picked the right product                       2.6s
  'paip pvc 25mm'                        asked, right product among the choices         5.3s
  'kipas siling'                         asked, right product not among the choices     5.7s
  'sarung tangan nitril'                 asked, right product among the choices         5.0s
  'pita pengukur 5m'                     picked the right product                       1.8s
  'gam epoksi'                           asked, right product among the choices         4.7s
  'pili air'                             asked, right product not among the choices     4.5s
  '100mm grinder'                        asked, right product among the choices         4.8s
  '16 ft tape'                           asked, right product among the choices         5.6s
  '1400mm ceiling fan'                   asked, right product among the choices         5.1s
  'm12 bolt, not the galvanised one'     asked, right product among the choices         5.2s
  'pg16 gland, the plastic one'          asked, right product among the choices         5.7s
  '18v drill without battery'            asked, right product among the choices         5.2s
  'led panel, the lower wattage one'     asked, right product among the choices         5.8s
  'galvanized hexbolt m12'               asked, right product among the choices         4.8s
  'siliconee seelant'                    picked the right product                       2.0s
  'cicular saw'                          picked the right product                       2.2s
  'anti-fog gogles'                      asked, right product among the choices         5.3s
  'insulashun tape'                      asked, right product among the choices         5.2s
  'torqe wrench'                         picked the right product                       2.5s

Right product picked     : 8/30
Asked, right in choices  : 20/30
Reached right product    : 28/30
Wrong product picked     : 0/30
Searched at all          : 30/30
Turn time                : p50 4.89s, max 7.31s
Per query                : 2.0 model calls, 2,806 tokens
Not reached (2):
  - 'kipas siling'                         expected=P-0034 asked_missed got=['P-0030', 'P-0054', 'P-0031', 'P-0050', 'P-0056'] searched=['kipas siling']
  - 'pili air'                             expected=P-0060 asked_missed got=['P-0034', 'P-0061', '0090013', 'P-0049', 'P-0051'] searched=['pili air']
```

Cloud, hard set:

```
Eval set   : eval/queries_hard.json (30 queries)
Search mode: hybrid

=== Agent eval: cloud (openai/gpt-oss-120b) ===
  'rawl bolt'                            asked, right product among the choices         3.7s
  'lan cable 305m'                       picked the right product                      10.8s
  'tv aerial cable'                      asked, right product among the choices         7.8s
  'earth leakage breaker 40a'            asked, right product among the choices        10.4s
  'lightning protector for db'           asked, right product among the choices        10.8s
  'consumer unit 8 way'                  picked the right product                       5.4s
  'lineman pliers'                       picked the right product                      10.9s
  'cap head bolt m8'                     asked, right product among the choices         7.0s
  'safety shoes size 7'                  picked the right product                      14.2s
  'reflective bib'                       asked, right product among the choices        10.3s
  'spanar 12mm'                          picked the right product                      11.1s
  'paip pvc 25mm'                        asked, right product among the choices        11.5s
  'kipas siling'                         asked, right product not among the choices    12.9s
  'sarung tangan nitril'                 asked, right product among the choices         8.6s
  'pita pengukur 5m'                     picked the right product                      16.4s
  'gam epoksi'                           asked, right product among the choices         8.3s
  'pili air'                             asked, right product not among the choices     7.6s
  '100mm grinder'                        asked, right product among the choices         7.8s
  '16 ft tape'                           asked, right product among the choices        13.3s
  '1400mm ceiling fan'                   asked, right product among the choices         7.1s
  'm12 bolt, not the galvanised one'     asked, right product among the choices        11.5s
  'pg16 gland, the plastic one'          asked, right product among the choices        11.6s
  '18v drill without battery'            asked, right product among the choices        12.8s
  'led panel, the lower wattage one'     asked, right product among the choices        11.9s
  'galvanized hexbolt m12'               asked, right product among the choices        10.5s
  'siliconee seelant'                    asked, right product among the choices         7.1s
  'cicular saw'                          picked the right product                      10.5s
  'anti-fog gogles'                      picked the right product                       9.5s
  'insulashun tape'                      asked, right product among the choices         8.8s
  'torqe wrench'                         picked the right product                      15.4s

Right product picked     : 9/30
Asked, right in choices  : 19/30
Reached right product    : 28/30
Wrong product picked     : 0/30
Searched at all          : 30/30
Turn time                : p50 10.48s, max 16.39s
Per query                : 2.3 model calls, 2,925 tokens
Not reached (2):
  - 'kipas siling'                         expected=P-0034 asked_missed got=['P-0030', 'P-0054', 'P-0031', 'P-0050', 'P-0056'] searched=['kipas siling']
  - 'pili air'                             expected=P-0060 asked_missed got=['P-0034', 'P-0061', '0090013', 'P-0049', 'P-0051'] searched=['pili air']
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
