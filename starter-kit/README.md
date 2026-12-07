# Product Catalog Research Agent

An agentic product-search, clarification, and shortlist assistant built on top of the read-only `CatalogService` starter kit using **LangChain `1.0.4`** (`create_agent`) and **LangGraph `1.0.3`**.

> **Starter-kit integrity:** `catalog/service.py`, `data/products.json`, and `eval/queries.json` are untouched. All normalization, category filtering, hybrid ranking, state management, and error handling live in the agent layer above.

---

## Architecture & Module Layout

```
├── catalog/                 # Read-only starter kit backend (untouched)
├── data/products.json       # Read-only 63-product catalog (untouched)
├── eval/
│   ├── queries.json         # Read-only 20-query evaluation set (untouched)
│   └── run_eval.py          # Baseline + before/after tuning evaluation script
├── state/
│   └── agent_state.py       # CatalogAgentState + custom add_shortlist_items reducer
├── services/
│   ├── normalize.py         # Text, SKU, unit (6mm <-> 6.0mm), and category normalization
│   ├── catalog_adapter.py   # Client-side category filter, stub detection, caveats
│   ├── embeddings.py        # CPU dense embeddings (BAAI/bge-small-en-v1.5 via fastembed) + TF-IDF fallback
│   ├── kev_client.py        # Optional HTTP reranker client (silently falls back when off)
│   └── scorer.py            # HybridSearchEngine + ScoringConfig
├── tools/
│   ├── guard.py             # Enforces <= 2,000-char JSON limit on every tool result
│   ├── search.py            # Async search_products tool (auto-select vs needs_clarification)
│   ├── details.py           # get_product_details tool with null/stock caveats
│   └── shortlist.py         # add_to_shortlist & get_shortlist (state-only running total)
├── agent/
│   ├── prompts.py           # System prompt + clarification turn addendum
│   ├── middleware.py        # ClarificationGuardMiddleware (wrap_model_call & awrap_model_call)
│   └── build_agent.py       # Single create_agent assembly + Ollama / OpenAI-compatible config
├── scripts/
│   └── probe_catalog_service.py  # Reproduces CatalogService bugs and data traps
├── tests/                   # Pytest unit & middleware tests
├── demo/
│   ├── run_demos.py         # Runs all 3 demo scenarios live against the agent
│   └── transcripts.md       # Captured live demo transcripts
├── main.py                  # Interactive CLI runner
├── requirements.txt         # Pinned dependencies (langchain==1.0.4, langgraph==1.0.3, ...)
└── WRITEUP.md               # 1–2 page technical write-up
```

---

## Setup

Python **3.10+** (tested on Python 3.11) is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Model Configuration

By default, the agent uses a local Ollama model with Qwen3 thinking disabled (`reasoning=False` on `ChatOllama`), while keeping embeddings on **CPU** (`BAAI/bge-small-en-v1.5` via `fastembed`) so GPU VRAM is reserved for the chat model.

```bash
# Default local Ollama setup
export AGENT_PROVIDER=ollama
export AGENT_MODEL=qwen3:4b          # or qwen3:1.7b on tighter VRAM
export AGENT_BASE_URL=http://127.0.0.1:11434
export AGENT_THINKING=false

# Optional OpenAI-compatible API fallback
# export AGENT_PROVIDER=openai
# export AGENT_MODEL=gpt-4o-mini
# export OPENAI_API_KEY=...
```

Make sure your chosen Ollama model is pulled (`ollama pull qwen3:4b` or `ollama pull qwen3:1.7b`). The repository runs completely with **no Kev server required** (`KEV_ENABLED=0` by default).

---

## Usage

### 1. Probe the third-party `CatalogService`
```bash
python scripts/probe_catalog_service.py
```

### 2. Run Unit & Integration Tests
```bash
pytest -v
```

### 3. Run the 20-Query Search Evaluation
```bash
python eval/run_eval.py
```

### 4. Run the Live Demo Scenarios
```bash
python demo/run_demos.py
```

### 5. Interactive CLI
```bash
python main.py
```
