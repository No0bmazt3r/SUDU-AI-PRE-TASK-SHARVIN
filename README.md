# Product Catalog Research Agent

An agentic product-search, clarification, and shortlist assistant built on top of the read-only `CatalogService` starter kit using **LangChain `1.0.4`** (`create_agent`) and **LangGraph `1.0.3`**.

---

## 📁 Repository Structure

```
product-catalog-agent/
│
├── starter-kit/                    # 📦 Original files from Sudu AI team (UNTOUCHED)
│   ├── PLAN.md                     # Project plan and grading lens
│   ├── README.md                   # Team's original README
│   ├── requirements.txt            # Pinned dependencies
│   ├── pyproject.toml              # Pytest configuration
│   ├── TASK_BRIEF.md               # User prompt / task brief
│   ├── REPO_CONTEXT.md             # Repository context document
│   ├── main.py                     # Interactive CLI runner (pre-existing)
│   ├── .gitignore                  # Git ignore rules
│   ├── .gitattributes              # Git attributes
│   ├── catalog/                    # Read-only CatalogService API
│   │   └── service.py
│   ├── data/                       # Read-only product catalog
│   │   └── products.json
│   └── eval/                       # Read-only evaluation queries
│       └── queries.json
│
├── agent/                          # AI agent implementation
│   ├── prompts.py                  # System prompt + clarification addendum
│   ├── middleware.py               # ClarificationGuardMiddleware
│   ├── build_agent.py              # create_agent assembly
│   └── __init__.py
│
├── services/                       # Hybrid search and scoring services
│   ├── normalize.py                # Text, SKU, unit normalization (6mm <-> 6.0mm)
│   ├── catalog_adapter.py          # Category filter, stub detection, caveats
│   ├── embeddings.py               # CPU dense embeddings (bge-small-en-v1.5)
│   ├── kev_client.py               # Optional HTTP reranker client (falls back silently)
│   └── scorer.py                   # HybridSearchEngine + ScoringConfig
│
├── tools/                          # The four required tools
│   ├── guard.py                    # 2,000-char JSON limit enforcement
│   ├── search.py                   # Async search_products tool
│   ├── details.py                  # get_product_details with null/stock caveats
│   └── shortlist.py                # add_to_shortlist & get_shortlist
│
├── state/                          # State management
│   ├── agent_state.py              # AgentState + add_shortlist_items reducer
│   └── __init__.py
│
├── scripts/                        # Utility scripts
│   ├── setup-environment-linux.sh  # Linux: Python, Node, Ollama setup
│   ├── setup-environment-windows.bat  # Windows: same checks
│   ├── probe_catalog_service.py    # Reproduces CatalogService bugs & data traps
│   ├── setup_for_eval.py           # Environment prep (RTX 3050-friendly)
│   ├── run_friend_eval.py          # Hybrid eval benchmark (baseline + before/after tuning)
│   └── benchmark_model.py          # Local Ollama model benchmarking
│
├── tests/                          # Unit & integration tests
│   ├── test_reducer.py             # add_shortlist_items unit tests
│   ├── test_normalize.py           # Normalize function tests
│   └── test_tools.py               # Tool tests
│
└── demo/                           # Demo scenarios
    ├── run_demos.py                # Runs all 3 demo scenarios live
    └── transcripts.md              # Captured live demo transcripts
```

---

## 🎯 Goal

Build ONE agent with `create_agent` (from `langchain.agents`) that:
- Searches a 63-product catalog
- Handles ambiguous queries via a tool-owned clarification flow
- Maintains a shortlist across turns

Reviewers grade **judgment, not volume**: honest eval numbers, bugs found in `CatalogService`, explainable scoring formula, and honest answers about holes.

**Time budget**: about one working day.

---

## ⚙️ Key Constraints (do not violate)

- Pin exactly: `langchain==1.0.4`, `langgraph==1.0.3`
- Use `create_agent` from `langchain.agents`. **Do NOT use `create_react_agent`**
- **Do NOT edit `data/products.json` or `catalog/service.py`**. These are third-party APIs.
- Required agent features: system prompt governing tool selection; four tools; custom state reducer; at least one middleware wrapping the model call; at least one genuinely async tool
- Tools use `InjectedState` where they read state. Tools return `Dict[str, Any]` or a LangGraph `Command`.
- **Every tool result must serialize to <= 2,000 characters.** Enforce with a final guard.
- Code in separate modules: state, tools, agent, services.
- **Kev is optional**: System must work with Kev OFF. If Kev is unreachable, silently fall back to keyword + embeddings.
- Keep LLM calls per turn low (one to choose a tool, one for the reply).

---

## 📦 Starter Kit Integrity

`catalog/service.py`, `data/products.json`, and `eval/queries.json` are **untouched**. All normalization, category filtering, hybrid ranking, state management, and error handling live in the agent layer above.

---

## 🛠️ Setup

Python **3.10+** is required.

```bash
# 1. Clone and enter the repo
git clone <your-repo-url>
cd product-catalog-agent

# 2. Run the setup script for your OS
# Linux:
bash scripts/setup-environment-linux.sh
# Windows:
scripts/setup-environment-windows.bat

# 3. Or manual setup
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## 🦙 Model Configuration

By default, the agent uses a local Ollama model with Qwen3 thinking disabled (`reasoning=False` on `ChatOllama`), while keeping embeddings on **CPU** (`BAAI/bge-small-en-v1.5` via `fastembed`) so GPU VRAM is reserved for the chat model.

```bash
# Default local Ollama setup
export AGENT_PROVIDER=ollama
export AGENT_MODEL=qwen3:1.7b         # or qwen3:4b on tighter VRAM
export AGENT_BASE_URL=http://127.0.0.1:11434
export AGENT_THINKING=false

# Optional OpenAI-compatible API fallback
# export AGENT_PROVIDER=openai
# export AGENT_MODEL=gpt-4o-mini
# export OPENAI_API_KEY=...
```

**Important**: My laptop has an **RTX 3050 (4GB VRAM)** which cannot run the full eval pipeline involving qwen3:1.7B + Kev reranker simultaneously. I am testing with another laptop (friend's machine) with better GPU resources.

- **Scripts provided**:
  - `scripts/setup_for_eval.py` — prepares the environment on any machine, notes VRAM limitations
  - `scripts/run_friend_eval.py` — runs the full hybrid eval benchmark on a machine with sufficient VRAM, or on a friend's laptop

---

## 📊 Available Commands

```bash
# 1. Probe the third-party CatalogService
python scripts/probe_catalog_service.py

# 2. Run Unit & Integration Tests
pytest -v

# 3. Run the 20-Query Search Evaluation
python eval/run_eval.py

# 4. Run the Live Demo Scenarios
python demo/run_demos.py

# 5. Interactive CLI
python main.py

# 6. Benchmark the model
AGENT_MODEL=qwen3:1.7b python scripts/benchmark_model.py
```

---

## 📝 Write-up Scaffold

The write-up follows `PLAN.md §9` with `[HUMAN: fill]` placeholders for:

1. **Scoring formula** — weights, thresholds, why, trade-off, when auto-select goes wrong
2. **CatalogService verification** — table from §2.1 with how each bug was found
3. **Eval numbers** — before/after plus failing query names
4. **Invented product_id hole** — what stops it ( §5.4) and what does not
5. **One improvement** — e.g. scaling to 1,000-10,000+ products

---

## 🚀 Usage Workflow

### First Time Setup

```bash
# Run the Linux setup script (or Windows equivalent)
bash scripts/setup-environment-linux.sh

# This will:
#   - Check/install Python, Node.js, Ollama
#   - Set up .venv virtual environment
#   - Install Python dependencies from requirements.txt
#   - Note VRAM limitations for RTX 3050

# Start Ollama if not running
ollama serve

# Pull the required model
ollama pull qwen3:1.7b

# Verify the environment works
python scripts/probe_catalog_service.py
```

### Running the Agent

```bash
# Activate venv
source .venv/bin/activate

# Run the probet to verify CatalogService behavior
python scripts/probe_catalog_service.py

# Run the eval benchmark (baseline + before/after tuning)
python scripts/run_friend_eval.py

# Or run the original eval (may be limited on RTX 3050)
python eval/run_eval.py
```

### Running Demos

```bash
python demo/run_demos.py
```

This will run all 3 demo scenarios:
1. Ambiguous search -> clarification choices -> user picks -> details
2. State across turns: add items over several messages, then view shortlist with merged quantities
3. One handled error (unknown product or invalid quantity)