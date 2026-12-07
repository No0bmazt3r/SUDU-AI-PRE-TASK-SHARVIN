"""Agent builder using langchain.agents.create_agent."""

from __future__ import annotations

import os
from typing import Any, Optional

from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import InMemorySaver

# Non-thinking Qwen3 build. Plain `qwen3:4b` on Ollama now resolves to the 2507 *thinking*
# model, which ignores think=false and leaks ~400 tokens of reasoning into every reply.
DEFAULT_OLLAMA_MODEL = "qwen3:4b-instruct-2507-q4_K_M"

from agent.middleware import ClarificationGuardMiddleware
from agent.prompts import SYSTEM_PROMPT
from services.catalog_adapter import CatalogAdapter
from services.scorer import HybridSearchEngine, ScoringConfig
from state.agent_state import CatalogAgentState
from tools.details import build_details_tool
from tools.search import build_search_tool
from tools.shortlist import build_shortlist_tools


def build_chat_model(
    *,
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
    base_url: Optional[str] = None,
    temperature: float = 0.0,
) -> BaseChatModel:
    """Create the chat model from args or env vars (Ollama default, OpenAI API fallback)."""
    prov = (provider or os.getenv("AGENT_PROVIDER", "ollama")).strip().lower()
    if prov == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_name or os.getenv("AGENT_MODEL", "gpt-4o-mini"),
            base_url=base_url or os.getenv("OPENAI_BASE_URL") or None,
            temperature=temperature,
        )

    from langchain_ollama import ChatOllama

    thinking = os.getenv("AGENT_THINKING", "false").strip().lower() in {"1", "true", "yes"}
    return ChatOllama(
        model=model_name or os.getenv("AGENT_MODEL", DEFAULT_OLLAMA_MODEL),
        base_url=base_url or os.getenv("AGENT_BASE_URL", "http://127.0.0.1:11434"),
        temperature=temperature,
        reasoning=thinking,
        # Ollama defaults to a 4096-token window and silently cuts the *start* of the
        # prompt (our system prompt) once a conversation grows past it; turns here are
        # already ~2-6k tokens. 8192 fits next to Kev-0.8B on an 8 GB GPU.
        num_ctx=int(os.getenv("AGENT_NUM_CTX", "8192")),
    )


def build_catalog_agent(
    *,
    model: Optional[BaseChatModel] = None,
    scoring_config: Optional[ScoringConfig] = None,
    checkpointer: Optional[Any] = None,
    use_checkpointer: bool = True,
):
    """Build and compile the Product Catalog Research Agent via ``create_agent``."""
    adapter = CatalogAdapter()
    engine = HybridSearchEngine(
        adapter=adapter,
        config=scoring_config or ScoringConfig(),
    )

    search_products = build_search_tool(engine)
    get_product_details = build_details_tool(adapter)
    add_to_shortlist, get_shortlist = build_shortlist_tools(adapter)

    tools = [
        search_products,
        get_product_details,
        add_to_shortlist,
        get_shortlist,
    ]

    llm = model or build_chat_model()
    saver = checkpointer if checkpointer is not None else (InMemorySaver() if use_checkpointer else None)

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=SYSTEM_PROMPT,
        middleware=[ClarificationGuardMiddleware()],
        state_schema=CatalogAgentState,
        checkpointer=saver,
    )
    return agent
