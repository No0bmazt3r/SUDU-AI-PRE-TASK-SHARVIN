"""Agent middleware wrapping model calls."""

from __future__ import annotations

import json
from typing import Any, Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import ToolMessage

from agent.prompts import CLARIFICATION_ADDENDUM


def _last_tool_payload(request: ModelRequest) -> dict[str, Any] | None:
    """Return parsed JSON payload if the latest message is a ToolMessage."""
    if not request.messages:
        return None
    last = request.messages[-1]
    if not isinstance(last, ToolMessage):
        return None
    content = last.content
    if not isinstance(content, str):
        return None
    try:
        parsed = json.loads(content)
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


class ClarificationGuardMiddleware(AgentMiddleware):
    """Wraps model calls to enforce tool-owned clarification & bounded context.

    When the immediately preceding tool output is a ``search_products``
    ``needs_clarification`` response, injects a strict system-prompt addendum
    so the model presents the tool's choices verbatim without inventing
    additional follow-up questions.
    """

    def __init__(self, max_history_messages: int = 24) -> None:
        super().__init__()
        self.max_history_messages = max_history_messages

    def _prepare_request(self, request: ModelRequest) -> ModelRequest:
        overrides: dict[str, Any] = {}

        payload = _last_tool_payload(request)
        if payload and payload.get("status") == "needs_clarification":
            base_prompt = request.system_prompt or ""
            if "[ACTIVE CLARIFICATION TURN]" not in base_prompt:
                overrides["system_prompt"] = base_prompt + CLARIFICATION_ADDENDUM

        if len(request.messages) > self.max_history_messages:
            trimmed = request.messages[-self.max_history_messages :]
            # Never start a sliced history with an orphaned ToolMessage
            while trimmed and isinstance(trimmed[0], ToolMessage):
                trimmed = trimmed[1:]
            overrides["messages"] = trimmed

        return request.override(**overrides) if overrides else request

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        return handler(self._prepare_request(request))

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        return await handler(self._prepare_request(request))
