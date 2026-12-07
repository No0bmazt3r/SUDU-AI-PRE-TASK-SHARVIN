"""Agent middleware wrapping model calls."""

from __future__ import annotations

import json
from typing import Any, Awaitable, Callable

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.prompts import CLARIFICATION_ADDENDUM, PICK_ADDENDUM, TOOL_NUDGE


def _clarification_pending(request: ModelRequest) -> bool:
    """True if any tool result since the last model turn is a needs_clarification search.

    Scans all trailing ToolMessages, so a parallel tool call can't hide the search result.
    """
    for msg in reversed(request.messages or []):
        if not isinstance(msg, ToolMessage):
            return False
        try:
            parsed = json.loads(msg.content) if isinstance(msg.content, str) else None
        except ValueError:
            continue
        if isinstance(parsed, dict) and parsed.get("status") == "needs_clarification":
            return True
    return False


def _pending_choices(request: ModelRequest) -> list[dict[str, Any]] | None:
    """Choices from a needs_clarification search that the user is now replying to.

    Matches the history tail [ToolMessage(needs_clarification), AIMessage(question), HumanMessage].
    """
    msgs = request.messages or []
    if len(msgs) < 3 or not isinstance(msgs[-1], HumanMessage) or not isinstance(msgs[-3], ToolMessage):
        return None
    try:
        payload = json.loads(msgs[-3].content)
    except (TypeError, ValueError):
        return None
    if isinstance(payload, dict) and payload.get("status") == "needs_clarification":
        return payload.get("choices") or None
    return None


def _skipped_tools(request: ModelRequest, response: ModelResponse) -> bool:
    """First model call of a turn answered in plain text without calling any tool."""
    if not request.messages or not isinstance(request.messages[-1], HumanMessage):
        return False
    ai = next((m for m in response.result if isinstance(m, AIMessage)), None)
    return ai is not None and not ai.tool_calls


def _with_nudge(request: ModelRequest) -> ModelRequest:
    # Reminder goes right after the user's message (only for this call, never saved to
    # state): a small model ignored the same text at the end of the system prompt.
    return request.override(messages=[*request.messages, HumanMessage(content=TOOL_NUDGE.strip())])


class ClarificationGuardMiddleware(AgentMiddleware):
    """Wraps model calls to enforce tool-owned clarification & bounded context.

    1. When a ``search_products`` result since the last model turn is
       ``needs_clarification``, adds a strict system-prompt addendum so the model
       presents the tool's choices without inventing follow-up questions.
    2. Small local models sometimes answer "Added!" / "not found" without calling
       any tool. Ollama ignores ``tool_choice``, so we can't force a call; instead,
       if the first model call of a turn skips tools, retry once with TOOL_NUDGE.
       ponytail: one retry, no intent classifier; greetings/thanks pay one extra call.
    3. When the user answers a clarification, spells out option -> product ID so the
       model calls get_product_details with the right ID (the brief's required flow).
    4. Trims long histories for the small model.
    """

    def __init__(self, max_history_messages: int = 24) -> None:
        super().__init__()
        self.max_history_messages = max_history_messages

    def _prepare_request(self, request: ModelRequest) -> ModelRequest:
        overrides: dict[str, Any] = {}

        if _clarification_pending(request):
            base_prompt = request.system_prompt or ""
            if "[ACTIVE CLARIFICATION TURN]" not in base_prompt:
                overrides["system_prompt"] = base_prompt + CLARIFICATION_ADDENDUM

        choices = _pending_choices(request)
        if choices:
            mapping = "\n".join(f"  option {c.get('option')} = {c['id']} ({c['name']}, {c['code']})" for c in choices)
            overrides["system_prompt"] = (request.system_prompt or "") + PICK_ADDENDUM.format(mapping=mapping)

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
        req = self._prepare_request(request)
        response = handler(req)
        if _skipped_tools(req, response):
            response = handler(_with_nudge(req))
        return response

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        req = self._prepare_request(request)
        response = await handler(req)
        if _skipped_tools(req, response):
            response = await handler(_with_nudge(req))
        return response
