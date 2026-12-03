"""Runner-wide observability plugin capturing structured Intent vs. Outcome telemetry.

Records pre-execution intent (`before_tool_callback`, `before_model_callback`)
paired with post-execution outcome and latency (`after_tool_callback`,
`on_tool_error_callback`, `after_model_callback`) as PII-scrubbed JSON log
events correlated with active OpenTelemetry trace/span IDs.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin, CallbackContext
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext

from app.app_utils.pii_redactor import redact_value
from app.app_utils.structured_logging import log_event

logger = logging.getLogger(__name__)


class ObservabilityAuditPlugin(BasePlugin):
    """Captures structured Intent vs. Outcome events across all agents and tools."""

    def __init__(self) -> None:
        super().__init__(name="ObservabilityAuditPlugin")
        self._tool_start_times: dict[str, float] = {}
        self._model_start_times: dict[str, float] = {}

    def _tool_timer_key(self, tool: BaseTool, tool_context: ToolContext) -> str:
        inv_id = getattr(tool_context, "invocation_id", "unknown")
        return f"{inv_id}:{tool.name}"

    def _model_timer_key(self, callback_context: CallbackContext) -> str:
        inv_id = getattr(callback_context, "invocation_id", "unknown")
        agent_name = getattr(callback_context, "agent_name", "unknown")
        return f"{inv_id}:{agent_name}"

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        key = self._model_timer_key(callback_context)
        self._model_start_times[key] = time.perf_counter()
        log_event(
            logger,
            "model_intent",
            "Dispatching LLM inference request.",
            agent_name=getattr(callback_context, "agent_name", "unknown"),
            invocation_id=getattr(callback_context, "invocation_id", "unknown"),
            model=getattr(llm_request, "model", "default"),
            message_count=len(getattr(llm_request, "contents", []) or []),
        )
        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        key = self._model_timer_key(callback_context)
        started = self._model_start_times.pop(key, None)
        latency_ms = round((time.perf_counter() - started) * 1000, 2) if started else None

        parts = (
            llm_response.content.parts
            if llm_response.content and llm_response.content.parts
            else []
        )
        tool_calls = [
            fc.name
            for p in parts
            if (fc := getattr(p, "function_call", None)) is not None and fc.name
        ]
        usage = getattr(llm_response, "usage_metadata", None)
        log_event(
            logger,
            "model_outcome",
            "Completed LLM inference response.",
            agent_name=getattr(callback_context, "agent_name", "unknown"),
            invocation_id=getattr(callback_context, "invocation_id", "unknown"),
            latency_ms=latency_ms,
            intended_tool_calls=tool_calls,
            has_text=any(bool(getattr(p, "text", None)) for p in parts),
            prompt_tokens=getattr(usage, "prompt_token_count", None) if usage else None,
            output_tokens=getattr(usage, "candidates_token_count", None)
            if usage
            else None,
        )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        key = self._tool_timer_key(tool, tool_context)
        self._tool_start_times[key] = time.perf_counter()
        log_event(
            logger,
            "tool_intent",
            f"Agent intends to execute tool '{tool.name}'.",
            agent_name=getattr(tool_context, "agent_name", "unknown"),
            invocation_id=getattr(tool_context, "invocation_id", "unknown"),
            tool_name=tool.name,
            intended_args=redact_value(tool_args),
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        del tool_args
        key = self._tool_timer_key(tool, tool_context)
        started = self._tool_start_times.pop(key, None)
        latency_ms = round((time.perf_counter() - started) * 1000, 2) if started else None

        status = result.get("status", "unknown") if isinstance(result, dict) else "ok"
        error_code = result.get("error_code") if isinstance(result, dict) else None
        log_event(
            logger,
            "tool_outcome",
            f"Completed tool '{tool.name}' with status '{status}'.",
            agent_name=getattr(tool_context, "agent_name", "unknown"),
            invocation_id=getattr(tool_context, "invocation_id", "unknown"),
            tool_name=tool.name,
            outcome_status=status,
            error_code=error_code,
            latency_ms=latency_ms,
        )
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        del tool_args
        key = self._tool_timer_key(tool, tool_context)
        started = self._tool_start_times.pop(key, None)
        latency_ms = round((time.perf_counter() - started) * 1000, 2) if started else None

        log_event(
            logger,
            "tool_error",
            f"Tool '{tool.name}' raised an unhandled exception.",
            level=logging.ERROR,
            agent_name=getattr(tool_context, "agent_name", "unknown"),
            invocation_id=getattr(tool_context, "invocation_id", "unknown"),
            tool_name=tool.name,
            error_type=type(error).__name__,
            latency_ms=latency_ms,
        )
        return None
