"""Cloud-Logging-compatible structured JSON logging with OTel trace correlation & PII scrubbing."""

from __future__ import annotations

import datetime
import json
import logging
import os
import sys
from typing import Any

from opentelemetry import trace

from app.app_utils.pii_redactor import redact_text, redact_value

_CONFIGURED = False


def _trace_correlation_fields() -> dict[str, Any]:
    """Extract active OpenTelemetry trace/span IDs for Cloud Logging correlation."""
    span = trace.get_current_span()
    if span is None:
        return {}
    ctx = span.get_span_context()
    if ctx is None or not ctx.is_valid:
        return {}

    trace_id = format(ctx.trace_id, "032x")
    span_id = format(ctx.span_id, "016x")
    project_id = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
    trace_value = (
        f"projects/{project_id}/traces/{trace_id}" if project_id else trace_id
    )
    return {
        "logging.googleapis.com/trace": trace_value,
        "logging.googleapis.com/spanId": span_id,
        "logging.googleapis.com/trace_sampled": bool(ctx.trace_flags.sampled),
    }


class StructuredJsonFormatter(logging.Formatter):
    """Formats Python log records as single-line PII-scrubbed JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        raw_message = record.getMessage()
        clean_message, redacted_types = redact_text(raw_message)

        payload: dict[str, Any] = {
            "timestamp": datetime.datetime.fromtimestamp(
                record.created, tz=datetime.UTC
            ).isoformat(),
            "severity": record.levelname,
            "logger": record.name,
            "message": clean_message,
        }
        payload.update(_trace_correlation_fields())

        structured_fields = getattr(record, "structured_fields", None)
        if isinstance(structured_fields, dict):
            payload.update(redact_value(structured_fields))

        if redacted_types:
            payload["pii_redacted"] = redacted_types

        if record.exc_info:
            exc_text = self.formatException(record.exc_info)
            clean_exc, _ = redact_text(exc_text)
            payload["exception"] = clean_exc

        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_structured_logging(level: str | None = None) -> None:
    """Attach StructuredJsonFormatter to the `app` logger namespace idempotently."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    resolved_level = (level or os.environ.get("LOG_LEVEL", "INFO")).upper()
    app_logger = logging.getLogger("app")
    app_logger.setLevel(getattr(logging, resolved_level, logging.INFO))
    if not any(
        isinstance(getattr(h, "formatter", None), StructuredJsonFormatter)
        for h in app_logger.handlers
    ):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(StructuredJsonFormatter())
        app_logger.addHandler(handler)
    app_logger.propagate = False
    _CONFIGURED = True


def log_event(
    logger: logging.Logger,
    event_type: str,
    message: str,
    *,
    level: int = logging.INFO,
    **fields: Any,
) -> None:
    """Emit a structured JSON log event with automatic PII redaction & trace context."""
    configure_structured_logging()
    logger.log(
        level,
        message,
        extra={"structured_fields": {"event_type": event_type, **fields}},
    )
