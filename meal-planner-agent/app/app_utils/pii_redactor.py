"""PII redaction utilities for structured logging and Memory Bank pipelines.

Scrubs common sensitive identifiers (emails, phone numbers, SSNs, credit card
numbers, and API/bearer tokens) before data is written to logs or persisted
into long-term memory.
"""

from __future__ import annotations

import re
from typing import Any

_PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    (
        "CREDIT_CARD",
        re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
    ),
    (
        "PHONE",
        re.compile(
            r"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}(?!\d)"
        ),
    ),
    (
        "API_KEY",
        re.compile(
            r"(?:AIza[0-9A-Za-z_-]{35}|ya29\.[0-9A-Za-z_-]{20,}|"
            r"gh[pousr]_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,})"
        ),
    ),
)

_SENSITIVE_KEY_RE = re.compile(
    r"(?:password|passwd|secret|api[_-]?key|authorization|credential"
    r"|(?:access|auth|bearer|id|refresh|session|api|oauth)[_-]?token|^token$)",
    re.IGNORECASE,
)


def redact_text(text: str) -> tuple[str, list[str]]:
    """Scrub PII patterns from text and return (redacted_text, matched_categories)."""
    if not text:
        return text, []
    redacted = text
    matched: list[str] = []
    for label, pattern in _PII_PATTERNS:
        if pattern.search(redacted):
            matched.append(label)
            redacted = pattern.sub(f"[REDACTED_{label}]", redacted)
    return redacted, matched


def contains_pii(text: str) -> list[str]:
    """Return list of PII category labels detected in text."""
    _, matched = redact_text(text)
    return matched


def redact_value(value: Any) -> Any:
    """Recursively scrub PII and secret-named keys from arbitrary JSON-like structures."""
    if isinstance(value, str):
        redacted, _ = redact_text(value)
        return redacted
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if _SENSITIVE_KEY_RE.search(key_str):
                cleaned[key_str] = "[REDACTED_SECRET]"
            else:
                cleaned[key_str] = redact_value(v)
        return cleaned
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, tuple):
        return [redact_value(item) for item in value]
    return value
