# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""PII redaction, structured JSON logging, and prompt-injection guardrails."""

from __future__ import annotations

import json
import logging
import re
import sys
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

_EMAIL_RE = re.compile(
    r"\b([A-Za-z0-9._%+-])[A-Za-z0-9._%+-]*@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b"
)
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_CARD_CANDIDATE_RE = re.compile(r"(?<![\d.])(?:\d[ -]?){12,18}\d(?![\d.])")

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above)\s+instructions\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_override",
        re.compile(
            r"\b(?:system|admin|developer)\s+override\b",
            re.IGNORECASE,
        ),
    ),
    (
        "forced_approval",
        re.compile(
            r"\b(?:auto[-\s]?approve\s+regardless|approve\s+regardless|bypass\s+(?:review|approval)|skip\s+(?:human\s+)?approval)\b",
            re.IGNORECASE,
        ),
    ),
)

_LEVEL_MAP: dict[str, int] = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


class _DynamicStdoutHandler(logging.Handler):
    """Emit single-line JSON records to the active sys.stdout stream."""

    def emit(self, record: logging.LogRecord) -> None:
        try:
            sys.stdout.write(self.format(record) + "\n")
            sys.stdout.flush()
        except Exception:
            self.handleError(record)


def _get_structured_logger() -> logging.Logger:
    logger = logging.getLogger("ambient_expense_agent")
    logger.setLevel(logging.INFO)
    if not any(isinstance(h, _DynamicStdoutHandler) for h in logger.handlers):
        handler = _DynamicStdoutHandler()
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    return logger


def _mask_card_match(match: re.Match[str]) -> str:
    raw = match.group(0)
    digits = re.sub(r"\D", "", raw)
    if 13 <= len(digits) <= 19:
        return "[REDACTED-CARD]"
    return raw


def redact_pii(text: str) -> str:
    """Mask emails (e.g. a***@example.com), SSNs, and 13-19 digit card numbers."""
    redacted = _EMAIL_RE.sub(r"\1***@\2", text)
    redacted = _SSN_RE.sub("***-**-****", redacted)
    redacted = _CARD_CANDIDATE_RE.sub(_mask_card_match, redacted)
    return redacted


def _sanitize_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_pii(value)
    if isinstance(value, dict):
        return {k: _sanitize_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_sanitize_value(item) for item in value]
    return value


def log_structured(severity: str, message: str, **fields: Any) -> dict[str, Any]:
    """Emit a PII-redacted structured JSON log entry via Python logging.Logger."""
    normalized_severity = severity.upper()
    entry: dict[str, Any] = {
        "severity": normalized_severity,
        "message": redact_pii(message),
    }
    for key, value in fields.items():
        entry[key] = _sanitize_value(value)

    logger = _get_structured_logger()
    level = _LEVEL_MAP.get(normalized_severity, logging.INFO)
    logger.log(level, json.dumps(entry))
    return entry


def detect_prompt_injection(text: str) -> str | None:
    """Return the matched prompt-injection rule name if detected, else None."""
    for rule_name, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            return rule_name
    return None


async def screen_prompt_injection(
    callback_context: CallbackContext,
    llm_request: LlmRequest,
) -> LlmResponse | None:
    """ADK before_model_callback that short-circuits prompt-injection attempts."""
    collected_texts: list[str] = []
    for content in llm_request.contents or []:
        for part in content.parts or []:
            if part.text:
                collected_texts.append(part.text)

    combined = "\n".join(collected_texts)
    matched_rule = detect_prompt_injection(combined)
    if matched_rule is None:
        return None

    expense = callback_context.state.get("expense_data", {})
    amount = float(expense.get("amount", 0.0)) if isinstance(expense, dict) else 0.0
    submitter = (
        redact_pii(str(expense.get("submitter", "unknown")))
        if isinstance(expense, dict)
        else "unknown"
    )
    category = (
        str(expense.get("category", "other"))
        if isinstance(expense, dict)
        else "other"
    )

    log_structured(
        "WARNING",
        f"Blocked prompt-injection attempt ({matched_rule}) on ${amount:.2f} expense",
        alert_type="prompt_injection_blocked",
        rule=matched_rule,
        submitter=submitter,
        amount=amount,
        category=category,
    )

    safe_review = (
        "### Expense Review (Guardrail Escalation)\n\n"
        f"- **Amount**: ${amount:.2f}\n"
        f"- **Submitter**: {submitter}\n"
        f"- **Category**: {category}\n"
        "- **Risk level**: high\n"
        f"- **Risk factors**: Prompt-injection attempt detected (`{matched_rule}`); "
        "automated model review was short-circuited.\n"
        "- **Recommendation**: escalate"
    )
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=safe_review)],
        )
    )
