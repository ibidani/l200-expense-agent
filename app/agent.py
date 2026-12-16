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

"""ADK 2.0 graph-based Ambient Expense Agent.

Processes incoming expense reports (from Pub/Sub trigger events, JSON payloads,
or natural-language messages) through a deterministic + LLM graph workflow:
- Expenses under $100 route to ``auto_approve`` and are approved immediately.
- Expenses >= $100 route to ``review_agent`` for LLM risk analysis and structured
  alerting, then trigger a HITL ``RequestInput`` pause before logging the
  manager's final decision.
"""

from __future__ import annotations

import base64
import datetime
import json
import math
import os
from collections.abc import Iterator
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.adk import Agent, Context, Event, Workflow
from google.adk.apps import App, ResumabilityConfig
from google.adk.events import RequestInput
from google.adk.models import Gemini
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import BaseModel, Field, ValidationError

from app.tools import emit_expense_alert

load_dotenv()

_OPENCODE_DEFAULT_BASE_URL = "https://opencode.ai/inference/go/google"
_OPENCODE_DEFAULT_USER_AGENT = "ambient-expense-agent/0.1.0"
_OPENCODE_DEFAULT_SESSION = "ambient-expense-agent-default"
_OPENCODE_DEFAULT_MODEL = "gemini-4-argon"


def _get_opencode_api_key() -> str | None:
    """Return the stripped OPENCODE_API_KEY if configured, else None."""
    key = (os.getenv("OPENCODE_API_KEY") or "").strip()
    return key or None


def _normalize_opencode_base_url(raw_url: str | None = None) -> str:
    """Normalize OPENCODE_BASE_URL so google-genai does not double-append /v1beta."""
    url = (
        raw_url
        if raw_url is not None
        else os.getenv("OPENCODE_BASE_URL", _OPENCODE_DEFAULT_BASE_URL)
    )
    cleaned = url.strip().rstrip("/")
    if cleaned.endswith("/v1beta"):
        cleaned = cleaned[: -len("/v1beta")]
    return cleaned or _OPENCODE_DEFAULT_BASE_URL


def _resolve_model(env_var: str, default_model: str) -> str:
    """Resolve model name from env, defaulting to OpenCode Go's Gemini model when active."""
    explicit = (os.getenv(env_var) or "").strip()
    if explicit:
        return explicit
    if _get_opencode_api_key():
        return _OPENCODE_DEFAULT_MODEL
    return default_model


FAST_MODEL = _resolve_model("FAST_MODEL", "gemini-2.5-flash")
REVIEW_MODEL = _resolve_model("REVIEW_MODEL", "gemini-4-hydrogen")
REVIEW_THRESHOLD = 100.0

_AFFIRMATIVE_DECISIONS = frozenset({"approve", "approved", "yes", "y", "true"})


class ExpenseData(BaseModel):
    """Structured expense report data flowing through the workflow."""

    amount: float = Field(description="Expense amount in USD")
    submitter: str = Field(description="Email of the person who submitted")
    category: str = Field(description="Expense category, e.g. travel, meals")
    description: str = Field(description="What the expense is for")
    date: str = Field(description="Date of the expense (YYYY-MM-DD)")


def _opencode_headers(session_id: str | None = None) -> dict[str, str]:
    """Build required OpenCode Go headers (custom User-Agent + stable session ID)."""
    user_agent = (
        os.getenv("OPENCODE_USER_AGENT") or _OPENCODE_DEFAULT_USER_AGENT
    ).strip() or _OPENCODE_DEFAULT_USER_AGENT
    resolved_session = (
        (session_id or "").strip()
        or (os.getenv("OPENCODE_SESSION_ID") or "").strip()
        or _OPENCODE_DEFAULT_SESSION
    )
    return {
        "User-Agent": user_agent,
        "x-opencode-session": resolved_session,
    }


def _build_client_kwargs(session_id: str | None = None) -> dict[str, Any]:
    """Build google.genai.Client kwargs for OpenCode.ai when OPENCODE_API_KEY is set."""
    api_key = _get_opencode_api_key()
    if not api_key:
        return {}
    return {
        "enterprise": False,
        "api_key": api_key,
        "http_options": types.HttpOptions(
            base_url=_normalize_opencode_base_url(),
            headers=_opencode_headers(session_id),
        ),
    }


def _inject_opencode_headers(
    callback_context: Context, llm_request: LlmRequest
) -> LlmResponse | None:
    """Attach per-session OpenCode Go headers on ADK model requests."""
    if not _get_opencode_api_key():
        return None
    if llm_request.config is None:
        llm_request.config = types.GenerateContentConfig()
    if llm_request.config.http_options is None:
        llm_request.config.http_options = types.HttpOptions()
    headers = dict(llm_request.config.http_options.headers or {})
    session = getattr(callback_context, "session", None)
    session_id = getattr(session, "id", None)
    headers.update(_opencode_headers(session_id))
    llm_request.config.http_options.headers = headers
    return None


def _get_genai_client() -> genai.Client:
    """Create a GenAI client lazily so module import requires no credentials."""
    return genai.Client(**_build_client_kwargs())


def _fail_closed_expense(
    description: str,
    warning: str,
    *,
    amount: float = 0.0,
    submitter: str = "unknown",
    category: str = "other",
    date: str | None = None,
) -> dict[str, Any]:
    """Build an expense dict marked with parse_warning so routing fails closed."""
    safe_amount = amount if math.isfinite(amount) else 0.0
    return {
        "amount": safe_amount,
        "submitter": submitter,
        "category": category,
        "description": description,
        "date": date or datetime.date.today().isoformat(),
        "parse_warning": warning,
    }


def _finalize_validated_expense(
    expense: ExpenseData, *, existing_warning: str | None = None
) -> dict[str, Any]:
    """Dump validated ExpenseData and attach parse_warning if amount <= 0."""
    data = expense.model_dump()
    if existing_warning:
        data["parse_warning"] = existing_warning
    amount = float(data.get("amount", 0.0))
    if not math.isfinite(amount):
        data["amount"] = 0.0
        data.setdefault(
            "parse_warning",
            "Expense amount is non-finite; routed for manual review.",
        )
    elif amount <= 0.0:
        data.setdefault(
            "parse_warning",
            f"Non-positive expense amount ({amount:.2f}); routed for manual review.",
        )
    return data


def _extract_expense_from_text(text: str) -> dict[str, Any]:
    """Extract structured ExpenseData from natural-language text via FAST_MODEL."""
    cleaned = text.strip()
    today = datetime.date.today().isoformat()
    if not cleaned:
        return _fail_closed_expense(
            "",
            "Empty expense message; routed for manual review.",
            date=today,
        )

    prompt = (
        "Extract structured expense report fields from the message below.\n"
        "- Convert shorthand USD amounts accurately (e.g. '30kUSD' -> 30000.0, "
        "'$1.5k' -> 1500.0).\n"
        "- Preserve negative or zero amounts as stated; if no amount is present, "
        "set amount to 0.0.\n"
        "- Use 'unknown' for submitter if no email/person is stated, 'other' for "
        f"category if unclear, and '{today}' for date if no date is stated.\n\n"
        f"Message:\n{cleaned}"
    )
    try:
        client = _get_genai_client()
        response = client.models.generate_content(
            model=FAST_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ExpenseData,
                temperature=0.0,
            ),
        )
        if isinstance(response.parsed, ExpenseData):
            validated = response.parsed
        elif isinstance(response.parsed, dict):
            validated = ExpenseData.model_validate(response.parsed)
        elif response.text:
            validated = ExpenseData.model_validate_json(response.text)
        else:
            return _fail_closed_expense(
                cleaned,
                "Fast LLM extractor returned an empty response.",
                date=today,
            )
    except Exception as exc:
        return _fail_closed_expense(
            cleaned,
            f"Fast LLM extraction failed: {exc}",
            date=today,
        )

    return _finalize_validated_expense(validated)


def parse_expense_email(node_input: str) -> Event:
    """Parse a Pub/Sub trigger event, JSON payload, or text message into expense fields."""
    raw = node_input.strip()
    parsed: Any = None
    if raw.startswith("{"):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = None

    if not isinstance(parsed, dict):
        return Event(output=_extract_expense_from_text(raw))

    # Support raw Pub/Sub push envelopes ({"message": {"data": ...}})
    # as well as ADK trigger payloads ({"data": ...}) and direct expense JSON.
    if "message" in parsed and isinstance(parsed["message"], dict):
        data: Any = parsed["message"].get("data", {})
    elif "data" in parsed:
        data = parsed.get("data", {})
    else:
        data = parsed

    if isinstance(data, str):
        try:
            decoded = base64.b64decode(data).decode("utf-8")
            data = json.loads(decoded)
        except Exception:
            try:
                data = json.loads(data)
            except Exception:
                return Event(output=_extract_expense_from_text(data))

    if not isinstance(data, dict):
        return Event(output=_extract_expense_from_text(str(data)))

    if "amount" not in data:
        return Event(
            output=_fail_closed_expense(
                json.dumps(data)[:200],
                "Structured expense payload is missing required 'amount' field.",
                submitter=str(data.get("submitter", "unknown")),
                category=str(data.get("category", "other")),
                date=str(data.get("date") or datetime.date.today().isoformat()),
            )
        )

    try:
        validated = ExpenseData.model_validate(
            {
                "amount": data["amount"],
                "submitter": str(data.get("submitter", "unknown")),
                "category": str(data.get("category", "other")),
                "description": str(data.get("description", "")),
                "date": str(data.get("date", "")),
            }
        )
    except (ValidationError, TypeError, ValueError) as exc:
        return Event(
            output=_fail_closed_expense(
                str(data.get("description", "")),
                f"Structured expense validation failed: {exc}",
                submitter=str(data.get("submitter", "unknown")),
                category=str(data.get("category", "other")),
                date=str(data.get("date") or datetime.date.today().isoformat()),
            )
        )

    existing_warn = (
        str(data["parse_warning"]) if data.get("parse_warning") else None
    )
    return Event(
        output=_finalize_validated_expense(
            validated, existing_warning=existing_warn
        )
    )


def route_by_amount(node_input: dict[str, Any], ctx: Context) -> Event:
    """Route expenses deterministically using the $100 threshold (fail closed).

    Any ``parse_warning`` or non-positive amount (``amount <= 0``) always routes
    to ``NEEDS_REVIEW`` and never ``AUTO_APPROVE``. Persists ``expense_data`` via
    ``state`` on the emitted event so managed session backends retain it across
    HITL pauses and resumes.
    """
    _ = ctx
    has_warning = bool(node_input.get("parse_warning"))
    try:
        amount = float(node_input.get("amount", 0.0))
    except (TypeError, ValueError):
        amount = 0.0
        has_warning = True

    if (
        has_warning
        or not math.isfinite(amount)
        or amount <= 0.0
        or amount >= REVIEW_THRESHOLD
    ):
        route = "NEEDS_REVIEW"
    else:
        route = "AUTO_APPROVE"

    return Event(
        route=route,
        output=node_input,
        state={"expense_data": node_input},
    )


def auto_approve(node_input: dict[str, Any]) -> Event:
    """Auto-approve an expense under $100 and emit a structured INFO log."""
    amount = float(node_input.get("amount", 0.0))
    submitter = str(node_input.get("submitter", "unknown"))
    category = str(node_input.get("category", "other"))
    summary = (
        f"Expense auto-approved: ${amount:.2f} from {submitter} ({category})."
    )
    log_entry = {
        "severity": "INFO",
        "message": f"Expense auto-approved: ${amount:.2f} from {submitter}",
        "decision": "approved",
        "amount": amount,
        "submitter": submitter,
        "category": category,
    }
    print(json.dumps(log_entry), flush=True)
    return Event(
        message=summary,
        output={"status": "approved", **node_input},
    )


review_agent = Agent(
    name="review_agent",
    model=Gemini(
        model=REVIEW_MODEL,
        retry_options=types.HttpRetryOptions(attempts=3),
        client_kwargs=_build_client_kwargs() or None,
    ),
    mode="single_turn",
    before_model_callback=_inject_opencode_headers,
    description="Reviews expenses of $100 or more (or flagged/invalid expenses) for policy and risk factors.",
    instruction="""You are an expense review agent. You receive expense reports
of $100 or more, or flagged submissions with a `parse_warning` or non-positive
amount, that need review before approval.

Analyze the expense and:
1. Check for risk factors: unusual category for the amount, personal/non-business
   use, vague description, suspiciously round numbers, very high value (>$1000),
   any `parse_warning` / non-positive amount, or potential policy violations.
2. Call the `emit_expense_alert` tool with the submitter, amount, category,
   and a brief risk summary explaining why this expense needs human review.
3. Return a structured review.

Your review MUST include:
- **Amount**: The expense amount
- **Submitter**: Who submitted it
- **Category**: The expense category
- **Risk level**: low, medium, or high
- **Risk factors**: What flags you found (if any)
- **Recommendation**: approve, request-more-info, or escalate""",
    input_schema=ExpenseData,
    tools=[emit_expense_alert],
)


def _extract_review_text(node_input: Any) -> str:
    """Extract text from review_agent's output if present."""
    if isinstance(node_input, str):
        return node_input
    if isinstance(node_input, types.Content) and node_input.parts:
        texts = [part.text for part in node_input.parts if part.text]
        return "\n".join(texts)
    if isinstance(node_input, dict):
        parts = node_input.get("parts")
        if isinstance(parts, list):
            texts = [
                p.get("text", "")
                for p in parts
                if isinstance(p, dict) and p.get("text")
            ]
            if texts:
                return "\n".join(texts)
    return ""


def request_approval(node_input: Any, ctx: Context) -> Iterator[RequestInput]:
    """Pause the workflow via HITL RequestInput until a human approves or rejects."""
    expense = dict(ctx.state.get("expense_data", {}))
    review_text = _extract_review_text(node_input)
    payload = {**expense, "review_summary": review_text} if review_text else expense
    yield RequestInput(
        message="Expense requires manager approval. Approve or reject.",
        payload=payload,
    )


def _is_explicit_approval(value: Any) -> bool:
    """Return True only for explicit affirmative decisions (fail closed)."""
    if isinstance(value, bool):
        return value is True
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return False
        if stripped.startswith("{"):
            try:
                parsed_json = json.loads(stripped)
            except json.JSONDecodeError:
                return False
            return isinstance(parsed_json, dict) and _is_explicit_approval(
                parsed_json
            )
        return stripped.lower().rstrip(".!") in _AFFIRMATIVE_DECISIONS
    if isinstance(value, dict):
        if "confirmed" in value:
            confirmed = value["confirmed"]
            if isinstance(confirmed, bool):
                return confirmed is True
            if isinstance(confirmed, str):
                return confirmed.strip().lower() in {"true", "yes", "y"}
            return False
        if "decision" in value:
            dec = value["decision"]
            return isinstance(dec, (str, bool)) and _is_explicit_approval(dec)
        if "result" in value and len(value) == 1:
            return _is_explicit_approval(value["result"])
        return False
    return False


def process_decision(node_input: Any, ctx: Context) -> Event:
    """Process the human's approval/rejection response and emit the final result."""
    approved = _is_explicit_approval(node_input)
    expense = ctx.state.get("expense_data", {})
    status = "approved" if approved else "rejected"

    log_entry = {
        "severity": "INFO" if approved else "WARNING",
        "message": f"Expense {status} by manager",
        "decision": status,
    }
    print(json.dumps(log_entry), flush=True)

    submitter = expense.get("submitter", "unknown")
    amount = float(expense.get("amount", 0.0))
    category = expense.get("category", "")
    description = expense.get("description", "")
    date = expense.get("date", "")

    parts = [f"${amount:.2f} expense from {submitter} has been {status}."]
    if description:
        parts.append(f'"{description}" ({category}) on {date}.')
    if approved:
        parts.append(
            "The expense has been logged and will be processed for reimbursement."
        )
    else:
        parts.append(
            "The submitter will be notified and may resubmit with additional documentation."
        )

    summary = " ".join(parts)
    return Event(
        message=summary,
        output={"status": status, "message": summary},
    )


root_agent = Workflow(
    # Keep in sync with create_params.root_agent_name in agents-cli-manifest.yaml:
    # telemetry reports this name as gen_ai.agent.name, and agents-cli reports the
    # manifest's value.
    name="ambient_expense_agent",
    description=(
        "Ambient expense processing agent that auto-approves expenses under $100 "
        "and routes expenses of $100 or more through an LLM review agent and "
        "human-in-the-loop approval."
    ),
    edges=[
        ("START", parse_expense_email, route_by_amount),
        (
            route_by_amount,
            {
                "AUTO_APPROVE": auto_approve,
                "NEEDS_REVIEW": review_agent,
            },
        ),
        (review_agent, request_approval, process_decision),
    ],
)

app = App(
    root_agent=root_agent,
    name="app",
    resumability_config=ResumabilityConfig(is_resumable=True),
)
