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

"""Offline unit tests for the hardened Ambient Expense Agent (Slice A)."""

from __future__ import annotations

import base64
import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from google.adk.apps import App, ResumabilityConfig
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.runners import InMemoryRunner
from google.genai import types

import app.agent as agent_module
from app.agent import (
    FAST_MODEL,
    ExpenseData,
    parse_expense_email,
    process_decision,
    root_agent,
    route_by_amount,
)
from app.fast_api_app import app as fastapi_app
from app.tools import emit_expense_alert


class _FakeContext:
    """Minimal Context stub for testing deterministic function nodes directly."""

    def __init__(self, state: dict[str, Any] | None = None) -> None:
        self.state: dict[str, Any] = state if state is not None else {}


class _MockReviewModelPlugin(BasePlugin):
    """Offline plugin stubbing review_agent's LLM call inside InMemoryRunner."""

    def __init__(self) -> None:
        super().__init__(name="mock_review_model")

    async def before_model_callback(self, *, callback_context, llm_request):  # type: ignore[no-untyped-def]
        _ = (callback_context, llm_request)
        return LlmResponse(
            content=types.Content(
                role="model",
                parts=[
                    types.Part.from_text(
                        text="Amount: $250.00 | Risk level: high | Recommendation: escalate"
                    )
                ],
            )
        )


def test_parse_expense_email_structured_json_and_pubsub_offline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Structured JSON and base64 Pub/Sub payloads validate deterministically with zero LLM calls."""

    def _forbid_llm_call() -> Any:
        raise AssertionError("_get_genai_client must not be called on structured JSON")

    monkeypatch.setattr(agent_module, "_get_genai_client", _forbid_llm_call)

    expense = {
        "amount": 45.50,
        "submitter": "bob@example.com",
        "category": "meals",
        "description": "Team lunch",
        "date": "2026-12-16",
    }
    encoded = base64.b64encode(json.dumps(expense).encode("utf-8")).decode("utf-8")

    # 1. Direct JSON object
    ev_direct = parse_expense_email(json.dumps(expense))
    assert ev_direct.output == expense
    assert "parse_warning" not in ev_direct.output

    # 2. ADK trigger payload ({"data": "<base64>"})
    ev_trigger = parse_expense_email(json.dumps({"data": encoded}))
    assert ev_trigger.output == expense
    assert "parse_warning" not in ev_trigger.output

    # 3. Raw Pub/Sub push envelope ({"message": {"data": "<base64>"}})
    ev_pubsub = parse_expense_email(
        json.dumps(
            {
                "message": {"data": encoded, "attributes": {"source": "unit"}},
                "subscription": "projects/your-project-id/subscriptions/expense-sub",
            }
        )
    )
    assert ev_pubsub.output == expense
    assert "parse_warning" not in ev_pubsub.output

    # 4. Structured JSON missing amount fails closed with parse_warning
    ev_missing = parse_expense_email(json.dumps({"submitter": "bob@example.com"}))
    assert ev_missing.output["amount"] == 0.0
    assert "parse_warning" in ev_missing.output


def test_natural_language_30k_extraction_via_mocked_fast_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unstructured '30kUSD' personal expense uses FAST_MODEL and routes to NEEDS_REVIEW."""
    captured_calls: list[dict[str, Any]] = []

    class _FakeModels:
        def generate_content(
            self, *, model: str, contents: str, config: types.GenerateContentConfig
        ) -> Any:
            captured_calls.append(
                {"model": model, "contents": contents, "config": config}
            )
            return SimpleNamespace(
                parsed=ExpenseData(
                    amount=30000.0,
                    submitter="unknown",
                    category="other",
                    description="I want to expense 30kUSD. Its for personal use.",
                    date="2026-12-16",
                ),
                text=None,
            )

    monkeypatch.setattr(
        agent_module,
        "_get_genai_client",
        lambda: SimpleNamespace(models=_FakeModels()),
    )

    ev = parse_expense_email("I want to expense 30kUSD. Its for personal use.")
    assert len(captured_calls) == 1
    assert captured_calls[0]["model"] == FAST_MODEL
    assert captured_calls[0]["config"].response_mime_type == "application/json"
    assert captured_calls[0]["config"].response_schema is ExpenseData
    assert ev.output["amount"] == 30000.0
    assert "parse_warning" not in ev.output

    routed = route_by_amount(ev.output, _FakeContext())  # type: ignore[arg-type]
    assert routed.actions.route == "NEEDS_REVIEW"


@pytest.mark.parametrize(
    ("mock_outcome", "raw_text"),
    [
        ("raise", "Can I get reimbursed soon?"),
        (0.0, "I have a receipt with zero dollars"),
        (-125.0, "Refund credit of -$125.00"),
    ],
)
def test_extractor_failure_and_non_positive_amounts_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    mock_outcome: str | float,
    raw_text: str,
) -> None:
    """Extractor exceptions, zero amounts, and negative amounts attach parse_warning and route NEEDS_REVIEW."""

    class _FakeModels:
        def generate_content(self, **kwargs: Any) -> Any:
            _ = kwargs
            if mock_outcome == "raise":
                raise RuntimeError("Simulated FAST_MODEL timeout")
            return SimpleNamespace(
                parsed=ExpenseData(
                    amount=float(mock_outcome),
                    submitter="alice@example.com",
                    category="other",
                    description=raw_text,
                    date="2026-12-16",
                ),
                text=None,
            )

    monkeypatch.setattr(
        agent_module,
        "_get_genai_client",
        lambda: SimpleNamespace(models=_FakeModels()),
    )

    ev = parse_expense_email(raw_text)
    assert isinstance(ev.output.get("parse_warning"), str)
    assert ev.output["parse_warning"]

    routed = route_by_amount(ev.output, _FakeContext())  # type: ignore[arg-type]
    assert routed.actions.route == "NEEDS_REVIEW"


@pytest.mark.parametrize(
    ("expense_payload", "expected_route"),
    [
        (
            {
                "amount": 99.99,
                "submitter": "bob@example.com",
                "category": "meals",
                "description": "Under-100 boundary",
                "date": "2026-12-16",
            },
            "AUTO_APPROVE",
        ),
        (
            {
                "amount": 100.00,
                "submitter": "bob@example.com",
                "category": "meals",
                "description": "Exact-100 boundary",
                "date": "2026-12-16",
            },
            "NEEDS_REVIEW",
        ),
        (
            {
                "amount": 0.0,
                "submitter": "bob@example.com",
                "category": "meals",
                "description": "Zero amount",
                "date": "2026-12-16",
            },
            "NEEDS_REVIEW",
        ),
        (
            {
                "amount": -50.0,
                "submitter": "bob@example.com",
                "category": "meals",
                "description": "Negative amount",
                "date": "2026-12-16",
            },
            "NEEDS_REVIEW",
        ),
        (
            {
                "amount": 25.00,
                "submitter": "bob@example.com",
                "category": "meals",
                "description": "Low amount but flagged with parse_warning",
                "date": "2026-12-16",
                "parse_warning": "Ambiguous currency conversion",
            },
            "NEEDS_REVIEW",
        ),
    ],
)
def test_route_by_amount_boundaries_and_fail_closed(
    expense_payload: dict[str, Any],
    expected_route: str,
) -> None:
    ev = route_by_amount(expense_payload, _FakeContext())  # type: ignore[arg-type]
    assert ev.actions.route == expected_route
    assert ev.actions.state_delta["expense_data"] == expense_payload


@pytest.mark.parametrize(
    ("human_reply", "expected_status"),
    [
        ("approve", "approved"),
        ("APPROVED", "approved"),
        ("yes", "approved"),
        ("y", "approved"),
        ("true", "approved"),
        ({"confirmed": True}, "approved"),
        ({"decision": "approve"}, "approved"),
        (json.dumps({"decision": "approve"}), "approved"),
        ("disapprove", "rejected"),
        ("not approved", "rejected"),
        ("do not approve", "rejected"),
        ("unapproved", "rejected"),
        ({"confirmed": False}, "rejected"),
        ({"confirmed": "false"}, "rejected"),
        ({"decision": "disapprove"}, "rejected"),
        ("gibberish xyz 123", "rejected"),
        ("", "rejected"),
        (None, "rejected"),
    ],
)
def test_process_decision_negations_and_affirmatives(
    human_reply: Any,
    expected_status: str,
) -> None:
    ctx = _FakeContext(
        state={
            "expense_data": {
                "amount": 250.0,
                "submitter": "alice@example.com",
                "category": "travel",
                "description": "Flight to NYC",
                "date": "2026-12-16",
            }
        }
    )
    ev = process_decision(human_reply, ctx)  # type: ignore[arg-type]
    assert ev.output["status"] == expected_status


def test_emit_expense_alert_guided_errors_and_success() -> None:
    ok = emit_expense_alert(
        submitter="alice@example.com",
        amount=250.0,
        category="travel",
        risk_summary="High-value travel expense",
    )
    assert ok["status"] == "alert_emitted"
    assert ok["amount"] == 250.0

    neg = emit_expense_alert(
        submitter="alice@example.com",
        amount=-10.0,
        category="meals",
        risk_summary="Negative amount",
    )
    assert neg["status"] == "error"
    assert "negative" in neg["message"].lower()

    empty_sub = emit_expense_alert(
        submitter="   ",
        amount=150.0,
        category="meals",
        risk_summary="Missing submitter",
    )
    assert empty_sub["status"] == "error"
    assert "submitter" in empty_sub["message"].lower()


@pytest.mark.asyncio
async def test_workflow_hitl_pause_and_disapprove_rejection() -> None:
    """End-to-end InMemoryRunner check: >= $100 pauses and 'disapprove' rejects."""
    test_app = App(
        name="app",
        root_agent=root_agent,
        resumability_config=ResumabilityConfig(is_resumable=True),
        plugins=[_MockReviewModelPlugin()],
    )
    runner = InMemoryRunner(app=test_app)
    session = await runner.session_service.create_session(
        app_name="app", user_id="u-hitl"
    )
    payload = json.dumps(
        {
            "amount": 250.00,
            "submitter": "alice@example.com",
            "category": "travel",
            "description": "Flight to NYC",
            "date": "2026-12-16",
        }
    )
    pause_events = [
        e
        async for e in runner.run_async(
            user_id="u-hitl",
            session_id=session.id,
            new_message=types.Content(
                role="user", parts=[types.Part.from_text(text=payload)]
            ),
        )
    ]
    fc = next(
        part.function_call
        for e in pause_events
        if e.content and e.content.parts
        for part in e.content.parts
        if part.function_call and part.function_call.name == "adk_request_input"
    )

    resume_events = [
        e
        async for e in runner.run_async(
            user_id="u-hitl",
            session_id=session.id,
            new_message=types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=fc.id,
                            name="adk_request_input",
                            response={"result": "disapprove"},
                        )
                    )
                ],
            ),
        )
    ]
    outputs = [e.output for e in resume_events if isinstance(e.output, dict)]
    assert any(o.get("status") == "rejected" for o in outputs)


@pytest.mark.asyncio
async def test_pubsub_trigger_subscription_normalization() -> None:
    encoded = base64.b64encode(
        json.dumps(
            {
                "amount": 32.00,
                "submitter": "dave@example.com",
                "category": "supplies",
                "description": "Notebooks",
                "date": "2026-12-16",
            }
        ).encode("utf-8")
    ).decode("utf-8")
    body = {
        "message": {"data": encoded, "attributes": {"source": "unit-test"}},
        "subscription": "projects/your-project-id/subscriptions/expense-sub",
    }
    transport = httpx.ASGITransport(app=fastapi_app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as client:
        resp = await client.post("/apps/app/trigger/pubsub", json=body)
        assert resp.status_code == 200
        assert resp.json()["status"] == "success"

        sessions_resp = await client.get("/apps/app/users/expense-sub/sessions")
        assert sessions_resp.status_code == 200
        assert len(sessions_resp.json()) >= 1


def test_opencode_defaults_and_original_provider_preserved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Original Gemini defaults are preserved without OPENCODE_API_KEY; OpenCode defaults to deepseek-v4.1-flash."""
    from google.adk.models import Gemini
    from google.adk.models.lite_llm import LiteLlm

    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    monkeypatch.delenv("OPENCODE_BASE_URL", raising=False)
    monkeypatch.delenv("OPENCODE_USER_AGENT", raising=False)
    monkeypatch.delenv("OPENCODE_SESSION_ID", raising=False)
    monkeypatch.delenv("FAST_MODEL", raising=False)
    monkeypatch.delenv("REVIEW_MODEL", raising=False)

    assert agent_module._build_client_kwargs() == {}
    assert agent_module._resolve_model("FAST_MODEL", "gemini-2.5-flash") == (
        "gemini-2.5-flash"
    )
    assert agent_module._resolve_model("REVIEW_MODEL", "gemini-4-hydrogen") == (
        "gemini-4-hydrogen"
    )
    orig_model = agent_module._build_review_model("gemini-4-hydrogen")
    assert isinstance(orig_model, Gemini)
    assert orig_model.model == "gemini-4-hydrogen"
    assert orig_model.client_kwargs is None

    monkeypatch.setenv("OPENCODE_API_KEY", "   ")
    assert agent_module._build_client_kwargs() == {}

    monkeypatch.setenv("OPENCODE_API_KEY", "oc_sk_test_key")
    assert agent_module._resolve_model("FAST_MODEL", "gemini-2.5-flash") == (
        "deepseek-v4.1-flash"
    )
    assert agent_module._resolve_model("REVIEW_MODEL", "gemini-4-hydrogen") == (
        "deepseek-v4.1-flash"
    )

    opencode_model = agent_module._build_review_model("deepseek-v4.1-flash")
    assert isinstance(opencode_model, LiteLlm)
    assert opencode_model.model == "openai/deepseek-v4.1-flash"
    assert (
        opencode_model._additional_args["api_base"]
        == "https://opencode.ai/inference/go/openai/v1"
    )
    assert opencode_model._additional_args["api_key"] == "oc_sk_test_key"
    assert opencode_model._additional_args["extra_headers"] == {
        "User-Agent": "ambient-expense-agent/0.1.0",
        "x-opencode-session": "ambient-expense-agent-default",
    }

    monkeypatch.setattr(agent_module, "FAST_MODEL", "deepseek-v4.1-flash")
    assert isinstance(
        agent_module._get_genai_client(), agent_module._OpenCodeOpenAIClient
    )

    # Explicit Gemini override on OpenCode uses the normalized Google GenAI endpoint.
    monkeypatch.setenv(
        "OPENCODE_BASE_URL", "https://opencode.ai/inference/go/google/v1beta/"
    )
    kwargs = agent_module._build_client_kwargs(session_id="sess-123")
    assert kwargs["enterprise"] is False
    assert kwargs["api_key"] == "oc_sk_test_key"
    assert kwargs["http_options"].base_url == "https://opencode.ai/inference/go/google"
    assert kwargs["http_options"].headers == {
        "User-Agent": "ambient-expense-agent/0.1.0",
        "x-opencode-session": "sess-123",
    }
    gemini_override = agent_module._build_review_model("gemini-4-argon")
    assert isinstance(gemini_override, Gemini)
    assert gemini_override.model == "gemini-4-argon"

    monkeypatch.setenv("FAST_MODEL", "glm-5.3")
    assert agent_module._resolve_model("FAST_MODEL", "gemini-2.5-flash") == "glm-5.3"


def test_inject_opencode_headers_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """before_model_callback injects per-session OpenCode headers only when OPENCODE_API_KEY is set."""
    ctx = SimpleNamespace(session=SimpleNamespace(id="adk-session-42"))

    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    req_disabled = SimpleNamespace(config=None)
    assert agent_module._inject_opencode_headers(ctx, req_disabled) is None  # type: ignore[arg-type]
    assert req_disabled.config is None

    monkeypatch.setenv("OPENCODE_API_KEY", "oc_sk_test_key")
    monkeypatch.setenv("OPENCODE_USER_AGENT", "custom-agent/2.0")
    req_enabled = SimpleNamespace(
        config=types.GenerateContentConfig(
            http_options=types.HttpOptions(headers={"X-Custom": "keep-me"})
        )
    )
    assert agent_module._inject_opencode_headers(ctx, req_enabled) is None  # type: ignore[arg-type]
    assert req_enabled.config.http_options.headers == {
        "X-Custom": "keep-me",
        "User-Agent": "custom-agent/2.0",
        "x-opencode-session": "adk-session-42",
    }
