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

"""Offline unit tests for multi-provider LLM configuration and adapters."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from google.adk.models import Gemini
from google.adk.models.lite_llm import LiteLlm
from google.genai import types

from app.agent import ExpenseData
from app.app_utils import providers

_ALL_PROVIDER_ENV_VARS = (
    "LLM_PROVIDER",
    "LLM_MODEL",
    "LLM_API_KEY",
    "LLM_BASE_URL",
    "FAST_MODEL",
    "REVIEW_MODEL",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GOOGLE_GENAI_USE_ENTERPRISE",
    "GOOGLE_GENAI_USE_VERTEXAI",
    "OPENCODE_API_KEY",
    "OPENCODE_BASE_URL",
    "OPENCODE_USER_AGENT",
    "OPENCODE_SESSION_ID",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_API_BASE",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_BASE_URL",
    "OPENROUTER_API_KEY",
    "OPENROUTER_BASE_URL",
    "OLLAMA_API_BASE",
    "OLLAMA_HOST",
)


@pytest.fixture
def clean_provider_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clear all provider-related env vars so tests are isolated from local .env."""
    for var in _ALL_PROVIDER_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def test_original_google_defaults_preserved(clean_provider_env: None) -> None:
    """With no provider env vars, original Google Gemini defaults are preserved."""
    assert providers.resolve_provider() == "google"
    assert providers.resolve_fast_model() == "gemini-2.5-flash"
    assert providers.resolve_review_model() == "gemini-4-hydrogen"
    assert providers.build_google_client_kwargs() == {}

    model = providers.build_review_model()
    assert isinstance(model, Gemini)
    assert model.model == "gemini-4-hydrogen"
    assert model.client_kwargs is None


def test_google_credentials_win_over_stray_third_party_keys(
    clean_provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicit Google config takes precedence over third-party keys unless LLM_PROVIDER is set."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-stray")
    monkeypatch.setenv("OPENCODE_API_KEY", "oc_sk_stray")
    monkeypatch.setenv("GOOGLE_GENAI_USE_ENTERPRISE", "true")

    assert providers.resolve_provider() == "google"
    assert providers.resolve_fast_model() == "gemini-2.5-flash"
    assert providers.resolve_review_model() == "gemini-4-hydrogen"

    # Explicit LLM_PROVIDER overrides auto-detection.
    monkeypatch.setenv("LLM_PROVIDER", "opencode")
    assert providers.resolve_provider() == "opencode"
    assert providers.resolve_fast_model() == "deepseek-v4.1-flash"
    assert providers.resolve_review_model() == "deepseek-v4.1-flash"


def test_invalid_llm_provider_raises_clear_error(
    clean_provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "unknown-provider")
    with pytest.raises(ValueError, match="Unsupported LLM_PROVIDER"):
        providers.resolve_provider()


@pytest.mark.parametrize(
    ("env_updates", "expected_provider", "expected_fast", "expected_review"),
    [
        (
            {"OPENCODE_API_KEY": "oc_sk_test"},
            "opencode",
            "deepseek-v4.1-flash",
            "deepseek-v4.1-flash",
        ),
        (
            {"OPENAI_API_KEY": "sk-test"},
            "openai",
            "gpt-4o-mini",
            "gpt-4o",
        ),
        (
            {"ANTHROPIC_API_KEY": "sk-ant-test"},
            "anthropic",
            "claude-haiku-4-5",
            "claude-sonnet-4-6",
        ),
        (
            {"OPENROUTER_API_KEY": "sk-or-test"},
            "openrouter",
            "openai/gpt-4o-mini",
            "anthropic/claude-sonnet-4-6",
        ),
        (
            {"OLLAMA_HOST": "http://localhost:11434"},
            "ollama",
            "llama3.2",
            "llama3.2",
        ),
        (
            {"LLM_BASE_URL": "http://localhost:4000/v1", "LLM_MODEL": "local-model"},
            "openai-compatible",
            "local-model",
            "local-model",
        ),
    ],
)
def test_provider_auto_detection_and_default_models(
    clean_provider_env: None,
    monkeypatch: pytest.MonkeyPatch,
    env_updates: dict[str, str],
    expected_provider: str,
    expected_fast: str,
    expected_review: str,
) -> None:
    for key, value in env_updates.items():
        monkeypatch.setenv(key, value)

    assert providers.resolve_provider() == expected_provider
    assert providers.resolve_fast_model() == expected_fast
    assert providers.resolve_review_model() == expected_review


@pytest.mark.parametrize(
    ("provider", "model_name", "expected_litellm_model"),
    [
        ("opencode", "deepseek-v4.1-flash", "openai/deepseek-v4.1-flash"),
        ("opencode", "openai/deepseek-v4.1-flash", "openai/deepseek-v4.1-flash"),
        ("openai", "gpt-4o-mini", "openai/gpt-4o-mini"),
        ("anthropic", "claude-sonnet-4-6", "anthropic/claude-sonnet-4-6"),
        ("openrouter", "openai/gpt-4o-mini", "openrouter/openai/gpt-4o-mini"),
        (
            "openrouter",
            "openrouter/anthropic/claude-sonnet-4-6",
            "openrouter/anthropic/claude-sonnet-4-6",
        ),
        ("ollama", "llama3.2", "ollama_chat/llama3.2"),
        ("ollama", "ollama/qwen2.5", "ollama/qwen2.5"),
        (
            "openai-compatible",
            "meta-llama/Llama-3.3-70B-Instruct",
            "openai/meta-llama/Llama-3.3-70B-Instruct",
        ),
        ("litellm", "groq/llama-3.3-70b-versatile", "groq/llama-3.3-70b-versatile"),
    ],
)
def test_format_litellm_model(
    provider: str, model_name: str, expected_litellm_model: str
) -> None:
    assert (
        providers.format_litellm_model(provider, model_name) == expected_litellm_model
    )


def test_opencode_deepseek_and_gemini_override_routing(
    clean_provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OpenCode uses OpenAI-compatible LiteLLM for deepseek-v4.1-flash and Google GenAI for gemini-*."""
    monkeypatch.setenv("OPENCODE_API_KEY", "oc_sk_test_key")

    review_model = providers.build_review_model()
    assert isinstance(review_model, LiteLlm)
    assert review_model.model == "openai/deepseek-v4.1-flash"
    assert (
        review_model._additional_args["api_base"]
        == "https://opencode.ai/inference/go/openai/v1"
    )
    assert review_model._additional_args["api_key"] == "oc_sk_test_key"
    assert review_model._additional_args["extra_headers"] == {
        "User-Agent": "ambient-expense-agent/0.1.0",
        "x-opencode-session": "ambient-expense-agent-default",
    }

    fast_client = providers.build_fast_client()
    assert isinstance(fast_client, providers.LiteLLMGenAIClient)
    assert fast_client.models.api_base == "https://opencode.ai/inference/go/openai/v1"

    # Explicit Gemini override on OpenCode uses normalized Google GenAI endpoint.
    monkeypatch.setenv(
        "OPENCODE_BASE_URL", "https://opencode.ai/inference/go/google/v1beta/"
    )
    google_kwargs = providers.build_google_client_kwargs(session_id="sess-123")
    assert google_kwargs["enterprise"] is False
    assert google_kwargs["api_key"] == "oc_sk_test_key"
    assert (
        google_kwargs["http_options"].base_url
        == "https://opencode.ai/inference/go/google"
    )
    assert google_kwargs["http_options"].headers == {
        "User-Agent": "ambient-expense-agent/0.1.0",
        "x-opencode-session": "sess-123",
    }

    gemini_override = providers.build_review_model("gemini-4-argon")
    assert isinstance(gemini_override, Gemini)
    assert gemini_override.model == "gemini-4-argon"


def test_other_providers_build_expected_adk_models(
    clean_provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Anthropic, OpenRouter, Ollama, and local OpenAI-compatible endpoints build LiteLlm models."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    anthropic_model = providers.build_review_model()
    assert isinstance(anthropic_model, LiteLlm)
    assert anthropic_model.model == "anthropic/claude-sonnet-4-6"
    assert anthropic_model._additional_args["api_key"] == "sk-ant-test"

    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:11434")
    ollama_model = providers.build_review_model()
    assert isinstance(ollama_model, LiteLlm)
    assert ollama_model.model == "ollama_chat/llama3.2"
    assert ollama_model._additional_args["api_base"] == "http://127.0.0.1:11434"

    monkeypatch.delenv("OLLAMA_HOST")
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:8080/v1")
    monkeypatch.setenv("LLM_MODEL", "qwen2.5-7b")
    compat = providers.build_review_model()
    assert isinstance(compat, LiteLlm)
    assert compat.model == "openai/qwen2.5-7b"
    assert compat._additional_args["api_base"] == "http://127.0.0.1:8080/v1"
    assert compat._additional_args["api_key"] == "not-needed"


def test_litellm_genai_adapter_parses_structured_output_and_strips_fences(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LiteLLMGenAIModels validates Pydantic response_schema and handles fenced JSON."""
    captured: list[dict[str, Any]] = []

    def _fake_completion(**kwargs: Any) -> Any:
        captured.append(kwargs)
        fenced = (
            '```json\n{"amount": 250.0, "submitter": "alice@example.com", '
            '"category": "travel", "description": "Flight", "date": "2026-12-16"}\n```'
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=fenced))]
        )

    import litellm

    monkeypatch.setattr(litellm, "completion", _fake_completion)

    client = providers.LiteLLMGenAIClient(
        provider="opencode",
        api_key="oc_sk_test",
        api_base="https://opencode.ai/inference/go/openai/v1",
        extra_headers={"User-Agent": "ambient-expense-agent/0.1.0"},
    )
    resp = client.models.generate_content(
        model="deepseek-v4.1-flash",
        contents="Expense $250 flight",
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=ExpenseData,
            temperature=0.0,
        ),
    )

    assert len(captured) == 1
    assert captured[0]["model"] == "openai/deepseek-v4.1-flash"
    assert captured[0]["response_format"] is ExpenseData
    assert captured[0]["drop_params"] is True
    assert isinstance(resp.parsed, ExpenseData)
    assert resp.parsed.amount == 250.0
    assert resp.parsed.submitter == "alice@example.com"


def test_inject_provider_headers_callback(
    clean_provider_env: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """inject_provider_headers attaches per-session OpenCode headers only when OpenCode is active."""
    ctx = SimpleNamespace(session=SimpleNamespace(id="adk-session-42"))

    req_disabled = SimpleNamespace(config=None)
    assert providers.inject_provider_headers(ctx, req_disabled) is None  # type: ignore[arg-type]
    assert req_disabled.config is None

    monkeypatch.setenv("OPENCODE_API_KEY", "oc_sk_test_key")
    monkeypatch.setenv("OPENCODE_USER_AGENT", "custom-agent/2.0")
    req_enabled = SimpleNamespace(
        config=types.GenerateContentConfig(
            http_options=types.HttpOptions(headers={"X-Custom": "keep-me"})
        )
    )
    assert providers.inject_provider_headers(ctx, req_enabled) is None  # type: ignore[arg-type]
    assert req_enabled.config.http_options.headers == {
        "X-Custom": "keep-me",
        "User-Agent": "custom-agent/2.0",
        "x-opencode-session": "adk-session-42",
    }
