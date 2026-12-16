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

"""Multi-provider LLM configuration and ADK model factories.

Preserves the original Google Vertex AI / Gemini defaults (`gemini-2.5-flash`
for fast extraction and `gemini-4-hydrogen` for review) while enabling seamless
switching to OpenCode.ai (`deepseek-v4.1-flash` default), OpenAI, Anthropic,
OpenRouter, Ollama, and any OpenAI-compatible or LiteLLM-backed provider.
"""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator
from contextvars import ContextVar
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.adk import Context
from google.adk.models import Gemini
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import BaseModel, ValidationError

load_dotenv()

DEFAULT_GOOGLE_FAST_MODEL = "gemini-2.5-flash"
DEFAULT_GOOGLE_REVIEW_MODEL = "gemini-4-hydrogen"

OPENCODE_DEFAULT_MODEL = "deepseek-v4.1-flash"
OPENCODE_DEFAULT_OPENAI_BASE_URL = "https://opencode.ai/inference/go/openai/v1"
OPENCODE_DEFAULT_GOOGLE_BASE_URL = "https://opencode.ai/inference/go/google"
OPENCODE_DEFAULT_USER_AGENT = "ambient-expense-agent/0.1.0"
OPENCODE_DEFAULT_SESSION = "ambient-expense-agent-default"

_OLLAMA_DEFAULT_BASE_URL = "http://localhost:11434"

_PROVIDER_ALIASES: dict[str, str] = {
    "google": "google",
    "gemini": "google",
    "vertex": "google",
    "vertexai": "google",
    "opencode": "opencode",
    "opencode.ai": "opencode",
    "openai": "openai",
    "anthropic": "anthropic",
    "openrouter": "openrouter",
    "ollama": "ollama",
    "openai-compatible": "openai-compatible",
    "openai_compatible": "openai-compatible",
    "litellm": "litellm",
}


@dataclass(frozen=True)
class ProviderSpec:
    """Default model names and LiteLLM prefix rules for a supported provider."""

    name: str
    default_fast_model: str
    default_review_model: str


PROVIDER_SPECS: dict[str, ProviderSpec] = {
    "google": ProviderSpec(
        name="google",
        default_fast_model=DEFAULT_GOOGLE_FAST_MODEL,
        default_review_model=DEFAULT_GOOGLE_REVIEW_MODEL,
    ),
    "opencode": ProviderSpec(
        name="opencode",
        default_fast_model=OPENCODE_DEFAULT_MODEL,
        default_review_model=OPENCODE_DEFAULT_MODEL,
    ),
    "openai": ProviderSpec(
        name="openai",
        default_fast_model="gpt-4o-mini",
        default_review_model="gpt-4o",
    ),
    "anthropic": ProviderSpec(
        name="anthropic",
        default_fast_model="claude-haiku-4-5",
        default_review_model="claude-sonnet-4-6",
    ),
    "openrouter": ProviderSpec(
        name="openrouter",
        default_fast_model="openai/gpt-4o-mini",
        default_review_model="anthropic/claude-sonnet-4-6",
    ),
    "ollama": ProviderSpec(
        name="ollama",
        default_fast_model="llama3.2",
        default_review_model="llama3.2",
    ),
    "openai-compatible": ProviderSpec(
        name="openai-compatible",
        default_fast_model="gpt-4o-mini",
        default_review_model="gpt-4o",
    ),
    "litellm": ProviderSpec(
        name="litellm",
        default_fast_model="gpt-4o-mini",
        default_review_model="gpt-4o",
    ),
}

_request_extra_headers: ContextVar[dict[str, str] | None] = ContextVar(
    "_request_extra_headers", default=None
)


def _env_str(name: str) -> str | None:
    """Return a stripped environment variable value, or None if unset/blank."""
    value = (os.getenv(name) or "").strip()
    return value or None


def _env_bool(name: str) -> bool:
    """Return True if an environment variable is set to a truthy boolean."""
    return (os.getenv(name) or "").strip().lower() in {"1", "true", "yes", "on"}


def _is_gemini_model(model_name: str) -> bool:
    """Return True if model_name targets a native Gemini model."""
    return model_name.strip().lower().startswith("gemini-")


def resolve_provider() -> str:
    """Resolve the active LLM provider from environment variables.

    Precedence:
    1. Explicit ``LLM_PROVIDER`` env var.
    2. Explicit Google credentials/config (``GEMINI_API_KEY``, ``GOOGLE_API_KEY``,
       ``GOOGLE_GENAI_USE_ENTERPRISE``, or ``GOOGLE_GENAI_USE_VERTEXAI``).
    3. Auto-detected third-party provider env vars (OpenCode, OpenAI, Anthropic,
       OpenRouter, Ollama, or generic ``LLM_BASE_URL``).
    4. Original ``google`` default (e.g. GCP ADC on Agent Runtime / Cloud Run).
    """
    explicit = _env_str("LLM_PROVIDER")
    if explicit:
        normalized = _PROVIDER_ALIASES.get(explicit.lower())
        if not normalized:
            supported = ", ".join(sorted(PROVIDER_SPECS))
            raise ValueError(
                f"Unsupported LLM_PROVIDER={explicit!r}. Supported providers: {supported}"
            )
        return normalized

    if (
        _env_str("GEMINI_API_KEY")
        or _env_str("GOOGLE_API_KEY")
        or _env_bool("GOOGLE_GENAI_USE_ENTERPRISE")
        or _env_bool("GOOGLE_GENAI_USE_VERTEXAI")
    ):
        return "google"

    if _env_str("OPENCODE_API_KEY"):
        return "opencode"
    if _env_str("OPENAI_API_KEY"):
        return "openai"
    if _env_str("ANTHROPIC_API_KEY"):
        return "anthropic"
    if _env_str("OPENROUTER_API_KEY"):
        return "openrouter"
    if _env_str("OLLAMA_API_BASE") or _env_str("OLLAMA_HOST"):
        return "ollama"
    if _env_str("LLM_BASE_URL"):
        return "openai-compatible"

    return "google"


def resolve_model(
    env_var: str,
    default_google_model: str,
    *,
    role: str = "fast",
    provider: str | None = None,
) -> str:
    """Resolve a model name from env vars with provider-appropriate defaults.

    Checks ``env_var`` (e.g. ``FAST_MODEL`` / ``REVIEW_MODEL``), then shared
    ``LLM_MODEL``, then the resolved provider's default model.
    """
    explicit = _env_str(env_var) or _env_str("LLM_MODEL")
    if explicit:
        return explicit

    active = provider or resolve_provider()
    if active == "google":
        return default_google_model
    spec = PROVIDER_SPECS[active]
    return spec.default_fast_model if role == "fast" else spec.default_review_model


def resolve_fast_model(provider: str | None = None) -> str:
    """Resolve the fast extraction model."""
    return resolve_model(
        "FAST_MODEL", DEFAULT_GOOGLE_FAST_MODEL, role="fast", provider=provider
    )


def resolve_review_model(provider: str | None = None) -> str:
    """Resolve the expense review model."""
    return resolve_model(
        "REVIEW_MODEL", DEFAULT_GOOGLE_REVIEW_MODEL, role="review", provider=provider
    )


def opencode_headers(session_id: str | None = None) -> dict[str, str]:
    """Build required OpenCode Go headers (custom User-Agent + stable session ID)."""
    user_agent = _env_str("OPENCODE_USER_AGENT") or OPENCODE_DEFAULT_USER_AGENT
    resolved_session = (
        (session_id or "").strip()
        or _env_str("OPENCODE_SESSION_ID")
        or OPENCODE_DEFAULT_SESSION
    )
    return {
        "User-Agent": user_agent,
        "x-opencode-session": resolved_session,
    }


def normalize_opencode_base_url(
    raw_url: str | None = None, *, google_genai: bool = False
) -> str:
    """Normalize OPENCODE_BASE_URL for OpenAI-compatible or Google GenAI endpoints."""
    default_url = (
        OPENCODE_DEFAULT_GOOGLE_BASE_URL
        if google_genai
        else OPENCODE_DEFAULT_OPENAI_BASE_URL
    )
    url = (
        raw_url
        if raw_url is not None
        else (_env_str("OPENCODE_BASE_URL") or default_url)
    )
    cleaned = url.strip().rstrip("/")
    if google_genai and cleaned.endswith("/v1beta"):
        cleaned = cleaned[: -len("/v1beta")]
    return cleaned or default_url


def _resolve_provider_connection(
    provider: str, *, model_name: str, session_id: str | None = None
) -> dict[str, Any]:
    """Resolve api_key, api_base, and extra_headers for a non-Google provider."""
    if provider == "opencode":
        google_genai = _is_gemini_model(model_name)
        return {
            "api_key": _env_str("OPENCODE_API_KEY"),
            "api_base": normalize_opencode_base_url(google_genai=google_genai),
            "extra_headers": opencode_headers(session_id),
        }
    if provider == "openai":
        return {
            "api_key": _env_str("OPENAI_API_KEY") or _env_str("LLM_API_KEY"),
            "api_base": (
                _env_str("OPENAI_BASE_URL")
                or _env_str("OPENAI_API_BASE")
                or _env_str("LLM_BASE_URL")
            ),
            "extra_headers": None,
        }
    if provider == "anthropic":
        return {
            "api_key": _env_str("ANTHROPIC_API_KEY") or _env_str("LLM_API_KEY"),
            "api_base": _env_str("ANTHROPIC_BASE_URL") or _env_str("LLM_BASE_URL"),
            "extra_headers": None,
        }
    if provider == "openrouter":
        return {
            "api_key": _env_str("OPENROUTER_API_KEY") or _env_str("LLM_API_KEY"),
            "api_base": _env_str("OPENROUTER_BASE_URL") or _env_str("LLM_BASE_URL"),
            "extra_headers": None,
        }
    if provider == "ollama":
        return {
            "api_key": _env_str("LLM_API_KEY"),
            "api_base": (
                _env_str("OLLAMA_API_BASE")
                or _env_str("OLLAMA_HOST")
                or _env_str("LLM_BASE_URL")
                or _OLLAMA_DEFAULT_BASE_URL
            ),
            "extra_headers": None,
        }
    if provider == "openai-compatible":
        base_url = _env_str("LLM_BASE_URL") or _env_str("OPENAI_BASE_URL")
        api_key = _env_str("LLM_API_KEY") or _env_str("OPENAI_API_KEY")
        if base_url and not api_key:
            api_key = "not-needed"
        return {
            "api_key": api_key,
            "api_base": base_url,
            "extra_headers": None,
        }
    # provider == "litellm"
    return {
        "api_key": _env_str("LLM_API_KEY"),
        "api_base": _env_str("LLM_BASE_URL"),
        "extra_headers": None,
    }


def format_litellm_model(provider: str, model_name: str) -> str:
    """Format a model string with the proper LiteLLM provider prefix."""
    cleaned = model_name.strip()
    if provider == "litellm":
        return cleaned
    if provider == "openrouter":
        return cleaned if cleaned.startswith("openrouter/") else f"openrouter/{cleaned}"
    if provider == "ollama":
        if cleaned.startswith(("ollama/", "ollama_chat/")):
            return cleaned
        return f"ollama_chat/{cleaned}"
    if provider == "anthropic":
        return cleaned if cleaned.startswith("anthropic/") else f"anthropic/{cleaned}"
    if provider == "openai-compatible":
        return cleaned if cleaned.startswith("openai/") else f"openai/{cleaned}"
    if provider == "openai":
        return cleaned if cleaned.startswith("openai/") else f"openai/{cleaned}"
    if provider == "opencode":
        return cleaned if "/" in cleaned else f"openai/{cleaned}"
    return cleaned


def build_google_client_kwargs(
    *, provider: str | None = None, session_id: str | None = None
) -> dict[str, Any]:
    """Build google.genai.Client kwargs (empty for standard Google, customized for OpenCode Gemini)."""
    active = provider or resolve_provider()
    if active != "opencode":
        return {}
    api_key = _env_str("OPENCODE_API_KEY")
    if not api_key:
        return {}
    return {
        "enterprise": False,
        "api_key": api_key,
        "http_options": types.HttpOptions(
            base_url=normalize_opencode_base_url(google_genai=True),
            headers=opencode_headers(session_id),
        ),
    }


def inject_provider_headers(
    callback_context: Context, llm_request: LlmRequest
) -> LlmResponse | None:
    """ADK before_model_callback attaching per-session provider headers (e.g. OpenCode Go)."""
    if resolve_provider() != "opencode" or not _env_str("OPENCODE_API_KEY"):
        return None
    if llm_request.config is None:
        llm_request.config = types.GenerateContentConfig()
    if llm_request.config.http_options is None:
        llm_request.config.http_options = types.HttpOptions()
    headers = dict(llm_request.config.http_options.headers or {})
    session = getattr(callback_context, "session", None)
    session_id = getattr(session, "id", None)
    headers.update(opencode_headers(session_id))
    llm_request.config.http_options.headers = headers
    return None


def _strip_json_fences(text: str) -> str:
    """Strip optional ```json ... ``` markdown fences from LLM JSON responses."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return cleaned


class LiteLLMGenAIModels:
    """Minimal google-genai Models adapter backed by LiteLLM for multi-provider extraction."""

    def __init__(
        self,
        *,
        provider: str,
        api_key: str | None = None,
        api_base: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.provider = provider
        self.api_key = api_key
        self.api_base = api_base
        self.extra_headers = extra_headers

    def generate_content(
        self,
        *,
        model: str,
        contents: str,
        config: types.GenerateContentConfig | None = None,
    ) -> Any:
        import litellm

        litellm_model = format_litellm_model(self.provider, model)
        kwargs: dict[str, Any] = {
            "model": litellm_model,
            "messages": [{"role": "user", "content": contents}],
            "drop_params": True,
        }
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.api_base:
            kwargs["api_base"] = self.api_base
        if self.extra_headers:
            kwargs["extra_headers"] = dict(self.extra_headers)
        if config is not None and config.temperature is not None:
            kwargs["temperature"] = config.temperature

        schema = config.response_schema if config is not None else None
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            kwargs["response_format"] = schema

        response: Any = litellm.completion(**kwargs)
        message = response.choices[0].message
        raw_text = message.content if isinstance(message.content, str) else None
        parsed: Any = None
        if raw_text and isinstance(schema, type) and issubclass(schema, BaseModel):
            try:
                parsed = schema.model_validate_json(_strip_json_fences(raw_text))
            except ValidationError:
                parsed = None
        return SimpleNamespace(parsed=parsed, text=raw_text)


class LiteLLMGenAIClient:
    """Minimal google.genai.Client-compatible wrapper backed by LiteLLM."""

    def __init__(
        self,
        *,
        provider: str,
        api_key: str | None = None,
        api_base: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.provider = provider
        self.models = LiteLLMGenAIModels(
            provider=provider,
            api_key=api_key,
            api_base=api_base,
            extra_headers=extra_headers,
        )


def _create_litellm_adk_model(
    *,
    provider: str,
    model_name: str,
    api_key: str | None = None,
    api_base: str | None = None,
    extra_headers: dict[str, str] | None = None,
) -> BaseLlm:
    """Build an async-safe ADK LiteLlm model forwarding per-session HTTP headers."""
    from google.adk.models.lite_llm import LiteLlm, LiteLLMClient

    class _HeaderForwardingLiteLLMClient(LiteLLMClient):
        async def acompletion(
            self, model: Any, messages: Any, tools: Any, **kwargs: Any
        ) -> Any:
            req_headers = _request_extra_headers.get()
            if req_headers:
                kwargs["extra_headers"] = {
                    **(kwargs.get("extra_headers") or {}),
                    **req_headers,
                }
            return await super().acompletion(model, messages, tools, **kwargs)

    class _ProviderLiteLlm(LiteLlm):
        async def generate_content_async(
            self, llm_request: LlmRequest, stream: bool = False
        ) -> AsyncGenerator[LlmResponse, None]:
            http_headers = (
                llm_request.config.http_options.headers
                if llm_request.config and llm_request.config.http_options
                else None
            )
            token = (
                _request_extra_headers.set(dict(http_headers)) if http_headers else None
            )
            try:
                async for resp in super().generate_content_async(
                    llm_request, stream=stream
                ):
                    yield resp
            finally:
                if token is not None:
                    _request_extra_headers.reset(token)

    kwargs: dict[str, Any] = {
        "model": format_litellm_model(provider, model_name),
        "drop_params": True,
        "llm_client": _HeaderForwardingLiteLLMClient(),
    }
    if api_base:
        kwargs["api_base"] = api_base
    if api_key:
        kwargs["api_key"] = api_key
    if extra_headers:
        kwargs["extra_headers"] = dict(extra_headers)
    return _ProviderLiteLlm(**kwargs)


def _use_native_google_client(provider: str, model_name: str) -> bool:
    """Return True when native google-genai / ADK Gemini should be used."""
    if provider == "google":
        return True
    if provider == "opencode" and _is_gemini_model(model_name):
        return True
    return False


def build_fast_client(
    model_name: str | None = None, *, provider: str | None = None
) -> Any:
    """Create the client for FAST_MODEL extraction (native genai.Client or LiteLLM adapter)."""
    active = provider or resolve_provider()
    resolved_model = model_name or resolve_fast_model(provider=active)
    if _use_native_google_client(active, resolved_model):
        return genai.Client(**build_google_client_kwargs(provider=active))

    conn = _resolve_provider_connection(active, model_name=resolved_model)
    return LiteLLMGenAIClient(
        provider=active,
        api_key=conn["api_key"],
        api_base=conn["api_base"],
        extra_headers=conn["extra_headers"],
    )


def build_review_model(
    model_name: str | None = None, *, provider: str | None = None
) -> BaseLlm:
    """Create the ADK model for review_agent (native Gemini or multi-provider LiteLlm)."""
    active = provider or resolve_provider()
    resolved_model = model_name or resolve_review_model(provider=active)
    if _use_native_google_client(active, resolved_model):
        return Gemini(
            model=resolved_model,
            retry_options=types.HttpRetryOptions(attempts=3),
            client_kwargs=build_google_client_kwargs(provider=active) or None,
        )

    conn = _resolve_provider_connection(active, model_name=resolved_model)
    return _create_litellm_adk_model(
        provider=active,
        model_name=resolved_model,
        api_key=conn["api_key"],
        api_base=conn["api_base"],
        extra_headers=conn["extra_headers"],
    )
