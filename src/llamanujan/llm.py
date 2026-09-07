from __future__ import annotations

import json
import http.client
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Mapping

class LLMConfigurationError(RuntimeError):
    """Raised when the OpenAI-compatible endpoint is not configured."""


class LLMAPIError(RuntimeError):
    """Raised when an OpenAI-compatible request or response is invalid."""


class LLMTransientError(LLMAPIError):
    """Raised for endpoint failures that are safe to retry."""


class LLMTruncatedResponseError(LLMAPIError):
    """Raised when the model exhausts its completion budget before answering."""


@dataclass(frozen=True)
class LLMUsage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True)
class LLMCompletion:
    """Visible answer plus non-authoritative reasoning and accounting metadata."""

    content: str
    reasoning_content: str = ""
    finish_reason: str | None = None
    usage: LLMUsage = LLMUsage()


@dataclass(frozen=True)
class OpenAICompatibleConfig:
    """Connection settings for an OpenAI-compatible Chat Completions endpoint."""

    base_url: str
    api_key: str
    model: str
    timeout: float = 1800.0
    temperature: float = 0.2
    max_completion_tokens: int | None = None
    enable_thinking: bool | None = None
    reasoning_effort: str | None = None
    thinking_budget: int | None = None
    max_retries: int = 2
    retry_backoff: float = 1.0
    request_dialect: str = "openai-compatible"
    structured_output: bool = False

    def __post_init__(self) -> None:
        if not self.base_url.strip():
            raise LLMConfigurationError("LLAMANUJAN_LLM_BASE_URL is required")
        if not self.api_key.strip():
            raise LLMConfigurationError("LLAMANUJAN_LLM_API_KEY is required")
        if not self.model.strip():
            raise LLMConfigurationError("LLAMANUJAN_LLM_MODEL is required")
        if self.timeout <= 0:
            raise ValueError("LLM timeout must be positive")
        if not 0 <= self.temperature <= 2:
            raise ValueError("LLM temperature must be between 0 and 2")
        if self.max_completion_tokens is not None and self.max_completion_tokens < 1:
            raise ValueError("LLM max_completion_tokens must be positive")
        if self.reasoning_effort is not None and not self.reasoning_effort.strip():
            raise ValueError("LLM reasoning_effort must not be empty")
        if self.thinking_budget is not None and self.thinking_budget < 1:
            raise ValueError("LLM thinking_budget must be positive")
        if self.reasoning_effort is not None and self.thinking_budget is not None:
            raise ValueError(
                "configure either LLM reasoning_effort or thinking_budget, not both"
            )
        if self.max_retries < 0:
            raise ValueError("LLM max_retries must be non-negative")
        if self.retry_backoff < 0:
            raise ValueError("LLM retry_backoff must be non-negative")
        if self.request_dialect not in {"openai-compatible", "openrouter"}:
            raise ValueError(
                "LLM request_dialect must be 'openai-compatible' or 'openrouter'"
            )

    @property
    def chat_completions_url(self) -> str:
        base = self.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return base + "/chat/completions"

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        profile: str | None = None,
    ) -> OpenAICompatibleConfig:
        values = os.environ if environ is None else environ
        selected_profile = profile or values.get("LLAMANUJAN_LLM_PROFILE")
        prefix = _profile_prefix(selected_profile) if selected_profile else None

        def setting(name: str, default: str = "") -> str:
            if prefix is not None:
                profiled = values.get(prefix + name)
                if profiled is not None:
                    return profiled
            return values.get("LLAMANUJAN_LLM_" + name, default)

        return cls(
            base_url=setting("BASE_URL"),
            api_key=setting("API_KEY"),
            model=setting("MODEL"),
            timeout=float(setting("TIMEOUT", "1800")),
            temperature=float(setting("TEMPERATURE", "0.2")),
            max_completion_tokens=_optional_int(
                setting("MAX_COMPLETION_TOKENS") or setting("MAX_TOKENS") or None
            ),
            enable_thinking=_optional_bool(setting("ENABLE_THINKING")),
            reasoning_effort=_optional_text(setting("REASONING_EFFORT")),
            thinking_budget=_optional_int(setting("THINKING_BUDGET")),
            max_retries=int(setting("MAX_RETRIES", "2")),
            retry_backoff=float(setting("RETRY_BACKOFF", "1.0")),
            request_dialect=setting("REQUEST_DIALECT", "openai-compatible"),
            structured_output=_optional_bool(setting("STRUCTURED_OUTPUT")) or False,
        )


LLMTransport = Callable[[str, Mapping[str, str], bytes, float], Mapping[str, Any]]


class OpenAICompatibleClient:
    """Small dependency-free client for the Chat Completions API shape."""

    def __init__(
        self,
        config: OpenAICompatibleConfig | None = None,
        *,
        transport: LLMTransport | None = None,
    ) -> None:
        self.config = config or OpenAICompatibleConfig.from_env()
        self._transport = transport or _urllib_transport
        self.last_completion: LLMCompletion | None = None

    def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        response_format: Mapping[str, object] | None = None,
    ) -> str:
        return self.complete_with_metadata(
            messages, response_format=response_format
        ).content

    def complete_with_metadata(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        response_format: Mapping[str, object] | None = None,
    ) -> LLMCompletion:
        if not messages:
            raise ValueError("at least one LLM message is required")
        request_object: dict[str, object] = {
            "model": self.config.model,
            "messages": list(messages),
            "temperature": self.config.temperature,
        }
        if response_format is not None:
            request_object["response_format"] = dict(response_format)
        if self.config.max_completion_tokens is not None:
            token_field = (
                "max_tokens"
                if self.config.request_dialect == "openrouter"
                else "max_completion_tokens"
            )
            request_object[token_field] = self.config.max_completion_tokens
        if self.config.request_dialect == "openrouter":
            reasoning: dict[str, object] = {}
            if self.config.enable_thinking is not None:
                reasoning["enabled"] = self.config.enable_thinking
            if self.config.reasoning_effort is not None:
                reasoning["effort"] = self.config.reasoning_effort
            if self.config.thinking_budget is not None:
                reasoning["max_tokens"] = self.config.thinking_budget
            if reasoning:
                request_object["reasoning"] = reasoning
        else:
            if self.config.enable_thinking is not None:
                request_object["enable_thinking"] = self.config.enable_thinking
            if self.config.reasoning_effort is not None:
                request_object["reasoning_effort"] = self.config.reasoning_effort
            if self.config.thinking_budget is not None:
                request_object["thinking_budget"] = self.config.thinking_budget
        payload = json.dumps(
            request_object,
            ensure_ascii=False,
        ).encode("utf-8")
        response = None
        for attempt in range(self.config.max_retries + 1):
            try:
                response = self._transport(
                    self.config.chat_completions_url,
                    {
                        "Authorization": f"Bearer {self.config.api_key}",
                        "Content-Type": "application/json",
                        "Accept": "application/json",
                    },
                    payload,
                    self.config.timeout,
                )
                break
            except (LLMTransientError, ConnectionError, TimeoutError, http.client.HTTPException):
                if attempt >= self.config.max_retries:
                    raise
                time.sleep(self.config.retry_backoff * (2**attempt))
        assert response is not None
        try:
            choice = response["choices"][0]
            message = choice["message"]
            content = message.get("content")
            reasoning_content = message.get("reasoning_content") or ""
            finish_reason = choice.get("finish_reason")
        except (KeyError, IndexError, TypeError) as error:
            raise LLMAPIError("response has no choices[0].message.content") from error
        usage = _parse_usage(response.get("usage"))
        if finish_reason in {"length", "max_tokens"}:
            raise LLMTruncatedResponseError(
                "model response was truncated by max_completion_tokens"
                + _usage_suffix(usage)
            )
        if not isinstance(content, str) or not content.strip():
            detail = " after producing reasoning" if reasoning_content else ""
            raise LLMAPIError(f"response content is empty or is not text{detail}")
        if not isinstance(reasoning_content, str):
            reasoning_content = ""
        completion = LLMCompletion(
            content=content,
            reasoning_content=reasoning_content,
            finish_reason=finish_reason if isinstance(finish_reason, str) else None,
            usage=usage,
        )
        self.last_completion = completion
        return completion


def _parse_usage(value: object) -> LLMUsage:
    if not isinstance(value, dict):
        return LLMUsage()
    details = value.get("completion_tokens_details")
    reasoning_tokens = details.get("reasoning_tokens") if isinstance(details, dict) else None
    return LLMUsage(
        prompt_tokens=_optional_nonnegative_int(value.get("prompt_tokens")),
        completion_tokens=_optional_nonnegative_int(value.get("completion_tokens")),
        reasoning_tokens=_optional_nonnegative_int(reasoning_tokens),
        total_tokens=_optional_nonnegative_int(value.get("total_tokens")),
    )


def _usage_suffix(usage: LLMUsage) -> str:
    if usage.completion_tokens is None:
        return ""
    suffix = f" (completion_tokens={usage.completion_tokens}"
    if usage.reasoning_tokens is not None:
        suffix += f", reasoning_tokens={usage.reasoning_tokens}"
    return suffix + ")"


def _optional_nonnegative_int(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _profile_prefix(profile: str) -> str:
    normalized = "".join(
        character.upper() if character.isalnum() else "_"
        for character in profile.strip()
    ).strip("_")
    if not normalized:
        raise LLMConfigurationError("LLAMANUJAN_LLM_PROFILE must not be empty")
    return f"LLAMANUJAN_LLM_PROFILE_{normalized}_"


def _optional_int(value: str | None) -> int | None:
    return None if value is None or not value.strip() else int(value)


def _optional_text(value: str | None) -> str | None:
    return None if value is None or not value.strip() else value.strip()


def _optional_bool(value: str | None) -> bool | None:
    if value is None or not value.strip():
        return None
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"invalid boolean environment value: {value!r}")


def _urllib_transport(
    url: str, headers: Mapping[str, str], body: bytes, timeout: float
) -> Mapping[str, Any]:
    request = urllib.request.Request(url, data=body, headers=dict(headers), method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")[:1000]
        error_type = LLMTransientError if error.code == 429 or error.code >= 500 else LLMAPIError
        raise error_type(f"LLM endpoint returned HTTP {error.code}: {detail}") from error
    except urllib.error.URLError as error:
        raise LLMTransientError(f"could not reach LLM endpoint: {error.reason}") from error
    except (ConnectionError, TimeoutError, http.client.HTTPException) as error:
        raise LLMTransientError(f"LLM connection failed: {error}") from error
    try:
        decoded = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise LLMAPIError("LLM endpoint returned invalid JSON") from error
    if not isinstance(decoded, dict):
        raise LLMAPIError("LLM endpoint returned a non-object JSON response")
    return decoded
