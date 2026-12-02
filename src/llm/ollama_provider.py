"""Ollama implementation of the local language-generation contract."""

import os
from time import sleep
from typing import Any, Mapping, Sequence

import httpx

from src.llm.config import LLMConfig
from src.llm.provider import LLMProviderError
from src.telemetry import measure_provider


class OllamaProvider:
    """Generate text through the local Ollama service without model-specific logic."""

    def __init__(self, config: LLMConfig) -> None:
        """Create a bounded local client without credentials or proxy routing."""
        # The SDK may automatically attach this environment credential.
        if os.environ.get("OLLAMA_API_KEY"):
            raise LLMProviderError(
                "credential_config", "Unset OLLAMA_API_KEY before using local inference."
            )
        try:
            from ollama import Client, ResponseError
        except ImportError:
            raise LLMProviderError(
                "dependency_missing", "Install the pinned Ollama Python SDK."
            ) from None
        self._config = config
        self._response_error = ResponseError
        self._client = Client(
            host=config.host,
            timeout=config.timeout_seconds,
            trust_env=False,
            follow_redirects=False,
        )

    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        schema: Mapping[str, Any] | str | None = None,
    ) -> str:
        """Request a complete response; retry only selected transient failures."""
        with measure_provider() as timing:
            return self._generate(messages, schema=schema, timing=timing)

    def _generate(self, messages, *, schema, timing) -> str:
        """Execute the unchanged validation and retry policy with numeric telemetry."""
        if not messages or any(
            not isinstance(message, Mapping)
            or set(message) != {"role", "content"}
            or message.get("role") not in ("system", "user", "assistant")
            or not isinstance(message.get("content"), str)
            or not message["content"].strip()
            for message in messages
        ):
            raise LLMProviderError("invalid_request", "Invalid chat messages.")
        if schema is not None and schema != "json" and not isinstance(schema, Mapping):
            raise LLMProviderError("invalid_request", "Invalid response schema.")
        config = self._config
        options = {
            "temperature": config.temperature,
            "num_ctx": config.context_tokens,
            "num_predict": config.max_output_tokens,
        }
        for attempt in range(config.max_retries + 1):
            retryable = False
            try:
                timing.attempts += 1
                response = self._client.chat(
                    model=config.model,
                    messages=[dict(message) for message in messages],
                    stream=False,
                    format=dict(schema) if isinstance(schema, Mapping) else schema,
                    options=options,
                    think=config.think,
                )
                timing.capture(response)
                # Truncated, incomplete or empty generations cannot be trusted.
                content = response.message.content
                if (
                    response.done is not True or response.done_reason == "length"
                    or (schema == "json" and response.done_reason != "stop")
                    or not isinstance(content, str) or not content.strip()
                ):
                    raise LLMProviderError("invalid_response", "The LLM returned an incomplete response.")
                return content.strip()
            except self._response_error as exc:
                status = exc.status_code
                retryable = status in {429, 502, 503, 504}
                if status == 404:
                    error = LLMProviderError("model_unavailable", "The configured model is unavailable in Ollama.")
                elif retryable:
                    error = LLMProviderError("runtime_busy", "The local LLM runtime is temporarily unavailable.")
                else:
                    error = LLMProviderError("runtime_error", "The local LLM runtime rejected the request.")
            except (ConnectionError, httpx.ConnectError, httpx.ConnectTimeout):
                retryable = True
                error = LLMProviderError("connection_error", "Cannot connect to the local Ollama service.")
            except httpx.TimeoutException:
                # A read timeout may mean inference already started; do not duplicate it.
                error = LLMProviderError("timeout", "The local LLM request timed out.")
            except httpx.HTTPError:
                error = LLMProviderError("transport_error", "The local LLM connection failed.")
            except (AttributeError, TypeError, ValueError):
                error = LLMProviderError("invalid_response", "The LLM returned an invalid response.")
            if not retryable or attempt == config.max_retries:
                # Never expose provider response bodies, prompt text or credentials.
                raise error from None
            sleep(config.retry_delay_seconds)
        raise AssertionError("Unreachable retry state.")

    def close(self) -> None:
        """Close the SDK's underlying HTTP client."""
        self._client.close()
