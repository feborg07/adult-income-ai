"""Runtime-independent language generation contract."""

from typing import Any, Mapping, Protocol, Sequence

from src.llm.config import LLMConfig


class LLMProviderError(RuntimeError):
    """Expose a stable, user-safe failure code without raw provider details."""

    def __init__(self, code: str, message: str) -> None:
        """Initialize the public error code and safe message."""
        self.code = code
        super().__init__(message)


class LLMProvider(Protocol):
    """Define the generation boundary used by conversational application code."""

    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        schema: Mapping[str, Any] | str | None = None,
    ) -> str:
        """Generate text, generic JSON ("json"), or JSON Schema-constrained output."""
        ...

    def close(self) -> None:
        """Release runtime client resources."""
        ...


def build_provider(config: LLMConfig) -> LLMProvider:
    """Construct the configured runtime without exposing SDK details to callers."""
    from src.llm.ollama_provider import OllamaProvider

    return OllamaProvider(config)
