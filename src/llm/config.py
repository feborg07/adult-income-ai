"""Validated configuration for local LLM execution."""

from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit
import os
import re

import yaml


DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "llm.yml"


class LLMConfigError(ValueError):
    """Indicate an invalid or unsafe runtime configuration."""


@dataclass(frozen=True)
class LLMConfig:
    """Store immutable runtime settings, independent of the inference model."""

    runtime: str
    model: str
    host: str
    timeout_seconds: float
    max_retries: int
    retry_delay_seconds: float
    temperature: float
    context_tokens: int
    max_output_tokens: int
    think: bool | str | None
    deployment: str = "native"

    def __post_init__(self) -> None:
        """Reject unsupported runtimes, unsafe hosts and invalid options."""
        if self.runtime != "ollama":
            raise LLMConfigError("Only the Ollama runtime is implemented.")
        if (
            not isinstance(self.model, str)
            or not re.fullmatch(r"[\w.-]+(?:/[\w.-]+)*:[\w.-]+", self.model, re.ASCII)
            or "cloud" in self.model.casefold()
        ):
            raise LLMConfigError("Use an explicit local model tag, not a cloud model.")
        # Native execution stays loopback-only; Compose uses one exact endpoint.
        if self.deployment not in ("native", "docker"):
            raise LLMConfigError("Invalid deployment mode.")
        try:
            url = urlsplit(self.host)
            valid_host = (
                url.scheme == "http"
                and url.hostname in {"127.0.0.1", "localhost", "::1"}
                and url.username is None and url.password is None
                and url.port is not None and 1 <= url.port <= 65535
                and url.path in {"", "/"} and not url.query and not url.fragment
            )
        except (TypeError, ValueError, AttributeError):
            valid_host = False
        if self.deployment == "docker":
            if self.host != "http://ollama:11434":
                raise LLMConfigError("Use the internal Docker Ollama endpoint.")
        elif not valid_host:
            raise LLMConfigError("Use a loopback HTTP Ollama URL with an explicit port.")
        for name, low, high in (
            ("timeout_seconds", 1, 600),
            ("retry_delay_seconds", 0, 30),
            ("temperature", 0, 2),
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not low <= value <= high or not isfinite(value):
                raise LLMConfigError(f"Invalid configuration field: {name}.")
        for name, low, high in (
            ("max_retries", 0, 3),
            ("context_tokens", 1024, 262144),
            ("max_output_tokens", 1, 32768),
        ):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise LLMConfigError(f"Invalid configuration field: {name}.")
        if self.max_output_tokens >= self.context_tokens:
            raise LLMConfigError("Output token budget must be smaller than context size.")
        if not (
            self.think is None or type(self.think) is bool
            or (isinstance(self.think, str) and self.think in {"low", "medium", "high"})
        ):
            raise LLMConfigError("Invalid thinking option.")


def load_llm_config(
    path: str | Path = DEFAULT_CONFIG,
    *,
    environ: Mapping[str, str] | None = None,
) -> LLMConfig:
    """Load YAML settings and optional process-environment overrides."""
    try:
        with Path(path).open(encoding="utf-8") as stream:
            values = yaml.safe_load(stream)
    except (OSError, UnicodeError, yaml.YAMLError):
        raise LLMConfigError("Unable to read LLM configuration.") from None
    expected = {field.name for field in fields(LLMConfig) if field.name != "deployment"}
    if not isinstance(values, dict) or set(values) != expected:
        raise LLMConfigError("LLM configuration fields are missing or unexpected.")
    env = os.environ if environ is None else environ
    # No secrets are needed by the local runtime.
    for field, key in (
        ("model", "ADULT_INCOME_LLM_MODEL"),
        ("host", "ADULT_INCOME_OLLAMA_HOST"),
    ):
        if key in env:
            values[field] = env[key]
    # Compose sets this explicitly; YAML remains the native configuration contract.
    values["deployment"] = env.get("ADULT_INCOME_DEPLOYMENT", "native")
    return LLMConfig(**values)
