"""Privacy-preserving timing primitives for application and provider calls."""

from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
from time import perf_counter
from typing import Mapping


@dataclass
class ElapsedTime:
    """Store an elapsed interval, including failed operations."""

    seconds: float | None = None


@contextmanager
def measure_elapsed():
    """Measure a wall-clock interval without swallowing operation errors."""
    result = ElapsedTime()
    start = perf_counter()
    try:
        yield result
    finally:
        result.seconds = perf_counter() - start


@dataclass(frozen=True)
class ProviderTiming:
    """Store numeric Ollama telemetry without prompts or response content."""

    total_seconds: float | None = None
    load_seconds: float | None = None
    prompt_seconds: float | None = None
    generation_seconds: float | None = None
    prompt_tokens: int | None = None
    output_tokens: int | None = None

    @classmethod
    def from_response(cls, response: Mapping):
        """Extract optional API metrics, converting nanoseconds to seconds."""
        return cls(
            total_seconds=_duration(response.get('total_duration')),
            load_seconds=_duration(response.get('load_duration')),
            prompt_seconds=_duration(response.get('prompt_eval_duration')),
            generation_seconds=_duration(response.get('eval_duration')),
            prompt_tokens=_count(response.get('prompt_eval_count')),
            output_tokens=_count(response.get('eval_count')),
        )


def _duration(value):
    """Reject invalid timing values without fabricating missing measurements."""
    if type(value) in (int, float) and 0 <= value and isfinite(value):
        return value / 1_000_000_000
    return None


def _count(value):
    """Accept only nonnegative integral token counts."""
    return value if type(value) is int and value >= 0 else None
