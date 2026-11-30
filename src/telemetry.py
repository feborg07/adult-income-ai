"""Privacy-preserving timing primitives for application and provider calls."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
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
    if type(value) not in (int, float) or value < 0:
        return None
    try:
        seconds = value / 1_000_000_000
    except OverflowError:
        return None
    return seconds if isfinite(seconds) else None


def _count(value):
    """Accept only nonnegative integral token counts."""
    return value if type(value) is int and value >= 0 else None


@dataclass(frozen=True)
class ProviderCall:
    """Describe one logical generation call, including retries and failures."""

    seconds: float
    succeeded: bool
    attempts: int
    metrics: ProviderTiming | None = None


@dataclass(frozen=True)
class InferenceCall:
    """Describe one uncached prediction attempt, including validation."""

    seconds: float
    succeeded: bool


@dataclass(frozen=True)
class TurnTiming:
    """Immutable numeric telemetry associated with one transcript response."""

    seconds: float
    provider_calls: tuple[ProviderCall, ...] = ()
    inference_calls: tuple[InferenceCall, ...] = ()


@dataclass
class _ProviderAttempt:
    """Accumulate optional metrics for the final API response of a call."""

    attempts: int = 0
    metrics: ProviderTiming | None = None

    def capture(self, response):
        """Read only documented numeric SDK fields, never the message body."""
        keys = ('total_duration', 'load_duration', 'prompt_eval_duration',
                'eval_duration', 'prompt_eval_count', 'eval_count')
        values = {key: getattr(response, key, None) for key in keys}
        metrics = ProviderTiming.from_response(values)
        if metrics != ProviderTiming():
            self.metrics = metrics


@dataclass
class TurnMeasurement:
    """Mutable collector local to one active synchronous turn."""

    elapsed: ElapsedTime
    providers: list[ProviderCall] = field(default_factory=list)
    inferences: list[InferenceCall] = field(default_factory=list)

    def snapshot(self) -> TurnTiming:
        """Freeze completed measurements for storage across UI reruns."""
        if self.elapsed.seconds is None:
            raise RuntimeError('Turn measurement is not complete.')
        return TurnTiming(self.elapsed.seconds, tuple(self.providers),
                          tuple(self.inferences))


# Context-local collection avoids shared mutable timing state across sessions.
_active_turn: ContextVar[TurnMeasurement | None] = ContextVar(
    'adult_income_turn_timing', default=None)


@contextmanager
def measure_turn():
    """Collect one turn, restoring the previous context even on failure."""
    with measure_elapsed() as elapsed:
        measurement = TurnMeasurement(elapsed)
        token = _active_turn.set(measurement)
        try:
            yield measurement
        finally:
            _active_turn.reset(token)


@contextmanager
def measure_provider():
    """Record logical provider wall time and optional final-response metrics."""
    active = _active_turn.get()
    attempt = _ProviderAttempt()
    succeeded = False
    try:
        with measure_elapsed() as elapsed:
            yield attempt
            succeeded = True
    finally:
        if active is not None:
            active.providers.append(ProviderCall(
                elapsed.seconds, succeeded, attempt.attempts, attempt.metrics))


@contextmanager
def measure_inference():
    """Record an actual prediction attempt, never a cached prediction."""
    active = _active_turn.get()
    succeeded = False
    try:
        with measure_elapsed() as elapsed:
            yield
            succeeded = True
    finally:
        if active is not None:
            active.inferences.append(InferenceCall(elapsed.seconds, succeeded))
