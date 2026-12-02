"""Opt-in, turn-local diagnostic events; no logging or disk writes by default."""
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

_events: ContextVar[list | None] = ContextVar('conversation_diagnostics', default=None)


@contextmanager
def capture_events(enabled: bool):
    """Isolate diagnostics to the current synchronous turn and restore context."""
    events = [] if enabled else None
    token = _events.set(events)
    try:
        yield events
    finally:
        _events.reset(token)


def event(kind: str, **details: Any) -> None:
    """Record explicitly selected data only when diagnostic capture is enabled."""
    events = _events.get()
    if events is not None:
        events.append({'kind': kind, **details})


def raw_output(stage: str, raw: str) -> None:
    """Capture bounded provider output, never the request or system prompt."""
    if _events.get() is not None:
        event('provider_output', stage=stage,
              output=raw[:32768] if isinstance(raw, str) else None,
              truncated=isinstance(raw, str) and len(raw) > 32768)


def extraction_result(result: Any) -> None:
    """Capture validated fields, evidence and unresolved issues before state merge."""
    if _events.get() is not None:
        event('validated_extraction', intent=result.intent, resolved=dict(result.resolved),
              evidence=dict(result.evidence), provenance=dict(result.provenance),
              issues={k: {'status': v.status, 'original_value': v.original_value,
                          'candidates': list(v.candidates)} for k, v in result.issues.items()},
              missing=list(result.missing))
