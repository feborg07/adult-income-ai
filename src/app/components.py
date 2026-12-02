"""Presentation helpers for the conversational interface."""
from dataclasses import dataclass
from typing import Any, Optional, Tuple

from src.telemetry import TurnTiming, measure_turn
from src.llm.feature_catalog import FEATURES
from src.llm.greetings import WELCOME
from src.app.conversation_log import finish
from contextlib import nullcontext


SAFE_ERROR = 'The request could not be processed. Please try again or start a new conversation.'
FIELDS = tuple((name, detail[0]) for name, detail in FEATURES.items())


@dataclass(frozen=True)
class ChatMessage:
    """Keep display-only text and optional authoritative response metadata."""

    role: str
    text: str
    status: Optional[str] = None
    source: Optional[str] = None
    timing: Optional[TurnTiming] = None


def initial_messages() -> list:
    """Return a fresh transcript for a new conversation."""
    return [ChatMessage('assistant', WELCOME)]


def _execute(session, action, user_input, operation, recorder=None):
    """Measure and optionally record one synchronous operation without exposing exceptions."""
    context = recorder.turn(session, action, user_input) if recorder else nullcontext(None)
    with context as record:
        result = None
        try:
            with measure_turn() as measurement:
                result = operation()
        except Exception as exc:
            if record is not None:
                record['failure_type'] = type(exc).__name__
            entry = ChatMessage('assistant', SAFE_ERROR, 'error', timing=measurement.snapshot())
        else:
            entry = ChatMessage('assistant', result.message, result.status,
                                result.response_source, measurement.snapshot())
        finish(record, entry, result)
        return entry


def submit_message(session: Any, messages: list, message: str, recorder=None) -> list:
    """Submit one turn and return a new display transcript without replaying history."""
    if not message.strip():
        return messages
    entry = _execute(session, 'message', message, lambda: session.submit(message), recorder)
    updated = initial_messages() if entry.status == 'reset' else [*messages, ChatMessage('user', message)]
    return [*updated, entry]


def submit_guided_form(session: Any, messages: list, values: dict, recorder=None) -> list:
    """Stage form inputs using the same recording and display path as chat."""
    entry = _execute(session, 'guided_form', dict(values),
                     lambda: session.prepare_structured_review(values), recorder)
    return [*messages, ChatMessage('user', 'I completed the guided profile form.'), entry]


def submit_confirmation(session: Any, messages: list, token: str, values: dict, recorder=None) -> list:
    """Record the approved values, never the private confirmation token."""
    entry = _execute(session, 'confirmation', dict(values),
                     lambda: session.confirm_profile(token, values), recorder)
    return [*messages, ChatMessage('user', 'I reviewed and confirmed the profile.'), entry]


def submit_reopen(session: Any, messages: list, recorder=None) -> list:
    """Record an explicit request to review or edit the confirmed profile."""
    return [*messages, _execute(session, 'reopen_review', 'Review or edit profile',
                                session.reopen_review, recorder)]


def profile_progress(state: Any) -> Optional[Tuple[int, tuple]]:
    """Read canonical completion and issue flags without displaying field values."""
    if state is None:
        return None
    rows = []
    for key, label in FIELDS:
        if key in state.issues:
            status = 'Needs attention'
        elif key in state.resolved:
            status = 'Provided'
        else:
            status = 'Missing'
        rows.append((label, status))
    return sum(status == 'Provided' for _, status in rows), tuple(rows)


def render_chat_message(st: Any, message: ChatMessage) -> None:
    """Render untrusted conversation text literally and label fallback output."""
    with st.chat_message(message.role):
        st.text(message.text)
        if message.source == 'fallback':
            st.caption('Deterministic fallback response')
        if message.status == 'clarification':
            st.caption('Additional information required')
        elif message.status == 'review':
            st.caption('Profile confirmation required')
        elif message.status == 'error':
            st.caption('Request failed')
        if message.timing is not None:
            render_timing(st, message.timing)


def render_profile(st: Any, state: Any) -> None:
    """Render status-only progress from the existing conversational state."""
    st.subheader('Profile progress')
    progress = profile_progress(state)
    if progress is None:
        st.info('Profile progress unavailable.')
        return
    count, rows = progress
    st.progress(count / len(FIELDS), text=f'{count} of {len(FIELDS)} fields provided')
    for label, status in rows:
        st.text(f'{label}: {status}')


def render_timing(st: Any, timing: TurnTiming) -> None:
    """Display measured turn latency and optional per-call numeric details."""
    st.caption(f'Response time: {timing.seconds:.2f} s')
    if not (timing.provider_calls or timing.inference_calls):
        return
    with st.expander('Performance details'):
        if timing.provider_calls:
            total = sum(call.seconds for call in timing.provider_calls)
            st.text(f'LLM request time: {total:.3f} s')
            for index, call in enumerate(timing.provider_calls, 1):
                status = 'completed' if call.succeeded else 'failed'
                st.text(f'LLM call {index}: {call.seconds:.3f} s '
                        f'({status}; {call.attempts} API attempts)')
                if call.metrics is None:
                    continue
                metrics = call.metrics
                for label, value in (
                    ('Runtime total', metrics.total_seconds),
                    ('Model loading', metrics.load_seconds),
                    ('Prompt processing', metrics.prompt_seconds),
                    ('Response generation', metrics.generation_seconds),
                ):
                    if value is not None:
                        st.text(f'{label}: {value:.3f} s')
                for label, value in (('Evaluated prompt tokens', metrics.prompt_tokens),
                                     ('Generated tokens', metrics.output_tokens)):
                    if value is not None:
                        st.text(f'{label}: {value}')
        for call in timing.inference_calls:
            status = 'completed' if call.succeeded else 'failed'
            st.text(f'XGBoost inference service: {call.seconds:.6f} s ({status})')
