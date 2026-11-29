"""Presentation helpers for the conversational interface."""
from dataclasses import dataclass
from typing import Any, Optional, Tuple


WELCOME = ('Describe a fictional profile, or voluntarily provide information '
           'to explore the historical income classification model. '
           'You may decline to provide personal information.')
SAFE_ERROR = 'The request could not be processed. Please try again or start a new conversation.'
FIELDS = (
    ('age', 'Age'), ('education', 'Education'), ('occupation', 'Occupation'),
    ('workclass', 'Workclass'), ('hours-per-week', 'Working hours'),
    ('marital-status', 'Marital status'), ('relationship', 'Household relationship'),
    ('capital-gain', 'Capital gain'), ('capital-loss', 'Capital loss'),
    ('native-country', 'Native country'), ('race', 'Race'), ('sex', 'Sex'),
)


@dataclass(frozen=True)
class ChatMessage:
    """Keep display-only text and optional authoritative response metadata."""

    role: str
    text: str
    status: Optional[str] = None
    source: Optional[str] = None


def initial_messages() -> list:
    """Return a fresh transcript for a new conversation."""
    return [ChatMessage('assistant', WELCOME)]


def submit_message(session: Any, messages: list, message: str) -> list:
    """Submit one turn and return a new display transcript without replaying history."""
    if not message.strip():
        return messages
    updated = [*messages, ChatMessage('user', message)]
    try:
        result = session.submit(message)
    except Exception:
        # Do not leak exception details or provider content.
        return [*updated, ChatMessage('assistant', SAFE_ERROR, 'error')]
    if result.status == 'reset':
        updated = initial_messages()
    return [*updated, ChatMessage('assistant', result.message,
                                  result.status, result.response_source)]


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
        elif message.status == 'error':
            st.caption('Request failed')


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
