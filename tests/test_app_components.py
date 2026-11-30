"""Verify presentation behavior independently of the live provider."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.app.components import initial_messages, profile_progress, submit_message, SAFE_ERROR
from tests.test_inference_schema import schema, schema_artifacts  # noqa: F401


def test_initial_transcripts_are_independent():
    """Allocate a new transcript for each session."""
    first, second = initial_messages(), initial_messages()
    first.clear()
    assert len(second) == 1


@pytest.mark.parametrize('status', ['clarification', 'scope', 'prediction', 'error'])
def test_turn_display(status):
    """Forward only the current message and preserve returned display metadata."""
    session = Mock()
    session.submit.return_value = SimpleNamespace(
        status=status, message='Authoritative reply', response_source=None)
    original = initial_messages()
    updated = submit_message(session, original, 'age 35')
    session.submit.assert_called_once_with('age 35')
    assert len(original) == 1
    assert updated[-2].role == 'user'
    assert updated[-1].text == 'Authoritative reply'
    assert updated[-1].status == status


def test_reset_clears_history():
    """Remove previous messages when the engine acknowledges reset."""
    session = Mock()
    session.submit.return_value = SimpleNamespace(
        status='reset', message='Reset complete', response_source=None)
    updated = submit_message(session, initial_messages(), 'reset')
    assert len(updated) == 2
    assert all(entry.role == 'assistant' for entry in updated)


def test_failure_is_safe():
    """Hide private exception contents from the transcript."""
    session = Mock()
    session.submit.side_effect = RuntimeError('private details')
    updated = submit_message(session, initial_messages(), 'hello')
    assert updated[-1].text == SAFE_ERROR
    assert updated[-1].status == 'error'


def test_blank_input_is_not_submitted():
    """Ignore whitespace without modifying history."""
    session = Mock()
    history = initial_messages()
    assert submit_message(session, history, '  ') is history
    session.submit.assert_not_called()


def test_profile_progress_uses_canonical_state():
    """Do not count unresolved issues or infer values from transcript text."""
    state = SimpleNamespace(resolved={'age': 35, 'education': 'Bachelors'},
                            issues={'education': object()})
    count, rows = profile_progress(state)
    assert count == 1
    assert len(rows) == 12
    assert dict(rows)['Education'] == 'Needs attention'
    assert dict(rows)['Age'] == 'Provided'
    assert dict(rows)['Race'] == 'Missing'


def test_unavailable_profile_is_not_empty_profile():
    """Do not misrepresent unavailable state as zero completed fields."""
    assert profile_progress(None) is None


@pytest.mark.parametrize('direct', [True, False])
def test_profile_state_accessor(direct):
    """Expose the snapshot from either supported engine state layout."""
    from threading import Lock
    from src.app.session import AppSession

    state = SimpleNamespace(resolved={}, issues={})
    engine = (SimpleNamespace(state=state) if direct else
              SimpleNamespace(session=SimpleNamespace(state=state)))
    session = AppSession(Mock(), engine, Lock())
    assert session.profile_state is state


def test_missing_state_accessor():
    """Return unavailable rather than inventing a profile snapshot."""
    from threading import Lock
    from src.app.session import AppSession

    session = AppSession(Mock(), SimpleNamespace(), Lock())
    assert session.profile_state is None


def test_fallback_metadata_retained():
    """Keep fallback responses distinguishable from LLM-generated responses."""
    session = Mock()
    session.submit.return_value = SimpleNamespace(
        status='prediction', message='Grounded reply', response_source='fallback')
    assert submit_message(session, initial_messages(), 'predict')[-1].source == 'fallback'


def test_profile_fields_match_inference_and_conversation_contract(schema):
    """Keep the display mapping aligned with all independent model inputs."""
    from src.app.components import FIELDS
    from src.llm.conversation import ConversationState

    fields = [key for key, _ in FIELDS]
    labels = [label for _, label in FIELDS]
    expected = set(schema.required_user_fields) | {'education'}
    assert len(fields) == len(set(fields)) == len(expected)
    assert len(labels) == len(set(labels))
    assert set(fields) == expected == set(ConversationState(schema).required_fields)
    assert 'education-num' not in fields and 'fnlwgt' not in fields


def test_profile_progress_matches_real_conversation_state(schema):
    """Display canonical completion and blocking issues without exposing values."""
    from src.llm.conversation import ConversationState
    from tests.test_conversation import complete_values, extract

    state = ConversationState(schema)
    count, rows = profile_progress(state)
    assert count == state.resolved_count == 0
    assert all(status == 'Missing' for _, status in rows)

    # A numeric education answer must count as one independent input.
    values = complete_values(schema)
    values.pop('education')
    values['education-num'] = 13
    state = state.merge(extract(schema, values))
    count, rows = profile_progress(state)
    assert state.ready and count == state.resolved_count == 12
    assert all(status == 'Provided' for _, status in rows)

    # A contradictory age must block the old value, even though it remains stored.
    blocked = state.merge(extract(schema, {'age': 38}))
    count, rows = profile_progress(blocked)
    assert not blocked.ready and count == blocked.resolved_count == 11
    assert dict(rows)['Age'] == 'Needs attention'
    assert 'age' in blocked.resolved
    fixed = blocked.merge(extract(schema, {'age': 38}), confirmed_field='age')
    assert fixed.ready and profile_progress(fixed)[0] == fixed.resolved_count == 12
