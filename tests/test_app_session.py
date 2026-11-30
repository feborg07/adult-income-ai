"""Verify isolated session operations and stale-result protection."""
from threading import Lock
from unittest.mock import Mock

import pytest

from src.app.session import AppSession, SessionBusyError


@pytest.fixture
def session_parts():
    """Construct a session with controlled collaborators."""
    provider, orchestrator = Mock(), Mock()
    return AppSession(provider, orchestrator, Lock()), provider, orchestrator


def test_submit_delegates(session_parts):
    """Forward original text and retain the returned result unchanged."""
    session, _, orchestrator = session_parts
    result = session.submit('fictional profile')
    orchestrator.submit.assert_called_once_with('fictional profile')
    assert session.latest_result is result


@pytest.mark.parametrize('status', ['clarification', 'scope', 'reset', 'error'])
def test_non_prediction_replaces_previous_result(session_parts, status):
    """Replace a previous prediction with the current authoritative turn."""
    session, _, orchestrator = session_parts
    session.submit('first')
    result = Mock(status=status, prediction=None)
    orchestrator.submit.return_value = result
    assert session.submit('next') is result
    assert session.latest_result.prediction is None


def test_failed_turn_clears_result(session_parts):
    """Never leave a previous prediction visible after an exception."""
    session, _, orchestrator = session_parts
    session.submit('first')
    orchestrator.submit.side_effect = RuntimeError('failure')
    with pytest.raises(RuntimeError):
        session.submit('next')
    assert session.latest_result is None


def test_reset_delegates(session_parts):
    """Clear display state and call the existing reset method."""
    session, _, orchestrator = session_parts
    session.submit('first')
    session.reset()
    orchestrator.reset.assert_called_once_with()
    assert session.latest_result is None


def test_close_is_idempotent(session_parts):
    """Release the provider once and prevent operations on a closed session."""
    session, provider, _ = session_parts
    session.close()
    session.close()
    provider.close.assert_called_once_with()
    assert session.closed
    assert session.latest_result is None
    with pytest.raises(RuntimeError, match='closed'):
        session.submit('next')
    with pytest.raises(RuntimeError, match='closed'):
        session.reset()


def test_overlapping_submit_is_rejected(session_parts):
    """Reject a second turn while the first is executing."""
    session, _, orchestrator = session_parts

    def nested_submit(message):
        """Attempt a nested turn while the original operation holds its lock."""
        with pytest.raises(SessionBusyError):
            session.submit('duplicate')
        return message

    orchestrator.submit.side_effect = nested_submit
    assert session.submit('first') == 'first'
    orchestrator.submit.assert_called_once_with('first')


def test_close_failure_still_releases_session(session_parts):
    """Mark the session closed even if the provider fails during cleanup."""
    session, provider, _ = session_parts
    provider.close.side_effect = RuntimeError('failure')
    with pytest.raises(RuntimeError):
        session.close()
    assert session.closed
    session.close()
    provider.close.assert_called_once_with()


def test_failed_reset_clears_result_and_allows_retry(session_parts):
    """Clear stale display state and release the lock when reset fails."""
    session, _, orchestrator = session_parts
    session.submit('first')
    orchestrator.reset.side_effect = RuntimeError('reset failure')
    with pytest.raises(RuntimeError, match='reset failure'):
        session.reset()
    assert session.latest_result is None
    assert not session.closed

    # A subsequent explicit reset must not be blocked by the failed operation.
    orchestrator.reset.side_effect = None
    session.reset()
    assert orchestrator.reset.call_count == 2
    assert session.latest_result is None
    assert session.submit('next') is orchestrator.submit.return_value
