"""Verify composition and ownership without a live LLM or model."""
from unittest.mock import Mock

import pytest

from src.app.controller import ApplicationController


def test_new_sessions_are_isolated():
    """Allocate different providers and orchestrators from one application."""
    application = Mock()
    first, second = Mock(), Mock()
    application.new_session.side_effect = [Mock(), Mock()]
    controller = ApplicationController(application, Mock(side_effect=[first, second]))
    a, b = controller.new_session(), controller.new_session()
    assert a is not b
    assert a.submit('one') is not b.submit('two')
    a.close()
    first.close.assert_called_once_with()
    second.close.assert_not_called()
    b.close()


def test_failed_session_creation_closes_provider():
    """Release a provider if orchestrator construction fails."""
    application, provider = Mock(), Mock()
    application.new_session.side_effect = ValueError('setup failure')
    controller = ApplicationController(application, lambda: provider)
    with pytest.raises(ValueError, match='setup failure'):
        controller.new_session()
    provider.close.assert_called_once_with()


def test_cleanup_failure_preserves_initial_error():
    """Keep the original initialization error if cleanup also fails."""
    application, provider = Mock(), Mock()
    application.new_session.side_effect = ValueError('setup failure')
    provider.close.side_effect = RuntimeError('cleanup failure')
    with pytest.raises(ValueError, match='setup failure'):
        ApplicationController(application, lambda: provider).new_session()
