"""Verify application integration using scripted LLM output and the approved model."""
import json
from collections import deque
from unittest.mock import Mock

import pytest

from src.app.components import initial_messages, profile_progress, submit_message
from src.app.controller import ApplicationController
from src.app.prediction import current_prediction
from src.inference.service import load_reference, predict
from src.llm.orchestrator import Application


PROFILE = {
    'age': 42, 'education': 'Bachelors', 'capital-gain': 0,
    'capital-loss': 0, 'hours-per-week': 45, 'workclass': 'Private',
    'marital-status': 'Married-civ-spouse', 'occupation': 'Exec-managerial',
    'relationship': 'Husband', 'race': 'White', 'sex': 'Male',
    'native-country': 'United-States',
}
# Explicit canonical labels and verbatim evidence remove extraction uncertainty.
PROFILE_TEXT = 'Predict income for this fictional profile: ' + '; '.join(
    f'{key}: {value}' for key, value in PROFILE.items()
)
AGE_TEXT = 'Age: 42'
PREDICT_TEXT = 'Give me a prediction'
SCOPE_TEXT = 'What is the capital of France?'


def extraction(values, intent='prediction'):
    """Build a deterministic extraction envelope with literal evidence."""
    return json.dumps({'intent': intent, 'resolved': values,
                       'evidence': {key: str(value) for key, value in values.items()}})


class ScriptedProvider:
    """Return queued JSON responses without contacting an LLM server."""

    def __init__(self, replies):
        """Initialize independent response queue and lifecycle counters."""
        self.replies = deque(replies)
        self.calls = 0
        self.closed = False

    def generate(self, *args, **kwargs):
        """Return the next scripted response or fail on unexpected requests."""
        self.calls += 1
        if not self.replies:
            raise AssertionError('Unexpected provider call')
        return self.replies.popleft()

    def close(self):
        """Record explicit session resource release."""
        self.closed = True


@pytest.fixture(scope='module')
def reference():
    """Load the actual DVC reference; absence is a failure, not a skip."""
    return load_reference()


@pytest.fixture(scope='module')
def application():
    """Construct the existing real conversational application once."""
    return Application()


def test_structured_input_reference(reference):
    """Exercise the existing validated inference path without an LLM."""
    result = predict(reference, PROFILE)
    assert result.model_sha256 == reference.model_sha256
    assert result.threshold == reference.threshold
    assert result.predicted_class == int(result.positive_class_score >= result.threshold)
    assert result == predict(reference, PROFILE)


def test_structured_input_rejects_invalid(reference):
    """Ensure the development path cannot bypass canonical validation."""
    from src.inference.schema import InputValidationError

    with pytest.raises(InputValidationError):
        predict(reference, {**PROFILE, 'age': 91})


def test_full_conversation_prediction_cache_scope_reset(application, reference):
    """Drive real extraction validation, inference, cache and UI transcript logic."""
    # Invalid contextual JSON intentionally exercises the grounded fallback.
    provider = ScriptedProvider([
        extraction({'age': 42}, 'provide_information'),
        extraction(PROFILE), '{}',
        extraction({}), '{}',
        extraction({}, 'out_of_scope'),
    ])
    session = ApplicationController(application, lambda: provider).new_session()
    try:
        messages = submit_message(session, initial_messages(), AGE_TEXT)
        assert messages[-1].status == 'clarification'
        assert profile_progress(session.profile_state)[0] == 1
        assert current_prediction(session.latest_result, messages[-1]) is None
        messages = submit_message(session, messages, PROFILE_TEXT)
        assert messages[-1].status == 'prediction'
        assert profile_progress(session.profile_state)[0] == 12
        expected = predict(reference, PROFILE)
        assert current_prediction(session.latest_result, messages[-1]) == expected
        assert session.latest_result.response_source == 'fallback'
        assert not session.latest_result.cached
        messages = submit_message(session, messages, PREDICT_TEXT)
        assert current_prediction(session.latest_result, messages[-1]) == expected
        assert session.latest_result.cached
        messages = submit_message(session, messages, SCOPE_TEXT)
        assert messages[-1].status == 'scope'
        assert current_prediction(session.latest_result, messages[-1]) is None
        assert profile_progress(session.profile_state)[0] == 12
        assert provider.calls == 6
        assert not provider.replies
        session.reset()
        assert profile_progress(session.profile_state)[0] == 0
        assert session.latest_result is None
    finally:
        session.close()
    assert provider.closed


def test_real_session_isolation(application):
    """Ensure distinct real orchestrators never share profile or cache state."""
    first = ScriptedProvider([extraction({'age': 42})])
    second = ScriptedProvider([])
    controller = ApplicationController(application, Mock(side_effect=[first, second]))
    a, b = controller.new_session(), controller.new_session()
    try:
        assert a.submit(AGE_TEXT).status == 'clarification'
        assert profile_progress(a.profile_state)[0] == 1
        assert profile_progress(b.profile_state)[0] == 0
        assert b.latest_result is None
        a.reset()
        assert profile_progress(a.profile_state)[0] == 0
    finally:
        a.close()
        b.close()
    assert first.closed and second.closed


@pytest.fixture
def browser_factory(monkeypatch, application):
    """Inject the real controller with scripted providers into Streamlit AppTest."""
    from pathlib import Path

    import streamlit as st
    from streamlit.testing.v1 import AppTest
    import src.app.controller as controller_module

    st.cache_resource.clear()
    providers = []

    def build():
        """Construct the controller without loading a live provider."""
        controller = ApplicationController(application, lambda: providers.pop(0))
        return controller

    monkeypatch.setattr(controller_module, 'build_controller', build)
    path = Path(__file__).resolve().parents[1] / 'src/app/streamlit_app.py'

    def browser(replies):
        """Start a separate simulated browser and retain its provider for assertions."""
        provider = ScriptedProvider(replies)
        providers.append(provider)
        app = AppTest.from_file(str(path), default_timeout=30).run()
        assert not app.exception
        assert not app.error
        return app, provider

    yield browser
    st.cache_resource.clear()


def send(app, message):
    """Submit one simulated chat input and check for rendering failures."""
    app.chat_input[0].set_value(message).run()
    assert not app.exception
    assert not app.error
    return app


def profile_count(app, count):
    """Check visible profile status using the sidebar's literal text elements."""
    assert sum(item.value.endswith(': Provided') for item in app.sidebar.text) == count


def test_browser_prediction_and_reset(browser_factory, reference):
    """Render actual inference results, clear stale metrics and reset the transcript."""
    app, provider = browser_factory([
        extraction({'age': 42}), extraction(PROFILE), '{}',
        extraction({}, 'out_of_scope'),
    ])
    try:
        profile_count(app, 0)
        assert len(app.chat_message) == 1
        send(app, AGE_TEXT)
        profile_count(app, 1)
        assert len(app.chat_message) == 3
        assert not app.metric
        send(app, PROFILE_TEXT)
        profile_count(app, 12)
        assert len(app.chat_message) == 5
        expected = predict(reference, PROFILE)
        metrics = {item.label: item.value for item in app.metric}
        assert metrics['Predicted income category'] == expected.predicted_income
        assert float(metrics['Positive-class score (>50K)']) == pytest.approx(
            expected.positive_class_score, abs=1e-6, rel=0)
        assert float(metrics['Decision threshold']) == pytest.approx(
            expected.threshold, abs=1e-6, rel=0)
        assert provider.calls == 3
        app.run()
        assert len(app.chat_message) == 5
        assert provider.calls == 3
        send(app, SCOPE_TEXT)
        assert not app.metric
        profile_count(app, 12)
        app.button(key='reset_conversation').click().run()
        assert not app.exception
        assert not app.error
        profile_count(app, 0)
        assert len(app.chat_message) == 1
        assert not app.metric
        assert provider.calls == 4
    finally:
        app.session_state['adult_income_session'].close()


def test_browser_isolation_and_close(browser_factory):
    """Keep independent browser sessions and prevent implicit reopening on rerun."""
    a, first = browser_factory([extraction({'age': 42})])
    b, second = browser_factory([])
    try:
        send(a, AGE_TEXT)
        profile_count(a, 1)
        b.run()
        profile_count(b, 0)
        assert len(b.chat_message) == 1
        assert second.calls == 0
        a.button(key='close_conversation').click().run()
        assert not a.exception
        assert first.closed
        a.run()
        assert not a.exception
        assert not a.chat_input
        assert a.button(key='reopen_conversation')
        assert not second.closed
    finally:
        b.session_state['adult_income_session'].close()
        if not first.closed:
            a.session_state['adult_income_session'].close()


def test_browser_malformed_provider_response(browser_factory):
    """Fail closed on invalid provider output without exposing raw response content."""
    marker = 'SYNTHETIC_INVALID_PROVIDER_OUTPUT'
    app, provider = browser_factory([marker])
    try:
        send(app, AGE_TEXT)
        profile_count(app, 0)
        assert not app.metric
        assert len(app.chat_message) == 3
        assert marker not in '\n'.join(item.value for item in app.text)
        assert provider.calls == 1
    finally:
        app.session_state['adult_income_session'].close()
