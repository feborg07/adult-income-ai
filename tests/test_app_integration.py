"""Verify application integration using scripted LLM output and the approved model."""
import json
from collections import deque
from unittest.mock import Mock

import pytest

from src.app.components import initial_messages, profile_progress, submit_message
from src.app.controller import ApplicationController
from src.app.prediction import current_prediction
from src.inference.service import PredictionError, load_reference, predict
from src.llm.orchestrator import Application
from src.llm.provider import LLMProviderError
from src.llm.response_schema import CONTEXT_OPTIONS, interpretation_options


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
    return json.dumps({'intent': intent, 'fields': [
        {'name': key, 'evidence': str(value), 'value': value} for key, value in values.items()]})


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
        reply = self.replies.popleft()
        if isinstance(reply, Exception):
            raise reply
        return reply

    def close(self):
        """Record explicit session resource release."""
        self.closed = True


@pytest.fixture(scope='module')
def reference():
    """Load the actual DVC reference; absence is a failure, not a skip."""
    return load_reference()


@pytest.fixture(scope='module')
def application():
    """Keep the historical automatic-inference regression suite comparable."""
    return Application(require_review=False)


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
def browser_factory(monkeypatch):
    """Inject the real controller with scripted providers into Streamlit AppTest."""
    from pathlib import Path

    import streamlit as st
    from streamlit.testing.v1 import AppTest
    import src.app.controller as controller_module

    st.cache_resource.clear()
    application = Application()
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
        app.radio(key='adult_income_input_mode').set_value('AI conversation').run()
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
        assert not app.metric and provider.calls == 2
        review = app.session_state['adult_income_session'].review
        assert review is not None
        submit = next(button for button in app.button if button.label == 'Confirm profile and predict')
        # Submitting without explicit approval must not invoke inference.
        submit.click().run()
        assert not app.metric and provider.calls == 2
        app.selectbox(key=f'review_{review.token}_education').select('Assoc-acdm')
        app.checkbox(key=f'review_approved_{review.token}').check()
        next(button for button in app.button if button.label == 'Confirm profile and predict').click().run()
        assert not app.exception and not app.error
        assert len(app.chat_message) == 7
        assert app.session_state['adult_income_session'].profile_state.resolved['education'] == 'Assoc-acdm'
        expected = predict(reference, {**PROFILE, 'education': 'Assoc-acdm'})
        metrics = {item.label: item.value for item in app.metric}
        assert metrics['Predicted income category'] == expected.predicted_income
        assert float(metrics['Positive-class score (>50K)']) == pytest.approx(
            expected.positive_class_score, abs=1e-6, rel=0)
        assert float(metrics['Decision threshold']) == pytest.approx(
            expected.threshold, abs=1e-6, rel=0)
        assert provider.calls == 3
        recorded_times = [item.value for item in app.caption
                          if item.value.startswith('Response time:')]
        assert len(recorded_times) == 3
        assert any(item.value.startswith('XGBoost inference service:') for item in app.text)
        app.run()
        assert len(app.chat_message) == 7
        assert provider.calls == 3
        assert [item.value for item in app.caption
                if item.value.startswith('Response time:')] == recorded_times
        send(app, SCOPE_TEXT)
        assert not app.metric
        profile_count(app, 12)
        app.button(key='reset_conversation').click().run()
        assert not app.exception
        assert not app.error
        profile_count(app, 0)
        assert len(app.chat_message) == 1
        assert not app.metric
        assert not any(item.value.startswith('Response time:') for item in app.caption)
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


def grounded_reply(result):
    """Select valid non-default contextual sentences for a scripted response."""
    return json.dumps({'interpretation': interpretation_options(result)[1],
                       'context': CONTEXT_OPTIONS[1]})


def test_corrected_profile_prediction_failure_and_recovery(application, reference, monkeypatch):
    """Prevent stale UI predictions after a failed correction and retry real inference."""
    import src.llm.orchestrator as engine

    corrected = {**PROFILE, 'age': 38}
    original = predict(reference, PROFILE)
    expected = predict(reference, corrected)
    marker = 'SYNTHETIC_PRIVATE_INFERENCE_FAILURE'
    # Successful calls execute the actual service; only the middle call fails.
    inference = Mock(side_effect=[None, PredictionError(marker), None])

    def invoke(loaded, payload):
        """Inject one failure while delegating every successful prediction."""
        inference(loaded, payload)
        return predict(loaded, payload)

    monkeypatch.setattr(engine, 'predict', invoke)
    provider = ScriptedProvider([
        extraction(PROFILE), grounded_reply(original),
        extraction({'age': 38}),
        extraction({}), grounded_reply(expected),
        extraction({}), grounded_reply(expected),
    ])
    session = ApplicationController(application, lambda: provider).new_session()
    try:
        messages = submit_message(session, initial_messages(), PROFILE_TEXT)
        assert current_prediction(session.latest_result, messages[-1]) == original
        assert messages[-1].source == 'llm'
        assert interpretation_options(original)[1] in messages[-1].text
        assert CONTEXT_OPTIONS[1] in messages[-1].text
        messages = submit_message(session, messages, 'Correction: age 38')
        assert messages[-1].status == 'error'
        assert marker not in messages[-1].text
        assert current_prediction(session.latest_result, messages[-1]) is None
        assert session.profile_state.resolved['age'] == 38
        assert profile_progress(session.profile_state)[0] == 12
        messages = submit_message(session, messages, PREDICT_TEXT)
        assert current_prediction(session.latest_result, messages[-1]) == expected
        assert messages[-1].source == 'llm'
        assert not session.latest_result.cached
        messages = submit_message(session, messages, PREDICT_TEXT)
        assert current_prediction(session.latest_result, messages[-1]) == expected
        assert session.latest_result.cached
        assert [call.args[1]['age'] for call in inference.call_args_list] == [42, 38, 38]
        assert provider.calls == 7
        assert not provider.replies
    finally:
        session.close()


def test_complete_sessions_keep_independent_predictions(application, reference, monkeypatch):
    """Isolate complete profiles, cached predictions and recovery across app sessions."""
    import src.llm.orchestrator as engine

    expected = predict(reference, PROFILE)
    reply = grounded_reply(expected)
    inference = Mock(wraps=predict)
    monkeypatch.setattr(engine, 'predict', inference)
    marker = 'SYNTHETIC_PRIVATE_PROVIDER_FAILURE'
    first = ScriptedProvider([
        extraction(PROFILE), reply,
        LLMProviderError('timeout', marker),
        extraction(PROFILE), reply,
    ])
    second = ScriptedProvider([extraction(PROFILE), reply, extraction({}), reply])
    controller = ApplicationController(application, Mock(side_effect=[first, second]))
    a, b = controller.new_session(), controller.new_session()
    try:
        a_messages = submit_message(a, initial_messages(), PROFILE_TEXT)
        b_messages = submit_message(b, initial_messages(), PROFILE_TEXT)
        assert current_prediction(a.latest_result, a_messages[-1]) == expected
        assert current_prediction(b.latest_result, b_messages[-1]) == expected
        assert not a.latest_result.cached and not b.latest_result.cached
        assert inference.call_count == 2
        a_messages = submit_message(a, a_messages, PREDICT_TEXT)
        assert a_messages[-1].status == 'error'
        assert marker not in a_messages[-1].text
        assert current_prediction(a.latest_result, a_messages[-1]) is None
        assert current_prediction(b.latest_result, b_messages[-1]) == expected
        a.reset()
        assert profile_progress(a.profile_state)[0] == 0
        assert profile_progress(b.profile_state)[0] == 12
        b_messages = submit_message(b, b_messages, PREDICT_TEXT)
        assert current_prediction(b.latest_result, b_messages[-1]) == expected
        assert b.latest_result.cached
        a_messages = submit_message(a, initial_messages(), PROFILE_TEXT)
        assert current_prediction(a.latest_result, a_messages[-1]) == expected
        assert not a.latest_result.cached
        assert inference.call_count == 3
        assert not first.replies and not second.replies
    finally:
        a.close()
        b.close()
    assert first.closed and second.closed
