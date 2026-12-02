"""Verify the chat-specific employment menu and final question order."""
import pytest
from src.llm.clarification import next_clarification, WORKCLASS_OPTIONS
from src.llm.conversation import ConversationState
from tests.test_conversation import complete_values, extract
from tests.test_inference_schema import schema, schema_artifacts  # noqa: F401
from tests.test_app_profile_review import provide
from tests.test_app_context_first import dialog  # noqa: F401
from tests.test_llm_precision_first import archived_schema  # noqa: F401


def test_employment_deferred(schema):
    """Ask other missing fields even if employment is ambiguous."""
    state = ConversationState(schema).merge(extract(schema, ambiguous={'workclass': {
        'original_value': 'public school', 'candidates': ['Local-gov', 'State-gov']}}))
    assert next_clarification(state, chat_order=True).field == 'age'


@pytest.mark.parametrize('index', range(1, 9))
def test_numbered_employment(dialog, index):
    """Map the displayed number to the canonical value without calling the LLM."""
    engine, provider, predictor = dialog
    values = complete_values(engine.state.schema)
    from src.app.session import AppSession
    from threading import Lock
    session = AppSession(provider, engine, Lock())
    profile = dict(values)
    profile.pop('workclass')
    provide(session, provider, profile)
    assert engine.pending_question.field == 'workclass'
    assert not engine.pending_question.options
    provide(session, provider, intent='out_of_scope', message='Not clear.')
    assert '9. I\'m not sure.' in engine.pending_question.text
    calls = provider.generate.call_count
    result = session.submit(str(index))
    assert result.status == 'review'
    assert engine.state.resolved['workclass'] == WORKCLASS_OPTIONS[index - 1][0]
    assert provider.generate.call_count == calls
    predictor.assert_not_called()


def test_unsure(dialog):
    """Keep employment unresolved when the user selects the unsure option."""
    engine, provider, predictor = dialog
    values = complete_values(engine.state.schema)
    from src.app.session import AppSession
    from threading import Lock
    session = AppSession(provider, engine, Lock())
    profile = dict(values)
    profile.pop('workclass')
    provide(session, provider, profile)
    provide(session, provider, intent='out_of_scope', message='Not clear.')
    calls = provider.generate.call_count
    result = session.submit('9')
    assert result.status == 'clarification'
    assert 'No problem!' in result.message
    assert 'workclass' not in engine.state.resolved
    assert provider.generate.call_count == calls
    predictor.assert_not_called()


@pytest.mark.parametrize('reply', ['0', '10', 'option 99'])
def test_invalid_option(dialog, reply):
    """Reject invalid menu numbers without handing them to the LLM as other fields."""
    engine, provider, predictor = dialog
    profile = complete_values(engine.state.schema)
    profile.pop('workclass')
    provide(engine, provider, profile)
    provide(engine, provider, intent='out_of_scope', message='Not clear.')
    calls = provider.generate.call_count
    assert engine.submit(reply).status == 'clarification'
    assert engine.pending_question.field == 'workclass'
    assert dict(engine.state.resolved) == profile
    assert provider.generate.call_count == calls
    predictor.assert_not_called()


def test_full_order(archived_schema):
    """Collect all twelve missing features in the advertised chat order."""
    state = ConversationState(archived_schema)
    values = complete_values(archived_schema)
    expected = ('age', 'education', 'occupation', 'hours-per-week', 'marital-status',
                'relationship', 'capital-gain', 'capital-loss', 'native-country', 'race', 'sex', 'workclass')
    for name in expected:
        assert next_clarification(state, chat_order=True).field == name
        state = state.merge(extract(archived_schema, {name: values[name]}))
    assert state.ready and next_clarification(state, chat_order=True) is None
