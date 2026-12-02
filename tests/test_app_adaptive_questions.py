"""Verify progressive categorical menus and trusted explicit selections."""
import pytest

from tests.test_app_context_first import dialog  # noqa: F401
from tests.test_app_profile_review import provide
from tests.test_llm_precision_first import archived_schema  # noqa: F401
from tests.test_conversation import complete_values


@pytest.mark.parametrize('field', ['education', 'occupation', 'marital-status', 'relationship',
                                   'race', 'sex', 'workclass'])
def test_menu_only_after_failed_answer(dialog, field):
    """Keep initial questions concise, then accept explicit menu selection without Ollama."""
    engine, provider, predictor = dialog
    profile = complete_values(engine.state.schema)
    profile.pop(field)
    turn = provide(engine, provider, profile)
    assert engine.pending_question.field == field
    assert not engine.pending_question.options
    assert 'Enter an option number' not in turn.message
    turn = provide(engine, provider, intent='out_of_scope', message='Hard to explain.')
    pending = engine.pending_question
    assert pending.options and 'Enter an option number' in turn.message
    calls = provider.generate.call_count
    turn = engine.submit('1')
    assert turn.status == 'review'
    assert engine.state.resolved[field] == pending.options[0][0]
    assert engine.state.provenance[field] == 'user_option'
    assert provider.generate.call_count == calls
    predictor.assert_not_called()


@pytest.mark.parametrize('field', ['race', 'sex'])
def test_sensitive_decline(dialog, field):
    """The explicit decline option never supplies a demographic value or predicts."""
    engine, provider, predictor = dialog
    profile = complete_values(engine.state.schema)
    profile.pop(field)
    provide(engine, provider, profile)
    provide(engine, provider, intent='out_of_scope', message='Hard to explain.')
    index = len(engine.pending_question.options)
    calls = provider.generate.call_count
    turn = engine.submit(str(index))
    assert turn.status == 'clarification'
    assert engine.state.issues[field].status == 'declined'
    assert field not in engine.state.resolved
    assert provider.generate.call_count == calls
    predictor.assert_not_called()


@pytest.mark.parametrize('field', ['age', 'hours-per-week', 'capital-gain', 'capital-loss', 'native-country'])
def test_no_long_menu(dialog, field):
    """Numeric and country questions remain open-ended even after a failed response."""
    engine, provider, predictor = dialog
    profile = complete_values(engine.state.schema)
    profile.pop(field)
    provide(engine, provider, profile)
    turn = provide(engine, provider, intent='out_of_scope', message='Hard to explain.')
    assert not engine.pending_question.options
    assert 'Enter an option number' not in turn.message
    predictor.assert_not_called()


def test_help_preserves_menu(dialog):
    """An explanation retains the displayed options without changing the profile."""
    engine, provider, predictor = dialog
    profile = complete_values(engine.state.schema)
    profile.pop('education')
    provide(engine, provider, profile)
    provide(engine, provider, intent='out_of_scope', message='Hard to explain.')
    menu = engine.pending_question
    engine.submit('What do you mean by education?')
    assert engine.pending_question == menu
    assert engine.submit('1').status == 'review'
    predictor.assert_not_called()
