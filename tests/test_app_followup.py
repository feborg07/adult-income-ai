"""Verify contextual follow-ups without relaxing inference or safety checks."""
import pytest

from tests.test_app_profile_review import runtime, provide  # noqa: F401
from tests.test_inference_schema import schema, schema_artifacts  # noqa: F401


def hours_pending(runtime):
    """Collect enough profile facts to reach the working-hours question."""
    session, provider, predictor, values = runtime
    provide(session, provider, {k: values[k] for k in ('age', 'education', 'occupation', 'workclass')})
    assert session.pending_question.field == 'hours-per-week'
    return session, provider, predictor


@pytest.mark.parametrize('text', ['around 40 - 42', '40–42', 'between 40 and 42 hours per week', '40 or 42'])
def test_range_repeats_question(runtime, text):
    """Ask for one number, retain state, and accept a subsequent exact answer."""
    session, provider, predictor = hours_pending(runtime)
    before = session.state
    calls = provider.generate.call_count
    turn = session.submit(text)
    assert turn.status == 'clarification' and 'one number' in turn.message
    assert 'How many hours' in turn.message
    assert session.state is before and provider.generate.call_count == calls
    assert session.pending_question.field == 'hours-per-week'
    provide(session, provider, {'hours-per-week': 41}, message='41')
    assert session.state.resolved['hours-per-week'] == 41
    predictor.assert_not_called()


def test_uncertain_repeats_pending(runtime):
    """Replace generic uncertain routing with the active question only."""
    session, provider, predictor = hours_pending(runtime)
    before = session.state
    turn = provide(session, provider, intent='uncertain', message='It depends on the week.')
    assert turn.status == 'clarification' and 'How many hours' in turn.message
    assert session.state is before
    predictor.assert_not_called()


def test_no_progress_repeats_pending(runtime):
    """Ask again if extraction returns no usable information."""
    session, provider, predictor = hours_pending(runtime)
    turn = provide(session, provider, message='Not sure.')
    assert turn.status == 'clarification' and 'more specific' in turn.message
    predictor.assert_not_called()


@pytest.mark.parametrize('intent', ['prompt_manipulation', 'consequential_decision', 'unsupported_prediction'])
def test_scope_stays_blocked(runtime, intent):
    """Never replace genuine scope restrictions with ordinary follow-ups."""
    session, provider, predictor = hours_pending(runtime)
    before = session.state
    turn = provide(session, provider, intent=intent, message='Unrelated request.')
    assert turn.status == 'scope' and session.state is before
    predictor.assert_not_called()


def test_no_pending_uncertainty(runtime):
    """Preserve initial uncertain intent handling without an active question."""
    session, provider, predictor, _ = runtime
    assert provide(session, provider, intent='uncertain', message='Maybe.').status == 'scope'
    predictor.assert_not_called()
