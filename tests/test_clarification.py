"""Test deterministic question selection against the fitted inference contract."""

import pytest

from src.llm.clarification import QUESTIONS, QUESTION_ORDER, next_clarification
from src.llm.conversation import ConversationState
from src.llm.feature_catalog import display_label
from tests.test_conversation import complete_values, extract
from tests.test_inference_schema import schema, schema_artifacts


def test_template_coverage(schema):
    """Provide exactly one base question per independent input."""
    required = set(ConversationState(schema).required_fields)
    assert set(QUESTIONS) == set(QUESTION_ORDER) == required
    assert len(QUESTION_ORDER) == len(required)


@pytest.mark.parametrize('name', QUESTION_ORDER)
def test_missing_question(schema, name):
    """Generate the expected targeted question for each individual missing field."""
    values = complete_values(schema)
    values.pop(name)
    question = next_clarification(ConversationState(schema).merge(extract(schema, values)))
    assert question.field == name and question.status == 'missing'
    assert question.text.startswith(QUESTIONS[name])
    if schema.feature(name).sensitive:
        assert 'You may decline' in question.text
        assert all(display_label(name, v) in question.text for v in schema.feature(name).categories)


def test_ambiguity_question(schema):
    """Prioritize ambiguous inputs and show only validated alternatives."""
    options = list(schema.feature('workclass').categories[:2])
    state = ConversationState(schema).merge(extract(schema, ambiguous={'workclass': {
        'original_value': 'ambiguous work', 'candidates': options}}))
    question = next_clarification(state)
    assert question.field == 'workclass' and question.status == 'ambiguous'
    assert all(display_label("workclass", v) in question.text for v in options)


def test_invalid_question(schema):
    """Explain the actual allowed numerical domain without echoing the raw input."""
    state = ConversationState(schema).merge(extract(schema, invalid={'age': {'original_value': '120'}}))
    question = next_clarification(state)
    assert question.status == 'invalid' and '17 to 90' in question.text and '120' not in question.text


def test_conflicting_question(schema):
    """Ask which canonical value is correct instead of selecting one."""
    state = ConversationState(schema).merge(extract(schema, {'age': 35})).merge(extract(schema, {'age': 38}))
    question = next_clarification(state)
    assert question.status == 'conflicting' and '35 or 38' in question.text


def test_declined_priority(schema):
    """Offer an exit or fictional profile rather than pressuring for disclosure."""
    state = ConversationState(schema).merge(extract(schema, declined={'race': {'original_value': 'decline'}},
        invalid={'age': {'original_value': '120'}}))
    question = next_clarification(state)
    assert question.status == 'declined' and question.field == 'race'
    assert 'fictional' in question.text and 'do not need to disclose' in question.text


def test_no_question_when_complete(schema):
    """Return no clarification for a valid complete profile."""
    state = ConversationState(schema).merge(extract(schema, complete_values(schema)))
    assert state.ready and next_clarification(state) is None
