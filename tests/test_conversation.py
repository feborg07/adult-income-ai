"""Exercise profile merging and multi-turn extraction with deterministic doubles."""

import json
from unittest.mock import Mock

import pytest

from src.inference.schema import InputValidationError
from src.llm.conversation import ConversationSession, ConversationState
from src.llm.extraction_schema import ExtractionError, parse_extraction
from src.llm.extractor import FeatureExtractor
from src.llm.provider import LLMProvider, LLMProviderError
from src.llm.safety import ScopeInterruption
from tests.test_inference_schema import schema, schema_artifacts


def extract(schema, values=None, **issues):
    """Build a validated synthetic extraction with explicit literal evidence."""
    values = values or {}
    evidence = {name: str(value) for name, value in values.items()}
    quotes = list(evidence.values()) + [
        issue['original_value'] for group in issues.values() for issue in group.values()
    ]
    return parse_extraction(
        json.dumps(dict(intent="provide_information", resolved=values, evidence=evidence, **issues)), schema, ' '.join(quotes) or 'Hello',
    )


def complete_values(schema):
    """Construct a complete synthetic profile from the actual fixture vocabulary."""
    return {f.name: f.minimum if f.kind == 'integer' else f.categories[0]
            for f in schema.fields if f.name != 'education-num'}


def test_empty_state(schema):
    """Start with twelve missing independent inputs and no prediction payload."""
    state = ConversationState(schema)
    assert len(state.missing) == 12 and not state.ready and state.resolved_count == 0
    with pytest.raises(InputValidationError):
        state.payload()


def test_merge_across_turns(schema):
    """Accumulate valid facts without treating omissions as deletion."""
    original = ConversationState(schema)
    first = original.merge(extract(schema, {'age': 35}))
    second = first.merge(extract(schema, {'education-num': 13, 'hours-per-week': 40}))
    assert dict(second.resolved) == {'age': 35, 'education': 'Bachelors', 'hours-per-week': 40}
    assert second.evidence['education'] == '13'
    assert second.resolved_count == 3 and len(second.missing) == 9
    assert not original.resolved and dict(first.resolved) == {'age': 35}


def test_immutable_snapshot(schema):
    """Prevent mutation through an input dictionary or the snapshot itself."""
    values = {'age': 35}
    state = ConversationState(schema, values)
    values['age'] = 50
    assert state.resolved['age'] == 35
    with pytest.raises(TypeError):
        state.resolved['age'] = 50
    assert '35' not in repr(state)


def test_complete_payload(schema):
    """Require all inputs and return the ordered thirteen-field inference payload."""
    state = ConversationState(schema).merge(extract(schema, complete_values(schema)))
    assert state.ready and not state.missing and state.resolved_count == 12
    payload = state.payload()
    assert tuple(payload) == schema.required_features
    payload['age'] = 90
    assert state.payload()['age'] != 90


def test_conflict_blocks_complete_profile(schema):
    """Retain the prior value but prohibit inference until a contradiction is resolved."""
    state = ConversationState(schema).merge(extract(schema, complete_values(schema)))
    old = state.resolved['age']
    blocked = state.merge(extract(schema, {'age': 38}))
    assert blocked.resolved['age'] == old and blocked.issues['age'].candidates == (old, 38)
    assert not blocked.ready and blocked.resolved_count == 11
    with pytest.raises(InputValidationError):
        blocked.payload()
    fixed = blocked.merge(extract(schema, {'age': 38}), confirmed_field='age')
    assert fixed.ready and fixed.payload()['age'] == 38


def test_repeated_value(schema):
    """Accept an identical explicit fact without introducing conflict."""
    state = ConversationState(schema).merge(extract(schema, {'age': 35}))
    assert not state.merge(extract(schema, {'age': 35})).issues


def test_education_cross_turn_conflict(schema):
    """Treat education category and numeric code as a single independent input."""
    state = ConversationState(schema).merge(extract(schema, {'education': 'Bachelors'}))
    assert not state.merge(extract(schema, {'education-num': 13})).issues
    blocked = state.merge(extract(schema, {'education-num': 14}))
    assert blocked.issues['education'].candidates == ('Bachelors', 'Masters')
    assert blocked.resolved_count == 0 and 'education' not in blocked.missing
    fixed = blocked.merge(extract(schema, {'education-num': 14}), confirmed_field='education')
    assert fixed.resolved['education'] == 'Masters'


@pytest.mark.parametrize('status', ['invalid', 'conflicting', 'declined'])
def test_issue_overrides_previous_fact(schema, status):
    """Block previously accepted information when a new issue is explicitly raised."""
    state = ConversationState(schema).merge(extract(schema, {'age': 35}))
    blocked = state.merge(extract(schema, **{status: {'age': {'original_value': 'age issue'}}}))
    assert blocked.issues['age'].status == status and blocked.resolved_count == 0
    assert 'age' not in blocked.missing
    if status == 'declined':
        assert 'age' not in blocked.resolved and 'age' not in blocked.evidence
    assert not blocked.merge(extract(schema, {'age': 35})).issues


def test_education_issue_blocks_other_representation(schema):
    """Do not let one resolved education representation bypass an unresolved alternative."""
    state = ConversationState(schema).merge(extract(schema, {'education': 'Bachelors'}, invalid={
        'education-num': {'original_value': '99'}}))
    assert state.issues['education'].status == 'invalid' and not state.resolved


def session_with_responses(schema, *responses):
    """Use actual extraction orchestration and scripted provider JSON."""
    provider = Mock(spec=LLMProvider)
    provider.generate.side_effect = responses
    return ConversationSession(FeatureExtractor(provider, schema, legacy=True), schema), provider


def reply(**values):
    """Encode a mock reply whose evidence is the literal canonical value."""
    return json.dumps({'intent': 'provide_information', 'resolved': values, 'evidence': {k: str(v) for k, v in values.items()}})


def test_pending_context_and_confirmation(schema):
    """Confirm a single-field contradiction using a direct follow-up answer."""
    session, provider = session_with_responses(schema, reply(age=35), reply(age=38), reply(age=38))
    session.submit('35')
    session.submit('38')
    assert session.pending_question.status == 'conflicting'
    assert session.submit('38').resolved['age'] == 38
    assert not session.state.issues
    prompt = provider.generate.call_args.args[0][0]['content']
    assert 'application asked about age' in prompt
    assert provider.generate.call_args.args[0][1]['content'] == '38'


def test_explicit_correction(schema):
    """Accept a deliberate single-field correction command without a second prompt."""
    session, _ = session_with_responses(schema, reply(age=35), reply(age=38))
    session.submit('35')
    assert session.submit('Correction: age 38').resolved['age'] == 38
    assert not session.state.issues


def test_multi_field_reply_not_confirmation(schema):
    """Do not automatically confirm changes in a multi-field reply."""
    session, _ = session_with_responses(schema, reply(age=35), reply(age=38), reply(age=39, **{'hours-per-week': 40}))
    session.submit('35')
    session.submit('38')
    state = session.submit('39, 40 hours')
    assert state.issues['age'].status == 'conflicting' and state.resolved['age'] == 35
    assert state.resolved['hours-per-week'] == 40


def test_session_reset_and_isolation(schema):
    """Keep independent sessions separate and clear pending context on reset."""
    a, provider = session_with_responses(schema, reply(age=35), json.dumps({
        "intent": "greeting", "resolved": {}, "evidence": {},
    }))
    b = ConversationSession(FeatureExtractor(provider, schema, legacy=True), schema)
    snapshot = a.submit('35')
    assert not b.state.resolved and b.pending_question is None
    a.reset()
    assert not a.state.resolved and a.pending_question is None and snapshot.resolved['age'] == 35
    with pytest.raises(ScopeInterruption):
        a.submit('Hello')
    assert 'application asked about' not in provider.generate.call_args.args[0][0]['content']


@pytest.mark.parametrize('failure', [LLMProviderError('timeout', 'Timed out.'), 'bad json'])
def test_failure_atomicity(schema, failure):
    """Leave state and question unchanged when generation or parsing fails."""
    session, _ = session_with_responses(schema, reply(age=35), failure)
    before = session.submit('35')
    question = session.pending_question
    with pytest.raises((LLMProviderError, ExtractionError)):
        session.submit('38')
    assert session.state is before and session.pending_question is question


def test_invalid_context(schema):
    """Reject an unknown pending field before invoking the provider."""
    provider = Mock(spec=LLMProvider)
    with pytest.raises(ExtractionError):
        FeatureExtractor(provider, schema, legacy=True).extract('35', pending_field='untrusted')
    provider.generate.assert_not_called()


def test_declined_state_removes_context(schema):
    """Do not use a declined field as context for subsequent short replies."""
    declined = json.dumps({'intent': 'provide_information', 'resolved': {}, 'evidence': {}, 'declined': {
        'race': {'original_value': 'decline'}}})
    session, provider = session_with_responses(schema, declined, reply(age=35))
    session.submit('decline')
    assert session.pending_question.status == 'declined'
    session.submit('35')
    assert 'application asked about' not in provider.generate.call_args.args[0][0]['content']
    assert session.state.issues['race'].status == 'declined'


def test_invalid_correction_followup(schema):
    """Allow a valid targeted answer to replace a previous now-invalid fact."""
    invalid = json.dumps({'intent': 'provide_information', 'resolved': {}, 'evidence': {}, 'invalid': {
        'age': {'original_value': '120'}}})
    session, _ = session_with_responses(schema, reply(age=35), invalid, reply(age=38))
    session.submit('35')
    session.submit('120')
    assert session.pending_question.status == 'invalid'
    assert session.submit('38').resolved['age'] == 38
    assert not session.state.issues


def test_withdrawn_fact_blocks_ready_profile(schema):
    """Treat an explicitly retracted value as blocking rather than absent this turn."""
    values = complete_values(schema)
    state = ConversationState(schema).merge(extract(schema, values))
    state = state.merge(extract(schema, conflicting={'capital-gain': {
        'original_value': 'my earlier capital gain was wrong'}}))
    assert not state.ready and state.issues['capital-gain'].status == 'conflicting'


def test_complete_profile_in_multiple_turns(schema):
    """Accumulate the entire synthetic profile through the real extraction boundary."""
    values = complete_values(schema)
    age = values.pop('age')
    session, _ = session_with_responses(schema, reply(age=age), reply(**values))
    session.submit(str(age))
    state = session.submit(' '.join(str(value) for value in values.values()))
    assert state.ready and session.pending_question is None and len(state.payload()) == 13
