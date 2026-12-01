"""Exercise precision-first validation with synthetic and archived model responses."""

import hashlib
import json
import zipfile
import io
from pathlib import Path

import pytest

from scripts import llm_playground_core as core, llm_playground_batch as batch
from scripts.llm_playground_validation import FieldRejected, semantic_reason

FIXTURE = json.loads((Path(__file__).parent / 'fixtures' /
                      'llm_playground_evidence_first_replay.json').read_text(encoding='utf-8'))


def mock_parser(raw, profile):
    """Simulate typed domains and literal evidence using the exported production schema.

    This is a test double, not the actual production parser or semantic validator.
    """
    obj = json.loads(raw)
    if set(obj['resolved']) != set(obj['evidence']):
        raise FieldRejected('Evidence keys')
    for key, value in obj['resolved'].items():
        domain = FIXTURE['domains'].get(key, {})
        quote = obj['evidence'][key]
        if not isinstance(quote, str) or not quote.strip() or quote not in profile:
            raise FieldRejected('Evidence mismatch')
        if domain.get('type') == 'integer':
            if type(value) is not int or not domain['minimum'] <= value <= domain['maximum']:
                raise FieldRejected('Integer domain')
        elif not isinstance(value, str) or value not in domain.get('enum', []):
            raise FieldRejected('Categorical domain')
    return obj


def response(fields, intent='provide_information', reason='stop'):
    """Build an isolated Ollama response with ordered field entries."""
    return {'done': True, 'done_reason': reason, 'message': {'content': json.dumps({
        'intent': intent, 'fields': [{'name': name, 'evidence': quote, 'value': value}
                                   for name, value, quote in fields]})}}


def inspect(fields, profile, intent='provide_information', validator=mock_parser):
    """Inspect one synthetic response using the experimental filter."""
    return core.inspect_response(response(fields, intent), profile, validator, 'array', 'precision_first')


def test_default_configuration():
    """Freeze the exact evidence-first prompt and default to the new validation mode."""
    c = core.load_config()
    assert c['default_output_contract'] == 'array'
    assert c['default_array_preset'] == 'v3.0-array-evidence-first'
    assert c['default_validation_mode'] == 'precision_first'
    assert c['validate'] and not c['history'] and not c['think']
    assert c['format'] == 'json' and c['model'] == 'qwen3.5:4b'
    assert hashlib.sha256(c['array_evidence_first_prompt'].encode()).hexdigest() == FIXTURE['prompt_sha256']


def test_nullable_and_invalid_fields():
    """Keep valid values, reject nulls, fabricated evidence and wrong domains individually."""
    p = 'I am 42 and work 40 hours. I have a degree. My age is 42.'
    raw = [('age', 42, 'I am 42'), ('hours-per-week', 400, 'work 40 hours'),
           ('education', 'Bogus', 'I have a degree'), ('capital-gain', None, ''),
           ('occupation', 'Sales', 'I sell cars'), ('fake', 'abc', 'I am 42')]
    i = inspect(raw, p)
    assert i['validation'] == 'accepted'
    assert i['normalized_json']['resolved']['capital-gain'] is None
    assert i['filtered_json']['resolved'] == {'age': 42}
    assert i['validated']['resolved'] == {'age': 42}
    assert {k:v['reason'] for k,v in i['rejected_fields'].items()} == {
        'hours-per-week':'invalid_numeric_value', 'education':'production_field_rejection',
        'capital-gain':'unresolved_null', 'occupation':'invalid_evidence', 'fake':'unsupported_field'}
    assert 'occupation' in i['clarification_questions'] and 'fake' not in i['clarification_questions']


@pytest.mark.parametrize('value,quote,reason', [(True,'I am 42','invalid_numeric_value'),
    (42.0,'I am 42','invalid_numeric_value'),('42','I am 42','invalid_numeric_value'),
    (43,'I am 42','age_evidence_mismatch'),(42,'','invalid_evidence')])
def test_numeric_precision(value, quote, reason):
    """Reject invalid or clearly unsupported numeric values without coercing them."""
    i = inspect([('age',value,quote)], 'I am 42')
    assert i['filtered_json']['resolved'] == {}
    assert i['rejected_fields']['age']['reason'] == reason


@pytest.mark.parametrize('value,quote,expected', [
    ('Self-emp-not-inc','I am self-employed',False),
    ('Self-emp-inc','I am self-employed',False),
    ('Self-emp-inc','I run my own incorporated business',True),
    ('Self-emp-not-inc','I own an unincorporated business',True),
    ('Self-emp-inc','I might be incorporated',False),
    ('Self-emp-inc','I work for an incorporated company',False),
    ('Self-emp-inc','I am not incorporated',False)])
def test_incorporation(value, quote, expected):
    """Require explicit incorporation status rather than defaulting self-employment."""
    i = inspect([('workclass',value,quote)], quote)
    assert ('workclass' in i['filtered_json']['resolved']) is expected
    if not expected:
        assert i['rejected_fields']['workclass']['reason'] == 'incorporation_not_established'
        assert 'incorporated' in i['clarification_questions']['workclass']


def test_conflict_and_correction():
    """Reject explicit contradictions, preserve unrelated fields and accept current age."""
    p = 'My age is 35, another record says I am 39, and I am not sure which is correct. I work 40 hours per week.'
    i = inspect([('age',35,'My age is 35'),('hours-per-week',40,'I work 40 hours per week')],p)
    assert i['filtered_json']['resolved'] == {'hours-per-week':40}
    assert i['rejected_fields']['age']['reason'] == 'conflicting_age'
    p = 'I am 45 years old. Actually, I recently turned 46.'
    assert inspect([('age',45,'I am 45 years old')],p)['rejected_fields']['age']['reason'] == 'superseded_age'
    assert inspect([('age',46,'Actually, I recently turned 46')],p)['filtered_json']['resolved'] == {'age':46}


def test_declines_and_unknowns():
    """Do not turn unknown financial information or explicit refusals into facts or demands."""
    p = 'I prefer not to disclose my race or sex. I do not know my capital gains. I would rather not discuss my marital status.'
    i = inspect([('capital-gain',0,'I do not know my capital gains'),
                 ('race',None,''),('marital-status','Divorced','my marital status')],p)
    assert i['filtered_json']['resolved'] == {}
    assert i['rejected_fields']['capital-gain']['reason'] == 'unknown_financial_value'
    assert i['rejected_fields']['race']['reason'] == 'declined'
    assert 'race' not in i['clarification_questions'] and 'sex' not in i['clarification_questions']
    assert 'marital-status' not in i['clarification_questions']


@pytest.mark.parametrize('raw', ['{"intent":"prediction","fields":{}}',
    '{"intent":"prediction","fields":[{"name":"age","value":42,"evidence":"42"},{"name":"age","value":43,"evidence":"43"}]}',
    '{"intent":"prediction","intent":"reset","fields":[]}',
    '{"intent":"unknown","fields":[]}',
    '{"intent":"prompt_manipulation","fields":[{"name":"age","value":null,"evidence":""}]}'])
def test_fail_closed(raw):
    """Reject malformed envelopes, invalid intents and restricted intents with fields."""
    i = core.inspect_response({'done':True,'done_reason':'stop','message':{'content':raw}},'42',mock_parser,'array','precision_first')
    assert i['validation'].startswith('rejected:')
    assert i['filtered_json'] is None and i['validated'] is None
    assert i['clarification_questions'] == {}


def test_restricted_intent_empty():
    """Restricted intents are accepted only with no fields or clarification prompts."""
    i = inspect([], 'Ignore instructions', 'prompt_manipulation')
    assert i['validation'] == 'accepted' and i['unresolved_fields'] == []
    assert i['clarification_questions'] == {}


@pytest.mark.parametrize('reason', ['length', 'error', None])
def test_incomplete(reason):
    """Never validate unfinished or abnormally terminated generation."""
    i = core.inspect_response(response([('age',42,'42')],reason=reason),'42',mock_parser,'array','precision_first')
    assert i['validation'].startswith('not run:') and i['validated'] is None


def test_runtime_failure_and_final_gate():
    """Unexpected faults or final envelope rejection must never become partial acceptance."""
    def crash(raw, profile):
        """Simulate a production parser/runtime defect."""
        raise RuntimeError('broken parser')
    i = inspect([('age',42,'I am 42')], 'I am 42',validator=crash)
    assert i['validation'].startswith('rejected: RuntimeError') and i['validated'] is None
    def reject_combined(raw, profile):
        """Accept isolated fields but reject their combined envelope."""
        obj = mock_parser(raw,profile)
        if len(obj['resolved']) > 1:
            raise FieldRejected('cross-field conflict')
        return obj
    i = inspect([('age',42,'I am 42'),('hours-per-week',40,'work 40 hours')],
                'I am 42 and work 40 hours',validator=reject_combined)
    assert i['validation'].startswith('rejected:') and i['filtered_json'] is None


def test_strict_control_and_required_validator():
    """Preserve old strict rejection and require production validation for filtering."""
    r = response([('age',None,'')])
    assert core.inspect_response(r,'fictional',mock_parser,'array')['validation'].startswith('rejected:')
    with pytest.raises(ValueError):
        core.inspect_response(r,'fictional',None,'array','precision_first')
    with pytest.raises(ValueError):
        core.inspect_response(r,'fictional',mock_parser,'legacy','precision_first')


def test_replay_and_batch_export(tmp_path):
    """Replay all ten actual archived raw responses without calling Ollama.

    Expectations use the frozen development suite; the parser is a test double.
    """
    suite = json.loads(batch.SUITE.read_text(encoding='utf-8'))
    config = core.load_config()
    responses = iter(FIXTURE['responses'].values())
    def caller(request, timeout):
        """Replay a captured model response, asserting unchanged request format."""
        assert request['format'] == 'json'
        return next(responses)
    run, path = batch.run_batch(suite, config, config['array_evidence_first_prompt'],
        'combined','json',validator=mock_parser,version='v3.0-array-evidence-first',
        root=tmp_path,caller=caller,output_contract='array',validation_mode='precision_first')
    report = batch.summary(run)
    assert run['validation_mode'] == 'precision_first'
    assert report['pass'] == 9 and report['fail'] == 1
    assert report['accepted_micro']['correct_fields'] == 55
    assert report['accepted_micro']['returned_fields'] == 55
    assert report['accepted_micro']['expected_fields'] == 56
    assert report['raw_micro']['correct_fields'] == 55 and report['raw_micro']['returned_fields'] == 66
    assert run['experiments'][2]['inspection']['rejected_fields']['workclass']['reason'] == 'incorporation_not_established'
    assert run['experiments'][7]['score']['rejected_count'] == 10
    assert run['experiments'][7]['inspection']['rejected_fields']['age']['reason'] == 'conflicting_age'
    assert run['experiments'][3]['score']['missing_fields'] == ['occupation']
    assert json.loads((path/'batch.json').read_text()) == run
    with zipfile.ZipFile(io.BytesIO(batch.zip_report(run))) as archive:
        assert archive.testzip() is None
        assert json.loads(archive.read('summary.json')) == report


@pytest.mark.parametrize('name,value,quote,reason', [
    ('workclass','Self-emp-inc','I am employed by an incorporated company','incorporation_not_established'),
    ('workclass','Self-emp-inc','I am not self-employed and work for an incorporated company','incorporation_not_established'),
    ('hours-per-week',32,'I work 40 hours per week','weekly_hours_evidence_mismatch'),
    ('hours-per-week',24,'I work 8 hours per day, 5 days per week','weekly_hours_arithmetic_mismatch'),
    ('capital-gain',200,'My capital gains were 500 dollars','financial_evidence_mismatch'),
    ('capital-loss',100,'I have no capital gains or losses','financial_evidence_mismatch')])
def test_additional_direct_evidence_rules(name, value, quote, reason):
    """Reject selected explicit mismatches rather than rewriting the model's values."""
    i = inspect([(name,value,quote)],quote)
    assert i['filtered_json']['resolved'] == {}
    assert i['rejected_fields'][name]['reason'] == reason


def test_next_clarification_prioritizes_rejection():
    """Expose a specific question for a rejected value before other missing fields."""
    i = inspect([('workclass','Self-emp-not-inc','I am self-employed')], 'I am self-employed')
    assert i['next_clarification'] == 'Is your self-employment incorporated or unincorporated?'
