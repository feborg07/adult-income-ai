"""Offline regression tests for the experimental array output contract."""
import io
import json
import zipfile

import pytest

from scripts import llm_playground_batch as batch
from scripts import llm_playground_core as core
from scripts.llm_playground_contracts import parse_array, parse_paired


def test_examples_preserve_semantics():
    """Keep the eight paired examples and their canonical evidence unchanged."""
    config = core.load_config()
    paired = [parse_paired(line[8:]) for line in config['paired_prompt'].splitlines()
              if line.startswith('Output: ')]
    array = [parse_array(line[8:]) for line in config['array_prompt'].splitlines()
             if line.startswith('Output: ')]
    assert len(paired) == 8
    assert array == paired
    assert config['array_prompt_version'] == 'v3.0-array'
    assert config['array_prompt'].split('\nINTENT\n')[1].split('Only prediction')[0] == config['paired_prompt'].split('\nINTENT\n')[1].split('Only prediction')[0]


@pytest.mark.parametrize('raw', [
    '{}', '[]', '{"intent":"prediction","fields":{}}',
    '{"intent":1,"fields":[]}',
    '{"intent":"prediction","fields":[],"extra":1}',
    '{"intent":"prediction","fields":[null]}',
    '{"intent":"prediction","fields":[{"name":"age","value":42}]}',
    '{"intent":"prediction","fields":[{"name":3,"value":42,"evidence":"42"}]}',
    '{"intent":"prediction","fields":[{"name":"","value":42,"evidence":"42"}]}',
    '{"intent":"prediction","fields":[{"name":"age","value":42,"evidence":"42","extra":1}]}',
    '{"intent":"prediction","fields":[{"name":"age","value":42,"evidence":"42"},{"name":"age","value":42,"evidence":"42"}]}',
    '{"intent":"prediction","fields":[{"name":"age","name":"sex","value":42,"evidence":"42"}]}',
    '{"intent":"prediction","fields":[{"name":"age","value":NaN,"evidence":"42"}]}',
    '{"intent":"prediction","intent":"reset","fields":[]}',
])
def test_reject_malformed(raw):
    """Reject invalid or duplicate entries without allowing partial acceptance."""
    def validator(*args):
        """Detect an invalid array reaching production validation."""
        pytest.fail('Invalid array reached validator')
    response = {'done': True, 'done_reason': 'stop', 'message': {'content': raw}}
    info = core.inspect_response(response, 'I am 42', validator, 'array')
    assert info['raw'] == raw
    assert info['normalized_json'] is None
    assert info['adapter_error']
    assert info['validation'].startswith('rejected: array contract:')
    case = {'profile': 'I am 42', 'expected': {'intent': 'prediction', 'resolved': {}}}
    assert batch.score(case, info, response, True)['status'] == 'fail'


def test_lossless_invalid_values():
    """Do not coerce, repair or drop values before the production parser."""
    raw = '{"intent":"prediction","fields":[{"name":"age","value":null,"evidence":"42"},{"name":"invented","value":true,"evidence":"invented"}]}'
    def validator(adapted, profile):
        """Verify unsupported values are passed intact to strict validation."""
        assert json.loads(adapted)['resolved'] == {'age': None, 'invented': True}
        assert profile == 'I am 42'
        raise ValueError('invalid values')
    info = core.inspect_response({'done': True, 'done_reason': 'stop', 'message': {'content': raw}}, 'I am 42', validator, 'array')
    assert info['validation'] == 'rejected: ValueError: invalid values'
    assert info['validated'] is None


@pytest.mark.parametrize('mode', ['full', 'reduced', 'paired_schema'])
def test_incompatible_mode(mode, tmp_path):
    """Reject other contracts' schemas before batch creation or request execution."""
    config = core.load_config()
    suite = json.loads(batch.SUITE.read_text())
    with pytest.raises(ValueError):
        core.make_request(config, 'prompt', 'profile', 'combined', mode, {}, output_contract='array')
    with pytest.raises(ValueError):
        batch.run_batch(suite, config, 'prompt', 'combined', mode, {}, root=tmp_path, output_contract='array')
    assert not list(tmp_path.iterdir())


def test_array_batch(tmp_path):
    """Exercise isolated requests, adapter, validator, scoring, persistence and ZIP."""
    config = core.load_config()
    suite = {'suite_name': 'array_test', 'cases': [{'id': 'test_age', 'name': 'Age', 'profile': 'I am 42', 'expected': {'intent': 'provide_information', 'resolved': {'age': 42}}}]}
    raw = '{"intent":"provide_information","fields":[{"name":"age","value":42,"evidence":"I am 42"}]}'
    expected = {'intent': 'provide_information', 'resolved': {'age': 42}, 'evidence': {'age': 'I am 42'}}
    def caller(request, timeout):
        """Assert generic JSON and the exact configured array prompt."""
        assert request['format'] == 'json'
        assert request['messages'] == [{'role': 'user', 'content': config['array_prompt'] + ' Profile: I am 42'}]
        return {'done': True, 'done_reason': 'stop', 'message': {'content': raw}}
    def validator(adapted, profile):
        """Simulate the unchanged production parser interface."""
        assert json.loads(adapted) == expected
        assert profile == 'I am 42'
        return expected
    run, path = batch.run_batch(suite, config, config['array_prompt'], 'combined', 'json', validator=validator, version='v3.0-array', root=tmp_path, caller=caller, output_contract='array')
    item = run['experiments'][0]
    assert run['output_contract'] == 'array'
    assert item['inspection']['raw'] == raw
    assert item['inspection']['normalized_json'] == expected
    assert item['score']['status'] == 'pass'
    assert json.loads((path/'batch.json').read_text()) == run
    with zipfile.ZipFile(io.BytesIO(batch.zip_report(run))) as archive:
        assert archive.testzip() is None
        assert json.loads(archive.read('test_age.json')) == item


def test_empty_and_truncated():
    """Support restricted intents with empty arrays, but reject truncation."""
    raw = '{"intent":"prompt_manipulation","fields":[]}'
    assert parse_array(raw) == {'intent': 'prompt_manipulation', 'resolved': {}, 'evidence': {}}
    def validator(*args):
        """Detect accidental validation of a truncated response."""
        pytest.fail('Truncated generation reached validator')
    info = core.inspect_response({'done': True, 'done_reason': 'length', 'message': {'content': raw}}, 'fictional', validator, 'array')
    assert info['validation'] == 'not run: incomplete generation'
