"""Offline regression tests for lossless paired-field adaptation."""

import json
import zipfile
import io

import pytest

from scripts import llm_playground_batch as batch
from scripts import llm_playground_core as core
from scripts.llm_playground_contracts import parse_paired


def response(raw, reason="stop"):
    """Build a synthetic Ollama response for deterministic tests."""
    return {"message": {"content": raw}, "done": True, "done_reason": reason}


def test_examples_match_control():
    """Verify all eight candidate examples preserve their control semantics."""
    config = core.load_config()
    legacy = [json.loads(line[8:]) for line in config['prompt'].splitlines()
              if line.startswith('Output: ')]
    paired = [parse_paired(line[8:]) for line in config['paired_prompt'].splitlines()
              if line.startswith('Output: ')]
    assert len(legacy) == 8
    assert paired == legacy
    assert config['prompt'].split('\nINTENT\n')[1].split('\nEXTRACTION\n')[0].split('Only prediction')[0] == config['paired_prompt'].split('\nINTENT\n')[1].split('\nEXTRACTION\n')[0].split('Only prediction')[0]


@pytest.mark.parametrize('raw', [
    '[]', '{}', '{"intent":"prediction","fields":[]}',
    '{"intent":1,"fields":{}}',
    '{"intent":"prediction","fields":{},"resolved":{}}',
    '{"intent":"prediction","fields":{"age":{"value":42}}}',
    '{"intent":"prediction","fields":{"age":{"evidence":"42"}}}',
    '{"intent":"prediction","fields":{"age":42}}',
    '{"intent":"prediction","fields":{"age":{"value":42,"evidence":"42","extra":1}}}',
    '{"intent":"prediction","intent":"reset","fields":{}}',
    '{"intent":"prediction","fields":{"age":{"value":42,"value":43,"evidence":"42"}}}',
    '{"intent":"prediction","fields":{"age":{"value":NaN,"evidence":"42"}}}',
])
def test_bad_contract(raw):
    """Reject malformed structures and duplicate keys before production validation."""
    def validator(*args):
        """Fail if an invalid structure reaches production validation."""
        pytest.fail('Malformed contract reached validator')
    result = core.inspect_response(response(raw), 'I am 42', validator, 'paired')
    assert result['raw'] == raw
    assert result['normalized_json'] is None
    assert result['adapter_error']
    assert result['validation'].startswith('rejected:')
    case = {'profile':'I am 42','expected':{'intent':'prediction','resolved':{}}}
    assert batch.score(case, result, {'done':True,'done_reason':'stop'}, False)['status'] == 'fail'


def test_lossless_conversion():
    """Preserve even unsupported values; never silently repair invalid output."""
    raw = json.dumps({'intent':'prediction','fields':{'age':{'value':None,'evidence':'42'},'invented':{'value':True,'evidence':'invented'}}})
    def validator(adapted, profile):
        """Verify invalid values reach the strict parser without coercion."""
        assert profile == 'I am 42'
        obj = json.loads(adapted)
        assert obj['resolved'] == {'age':None,'invented':True}
        assert obj['evidence'] == {'age':'42','invented':'invented'}
        raise ValueError('Invalid fields')
    checked = core.inspect_response(response(raw), 'I am 42', validator, 'paired')
    assert checked['json'] == json.loads(raw)
    assert checked['validation'].startswith('rejected:')
    assert checked['validated'] is None


def test_incomplete():
    """Never pass length-truncated generation to the validator."""
    def validator(*args):
        """Detect accidental validation of incomplete generation."""
        pytest.fail('Incomplete response reached validator')
    result = core.inspect_response(response('{"intent":"reset","fields":{}}','length'), 'reset', validator, 'paired')
    assert result['validation'].startswith('not run:')


@pytest.mark.parametrize('mode',['full','reduced'])
def test_incompatible_enforcement(mode):
    """Block legacy schema enforcement for the paired contract."""
    with pytest.raises(ValueError, match='Paired output'):
        core.make_request(core.load_config(),'instructions','profile','combined',mode,{},output_contract='paired')


def test_paired_batch(tmp_path):
    """Score adapted fields, persist raw outputs, export and retain batch metadata."""
    config = core.load_config()
    suite = {'suite_name':'paired_test','cases':[{'id':'test_a','name':'Age','profile':'I am 42','expected':{'intent':'provide_information','resolved':{'age':42}}}]}
    raw = '{"intent":"provide_information","fields":{"age":{"value":42,"evidence":"I am 42"}}}'
    def caller(request, timeout):
        """Confirm unchanged generic JSON request and candidate instructions."""
        assert request['format'] == 'json'
        assert request['messages'][0]['content'] == config['paired_prompt'] + ' Profile: I am 42'
        return response(raw)
    def validator(adapted, profile):
        """Assert the production-shaped adapter input exactly."""
        assert profile == 'I am 42'
        assert json.loads(adapted) == {'intent':'provide_information','resolved':{'age':42},'evidence':{'age':'I am 42'}}
        return json.loads(adapted)
    run, path = batch.run_batch(suite,config,config['paired_prompt'],'combined','json',validator=validator,version='v3.0-paired',root=tmp_path,caller=caller,output_contract='paired')
    assert run['output_contract'] == 'paired'
    assert run['experiments'][0]['score']['status'] == 'pass'
    assert run['experiments'][0]['inspection']['raw'] == raw
    assert json.loads((path/'batch.json').read_text()) == run
    with zipfile.ZipFile(io.BytesIO(batch.zip_report(run))) as archive:
        assert archive.testzip() is None
        assert json.loads(archive.read('test_a.json')) == run['experiments'][0]


def test_empty_restricted_intent():
    """Convert an empty field map without adding any inferred content."""
    assert parse_paired('{"intent":"prompt_manipulation","fields":{}}') == {'intent':'prompt_manipulation','resolved':{},'evidence':{}}
