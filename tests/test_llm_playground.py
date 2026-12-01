"""Offline regression tests for the isolated LLM playground."""

import copy
import json

import httpx
import pytest

from scripts import llm_playground_core as core


def test_default_reproduces_g4():
    """Preserve the successful Test F prompt and G4 format settings."""
    config = core.load_config()
    request = core.make_request(config, config['prompt'], config['profile'],
                                config['layout'], config['format'])
    assert request['format'] == 'json'
    assert request['think'] is False
    assert request['options'] == dict(temperature=0, num_ctx=8192,
                                     num_predict=1024)
    assert request['messages'] == [{
        'role': 'user', 'content': config['prompt'] + ' Profile: ' + config['profile']
    }]


@pytest.mark.parametrize('mode', ['none', 'json', 'full', 'reduced'])
def test_formats(mode):
    """Toggle only the requested format and never mutate the source schema."""
    config = core.load_config()
    schema = {'type': 'object', 'properties': {
        key: {} for key in ('intent', 'resolved', 'evidence', 'ambiguous')},
        'required': ['intent', 'resolved', 'evidence']}
    original = copy.deepcopy(schema)
    request = core.make_request(config, 'instructions', 'profile', 'system',
                                mode, schema)
    assert schema == original
    assert request['messages'] == [{'role': 'system', 'content': 'instructions'},
                                   {'role': 'user', 'content': 'profile'}]
    if mode == 'none':
        assert 'format' not in request
    elif mode == 'json':
        assert request['format'] == 'json'
    elif mode == 'full':
        assert request['format'] == schema
    else:
        assert set(request['format']['properties']) == {
            'intent', 'resolved', 'evidence'}


def test_history():
    """Include supplied history only before the current user message."""
    history = [{'role': 'user', 'content': 'previous'},
               {'role': 'assistant', 'content': '{}'}]
    request = core.make_request(core.load_config(), 'instructions', '45',
                                'system', 'json', history=history)
    assert request['messages'][1:-1] == history
    assert request['messages'][-1]['content'] == '45'


def test_optional_validation():
    """Preserve raw content and pass only current profile to the parser."""
    response = {'done': True, 'done_reason': 'stop',
                'message': {'content': '{"age":42}'}}

    def validator(raw, profile):
        """Verify the raw response and profile supplied to the adapter."""
        assert profile == 'I am 42'
        return json.loads(raw)

    assert core.inspect_response(response, 'I am 42')['validation'] == 'not requested'
    checked = core.inspect_response(response, 'I am 42', validator)
    assert checked['validation'] == 'accepted'
    assert checked['validated'] == {'age': 42}
    assert checked['raw'] == response['message']['content']


def test_rejected_or_truncated():
    """Do not silently accept malformed or length-truncated outputs."""
    response = {'done': True, 'done_reason': 'stop',
                'message': {'content': 'not json'}}

    def validator(raw, profile):
        """Simulate a strict production parser rejection."""
        raise ValueError('invalid output')

    checked = core.inspect_response(response, 'fictional', validator)
    assert checked['validation'].startswith('rejected:')
    assert checked['json_error']
    assert checked['validated'] is None
    response['done_reason'] = 'length'
    checked = core.inspect_response(response, 'fictional', validator)
    assert checked['validation'].startswith('not run:')


def test_telemetry():
    """Report generation duration separately from load and prompt durations."""
    metrics = core.summarize({'eval_duration': 1230000000,
                              'eval_count': 42, 'done': True})
    assert metrics['eval_duration_seconds'] == 1.23
    assert metrics['output_tokens'] == 42
    assert metrics['cached_input_tokens'] is None


def test_local_api(monkeypatch):
    """Use the fixed loopback URL with proxies and redirects disabled."""
    real_client = httpx.Client

    def handler(request):
        """Return an offline synthetic Ollama response."""
        assert str(request.url) == core.URL
        assert json.loads(request.content)['model'] == 'qwen3.5:4b'
        return httpx.Response(200, json={'message': {'content': '{}'}})

    def client(**kwargs):
        """Assert transport settings and inject the offline mock transport."""
        assert kwargs['trust_env'] is False
        assert kwargs['follow_redirects'] is False
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(core.httpx, 'Client', client)
    assert core.call_ollama({'model': 'qwen3.5:4b'}, 10)['message']['content'] == '{}'
