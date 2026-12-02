"""Verify synthetic-only diagnostics, parser replay and independent measurements."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts.diagnose_llm_live import (
    DiagnosticProvider, attach_traces, extraction_trace, independent_probes,
    run_independent, summarize_independent,
)
from scripts.verify_llm_live import benchmark_cases
from src.llm.extraction_schema import build_extraction_schema
from src.llm.prompts import build_extraction_prompt
from src.llm.provider import LLMProviderError

from tests import test_inference_schema

# Register only the needed fixtures without shadowing imported names.
schema = test_inference_schema.schema
schema_artifacts = test_inference_schema.schema_artifacts


def test_probe_coverage():
    """Cover exactly the baseline workload, with oracle context for short answers."""
    probes = independent_probes()
    assert [(p.case, p.turn) for p in probes] == [
        (case, index) for case, turns in benchmark_cases().items()
        for index in range(1, len(turns) + 1)
    ]
    assert len(probes) == 23
    assert next(p for p in probes if p.case == 'ambiguity' and p.turn == 2).pending == 'workclass'


@pytest.mark.parametrize('raw,expected', [
    ('{', 'Invalid structured extraction output.'),
    ('{"intent":"prediction","resolved":{"age":"42"},"evidence":{"age":"42"}}',
     'Extraction contains a noncanonical feature value.'),
    ('{"intent":"prediction","resolved":{"age":42},"evidence":{}}',
     'Every resolved field requires exactly one evidence quote.'),
    ('{"intent":"prediction","resolved":{"age":42},"evidence":{"age":"43"}}',
     'Extraction evidence does not match the user message.'),
    ('{"intent":"uncertain","resolved":{"age":42},"evidence":{"age":"42"}}',
     'Non-profile intent contains unexpected feature data.'),
    ('{"intent":"prediction","intent":"prediction","resolved":{},"evidence":{}}',
     'Invalid structured extraction output.'),
])
def test_parser_replay(schema, raw, expected):
    """Preserve raw output and report the actual production validation failure."""
    trace = extraction_trace(raw, schema, '42')
    assert trace['raw'] == raw
    assert trace['validation_error'] == expected
    assert trace['validated'] is None


def test_valid_empty_output(schema):
    """Distinguish valid but empty extraction from a rejected response."""
    trace = extraction_trace('{"intent":"prediction","resolved":{},"evidence":{}}', schema, '42')
    assert trace['validation_error'] is None
    assert trace['validated']['resolved'] == {}
    assert len(trace['validated']['missing']) == 12


def test_envelope_details(schema):
    """Capture additional Pydantic diagnostics for missing required sections."""
    trace = extraction_trace('{"intent":"prediction"}', schema, '42')
    assert {tuple(e['loc']) for e in trace['envelope_errors']} == {('resolved',), ('evidence',)}


def test_telemetry_and_forwarding(schema):
    """Trace SDK counters without changing the returned generation or client call."""
    raw = '{"intent":"provide_information","resolved":{"age":42},"evidence":{"age":"42"}}'
    client = SimpleNamespace(chat=Mock(return_value=SimpleNamespace(
        message=SimpleNamespace(content=raw), prompt_eval_count=123, eval_count=27,
        done=True, done_reason='stop', eval_duration=1500,
    )))

    class Runtime:
        """Simulate the production adapter's SDK boundary."""

        def __init__(self):
            """Expose the fake SDK client."""
            self._client = client

        def generate(self, messages, *, schema=None):
            """Return the SDK's content exactly as the application expects."""
            return self._client.chat(messages=messages, format=schema).message.content

        def close(self):
            """Release no resources for this test double."""

    provider = DiagnosticProvider(Runtime(), schema)
    messages = [{'role': 'system', 'content': build_extraction_prompt(schema) +
                 '\nThe application asked about age.'}, {'role': 'user', 'content': '42'}]
    assert provider.generate(messages, schema=build_extraction_schema(schema)) == raw
    record = provider.records[0]
    assert record['pending_field'] == 'age'
    assert record['attempts'][0]['prompt_eval_count'] == 123
    assert record['attempts'][0]['eval_count'] == 27
    assert record['output']['validated']['resolved'] == {'age': 42}
    client.chat.assert_called_once()
    provider.close()


def test_nonfixture_rejected(schema):
    """Prevent using the diagnostic provider to record arbitrary profile text."""
    runtime = Mock()
    provider = DiagnosticProvider(runtime, schema)
    with pytest.raises(ValueError, match='built-in synthetic'):
        provider.generate([{'role': 'user', 'content': 'unlisted private input'}])
    runtime.generate.assert_not_called()
    assert provider.records == []


def test_provider_failure(schema):
    """Capture safe failure codes and leave the underlying behavior unchanged."""
    runtime = Mock(spec=['generate', 'close'])
    runtime.generate.side_effect = LLMProviderError('timeout', 'private detail')
    provider = DiagnosticProvider(runtime, schema)
    with pytest.raises(LLMProviderError):
        provider.generate([{'role': 'system', 'content': 'fixture'},
                           {'role': 'user', 'content': '42'}])
    assert provider.records[0]['provider_error'] == 'timeout'
    assert provider.errors == ['timeout']
    assert provider.records[0]['output'] is None


def test_attach_traces():
    """Account for zero-, one- and two-call sequential turns without misalignment."""
    rows = [{'provider_calls': count} for count in (0, 1, 2)]
    records = [{'i': i} for i in range(3)]
    attached = attach_traces(rows, records)
    assert [r['diagnostics'] for r in attached] == [[], records[:1], records[1:]]
    with pytest.raises(RuntimeError):
        attach_traces(rows, records[:1])


def test_independent_context_and_summary(schema):
    """Run independent probes with controlled context and separate aggregate accounting."""
    runtime = Mock(spec=['generate', 'close'])

    def generate(messages, *, schema=None):
        """Resolve bare ages only when the actual pending field is age."""
        message = messages[-1]['content']
        resolved = {'age': int(message)} if message in ('42', '38') and (
            'The application asked about age.' in messages[0]['content']) else {}
        return json.dumps({'intent': 'provide_information', 'fields': [
            {'name': k, 'evidence': message, 'value': v} for k, v in resolved.items()]})

    runtime.generate.side_effect = generate
    provider = DiagnosticProvider(runtime, schema)
    rows = run_independent(schema, provider)
    assert len(rows) == 23
    assert provider.calls == 20  # Three deterministic scope/reset cases.
    short = next(r for r in rows if r['case'] == 'short_answer_and_conflict' and r['turn'] == 2)
    assert short['passed'] and short['actual_resolved'] == {'age': 42}
    assert summarize_independent(rows)['field_recall'] < 1
    assert summarize_independent([])['field_precision'] is None


def test_nonfinite_trace_serializable(schema):
    """Malformed nonfinite output cannot prevent the diagnostic report from being saved."""
    raw = '{"intent":"prediction","resolved":{"age":1e999},"evidence":{}}'
    trace = extraction_trace(raw, schema, '42')
    assert trace['validation_error'] is not None
    assert trace['raw'] == raw
    json.dumps(trace, allow_nan=False)


def test_response_replay():
    """Report an invalid contextual response against the real prediction vocabulary."""
    from dataclasses import asdict
    from src.inference.service import PredictionResult

    result = PredictionResult(1, '>50K', 0.8, 1, 0.36, 'xgboost', 'baseline',
                              'no_fnlwgt', 'model', 'approval', ())
    record = {'kind': 'response', 'output': {'raw': '{}'}}
    rows = [{'provider_calls': 1, 'prediction': asdict(result)}]
    attach_traces(rows, [record])
    assert record['output']['validation_error'] == 'Invalid response output.'
