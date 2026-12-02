"""Test the interactive developer console without requiring Ollama."""

import json
from unittest.mock import Mock

import pytest

from scripts.chat_llm_live import ConsoleProvider, interact, safe_text
from src.inference.service import LoadedReference
from src.llm.orchestrator import ConversationOrchestrator
from src.llm.provider import LLMProviderError
from tests import test_inference_schema

schema = test_inference_schema.schema
schema_artifacts = test_inference_schema.schema_artifacts


def test_console_forwards_exact_request(schema, capsys):
    """Show the request and valid extraction without modifying either."""
    runtime = Mock()
    raw = json.dumps({'intent': 'provide_information', 'resolved': {'age': 42},
                      'evidence': {'age': '42'}})
    runtime.generate.return_value = raw
    provider = ConsoleProvider(runtime, schema, show_request=True)
    messages = [{'role': 'system', 'content': 'Extract facts.'},
                {'role': 'user', 'content': '42'}]
    contract = {'properties': {'intent': {}}}
    assert provider.generate(messages, schema=contract) == raw
    runtime.generate.assert_called_once_with(messages, schema=contract)
    output = capsys.readouterr().out
    assert 'Extract facts.' in output and raw in output
    assert '[Validated extraction]' in output
    provider.close()
    runtime.close.assert_called_once()


def test_rejected_output_preserved(schema, capsys):
    """Expose parser errors without altering the raw generation."""
    runtime = Mock()
    runtime.generate.return_value = '{'
    provider = ConsoleProvider(runtime, schema)
    assert provider.generate([{'role': 'user', 'content': '42'}],
                             schema={'properties': {'intent': {}}}) == '{'
    assert 'Extraction rejected' in capsys.readouterr().out


def test_provider_failure_propagates(schema, capsys):
    """Preserve the production failure path and print only the safe error code."""
    runtime = Mock()
    runtime.generate.side_effect = LLMProviderError('timeout', 'Request timed out.')
    provider = ConsoleProvider(runtime, schema)
    with pytest.raises(LLMProviderError):
        provider.generate([{'role': 'user', 'content': '42'}])
    assert '[Provider error: timeout]' in capsys.readouterr().out


def test_interactive_session(schema, monkeypatch, capsys):
    """Exercise inspection, state accumulation and reset through the real orchestrator."""
    runtime = Mock()
    runtime.generate.return_value = json.dumps({
        'intent': 'provide_information', 'fields': [{'name': 'age', 'evidence': '42', 'value': 42}],
    })
    provider = ConsoleProvider(runtime, schema)
    reference = LoadedReference(Mock(), schema, 0.36, 1, 'xgboost', 'baseline',
                                'no_fnlwgt', 'a' * 64, 'b' * 64)
    session = ConversationOrchestrator(reference, provider)
    inputs = iter([':prompt', ':schema', ':request', 'I am 42', ':state', 'reset', ':quit'])
    monkeypatch.setattr('builtins.input', lambda _: next(inputs))
    interact(session, provider, schema)
    assert runtime.generate.call_count == 1
    assert not session.state.resolved
    output = capsys.readouterr().out
    assert 'Assistant [clarification]' in output and 'Assistant [reset]' in output
    assert 'Full request display: True' in output
    assert 'I am 42' in output


def test_terminal_controls():
    """Prevent generated escape sequences from controlling the terminal."""
    assert safe_text('A\x1b[2J\nB') == 'A\\x1b[2J\nB'
