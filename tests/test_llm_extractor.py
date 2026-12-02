"""Test single-turn extraction orchestration using deterministic provider doubles."""

import json
from unittest.mock import Mock

import pytest

from src.llm.extraction_schema import ExtractionError, build_extraction_schema
from src.llm.extractor import FeatureExtractor
from src.llm.provider import LLMProvider, LLMProviderError
from tests.test_inference_schema import schema, schema_artifacts


def test_extraction_provider_contract(schema):
    """Pass separate system/user messages and the generated JSON Schema to the provider."""
    provider = Mock(spec=LLMProvider)
    provider.generate.return_value = json.dumps({
        "intent": "provide_information",
        "resolved": {"age": 35, "education": "Bachelors", "hours-per-week": 40},
        "evidence": {"age": "35", "education": "bachelor's degree", "hours-per-week": "40 hours"},
    })
    message = "I am 35, have a bachelor's degree, and work 40 hours per week."
    result = FeatureExtractor(provider, schema, legacy=True).extract(message)
    assert dict(result.resolved) == {"age": 35, "education": "Bachelors", "hours-per-week": 40}
    assert len(result.missing) == 9
    args, kwargs = provider.generate.call_args
    assert args[0][0]["role"] == "system"
    assert args[0][1] == {"role": "user", "content": message}
    assert kwargs["schema"] == build_extraction_schema(schema)
    provider.generate.assert_called_once()


@pytest.mark.parametrize("message", [None, "", "  ", 123])
def test_invalid_message(schema, message):
    """Reject invalid user messages without calling the provider."""
    provider = Mock(spec=LLMProvider)
    with pytest.raises(ExtractionError):
        FeatureExtractor(provider, schema, legacy=True).extract(message)
    provider.generate.assert_not_called()


def test_provider_error_propagation(schema):
    """Preserve the runtime's user-safe error for later conversation handling."""
    provider = Mock(spec=LLMProvider)
    provider.generate.side_effect = LLMProviderError("timeout", "Local request timed out.")
    with pytest.raises(LLMProviderError) as exc:
        FeatureExtractor(provider, schema, legacy=True).extract("I am 35")
    assert exc.value.code == "timeout"


def test_malformed_provider_result(schema):
    """Reject invalid structured output rather than manufacturing a partial result."""
    provider = Mock(spec=LLMProvider)
    provider.generate.return_value = '{"intent": "provide_information", "resolved":{"age":35},"evidence":{"age":"35"}}'
    with pytest.raises(ExtractionError):
        FeatureExtractor(provider, schema, legacy=True).extract("Hello")


def test_no_conversation_state(schema):
    """Do not carry previous facts or provider messages into another extraction."""
    provider = Mock(spec=LLMProvider)
    provider.generate.side_effect = [
        '{"intent": "provide_information", "resolved":{"age":35},"evidence":{"age":"35"}}',
        '{"intent": "greeting", "resolved":{},"evidence":{}}',
    ]
    extractor = FeatureExtractor(provider, schema, legacy=True)
    assert extractor.extract("35").resolved["age"] == 35
    assert not extractor.extract("Hello").resolved
    assert len(provider.generate.call_args.args[0]) == 2
