"""Verify grounded rendering, runtime failures and numerical consistency."""

from dataclasses import replace
import json
from unittest.mock import Mock

import pytest

from src.llm.provider import LLMProvider, LLMProviderError
from src.llm.response_generator import ResponseGenerator
from tests.test_response_schema import prediction, valid_response


def test_valid_response(prediction):
    """Include the selected sentences and all authoritative model facts."""
    provider = Mock(spec=LLMProvider)
    response = valid_response(prediction)
    provider.generate.return_value = json.dumps(response)
    generated = ResponseGenerator(provider).generate(prediction)
    assert generated.source == "llm"
    assert all(value in generated.text for value in response.values())
    assert "0.803610" in generated.text and "0.363596" in generated.text
    assert "above $50,000" in generated.text
    assert prediction.model_family in generated.text
    assert all(item in generated.text for item in prediction.limitations)
    provider.generate.assert_called_once()


@pytest.mark.parametrize("raw", ["not JSON", "{}", '{"interpretation":"You earn $100K","context":"bad"}'])
def test_invalid_response_fallback(prediction, raw):
    """Keep actual prediction facts and omit unsupported provider content."""
    provider = Mock(spec=LLMProvider)
    provider.generate.return_value = raw
    generated = ResponseGenerator(provider).generate(prediction)
    assert generated.source == "fallback"
    assert "0.803610" in generated.text and "above $50,000" in generated.text
    assert "$100K" not in generated.text
    assert all(item in generated.text for item in prediction.limitations)


def test_provider_failure_fallback(prediction):
    """Return a deterministic prediction without leaking private provider errors."""
    provider = Mock(spec=LLMProvider)
    provider.generate.side_effect = LLMProviderError("timeout", "private diagnostic")
    generated = ResponseGenerator(provider).generate(prediction)
    assert generated.source == "fallback" and "private diagnostic" not in generated.text
    assert prediction.predicted_income in generated.text


@pytest.mark.parametrize("score", [0.1, 0.3635956048965453, 0.3635956048965454])
def test_negative_and_boundary_rendering(prediction, score):
    """Preserve correct classifications at and immediately below the threshold."""
    label = int(score >= prediction.threshold)
    result = replace(prediction, positive_class_score=score, predicted_class=label,
                     predicted_income=">50K" if label else "<=50K")
    provider = Mock(spec=LLMProvider)
    provider.generate.return_value = json.dumps(valid_response(result))
    generated = ResponseGenerator(provider).generate(result)
    assert generated.source == "llm"
    assert result.predicted_income in generated.text
    assert ("at or above" if label else "is below") in generated.text
    if score < result.threshold and f"{score:.6f}" == f"{result.threshold:.6f}":
        assert str(score) in generated.text and str(result.threshold) in generated.text
