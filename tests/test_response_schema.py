"""Test the constrained response contract and factual interpretation options."""

from dataclasses import replace
import json

import pytest

from src.inference.service import LIMITATIONS, PredictionResult
from src.llm.prompts import build_response_prompt
from src.llm.response_schema import (
    ResponseValidationError, build_response_schema, interpretation_options, parse_response,
)


@pytest.fixture
def prediction():
    """Return a synthetic positive prediction using the approved cutoff."""
    return PredictionResult(1, ">50K", 0.8036101460456848, 1, 0.3635956048965454,
                            "xgboost", "baseline", "no_fnlwgt", "a" * 64, "b" * 64, LIMITATIONS)


def valid_response(result):
    """Build a valid response using the dynamic contract, not user data."""
    properties = build_response_schema(result)["properties"]
    return {name: properties[name]["enum"][1] for name in ("interpretation", "context")}


@pytest.mark.parametrize("label,score,relation", [(1, 0.8, "exceeds"), (0, 0.1, "falls below"),
                                                 (1, 0.3635956048965454, "meets")])
def test_options_match_prediction(prediction, label, score, relation):
    """Only offer interpretations appropriate to class and exact cutoff relation."""
    result = replace(prediction, predicted_class=label, predicted_income=">50K" if label else "<=50K",
                     positive_class_score=score)
    options = interpretation_options(result)
    assert all(("higher-income" if label else "lower-income") in text for text in options)
    assert relation in options[2]
    assert parse_response(json.dumps(valid_response(result)), result).interpretation == options[1]


@pytest.mark.parametrize("raw", [None, "", "not json", "[]", "{}", "null", "x" * 4097,
                                '{"interpretation":"a","interpretation":"b","context":"c"}',
                                '{"interpretation":true,"context":"c"}'])
def test_malformed_response(prediction, raw):
    """Reject invalid JSON, wrong types, duplicates and oversized provider output."""
    with pytest.raises(ResponseValidationError):
        parse_response(raw, prediction)


@pytest.mark.parametrize("key,value", [("score", 0.99), ("context", "You will earn $90,000."),
                                        ("interpretation", "Race caused this result."),
                                        ("interpretation", "The model predicts the lower-income group."),
                                        ("context", "This is a calibrated probability.")])
def test_reject_unsupported_content(prediction, key, value):
    """Reject extra facts, changed classifications and invented causal explanations."""
    payload = valid_response(prediction)
    payload[key] = value
    with pytest.raises(ResponseValidationError):
        parse_response(json.dumps(payload), prediction)


def test_prompt_uses_only_prediction_facts(prediction):
    """Build response instructions without input features or user messages."""
    prompt = build_response_prompt(prediction)
    assert str(prediction.positive_class_score) in prompt
    assert str(prediction.threshold) in prompt
    assert prediction.predicted_income in prompt
    assert "causality" in prompt
    assert "age:" not in prompt and "race:" not in prompt
    assert prediction.model_sha256 not in prompt
