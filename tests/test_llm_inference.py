"""Exercise the conversational path with fitted XGBoost inference, not prediction mocks."""

from unittest.mock import Mock

import pytest

from src.inference.service import load_reference, predict
from src.llm.orchestrator import ConversationOrchestrator
from src.llm.provider import LLMProvider
from tests.test_conversation import complete_values
from tests.test_inference_reference import approved_reference, example_payload, V2_SHA256
from tests.test_inference_service import release
from tests.test_llm_orchestrator import send


def test_synthetic_fitted_pipeline(release):
    """Use a disposable verified fitted pipeline to exercise the real prediction service."""
    reference = load_reference(release[0])
    provider = Mock(spec=LLMProvider)
    session = ConversationOrchestrator(reference, provider, legacy=True, require_review=False)
    values = complete_values(reference.schema)
    result = send(session, provider, values)
    assert result.status == "prediction" and not result.cached
    assert result.prediction == predict(reference, values)
    assert result.response_source == "llm"
    assert result.prediction.predicted_income in result.message
    assert result.prediction.threshold == reference.threshold
    assert send(session, provider, intent="prediction").cached


def test_approved_reference_parity(approved_reference, example_payload):
    """Compare the conversational result to direct inference using the actual DVC release."""
    reference = approved_reference
    provider = Mock(spec=LLMProvider)
    session = ConversationOrchestrator(reference, provider, legacy=True, require_review=False)
    values = dict(example_payload)
    age = values.pop("age")
    partial = send(session, provider, {"age": age})
    assert partial.status == "clarification" and partial.prediction is None
    outcome = send(session, provider, values)
    expected = predict(reference, example_payload)
    assert outcome.status == "prediction" and not outcome.cached
    assert outcome.prediction == expected
    assert outcome.response_source == "llm"
    assert expected.predicted_income in outcome.message
    assert all(item in outcome.message for item in expected.limitations)
    assert outcome.prediction.threshold == reference.threshold
    assert outcome.prediction.model_sha256 == reference.model_sha256
    assert outcome.prediction.approval_sha256 == reference.approval_sha256
    if reference.model_sha256 == V2_SHA256:
        assert outcome.prediction.positive_class_score == pytest.approx(
            0.8036101460456848, abs=1e-6, rel=0,
        )
        assert outcome.prediction.threshold == 0.3635956048965454
        assert outcome.prediction.predicted_income == ">50K"
    cached = send(session, provider, intent="prediction")
    assert cached.cached and cached.prediction == expected


def test_approved_reference_blocks_then_repredicts(approved_reference, example_payload, monkeypatch):
    """Count real classifier calls across blocked turns, corrections and reset."""
    reference = approved_reference
    provider = Mock(spec=LLMProvider)
    session = ConversationOrchestrator(reference, provider, legacy=True, require_review=False)
    counted = Mock(wraps=reference.model.predict_proba)
    monkeypatch.setattr(reference.model, "predict_proba", counted)
    first = send(session, provider, example_payload)
    assert first.status == "prediction" and counted.call_count == 1
    blocked = send(session, provider, intent="consequential_decision")
    assert blocked.status == "scope" and blocked.prediction is None
    assert blocked.response_source is None
    conflict = send(session, provider, {"age": 38})
    assert conflict.status == "clarification" and conflict.prediction is None
    assert counted.call_count == 1
    corrected = send(session, provider, {"age": 38})
    assert corrected.status == "prediction" and not corrected.cached
    assert counted.call_count == 2
    assert corrected.prediction == predict(reference, {**example_payload, "age": 38})
    assert session.submit("reset").status == "reset"
    before = counted.call_count
    assert send(session, provider, {"age": 38}).status == "clarification"
    assert counted.call_count == before
