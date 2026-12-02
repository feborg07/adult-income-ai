"""Verify orchestration with deterministic provider and inference doubles."""

import json
from unittest.mock import Mock

import pytest

from src.inference.service import LoadedReference, PredictionError, PredictionResult, LIMITATIONS
from src.llm import orchestrator
from src.llm.provider import LLMProvider, LLMProviderError
from tests.test_conversation import complete_values
from tests.test_inference_schema import schema, schema_artifacts
from tests.test_llm_provider import fake_sdk  # noqa: F401


def reply(values=None, intent="provide_information", **issues):
    """Build a synthetic message and matching structured provider response."""
    values = values or {}
    evidence = {name: str(value) for name, value in values.items()}
    quotes = [f"{name}: {value}" for name, value in values.items()]
    quotes.extend(issue["original_value"] for group in issues.values() for issue in group.values())
    return "; ".join(quotes) or "predict", json.dumps({
        "intent": intent, "resolved": values, "evidence": evidence, **issues,
    })


def send(session, provider, values=None, intent="provide_information", **issues):
    """Submit one synthetic turn through the actual extractor and state manager."""
    message, raw = reply(values, intent, **issues)
    provider.generate.return_value = raw

    def generate(messages, *, schema=None):
        """Return extraction or a valid contextual response for its own contract."""
        properties = schema["properties"]
        if "interpretation" in properties:
            return json.dumps({name: properties[name]["enum"][1] for name in ("interpretation", "context")})
        return provider.generate.return_value

    provider.generate.side_effect = generate
    return session.submit(message)


@pytest.fixture
def runtime(schema, monkeypatch):
    """Provide a fixed reference contract and a counted prediction double."""
    reference = LoadedReference(Mock(), schema, 0.3635956048965454, 1,
                                "xgboost", "baseline", "no_fnlwgt", "a" * 64, "b" * 64)
    result = PredictionResult(1, ">50K", 0.6, 1, reference.threshold, "xgboost", "baseline",
                              "no_fnlwgt", reference.model_sha256, reference.approval_sha256, LIMITATIONS)
    loader = Mock(return_value=reference)
    predictor = Mock(return_value=result)
    monkeypatch.setattr(orchestrator, "load_reference", loader)
    monkeypatch.setattr(orchestrator, "predict", predictor)
    app = orchestrator.Application(legacy=True, require_review=False)
    provider = Mock(spec=LLMProvider)
    return app, app.new_session(provider), provider, predictor, loader, reference


def test_reference_loaded_once(runtime):
    """Create multiple sessions without reloading the model or sharing profiles."""
    app, session, provider, predictor, loader, reference = runtime
    other = app.new_session(provider)
    send(session, provider, complete_values(reference.schema))
    assert not other.state.resolved
    loader.assert_called_once()
    predictor.assert_called_once()


def test_incomplete_then_complete(runtime):
    """Invoke the service only after a complete canonical payload is available."""
    _, session, provider, predictor, _, reference = runtime
    assert send(session, provider, {"age": 35}).status == "clarification"
    predictor.assert_not_called()
    values = complete_values(reference.schema)
    values.pop("age")
    outcome = send(session, provider, values)
    assert outcome.status == "prediction" and not outcome.cached
    assert outcome.prediction == predictor.return_value
    assert outcome.response_source == "llm"
    assert "0.600000" in outcome.message
    predictor.assert_called_once_with(reference, session.state.payload())
    assert len(predictor.call_args.args[1]) == 13


def test_cache_and_equivalent_education(runtime):
    """Reuse an unchanged canonical payload even with equivalent education codes."""
    _, session, provider, predictor, _, reference = runtime
    values = complete_values(reference.schema)
    values["education"] = "Bachelors"
    first = send(session, provider, values)
    second = send(session, provider, {"education-num": 13})
    third = send(session, provider, intent="prediction")
    assert not first.cached and second.cached and third.cached
    assert first.prediction == second.prediction == third.prediction
    predictor.assert_called_once()
    assert provider.generate.call_count == 6


def test_conflict_and_correction(runtime):
    """Invalidate cache on conflict and predict again only after confirmation."""
    _, session, provider, predictor, _, reference = runtime
    send(session, provider, complete_values(reference.schema))
    blocked = send(session, provider, {"age": 38})
    assert blocked.status == "clarification" and blocked.prediction is None
    predictor.assert_called_once()
    fixed = send(session, provider, {"age": 38})
    assert fixed.status == "prediction" and not fixed.cached
    assert predictor.call_count == 2 and predictor.call_args.args[1]["age"] == 38


@pytest.mark.parametrize("intent", ["greeting", "model_information", "reset", "out_of_scope",
                                     "unsupported_prediction", "consequential_decision",
                                     "prompt_manipulation", "uncertain"])
def test_blocked_intent_cannot_reuse_cache(runtime, intent):
    """Never expose a cached prediction for an unauthorized turn."""
    _, session, provider, predictor, _, reference = runtime
    send(session, provider, complete_values(reference.schema))
    original = session.state
    outcome = send(session, provider, intent=intent)
    assert outcome.status == "scope" and outcome.prediction is None and not outcome.cached
    assert session.state is original
    predictor.assert_called_once()


def test_reset_discards_cache(runtime):
    """Clear state and cache without calling the LLM for an explicit reset."""
    _, session, provider, predictor, _, reference = runtime
    values = complete_values(reference.schema)
    send(session, provider, values)
    outcome = session.submit("reset")
    assert outcome.status == "reset" and outcome.prediction is None
    assert not session.state.resolved and provider.generate.call_count == 2
    assert not send(session, provider, values).cached
    assert predictor.call_count == 2
    session.reset()
    assert not session.state.resolved
    assert not send(session, provider, values).cached
    assert predictor.call_count == 3


def test_cache_is_session_local(runtime):
    """Never reuse a result from another conversation even for identical inputs."""
    app, session, provider, predictor, _, reference = runtime
    values = complete_values(reference.schema)
    assert not send(session, provider, values).cached
    assert not send(app.new_session(provider), provider, values).cached
    assert predictor.call_count == 2


@pytest.mark.parametrize("issue", ["invalid", "declined", "ambiguous"])
def test_unresolved_issue_invalidates_cache(runtime, issue):
    """Prevent stale prediction use when an accepted turn introduces a blocker."""
    _, session, provider, predictor, _, reference = runtime
    values = complete_values(reference.schema)
    send(session, provider, values)
    data = {"original_value": "not sure"}
    if issue == "ambiguous":
        data["candidates"] = [35, 38]
    result = send(session, provider, **{issue: {"age": data}})
    assert result.status == "clarification" and result.prediction is None
    predictor.assert_called_once()
    fixed = send(session, provider, {"age": values["age"]})
    assert fixed.status == "prediction" and not fixed.cached
    assert predictor.call_count == 2


def test_provider_and_malformed_output_errors(runtime):
    """Keep state intact and never leak provider diagnostics or stale predictions."""
    _, session, provider, predictor, _, reference = runtime
    send(session, provider, complete_values(reference.schema))
    original = session.state
    provider.generate.side_effect = LLMProviderError("unavailable", "private diagnostic")
    outcome = session.submit("predict")
    assert outcome.status == "error" and outcome.prediction is None
    assert "private diagnostic" not in outcome.message
    provider.generate.side_effect = None
    provider.generate.return_value = "invalid JSON"
    assert session.submit("predict").status == "error"
    assert session.state is original
    predictor.assert_called_once()


def test_failed_replacement_prediction(runtime):
    """Clear the stale cache on a failed new prediction and allow a retry."""
    _, session, provider, predictor, _, reference = runtime
    send(session, provider, complete_values(reference.schema))
    predictor.side_effect = PredictionError("private diagnostic")
    message, raw = reply({"age": 38})
    provider.generate.return_value = raw
    outcome = session.submit("Correction: " + message)
    assert outcome.status == "error" and outcome.prediction is None
    assert "private diagnostic" not in outcome.message
    assert session.state.payload()["age"] == 38
    predictor.side_effect = None
    assert not send(session, provider, intent="prediction").cached
    assert predictor.call_count == 3


def test_startup_fails_closed(runtime, monkeypatch):
    """Propagate an unavailable reference error rather than constructing an app."""
    from src.inference.service import ReferenceLoadError
    monkeypatch.setattr(orchestrator, "load_reference", Mock(side_effect=ReferenceLoadError("missing")))
    with pytest.raises(ReferenceLoadError):
        orchestrator.Application()


def test_response_failure_preserves_prediction(runtime):
    """Return the valid model result with fallback text after generation fails."""
    _, session, provider, predictor, _, reference = runtime
    message, raw = reply(complete_values(reference.schema))
    provider.generate.side_effect = [raw, LLMProviderError("timeout", "private diagnostic")]
    result = session.submit(message)
    assert result.status == "prediction" and result.response_source == "fallback"
    assert result.prediction == predictor.return_value
    assert "private diagnostic" not in result.message
    assert send(session, provider, intent="prediction").cached
    predictor.assert_called_once()


def test_clarification_never_generates_prediction_response(runtime):
    """Use only extraction for incomplete profiles, not response generation."""
    _, session, provider, predictor, _, _ = runtime
    outcome = send(session, provider, {"age": 35})
    assert outcome.status == "clarification" and outcome.response_source is None
    assert provider.generate.call_count == 1
    predictor.assert_not_called()


def test_prediction_timing_distinguishes_actual_and_cached_inference(runtime):
    """Time the approved inference service only when the cache is not used."""
    from src.telemetry import measure_turn

    _, session, provider, predictor, _, reference = runtime
    with measure_turn() as incomplete:
        assert send(session, provider, {'age': 35}).status == 'clarification'
    assert not incomplete.snapshot().inference_calls
    values = complete_values(reference.schema)
    values['age'] = 35
    with measure_turn() as fresh:
        result = send(session, provider, values)
        assert result.status == 'prediction' and not result.cached
    call, = fresh.snapshot().inference_calls
    assert call.succeeded and call.seconds >= 0
    with measure_turn() as cached:
        assert send(session, provider, intent='prediction').cached
    assert not cached.snapshot().inference_calls
    predictor.assert_called_once()


def test_failed_inference_timing(runtime):
    """Retain timing of a failed prediction without returning an old result."""
    from src.telemetry import measure_turn

    _, session, provider, predictor, _, reference = runtime
    predictor.side_effect = PredictionError('private')
    with measure_turn() as turn:
        result = send(session, provider, complete_values(reference.schema))
    assert result.status == 'error' and result.prediction is None
    call, = turn.snapshot().inference_calls
    assert not call.succeeded and call.seconds >= 0


def test_transcript_combines_provider_and_inference_timing(runtime, fake_sdk):
    """Drive a real orchestrator and Ollama adapter through a timed application turn."""
    from threading import Lock
    from src.app.components import initial_messages, submit_message
    from src.app.session import AppSession
    from tests.test_llm_provider import make_provider, response

    app, _, _, predictor, _, reference = runtime
    _, client = fake_sdk
    provider = make_provider()
    session = AppSession(provider, app.new_session(provider), Lock())
    message, raw = reply(complete_values(reference.schema))

    def generate(**kwargs):
        """Return schema-matched synthetic responses with API timing fields."""
        properties = kwargs['format']['properties']
        content = (json.dumps({name: properties[name]['enum'][1]
                               for name in ('interpretation', 'context')})
                   if 'interpretation' in properties else raw)
        result = response(content)
        result.total_duration = 1_000_000_000
        return result

    client.chat.side_effect = generate
    try:
        messages = submit_message(session, initial_messages(), message)
        assert messages[-1].status == 'prediction'
        timing = messages[-1].timing
        assert len(timing.provider_calls) == 2
        assert all(call.succeeded and call.metrics.total_seconds == 1
                   for call in timing.provider_calls)
        assert len(timing.inference_calls) == 1
        assert timing.inference_calls[0].succeeded
        assert timing.seconds >= sum(call.seconds for call in timing.provider_calls)
        predictor.assert_called_once()
    finally:
        session.close()
