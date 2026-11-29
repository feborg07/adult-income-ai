"""Verify the prediction panel using deterministic structured results."""
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.app.components import ChatMessage
from src.app.prediction import current_prediction, format_scores, render_prediction


@pytest.fixture
def turn():
    """Provide synthetic structured facts, not a live model prediction."""
    prediction = SimpleNamespace(
        predicted_income='>50K', positive_class_score=0.4,
        threshold=0.3635956048965454, model_family='xgboost',
        preprocessing_variant='baseline', representation='no_fnlwgt',
        limitations=('Educational only.',), model_sha256='test-model',
        approval_sha256='test-approval',
    )
    return SimpleNamespace(status='prediction', prediction=prediction,
                           cached=True, response_source='fallback')


def test_authoritative_prediction(turn):
    """Use the original result object without deriving a new classification."""
    assert current_prediction(turn, ChatMessage('assistant', 'reply', 'prediction')) is turn.prediction


@pytest.mark.parametrize('status', ['clarification', 'scope', 'reset', 'error'])
def test_non_prediction_turn_hides_result(turn, status):
    """Hide predictions even if an unexpected result retains old data."""
    turn.status = status
    assert current_prediction(turn, ChatMessage('assistant', 'reply', 'prediction')) is None


@pytest.mark.parametrize('status', ['clarification', 'scope', 'reset', 'error', None])
def test_transcript_blocks_stale_result(turn, status):
    """Hide earlier results when the last displayed turn is not a prediction."""
    assert current_prediction(turn, ChatMessage('assistant', 'reply', status)) is None


def test_missing_result(turn):
    """Handle startup, missing transcript and missing prediction without fabrication."""
    message = ChatMessage('assistant', 'reply', 'prediction')
    assert current_prediction(None, message) is None
    assert current_prediction(turn, None) is None
    turn.prediction = None
    assert current_prediction(turn, message) is None


def test_rounding_near_threshold():
    """Preserve the visible distinction for nearly equal values."""
    score, threshold = format_scores(0.36359561, 0.36359560)
    assert float(score) > float(threshold)
    assert format_scores(0.4, 0.36) == ('0.400000', '0.360000')


@pytest.mark.parametrize('score', [float('nan'), float('inf'), -0.1, 1.1])
def test_invalid_score(score):
    """Reject nonfinite or out-of-range display values."""
    with pytest.raises(ValueError):
        format_scores(score, 0.36)


def test_panel_renders_structured_facts(turn):
    """Display authoritative category, score, cutoff and fallback provenance."""
    ui = MagicMock()
    left, right = MagicMock(), MagicMock()
    ui.columns.return_value = (left, right)
    render_prediction(ui, turn, ChatMessage('assistant', 'reply', 'prediction'))
    ui.metric.assert_called_once_with('Predicted income category', '>50K')
    left.metric.assert_called_once_with('Positive-class score (>50K)', '0.400000')
    right.metric.assert_called_once_with('Decision threshold', '0.363596')
    ui.caption.assert_any_call('Explanation: deterministic fallback.')
    ui.caption.assert_any_call('Prediction reused for an identical validated profile.')
    ui.text.assert_any_call('Educational only.')


def test_panel_empty(turn):
    """Do not render numeric metrics for an error turn."""
    ui = MagicMock()
    render_prediction(ui, turn, ChatMessage('assistant', 'error', 'error'))
    ui.metric.assert_not_called()
    ui.columns.assert_not_called()
    ui.info.assert_called_once_with('No prediction for the current turn.')
