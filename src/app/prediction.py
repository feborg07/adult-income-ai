"""Render only the current authoritative prediction, never an earlier turn."""
from math import isfinite
from typing import Any, Optional


def current_prediction(result: Any, last_message: Any) -> Optional[Any]:
    """Return a current prediction only for an acknowledged prediction turn."""
    if (result is None or last_message is None or
            last_message.role != 'assistant' or
            last_message.status != 'prediction' or result.status != 'prediction'):
        return None
    return result.prediction


def format_scores(score: float, threshold: float) -> tuple:
    """Avoid rounding distinct values to an apparently identical cutoff."""
    if not all(isfinite(value) and 0 <= value <= 1
               for value in (score, threshold)):
        raise ValueError('Invalid prediction score or threshold.')
    values = (f'{score:.6f}', f'{threshold:.6f}')
    if score != threshold and values[0] == values[1]:
        return repr(score), repr(threshold)
    return values


def render_prediction(st: Any, result: Any, last_message: Any) -> None:
    """Display structured model facts and limitations without reclassification."""
    st.subheader('Current prediction')
    prediction = current_prediction(result, last_message)
    if prediction is None:
        st.info('No prediction for the current turn.')
        return
    score, threshold = format_scores(prediction.positive_class_score,
                                     prediction.threshold)
    st.metric('Predicted income category', prediction.predicted_income)
    left, right = st.columns(2)
    left.metric('Positive-class score (>50K)', score)
    right.metric('Decision threshold', threshold)
    st.caption('The score is not established as a calibrated probability.')
    st.text(f'Model: {prediction.model_family} | '
            f'{prediction.preprocessing_variant} | {prediction.representation}')
    if result.cached:
        st.caption('Prediction reused for an identical validated profile.')
    if result.response_source == 'fallback':
        st.caption('Explanation: deterministic fallback.')
    with st.expander('Model limitations and provenance'):
        for limitation in prediction.limitations:
            st.text(limitation)
        st.text(f'Model SHA-256: {prediction.model_sha256}')
        st.text(f'Approval SHA-256: {prediction.approval_sha256}')
