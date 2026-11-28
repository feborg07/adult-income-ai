"""Define a constrained interpretation contract for actual model predictions."""

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from src.inference.service import PredictionResult


class ResponseValidationError(ValueError):
    """Report invalid response generation without exposing provider content."""


class InterpretationPayload(BaseModel):
    """Accept only the two contextual sentences requested from the runtime."""

    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)
    interpretation: str
    context: str


def interpretation_options(result: PredictionResult) -> tuple[str, ...]:
    """Return approved contextual wording consistent with the actual classification."""
    category = "higher-income" if result.predicted_class == 1 else "lower-income"
    if result.positive_class_score == result.threshold:
        comparison = "meets"
    elif result.positive_class_score > result.threshold:
        comparison = "exceeds"
    else:
        comparison = "falls below"
    return (
        f"For the supplied profile, the classifier assigns the {category} category.",
        f"The historical income classifier places this profile in the {category} group.",
        f"The model score {comparison} the approved decision cutoff, "
        f"resulting in the {category} classification.",
    )


CONTEXT_OPTIONS = (
    "This is a binary classification rather than an estimate of an exact salary.",
    "The result describes a model classification based on historical data, not verified earnings.",
    "The prediction should be interpreted in the context of the historical dataset and its limitations.",
)


def build_response_schema(result: PredictionResult) -> dict[str, Any]:
    """Constrain the LLM to prediction-compatible contextual statements."""
    return {
        "type": "object",
        "properties": {
            "interpretation": {"type": "string", "enum": list(interpretation_options(result))},
            "context": {"type": "string", "enum": list(CONTEXT_OPTIONS)},
        },
        "required": ["interpretation", "context"],
        "additionalProperties": False,
    }


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate JSON keys before validating the generated envelope."""
    output = {}
    for key, value in pairs:
        if key in output:
            raise ResponseValidationError("Duplicate keys in response output.")
        output[key] = value
    return output


def parse_response(raw: str, result: PredictionResult) -> InterpretationPayload:
    """Validate strict JSON and exact membership in the approved sentence sets."""
    if not isinstance(raw, str) or not raw.strip() or len(raw) > 4096:
        raise ResponseValidationError("Invalid response output.")
    try:
        payload = InterpretationPayload.model_validate(json.loads(raw, object_pairs_hook=_unique_object))
    except (ValueError, ValidationError, RecursionError):
        raise ResponseValidationError("Invalid response output.") from None
    if (payload.interpretation not in interpretation_options(result)
            or payload.context not in CONTEXT_OPTIONS):
        raise ResponseValidationError("Response contains unsupported interpretation.")
    return payload
