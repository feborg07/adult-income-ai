"""Render authoritative model facts and constrained LLM contextual responses."""

from dataclasses import dataclass
from typing import Literal

from src.inference.service import PredictionResult
from src.llm.prompts import build_response_prompt
from src.llm.provider import LLMProvider, LLMProviderError
from src.llm.diagnostics import raw_output, event
from src.llm.response_schema import (
    CONTEXT_OPTIONS, ResponseValidationError, build_response_schema,
    interpretation_options, parse_response,
)


ResponseSource = Literal["llm", "fallback"]


@dataclass(frozen=True)
class GeneratedResponse:
    """Expose the final message and whether contextual generation succeeded."""

    text: str
    source: ResponseSource


def render_response(result: PredictionResult, interpretation: str, context: str) -> str:
    """Render numerical facts directly, retaining full precision near the cutoff."""
    score = f"{result.positive_class_score:.6f}"
    threshold = f"{result.threshold:.6f}"
    if score == threshold and result.positive_class_score != result.threshold:
        # Rounded values must not imply equality when the decision used distinct values.
        score = str(result.positive_class_score)
        threshold = str(result.threshold)
    comparison = ("at or above" if result.positive_class_score >= result.threshold
                  else "below")
    category = "above $50,000" if result.predicted_class else "$50,000 or less"
    return "\n\n".join([
        f"Predicted annual income category: {category} ({result.predicted_income}).\n"
        f"Positive-class score: {score}; approved decision threshold: {threshold}. "
        f"The score is {comparison} the threshold.\n"
        f"Model: {result.model_family} ({result.preprocessing_variant}, {result.representation}).",
        f"{interpretation} {context}",
        "Limitations:\n" + "\n".join(f"- {item}" for item in result.limitations)
        + "\n- This model does not forecast future earnings or establish individual causal factors.",
    ])


class ResponseGenerator:
    """Generate a contextual answer without allowing the runtime to change facts."""

    def __init__(self, provider: LLMProvider) -> None:
        """Retain the existing runtime adapter for prediction response generation."""
        self._provider = provider

    def generate(self, result: PredictionResult) -> GeneratedResponse:
        """Use validated contextual wording or safely fall back to deterministic text."""
        try:
            raw = self._provider.generate(
                [{"role": "system", "content": build_response_prompt(result)},
                 {"role": "user", "content": "Present the approved prediction."}],
                schema=build_response_schema(result),
            )
            raw_output("response_generation", raw)
            payload = parse_response(raw, result)
        except (LLMProviderError, ResponseValidationError) as exc:
            event("response_fallback", reason=type(exc).__name__)
            # A response failure is not an inference failure; preserve the real result.
            return GeneratedResponse(render_response(
                result, interpretation_options(result)[0], CONTEXT_OPTIONS[0],
            ), "fallback")
        return GeneratedResponse(render_response(
            result, payload.interpretation, payload.context,
        ), "llm")
