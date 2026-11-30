"""Connect isolated conversational sessions to the approved inference service."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from src.inference.schema import InputValidationError
from src.inference.service import (
    DEFAULT_REFERENCE, LoadedReference, PredictionError, PredictionResult,
    load_reference, predict,
)
from src.llm.clarification import next_clarification
from src.llm.conversation import ConversationSession, ConversationState
from src.llm.extraction_schema import ExtractionError, FeatureValue
from src.llm.extractor import FeatureExtractor
from src.llm.provider import LLMProvider, LLMProviderError
from src.llm.response_generator import ResponseGenerator, ResponseSource
from src.llm.safety import ScopeInterruption, is_reset_command
from src.telemetry import measure_inference


TurnStatus = Literal["prediction", "clarification", "scope", "reset", "error"]


@dataclass(frozen=True)
class TurnResult:
    """Expose the outcome of this turn, not an earlier conversational result."""

    status: TurnStatus
    message: str = field(default="", repr=False)
    prediction: PredictionResult | None = field(default=None, repr=False)
    cached: bool = False
    response_source: ResponseSource | None = None


class Application:
    """Own one verified reference for the lifetime of the application."""

    def __init__(self, reference_dir: Path = DEFAULT_REFERENCE) -> None:
        """Load the trusted release once; propagate ReferenceLoadError on startup."""
        self._reference = load_reference(reference_dir)

    def new_session(self, provider: LLMProvider) -> "ConversationOrchestrator":
        """Create independent state; the caller owns the provider's lifetime."""
        return ConversationOrchestrator(self._reference, provider)


class ConversationOrchestrator:
    """Coordinate one conversation and cache only its latest valid prediction.

    Calls are sequential; concurrent use of a session is not supported.
    The reference must remain fixed and read-only throughout the session.
    """

    def __init__(self, reference: LoadedReference, provider: LLMProvider) -> None:
        """Bind an already loaded reference and create an empty session."""
        self._reference = reference
        self._session = ConversationSession(
            FeatureExtractor(provider, reference.schema), reference.schema,
        )
        self._response_generator = ResponseGenerator(provider)
        self._cache_key: tuple[tuple[str, FeatureValue], ...] | None = None
        self._cached_prediction: PredictionResult | None = None

    @property
    def state(self) -> ConversationState:
        """Expose the current immutable state for application use."""
        return self._session.state

    def _clear_prediction(self) -> None:
        """Discard the cached payload and result together."""
        self._cache_key = None
        self._cached_prediction = None

    def reset(self) -> None:
        """Clear all active conversational and prediction state."""
        self._session.reset()
        self._clear_prediction()

    def _prediction_turn(self, result: PredictionResult, *, cached: bool = False) -> TurnResult:
        """Render a successful prediction, preserving provenance and fallback status."""
        response = self._response_generator.generate(result)
        return TurnResult("prediction", response.text, result, cached, response.source)

    def submit(self, message: str) -> TurnResult:
        """Process one authorized turn and return only its own result.

        Scope and extraction checks always run before accessing the cache.
        Expected provider and inference failures never return old predictions.
        """
        try:
            state = self._session.submit(message)
        except ScopeInterruption as exc:
            return TurnResult("scope", str(exc))
        except (LLMProviderError, ExtractionError):
            return TurnResult("error", "The message could not be processed. Please try again.")

        if is_reset_command(message):
            self._clear_prediction()
            return TurnResult("reset", "Profile cleared. Describe a new fictional or voluntary profile.")

        # Do not retain predictions after an accepted turn makes a profile incomplete.
        if not state.ready:
            self._clear_prediction()
            question = self._session.pending_question or next_clarification(state)
            return TurnResult("clarification", question.text if question else
                              "Please clarify the profile information before prediction.")

        try:
            # Reuse the canonical validator, including its education normalization.
            payload = state.payload()
            key = tuple((name, payload[name]) for name in self._reference.schema.required_features)
            if key == self._cache_key and self._cached_prediction is not None:
                return self._prediction_turn(self._cached_prediction, cached=True)

            # An old result must not survive a failed replacement prediction.
            self._clear_prediction()
            with measure_inference():
                result = predict(self._reference, payload)
        except InputValidationError:
            self._clear_prediction()
            return TurnResult("error", "The profile could not be validated. Please clarify the information.")
        except PredictionError:
            self._clear_prediction()
            return TurnResult("error", "The approved model could not produce a prediction. Please try again.")

        self._cache_key, self._cached_prediction = key, result
        return self._prediction_turn(result)
