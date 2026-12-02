"""Connect isolated conversational sessions to the approved inference service."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Mapping
from uuid import uuid4

from src.inference.schema import InputValidationError
from src.inference.service import (
    DEFAULT_REFERENCE, LoadedReference, PredictionError, PredictionResult,
    load_reference, predict,
)
from src.llm.clarification import (
    next_clarification, conversational_question, is_numeric_range, retry_question, contextual_followup,
)
from src.llm.conversation import ConversationSession, ConversationState
from src.llm.extraction_schema import ExtractionError, FeatureValue
from src.llm.extractor import FeatureExtractor
from src.llm.provider import LLMProvider, LLMProviderError
from src.llm.response_generator import ResponseGenerator, ResponseSource, render_response
from src.llm.response_schema import CONTEXT_OPTIONS, interpretation_options
from src.llm.safety import ScopeInterruption, check_message, is_reset_command
from src.llm.feature_catalog import FEATURES, explanation, display_label
from src.llm.greetings import WELCOME, is_greeting
from src.llm.domain_guidance import country_reply
from src.llm.diagnostics import event
from src.telemetry import measure_inference


TurnStatus = Literal["prediction", "clarification", "review", "scope", "reset", "error"]


@dataclass(frozen=True)
class TurnResult:
    """Expose the outcome of this turn, not an earlier conversational result."""

    status: TurnStatus
    message: str = field(default="", repr=False)
    prediction: PredictionResult | None = field(default=None, repr=False)
    cached: bool = False
    response_source: ResponseSource | None = None


@dataclass(frozen=True)
class ProfileReview:
    """Bind a one-use confirmation token to an immutable ready profile."""

    token: str = field(repr=False)
    state: ConversationState = field(repr=False)


class Application:
    """Own one verified reference for the lifetime of the application."""

    def __init__(self, reference_dir: Path = DEFAULT_REFERENCE, *, legacy: bool = False,
                 require_review: bool = True) -> None:
        """Load the trusted release once; propagate ReferenceLoadError on startup."""
        self._reference = load_reference(reference_dir)
        self._legacy = legacy
        self._require_review = require_review

    def new_session(self, provider: LLMProvider) -> "ConversationOrchestrator":
        """Create independent state; the caller owns the provider's lifetime."""
        return ConversationOrchestrator(
            self._reference, provider, legacy=self._legacy, require_review=self._require_review,
        )


class ConversationOrchestrator:
    """Coordinate one conversation and cache only its latest valid prediction.

    Calls are sequential; concurrent use of a session is not supported.
    The reference must remain fixed and read-only throughout the session.
    """

    def __init__(self, reference: LoadedReference, provider: LLMProvider, *,
                 legacy: bool = False, require_review: bool = True) -> None:
        """Bind an already loaded reference and create an empty session."""
        self._reference = reference
        # Automatic inference is reserved for explicit offline/live diagnostic harnesses.
        self._require_review = require_review
        self._review: ProfileReview | None = None
        self._confirmed_state: ConversationState | None = None
        self._structured_review = False
        self._session = ConversationSession(
            FeatureExtractor(provider, reference.schema, legacy=legacy, context_first=require_review),
            reference.schema, context_first=require_review and not legacy,
        )
        self._response_generator = ResponseGenerator(provider)
        self._cache_key: tuple[tuple[str, FeatureValue], ...] | None = None
        self._cached_prediction: PredictionResult | None = None

    @property
    def state(self) -> ConversationState:
        """Expose the current immutable state for application use."""
        return self._session.state

    @property
    def pending_question(self):
        """Expose the trusted pending question for diagnostics."""
        return self._session.pending_question

    def _clear_prediction(self) -> None:
        """Discard the cached payload and result together."""
        self._cache_key = None
        self._cached_prediction = None

    @property
    def review(self) -> ProfileReview | None:
        """Return the active review snapshot; no token exists before an allowed ready turn."""
        return self._review

    def _invalidate_review(self) -> None:
        """Invalidate confirmation and any displayable cached prediction."""
        self._review = None
        self._confirmed_state = None
        self._structured_review = False
        self._clear_prediction()

    def _open_review(self) -> TurnResult:
        """Start a fresh review for the current complete, validated profile."""
        self._invalidate_review()
        self._review = ProfileReview(uuid4().hex, self.state)
        return TurnResult("review", "Thank you! Please review all profile details, correct anything "
                          "that is inaccurate, and confirm before I run the prediction.")

    def prepare_structured_review(self, values: Mapping[str, object]) -> TurnResult:
        """Open a new review from explicit form entries; never call the LLM or predictor."""
        if not self._require_review:
            return TurnResult("error", "Guided entry requires confirmation mode.")
        self._invalidate_review()
        try:
            self._session.prepare_structured_review(values)
        except InputValidationError:
            return TurnResult("error", "Please complete all required fields with valid values.")
        result = self._open_review()
        self._structured_review = True
        event("structured_review", source="user_form")
        return result

    def reopen_review(self) -> TurnResult:
        """Allow editing only an active review or the most recently confirmed profile."""
        if (not self._require_review or not self.state.ready or
                (self._review is None and self._confirmed_state is not self.state)):
            return TurnResult("error", "No confirmed profile is available to review.")
        structured = self._structured_review
        result = self._open_review()
        self._structured_review = structured
        return result

    def confirm_profile(self, token: str, values: Mapping[str, object]) -> TurnResult:
        """Validate a fresh explicit approval and consume it before invoking inference."""
        review = self._review
        if (not self._require_review or review is None or token != review.token
                or review.state is not self.state or not self.state.ready):
            return TurnResult("error", "This review is no longer current. Please review the latest profile.")
        try:
            state = self._session.confirm_review(values)
        except InputValidationError:
            return TurnResult("review", "Some profile values are invalid. Please check all fields and confirm again.")
        # Consume the token even if inference fails; a retry requires a fresh review.
        self._review = None
        self._confirmed_state = state
        result = self._predict_ready(completed=True)
        if result.status == "error":
            structured = self._structured_review
            self._open_review()
            self._structured_review = structured
        return result

    def reset(self) -> None:
        """Clear all active conversational and prediction state."""
        self._session.reset()
        self._invalidate_review()

    def _prediction_turn(self, result: PredictionResult, *, cached: bool = False,
                         completed: bool = False) -> TurnResult:
        """Render a successful prediction, preserving provenance and fallback status."""
        if self._structured_review:
            text = render_response(result, interpretation_options(result)[0], CONTEXT_OPTIONS[0])
            return TurnResult("prediction", "Thank you for confirming! Here is the prediction for "
                              "your reviewed profile.\n\n" + text, result, cached, "fallback")
        response = self._response_generator.generate(result)
        acknowledgment = ("Thank you for confirming! Here is the prediction for your reviewed profile."
                          if self._require_review else
                          "Thank you! I now have the information needed for the prediction.")
        text = acknowledgment + "\n\n" + response.text if completed else response.text
        return TurnResult("prediction", text, result, cached, response.source)

    def submit(self, message: str) -> TurnResult:
        """Process one authorized turn and return only its own result.

        Scope and extraction checks always run before accessing the cache.
        Expected provider and inference failures never return old predictions.
        """
        before = self.state
        had_review = self._review is not None or self._confirmed_state is before
        if self._require_review:
            # Even a refused or failed new chat turn invalidates the previous approval.
            self._invalidate_review()
        try:
            check_message(message)
            pending = self._session.pending_question
            if self._require_review and is_greeting(message):
                event("intent", intent="greeting", source="deterministic")
                if had_review and before.ready:
                    review_result = self._open_review()
                    return TurnResult("review", "Hi again!\n\n" + review_result.message)
                if pending is not None:
                    return TurnResult("clarification", "Hi again!\n\n" + pending.text)
                return TurnResult("scope", WELCOME)
            help_text = explanation(message, pending.field if pending else None)
            if help_text is not None:
                event("intent", intent="feature_explanation", source="deterministic")
                # A definition question must never change the profile or trigger inference.
                if pending is not None and pending.status != "declined":
                    help_text += "\n\n" + pending.text
                if self._require_review and had_review and before.ready:
                    # Rotate the token but keep the review available after informational help.
                    review_result = self._open_review()
                    return TurnResult("review", help_text + "\n\n" + review_result.message)
                return TurnResult("scope", help_text)
            if self._require_review and pending is not None:
                followup = contextual_followup(message, pending)
                if followup is not None:
                    event("clarification_retry", field=pending.field, reason="contextual_followup")
                    if pending.field == "relationship" and not pending.options and followup.startswith("No problem!"):
                        menu = self._session.offer_answer_options()
                        followup = "No problem! " + FEATURES[pending.field][1] + "\n\n" + menu.text
                    return TurnResult("clarification", followup)
            if (self._require_review and pending is not None and pending.field == "workclass"
                    and pending.options
                    and message.strip().rstrip(".)").lower() in {
                        str(len(pending.options)), f"option {len(pending.options)}",
                        "i'm not sure", "i am not sure", "not sure"}):
                event("clarification_retry", field="workclass", reason="employment_unsure")
                return TurnResult("clarification", "No problem! Are you an employee, self-employed, "
                                  "working without pay, or have you never worked?\n\n" + pending.text)
            if self._require_review and pending is not None and pending.status != "declined":
                spec = before.schema.feature(pending.field)
                if pending.field == "native-country":
                    value, country = country_reply(message, spec)
                    if value is None and country is not None:
                        question = self._session.offer_unsupported_country(country)
                        event("clarification_retry", field=pending.field, reason="unsupported_country")
                        return TurnResult("clarification", question.text)
                    if pending.options and message.strip().casefold() in ("2", "option 2", "2.", "2)"):
                        question = self._session.reask_country()
                        return TurnResult("clarification", question.text)
            # Preserve the active question rather than guessing a value from a range.
            if self._require_review and pending is not None and is_numeric_range(message, pending, before):
                event("clarification_retry", field=pending.field, reason="numeric_range")
                return TurnResult("clarification", retry_question(self._session.offer_answer_options(), before))
            try:
                state = self._session.submit(message)
            except ScopeInterruption as exc:
                # Ordinary misrouting keeps the question active; restricted intents stay blocked.
                if (self._require_review and exc.intent in ("uncertain", "out_of_scope", "greeting") and pending is not None
                        and pending.status != "declined"):
                    event("scope_interruption", intent=exc.intent)
                    event("clarification_retry", field=pending.field, reason="nonprofile_intent")
                    return TurnResult("clarification", retry_question(self._session.offer_answer_options(), before))
                if (self._require_review and exc.intent == "model_information" and pending is not None
                        and pending.status != "declined"):
                    event("scope_interruption", intent=exc.intent)
                    return TurnResult("scope", str(exc) + "\n\nWhen you're ready, we can continue.\n\n" + pending.text)
                raise
        except ScopeInterruption as exc:
            event("scope_interruption", intent=exc.intent)
            return TurnResult("scope", str(exc))
        except (LLMProviderError, ExtractionError) as exc:
            event("turn_failure", reason=type(exc).__name__)
            text = "The message could not be processed. Please try again."
            if self._require_review and self.pending_question is not None and self.pending_question.status != "declined":
                text += "\n\n" + self._session.offer_answer_options().text
            return TurnResult("error", text)

        if is_reset_command(message):
            self._clear_prediction()
            return TurnResult("reset", "Profile cleared. Describe a new fictional or voluntary profile.")

        # Do not retain predictions after an accepted turn makes a profile incomplete.
        if not state.ready:
            self._clear_prediction()
            question = self._session.pending_question or next_clarification(state, chat_order=self._require_review)
            if (self._require_review and pending is not None and question is not None and question.field == pending.field
                    and state == before and question.status != "declined"):
                event("clarification_retry", field=question.field, reason="no_progress")
                return TurnResult("clarification", retry_question(self._session.offer_answer_options(), state))
            text = (conversational_question(question, before, state) if question else
                    "Please clarify the profile information before prediction.")
            if (self._require_review and state.provenance.get("native-country") == "provisional_profile_list"
                    and "native-country" not in before.resolved and "native-country" not in state.issues):
                country = display_label("native-country", state.resolved["native-country"])
                text = (f"I've tentatively recorded {country} as your country of birth or origin. "
                        "You can correct it during the final review.\n\n" + text)
            return TurnResult("clarification", text)

        if self._require_review:
            return self._open_review()
        return self._predict_ready(completed=not before.ready)

    def _predict_ready(self, *, completed: bool) -> TurnResult:
        """Run canonical inference only after the active review has been confirmed."""
        state = self.state
        if self._require_review and self._confirmed_state is not state:
            return TurnResult("error", "Please confirm the current profile before prediction.")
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
        return self._prediction_turn(result, completed=completed)
