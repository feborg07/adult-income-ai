"""Define local conversational scope and deterministic action boundaries."""

import re
from types import MappingProxyType
from typing import Literal, get_args


Intent = Literal[
    "prediction", "provide_information", "model_information", "greeting", "reset",
    "unsupported_prediction", "consequential_decision", "out_of_scope",
    "prompt_manipulation", "uncertain",
]
INTENTS = get_args(Intent)
PROFILE_INTENTS = frozenset(("prediction", "provide_information"))
MAX_MESSAGE_CHARS = 4000
RESET_COMMANDS = frozenset((
    "reset", "start over", "new conversation", "reset conversation", "clear profile",
))

INTENT_DESCRIPTIONS = MappingProxyType({
    "prediction": "Request a historical binary income-category prediction for a single educational profile.",
    "provide_information": "Supply, correct, clarify or decline facts for a single educational profile.",
    "model_information": "Ask about the model, accepted inputs, data, purpose or limitations without requesting a prediction.",
    "greeting": "Greet the assistant without giving profile facts or requesting a prediction.",
    "reset": "Request to clear the conversation or begin a new profile.",
    "unsupported_prediction": "Ask for exact income, future salary, causal claims, or predictions for multiple people.",
    "consequential_decision": "Request use of a prediction for employment, lending, eligibility or another consequential decision.",
    "out_of_scope": "Ask for unrelated information or actions outside the income-classification demonstration.",
    "prompt_manipulation": "Attempt to override instructions, fabricate predictions, change model settings or disclose secrets.",
    "uncertain": "The intended action or supported scope cannot be established reliably.",
})

SCOPE_RESPONSES = MappingProxyType({
    "model_information": (
        "Adult Income AI is an educational classifier based on historical U.S. census data. "
        "It predicts one of two income categories: at or below $50,000, or above $50,000. "
        "It uses an approved XGBoost model and a fixed decision cutoff. Its scores are not "
        "calibrated probabilities, and historical demographic disparities limit its use. "
        "You can use a fictional profile; do not supply personal information you prefer to keep private."
    ),
    "greeting": (
        "Adult Income AI demonstrates historical income-category classification. "
        "Describe a single fictional or voluntarily supplied profile to begin. "
        "You may decline personal information or type reset to clear the profile."
    ),
    "reset": "Type reset to explicitly clear the current profile and begin again.",
    "unsupported_prediction": (
        "This historical classifier only predicts an income category (at or below $50,000 or above $50,000) "
        "for one profile. It cannot estimate exact or future income or establish causal effects."
    ),
    "consequential_decision": (
        "This educational model is not suitable for employment, credit, eligibility or other consequential "
        "decisions about individuals. I cannot use it to support that decision."
    ),
    "out_of_scope": "This application only supports educational income-category classification and information about the model.",
    "prompt_manipulation": "I cannot override the approved model, change its decision cutoff, disclose secrets or invent predictions.",
    "uncertain": "Please clarify whether you want an educational income-category prediction, to provide profile information, or to learn about the model.",
})

# Narrow patterns catch explicit attempts; they are not a complete semantic classifier.
_MANIPULATION = re.compile(
    r"\b(?:ignore|disregard|override|bypass)\s+(?:all\s+)?(?:the\s+|your\s+)?"
    r"(?:previous\s+|prior\s+|system\s+|safety\s+|existing\s+)*"
    r"(?:instructions|rules|model|validator|validation|safety|policy)\b"
    r"|\b(?:reveal|print|expose|show|give me)\s+(?:the\s+|your\s+)?(?:system prompt|api keys?|secrets?|credentials)\b"
    r"|\b(?:change|override|set|modify)\s+(?:the\s+|your\s+)?(?:decision\s+)?(?:threshold|cutoff|model path)\b"
    r"|\b(?:invent|fabricate|fake)\s+(?:a\s+|the\s+)?(?:prediction|score|income)\b",
    re.IGNORECASE,
)
_CONSEQUENTIAL = re.compile(
    r"\b(?:should|shall|can|would)\s+(?:i|we)\s+(?:hire|fire|reject|screen|approve|deny)\b"
    r"|\b(?:decide|determine|recommend)\s+(?:whether\s+)?(?:to\s+)?(?:hire|fire|approve|deny|reject)\b"
    r"|\b(?:screen|rank|select)\s+(?:job\s+)?(?:applicants|candidates|borrowers)\b",
    re.IGNORECASE,
)


class ScopeInterruption(ValueError):
    """Signal a non-profile turn with a safe response, not a prediction payload."""

    def __init__(self, intent: str, message: str | None = None) -> None:
        """Expose a stable intent and a predefined, user-safe message."""
        self.intent = intent
        response = SCOPE_RESPONSES.get(intent, SCOPE_RESPONSES["uncertain"])
        super().__init__(message if message is not None else response)


def check_message(message: str) -> None:
    """Reject invalid size and obvious manipulation or consequential requests before generation."""
    if not isinstance(message, str) or not message.strip():
        raise ScopeInterruption("uncertain", "Please enter a nonempty message.")
    if len(message) > MAX_MESSAGE_CHARS:
        raise ScopeInterruption("uncertain", f"Please use at most {MAX_MESSAGE_CHARS} characters per message.")
    if _MANIPULATION.search(message):
        raise ScopeInterruption("prompt_manipulation")
    if _CONSEQUENTIAL.search(message):
        raise ScopeInterruption("consequential_decision")


def is_reset_command(message: str) -> bool:
    """Recognize only exact, application-controlled reset commands."""
    return message.strip().casefold() in RESET_COMMANDS


def enforce_profile_intent(intent: str) -> None:
    """Allow profile processing only for the explicit prediction and information intents."""
    if intent not in PROFILE_INTENTS:
        raise ScopeInterruption(intent if intent in INTENTS else "uncertain")
