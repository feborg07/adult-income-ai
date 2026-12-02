"""Offer optional structured entry after repeated unresolved chat answers."""
from dataclasses import dataclass

from src.llm.clarification import Clarification, contextual_followup
from src.llm.feature_catalog import explanation
from src.llm.greetings import is_greeting


RETRY_LIMIT = 3
GUIDED_OFFER = (
    "I'm having trouble confirming this detail. You can keep chatting with me, "
    "or switch to Guided form to finish your profile. I've already filled in "
    "the information we collected, so you won't need to start over."
)


@dataclass
class ChatFallback:
    """Track unsuccessful answers to one pending field, independently per session."""

    field: str | None = None
    attempts: int = 0

    @property
    def suggested(self) -> bool:
        """Return whether the active question has reached the retry limit."""
        return self.attempts >= RETRY_LIMIT

    def reset(self) -> None:
        """Forget previous retries on a new question or completed profile."""
        self.field = None
        self.attempts = 0

    def observe(self, before, after, status: str, message: str) -> bool:
        """Return true once per field when three answer attempts remain unresolved."""
        if (not isinstance(after, Clarification) or after.status == 'declined'
                or status in ('reset', 'review', 'prediction')):
            self.reset()
            return False
        if self.field != after.field:
            self.field = after.field
            self.attempts = 0
        if (not isinstance(before, Clarification) or before.field != after.field
                or before.status == 'declined' or status not in ('clarification', 'error')):
            return False
        # Informational interruptions are not unsuccessful answers.
        if (is_greeting(message) or explanation(message, before.field) is not None
                or contextual_followup(message, before) is not None):
            return False
        self.attempts += 1
        return self.attempts == RETRY_LIMIT
