"""Maintain isolated, deterministic profile state across conversational turns."""

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping, TYPE_CHECKING

from src.inference.schema import (
    InputSchema, InputValidationError, NUMBER_TO_EDUCATION, validate_input,
)
from src.llm.extraction_schema import ExtractionResult, FeatureValue
from src.llm.extractor import FeatureExtractor
from src.llm.safety import ScopeInterruption, check_message, enforce_profile_intent, is_reset_command

if TYPE_CHECKING:
    from src.llm.clarification import Clarification


@dataclass(frozen=True)
class ProfileIssue:
    """Represent a blocking issue without retaining the raw user message."""

    status: str
    candidates: tuple[FeatureValue, ...] = field(default=(), repr=False)


@dataclass(frozen=True)
class ConversationState:
    """Hold an immutable snapshot of one profile, with no persistent storage."""

    schema: InputSchema = field(repr=False)
    resolved: Mapping[str, FeatureValue] = field(default_factory=lambda: MappingProxyType({}), repr=False)
    evidence: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}), repr=False)
    issues: Mapping[str, ProfileIssue] = field(default_factory=lambda: MappingProxyType({}), repr=False)

    def __post_init__(self) -> None:
        """Copy maps so callers cannot mutate state through retained references."""
        for name in ("resolved", "evidence", "issues"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))

    @property
    def required_fields(self) -> tuple[str, ...]:
        """Return independent fields, representing education by its category."""
        return tuple(name for name in self.schema.required_features if name != "education-num")

    @property
    def missing(self) -> tuple[str, ...]:
        """Identify absent fields separately from explicitly blocking issues."""
        return tuple(name for name in self.required_fields
                     if name not in self.resolved and name not in self.issues)

    @property
    def resolved_count(self) -> int:
        """Count only usable independent inputs, excluding blocked prior values."""
        return sum(name in self.resolved and name not in self.issues
                   for name in self.required_fields)

    @property
    def ready(self) -> bool:
        """Permit inference only for a complete profile accepted by the ML validator."""
        try:
            self.payload()
        except InputValidationError:
            return False
        return True

    def payload(self) -> dict[str, FeatureValue]:
        """Return a fresh canonical raw payload or fail closed on unresolved input."""
        if self.issues:
            raise InputValidationError({name: "Clarification required." for name in self.issues})
        return validate_input(self.resolved, self.schema)

    def merge(self, result: ExtractionResult, *, confirmed_field: str | None = None) -> "ConversationState":
        """Merge a validated extraction; only a confirmed field may replace a conflicting fact.

        The caller supplies confirmation from application-controlled interaction,
        not from an LLM confidence flag. Unresolved issues override new facts.
        """
        enforce_profile_intent(result.intent)
        if confirmed_field is not None and confirmed_field not in self.required_fields:
            raise ValueError("Unknown confirmation field.")
        values, evidence, issues = dict(self.resolved), dict(self.evidence), dict(self.issues)
        incoming = {}
        incoming_evidence = {}
        for name, value in result.resolved.items():
            canonical, mapped = _canonical(name, value)
            # Prefer category evidence when both equivalent forms are supplied.
            if canonical not in incoming or name == canonical:
                incoming[canonical] = mapped
                incoming_evidence[canonical] = result.evidence[name]
        new_issues = {}
        for name, issue in result.issues.items():
            canonical = _field_name(name)
            candidates = tuple(dict.fromkeys(_canonical(name, v)[1] for v in issue.candidates))
            existing = new_issues.get(canonical)
            # Declining is never overridden by another status for the same input.
            if existing is None or issue.status == "declined":
                new_issues[canonical] = ProfileIssue(issue.status, candidates)
        for name, value in incoming.items():
            if name in new_issues:
                continue
            if name in values and values[name] != value and name != confirmed_field:
                issues[name] = ProfileIssue("conflicting", (values[name], value))
                continue
            values[name] = value
            evidence[name] = incoming_evidence[name]
            issues.pop(name, None)
        # A refused field discards previously accepted sensitive or personal data.
        for name, issue in new_issues.items():
            issues[name] = issue
            if issue.status == "declined":
                values.pop(name, None)
                evidence.pop(name, None)
        return ConversationState(self.schema, values, evidence, issues)


def _field_name(name: str) -> str:
    """Collapse the redundant education code to the independent category key."""
    return "education" if name == "education-num" else name


def _canonical(name: str, value: FeatureValue) -> tuple[str, FeatureValue]:
    """Convert education codes using the approved deterministic mapping."""
    if name == "education-num":
        return "education", NUMBER_TO_EDUCATION[value]
    return name, value


class ConversationSession:
    """Own one profile and its pending question; never invoke the classifier."""

    def __init__(self, extractor: FeatureExtractor, schema: InputSchema) -> None:
        """Initialize an empty session with an explicitly supplied extractor."""
        self._extractor = extractor
        self._schema = schema
        self._state = ConversationState(schema)
        self._pending = None

    @property
    def state(self) -> ConversationState:
        """Expose the current immutable snapshot."""
        return self._state

    @property
    def pending_question(self) -> "Clarification | None":
        """Return the most recently generated clarification, if any."""
        return self._pending

    def submit(self, message: str) -> ConversationState:
        """Process an allowed turn atomically; non-profile turns raise ScopeInterruption.

        Callers must not invoke inference using a previous snapshot after interruption.
        """
        from src.llm.clarification import next_clarification

        check_message(message)
        # A reset must be an explicit command, not an LLM-selected action.
        if is_reset_command(message):
            self.reset()
            return self._state
        pending = self._pending
        context = pending.field if pending and pending.status != "declined" else None
        result = self._extractor.extract(message, pending_field=context)
        # Stop non-profile turns before merging or returning an inference-ready state.
        enforce_profile_intent(result.intent)
        if (
            result.intent == "provide_information" and not result.resolved
            and not result.issues and self._state.ready
        ):
            raise ScopeInterruption("uncertain")
        confirmed = None
        # A direct answer to an unresolved-field question may select a new
        # explicit value. Never treat unrelated multi-field replies as confirmation.
        supplied = {_field_name(name) for name in result.resolved}
        if pending and pending.status in ("conflicting", "ambiguous", "invalid"):
            if supplied == {pending.field} and not result.issues:
                confirmed = pending.field
        # A deliberate, single-field correction command is also confirmation.
        if message.lstrip().casefold().startswith("correction:") and len(supplied) == 1 and not result.issues:
            confirmed = next(iter(supplied))
        updated = self._state.merge(result, confirmed_field=confirmed)
        question = next_clarification(updated)
        self._state, self._pending = updated, question
        return updated

    def reset(self) -> None:
        """Discard the active profile and all pending context."""
        self._state = ConversationState(self._schema)
        self._pending = None
