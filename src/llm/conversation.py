"""Maintain isolated, deterministic profile state across conversational turns."""

import json
import re
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Mapping, TYPE_CHECKING

from src.inference.schema import (
    InputSchema, InputValidationError, NUMBER_TO_EDUCATION, validate_input,
)
from src.llm.extraction_schema import ExtractionIssue, ExtractionResult, FeatureValue, parse_extraction
from src.llm.extractor import FeatureExtractor
from src.llm.precision_validation import semantic_reason
from src.llm.diagnostics import event, extraction_result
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
    provenance: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}), repr=False, compare=False)

    def __post_init__(self) -> None:
        """Copy maps so callers cannot mutate state through retained references."""
        for name in ("resolved", "evidence", "issues", "provenance"):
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
        incoming_provenance = {}
        provenance = dict(self.provenance)
        for name, value in result.resolved.items():
            canonical, mapped = _canonical(name, value)
            # Prefer category evidence when both equivalent forms are supplied.
            if canonical not in incoming or name == canonical:
                incoming[canonical] = mapped
                incoming_evidence[canonical] = result.evidence[name]
                incoming_provenance[canonical] = result.provenance.get(name, "canonical_parser")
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
            provenance[name] = incoming_provenance[name]
            issues.pop(name, None)
        # A refused field discards previously accepted sensitive or personal data.
        for name, issue in new_issues.items():
            issues[name] = issue
            if issue.status == "declined":
                values.pop(name, None)
                evidence.pop(name, None)
                provenance.pop(name, None)
        return ConversationState(self.schema, values, evidence, issues, provenance)


def _field_name(name: str) -> str:
    """Collapse the redundant education code to the independent category key."""
    return "education" if name == "education-num" else name


def _canonical(name: str, value: FeatureValue) -> tuple[str, FeatureValue]:
    """Convert education codes using the approved deterministic mapping."""
    if name == "education-num":
        return "education", NUMBER_TO_EDUCATION[value]
    return name, value


_PUBLIC_SCHOOL = re.compile(
    r"(?:(?:i work|i teach|i am employed|i'm employed)\s+)?"
    r"(?:(?:for|at|in|by)\s+)?(?:a |the )?public school[.!]?", re.I,
)
_GOVERNMENT_EMPLOYERS = ("Local-gov", "State-gov", "Federal-gov", "Private")


def _contextual_option(message: str, state: ConversationState,
                       pending: "Clarification | None") -> ExtractionResult | None:
    """Bind a number exclusively to the menu actually shown to the user."""
    text = message.strip()
    if not pending or not pending.options or not re.fullmatch(r"(?:option\s+)?[0-9]{1,9}[.)]?", text, re.I):
        return None
    index = int(re.search(r"[0-9]+", text).group())
    value = pending.options[index - 1][0] if 1 <= index <= len(pending.options) else None
    payload = {"intent": "provide_information", "resolved": {}, "evidence": {}}
    if value is not None:
        # The displayed menu supplies explicit category evidence, including sensitive fields.
        # This trusted UI path is distinct from parsing untrusted LLM output.
        spec = state.schema.feature(pending.field)
        if value not in spec.categories or (value == "Unknown" and not (
                pending.field == "native-country" and spec.allows_unknown)):
            return None
        return ExtractionResult(
            MappingProxyType({pending.field: value}), MappingProxyType({pending.field: text}),
            MappingProxyType({}), tuple(n for n in state.required_fields if n != pending.field),
            "provide_information", MappingProxyType({pending.field: "user_option"}),
        )
    elif 1 <= index <= len(pending.options) and pending.field in ("race", "sex"):
        payload["declined"] = {pending.field: {"original_value": text}}
    else:
        payload["invalid"] = {pending.field: {"original_value": text}}
    result = parse_extraction(json.dumps(payload), state.schema, message)
    return replace(result, provenance=MappingProxyType({name: "user_option" for name in result.resolved}))


def _contextual_employment(message: str, state: ConversationState,
                           pending: "Clarification | None") -> ExtractionResult | None:
    """Resolve narrow employer replies or ask which employer actually pays the user."""
    if pending is None or pending.field != "workclass" or pending.status == "declined":
        return None
    schema = state.schema
    domain = schema.feature("workclass").categories
    text = message.strip()
    payload = {"intent": "provide_information", "resolved": {}, "evidence": {}}
    if _PUBLIC_SCHOOL.fullmatch(text) and set(_GOVERNMENT_EMPLOYERS) <= set(domain):
        # A public school does not establish the level of government or direct employment.
        payload["ambiguous"] = {"workclass": {"original_value": text,
                                                 "candidates": list(_GOVERNMENT_EMPLOYERS)}}
    else:
        reply = re.sub(r"[.!]+$", "", text).casefold()
        choices = {"local government": "Local-gov", "city government": "Local-gov",
                   "municipal government": "Local-gov", "state government": "State-gov",
                   "federal government": "Federal-gov", "national government": "Federal-gov",
                   "private company": "Private", "private sector": "Private"}
        # Single-word government levels are meaningful only after this specific clarification.
        issue = state.issues.get("workclass")
        if issue is not None and issue.status == "ambiguous" and set(issue.candidates) == set(_GOVERNMENT_EMPLOYERS):
            choices.update({"local": "Local-gov", "city": "Local-gov", "state": "State-gov",
                            "federal": "Federal-gov", "national": "Federal-gov", "private": "Private"})
        value = choices.get(reply)
        if value not in domain or semantic_reason("workclass", value, text, message):
            return None
        payload["resolved"]["workclass"] = value
        payload["evidence"]["workclass"] = text
    result = parse_extraction(json.dumps(payload), schema, message)
    return replace(result, provenance=MappingProxyType({
        name: "deterministic_context" for name in result.resolved}))


def _contextual_unknown(message: str, state: ConversationState,
                        pending: "Clarification | None") -> ExtractionResult | None:
    """Honor an explicit Unknown reply only for a field whose fitted domain permits it."""
    if (not pending or pending.status == "declined" or pending.field == "native-country"
            or not state.schema.feature(pending.field).allows_unknown
            or message.strip().rstrip(".!").casefold() not in ("unknown", "use unknown")):
        return None
    text = message.strip()
    return ExtractionResult(
        MappingProxyType({pending.field: "Unknown"}), MappingProxyType({pending.field: text}),
        MappingProxyType({}), tuple(n for n in state.required_fields if n != pending.field),
        "provide_information", MappingProxyType({pending.field: "deterministic_context"}),
    )


def _contextual_numeric(message: str, state: ConversationState,
                        pending: "Clarification | None") -> ExtractionResult | None:
    """Block a literal out-of-range answer before provider calls; never clip the amount."""
    if not pending or pending.status == "declined":
        return None
    from src.llm.domain_guidance import numeric_reply
    spec = state.schema.feature(pending.field)
    value = numeric_reply(message, spec)
    if value is None or spec.minimum <= value <= spec.maximum:
        return None
    # Keep an explicit blocking issue; never clip an out-of-range amount.
    payload = {"intent": "provide_information", "resolved": {}, "evidence": {},
               "invalid": {pending.field: {"original_value": message.strip()}}}
    return parse_extraction(json.dumps(payload), state.schema, message)


def _contextual_country(message: str, state: ConversationState,
                        pending: "Clarification | None") -> ExtractionResult | None:
    """Resolve exact supported country replies without asking the provider to guess."""
    if not pending or pending.field != "native-country" or pending.status == "declined":
        return None
    from src.llm.domain_guidance import country_reply
    spec = state.schema.feature("native-country")
    value, _ = country_reply(message, spec)
    if value is None:
        return None
    return ExtractionResult(
        MappingProxyType({"native-country": value}),
        MappingProxyType({"native-country": message.strip()}), MappingProxyType({}),
        tuple(n for n in state.required_fields if n != "native-country"),
        "provide_information", MappingProxyType({"native-country": "deterministic_context"}),
    )


def _provisional_country(message: str, schema: InputSchema, state: ConversationState,
                         result: ExtractionResult) -> ExtractionResult:
    """Recover a trailing country in an initial short profile list for mandatory review only."""
    if state.resolved or state.issues or "native-country" not in schema.required_features:
        return result
    if "native-country" in result.resolved or "native-country" in result.issues:
        return result
    if result.intent not in ("prediction", "provide_information") or not {"age", "occupation"} <= set(result.resolved):
        return result
    # Match the welcome's short-list format, not a country mentioned in free-form prose.
    parts = [part.strip() for part in message.split(",")]
    if (len(parts) < 4 or len(parts) > 8 or not re.fullmatch(r"[0-9]{1,3}", parts[0])
            or re.search(r"[?;\n]|\b(?:live|living|resid\w*|citizen\w*|nationality|not|maybe|or|"
                         r"if|from|born|birth|country|origin|moved|travel\w*|another|someone|he|she|they)\b", message, re.I)):
        return result
    if int(parts[0]) != result.resolved["age"]:
        return result
    quote = parts[-1].rstrip(".!").strip()
    domain = schema.feature("native-country").categories
    if any(part.casefold() in {v.replace("-", " ").casefold() for v in domain}
           for part in parts[1:-1]):
        return result
    country = next((v for v in domain if v not in ("Unknown", "South") and
                    v.replace("-", " ").casefold() == quote.casefold()), None)
    if country is None or semantic_reason("native-country", country, quote, message):
        return result
    verified = parse_extraction(json.dumps({"intent": result.intent,
                                          "resolved": {"native-country": country},
                                          "evidence": {"native-country": quote}}), schema, message)
    event("provisional_country", field="native-country", reason="initial_profile_list")
    return replace(result, resolved=MappingProxyType({**result.resolved, **verified.resolved}),
                   evidence=MappingProxyType({**result.evidence, **verified.evidence}),
                   missing=tuple(k for k in result.missing if k != "native-country"),
                   provenance=MappingProxyType({**result.provenance,
                                                "native-country": "provisional_profile_list"}))


class ConversationSession:
    """Own one profile and its pending question; never invoke the classifier."""

    def __init__(self, extractor: FeatureExtractor, schema: InputSchema, *,
                 context_first: bool = False) -> None:
        """Initialize an empty session with an explicitly supplied extractor."""
        self._extractor = extractor
        self._schema = schema
        self._context_first = context_first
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

    def offer_answer_options(self):
        """Persist the displayed follow-up menu as trusted session context."""
        from src.llm.clarification import with_answer_options
        if self._pending is not None and self._context_first:
            self._pending = with_answer_options(self._pending, self._state)
        return self._pending

    def offer_unsupported_country(self, country: str) -> "Clarification | None":
        """Offer an explicit unknown-country choice without accepting or changing data."""
        if self._pending is None or self._pending.field != "native-country":
            return None
        spec = self._schema.feature("native-country")
        text = (f"I understand that you mean {country}. This country is not in the "
                "historical model's supported country categories. ")
        if spec.allows_unknown:
            text += ("I can use Unknown (country not represented) for this prediction, "
                     "but only if you choose it.\n\n1. Use Unknown\n2. Enter a different country")
            options = (("Unknown", "Use Unknown"), (None, "Enter a different country"))
        else:
            text += "Please choose a supported country for a fictional profile, or stop."
            options = ()
        self._pending = replace(self._pending, text=text, options=options)
        return self._pending

    def reask_country(self) -> "Clarification | None":
        """Withdraw the numbered fallback when the user chooses a different country."""
        if self._pending is not None and self._pending.field == "native-country":
            from src.llm.clarification import QUESTIONS
            self._pending = replace(self._pending, text=QUESTIONS["native-country"], options=())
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
        result = ((_contextual_option(message, self._state, pending)
                   or _contextual_employment(message, self._state, pending)
                   or _contextual_country(message, self._state, pending)
                   or _contextual_unknown(message, self._state, pending)
                   or _contextual_numeric(message, self._state, pending))
                  if self._context_first else None)
        if result is not None:
            event("intent", intent=result.intent, source="deterministic_context")
            extraction_result(result)
        else:
            result = self._extractor.extract(message, pending_field=context)
        if self._context_first and pending is None:
            result = _provisional_country(message, self._schema, self._state, result)
            if result.provenance.get("native-country") == "provisional_profile_list":
                extraction_result(result)
        # Stop non-profile turns before merging or returning an inference-ready state.
        enforce_profile_intent(result.intent)
        # A previously accepted financial amount cannot survive explicit retraction.
        retracted = {name: ExtractionIssue("invalid", message)
                     for name in ("capital-gain", "capital-loss")
                     if name in self._state.resolved and name not in result.issues
                     and semantic_reason(name, None, "", message) == "unknown_financial_value"}
        if retracted:
            result = replace(result, issues=MappingProxyType({**result.issues, **retracted}),
                             resolved=MappingProxyType({k: v for k, v in result.resolved.items()
                                                        if k not in retracted}),
                             evidence=MappingProxyType({k: v for k, v in result.evidence.items()
                                                        if k not in retracted}),
                             missing=tuple(k for k in result.missing if k not in retracted),
                             provenance=MappingProxyType({k: v for k, v in result.provenance.items()
                                                          if k not in retracted}))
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
        question = next_clarification(updated, chat_order=self._context_first)
        self._state, self._pending = updated, question
        if (self._context_first and pending and question and pending.field == question.field
                and question.status != "declined"):
            self.offer_answer_options()
        return updated

    def prepare_structured_review(self, values: Mapping[str, object]) -> ConversationState:
        """Replace the draft with explicitly supplied, complete validated form values."""
        if not isinstance(values, Mapping) or set(values) != set(self._state.required_fields):
            raise InputValidationError({"__input__": "Supply all independent profile fields."})
        normalized = validate_input(values, self._schema)
        reviewed = {name: normalized[name] for name in self._state.required_fields}
        self._state = ConversationState(
            self._schema, reviewed, {name: str(value) for name, value in reviewed.items()},
            {}, {name: "user_form" for name in reviewed},
        )
        self._pending = None
        return self._state

    def confirm_review(self, values: Mapping[str, object]) -> ConversationState:
        """Atomically validate a complete user-reviewed profile without an LLM call."""
        if not self._state.ready:
            raise InputValidationError({"__input__": "Resolve outstanding profile issues first."})
        if not isinstance(values, Mapping) or set(values) != set(self._state.required_fields):
            raise InputValidationError({"__input__": "Review all independent profile fields."})
        normalized = validate_input(values, self._schema)
        reviewed = {name: normalized[name] for name in self._state.required_fields}
        evidence = dict(self._state.evidence)
        provenance = dict(self._state.provenance)
        # Structured edits are explicit user declarations, not LLM evidence.
        for name, value in reviewed.items():
            if self._state.resolved.get(name) != value:
                evidence[name] = str(value)
                provenance[name] = "user_review"
        self._state = ConversationState(self._schema, reviewed, evidence, {}, provenance)
        self._pending = None
        return self._state

    def reset(self) -> None:
        """Discard the active profile and all pending context."""
        self._state = ConversationState(self._schema)
        self._pending = None
