"""Build and validate partial extraction contracts from the inference schema."""

import json
import re
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.inference.schema import EDUCATION_TO_NUMBER, FeatureSpec, InputSchema
from src.llm.safety import INTENTS, PROFILE_INTENTS, Intent


ISSUE_STATUSES = ("ambiguous", "invalid", "conflicting", "declined")
FeatureValue = int | str


class ExtractionError(ValueError):
    """Report a malformed or unsupported extraction without exposing user data."""


class IssuePayload(BaseModel):
    """Represent an unresolved field using a literal quote from the message."""

    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)
    original_value: str = Field(min_length=1)


class AmbiguousPayload(IssuePayload):
    """Represent ambiguity between at least two distinct canonical values."""

    candidates: list[FeatureValue] = Field(min_length=2)


class ExtractionPayload(BaseModel):
    """Validate the provider envelope before checking the fitted feature domains."""

    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)
    intent: Intent
    resolved: dict[str, FeatureValue]
    evidence: dict[str, str]
    ambiguous: dict[str, AmbiguousPayload] = Field(default_factory=dict)
    invalid: dict[str, IssuePayload] = Field(default_factory=dict)
    conflicting: dict[str, IssuePayload] = Field(default_factory=dict)
    declined: dict[str, IssuePayload] = Field(default_factory=dict)


@dataclass(frozen=True)
class ExtractionIssue:
    """Store an unresolved field and any possible canonical alternatives."""

    status: str
    original_value: str = field(repr=False)
    candidates: tuple[FeatureValue, ...] = field(default=(), repr=False)


@dataclass(frozen=True)
class ExtractionResult:
    """Represent validated facts and issues, not a complete inference request."""

    resolved: Mapping[str, FeatureValue] = field(repr=False)
    evidence: Mapping[str, str] = field(repr=False)
    issues: Mapping[str, ExtractionIssue] = field(repr=False)
    missing: tuple[str, ...]
    intent: Intent
    provenance: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}), repr=False, compare=False)


def _value_schema(field: FeatureSpec) -> dict[str, Any]:
    """Translate an existing field specification into a JSON Schema property."""
    if field.kind == "integer":
        return {"type": "integer", "minimum": field.minimum, "maximum": field.maximum}
    return {"type": "string", "enum": list(field.categories)}


def _field_map(properties: dict[str, Any]) -> dict[str, Any]:
    """Build an object with optional known fields and no additional keys."""
    return {"type": "object", "properties": properties, "additionalProperties": False}


def build_extraction_schema(schema: InputSchema) -> dict[str, Any]:
    """Create a partial-output schema using only the reference's feature vocabulary."""
    quote = {"type": "string", "minLength": 1}
    sections = {
        "intent": {"type": "string", "enum": list(INTENTS)},
        "resolved": _field_map({f.name: _value_schema(f) for f in schema.fields}),
        "evidence": _field_map({f.name: dict(quote) for f in schema.fields}),
    }
    for status in ISSUE_STATUSES:
        properties = {}
        for field in schema.fields:
            issue = _field_map({"original_value": dict(quote)})
            issue["required"] = ["original_value"]
            if status == "ambiguous":
                issue["properties"]["candidates"] = {
                    "type": "array", "items": _value_schema(field), "minItems": 2,
                }
                issue["required"].append("candidates")
            properties[field.name] = issue
        sections[status] = _field_map(properties)
    result = _field_map(sections)
    result["required"] = ["intent", "resolved", "evidence"]
    return result


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate JSON keys rather than silently retaining the last value."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ExtractionError("Duplicate keys in extraction output.")
        result[key] = value
    return result


def _check_value(value: FeatureValue, field: FeatureSpec) -> None:
    """Reject any noncanonical value or value outside the existing field domain."""
    if field.kind == "integer":
        valid = type(value) is int and field.minimum <= value <= field.maximum
    else:
        valid = type(value) is str and value in field.categories
        if value == "Unknown" and not field.allows_unknown:
            valid = False
    if not valid:
        raise ExtractionError("Extraction contains a noncanonical feature value.")


def _check_quote(quote: str, message: str) -> None:
    """Require nonempty verbatim evidence; this does not prove semantic entailment."""
    if not quote.strip() or quote not in message:
        raise ExtractionError("Extraction evidence does not match the user message.")


def _check_resolved_evidence(value: FeatureValue, field: FeatureSpec, quote: str, message: str) -> None:
    """Reject obvious numeric contradictions and sensitive values lacking direct label evidence."""
    _check_quote(quote, message)
    # A bare integer is not an arithmetic expression or an ambiguous description.
    if field.kind == "integer" and re.fullmatch(r"[0-9]+", quote.strip()):
        digits = quote.strip().lstrip("0") or "0"
        if digits != str(value):
            raise ExtractionError("Numeric extraction contradicts its evidence.")
    # This conservative check blocks simple proxy inference; it cannot verify
    # that the quoted statement actually describes the intended person.
    if field.sensitive and not re.search(
        rf"(?<!\w){re.escape(str(value))}(?!\w)", quote, flags=re.IGNORECASE
    ):
        raise ExtractionError("Sensitive extraction requires explicit category evidence.")


def parse_extraction(raw: str, schema: InputSchema, message: str) -> ExtractionResult:
    """Validate strict JSON, field domains, evidence and mutually exclusive statuses."""
    if not isinstance(raw, str) or not raw.strip() or len(raw) > 32768:
        raise ExtractionError("Invalid extraction output size or type.")
    if not isinstance(message, str) or not message.strip():
        raise ExtractionError("Expected a nonempty user message.")
    try:
        data = json.loads(raw, object_pairs_hook=_unique_object)
        payload = ExtractionPayload.model_validate(data)
    except (ValueError, ValidationError, RecursionError):
        raise ExtractionError("Invalid structured extraction output.") from None
    # Non-profile turns must not carry facts or issues into the conversation.
    if payload.intent not in PROFILE_INTENTS and (
        payload.resolved or payload.evidence or any(getattr(payload, status) for status in ISSUE_STATUSES)
    ):
        raise ExtractionError("Non-profile intent contains unexpected feature data.")
    known = set(schema.required_features)
    if set(payload.evidence) != set(payload.resolved):
        raise ExtractionError("Every resolved field requires exactly one evidence quote.")
    seen = set(payload.resolved)
    if not seen <= known:
        raise ExtractionError("Extraction contains an unknown field.")
    for name, value in payload.resolved.items():
        field = schema.feature(name)
        _check_value(value, field)
        _check_resolved_evidence(value, field, payload.evidence[name], message)
    issues = {}
    for status in ISSUE_STATUSES:
        for name, issue in getattr(payload, status).items():
            if name not in known or name in seen:
                raise ExtractionError("Unknown field or overlapping extraction statuses.")
            seen.add(name)
            _check_quote(issue.original_value, message)
            candidates = tuple(issue.candidates) if status == "ambiguous" else ()
            if status == "ambiguous":
                for candidate in candidates:
                    _check_value(candidate, schema.feature(name))
                if len(set(candidates)) != len(candidates):
                    raise ExtractionError("Ambiguity candidates must be distinct.")
            issues[name] = ExtractionIssue(status, issue.original_value, candidates)
    # Education is one independent input, even if both raw fields are supplied.
    category, number = schema.education_alternatives
    resolved = payload.resolved
    if category in resolved and number in resolved:
        if EDUCATION_TO_NUMBER[resolved[category]] != resolved[number]:
            raise ExtractionError("Conflicting education values must be marked unresolved.")
    missing = [name for name in schema.required_user_fields if name not in seen]
    if not set(schema.education_alternatives) & seen:
        missing.append(category)
    return ExtractionResult(
        MappingProxyType(dict(resolved)), MappingProxyType(dict(payload.evidence)),
        MappingProxyType(issues), tuple(missing), payload.intent,
    )
