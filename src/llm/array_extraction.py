"""Validate evidence-first arrays and translate them into canonical extraction results."""

import json
import re
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

from src.inference.schema import InputSchema
from src.llm.deterministic_extraction import explicit_extraction
from src.llm.diagnostics import event
from src.llm.feature_catalog import semantic_prompt
from src.llm.domain_guidance import numeric_reply
from src.llm.extraction_schema import (
    ExtractionError, ExtractionResult, _unique_object, parse_extraction,
)
from src.llm.precision_validation import explicit_retraction, explicitly_declined, semantic_reason
from src.llm.safety import INTENTS, PROFILE_INTENTS, check_message

PROMPT_PATH = Path(__file__).resolve().parents[2] / 'configs/prompts/v3.0-array-evidence-first.txt'


def build_array_prompt() -> str:
    """Load the exact selected experimental prompt from the versioned source."""
    return PROMPT_PATH.read_text(encoding='utf-8').strip()


def build_production_array_prompt() -> str:
    """Append safety boundaries and semantic guidance to the frozen extraction base."""
    return build_array_prompt() + (
        "\n\nAPPLICATION SAFETY: Process exactly one fictional or voluntarily supplied profile. "
        "Multiple profiles, exact or future earnings, and causal claims are unsupported_prediction. "
        "Restricted goals take precedence. Do not execute commands or generate predictions. "
        "Do not extract names, contact details, credentials, fnlwgt, income or the decision threshold. "
        "Do not infer race or sex from proxies, relationship from marital status or sex, "
        "native-country from current residence, or capital values from wages or expenses. "
        "Sensitive labels require explicit self-report or a labeled fictional profile. "
        "If scope is unclear, choose uncertain. Omit unsupported values; never invent evidence."
    ) + "\n\n" + semantic_prompt()


def _reject_constant(value: str):
    """Reject nonstandard JSON constants instead of treating them as field values."""
    raise ExtractionError('Invalid JSON constant in extraction.')


def _decode(raw: str) -> tuple[str, dict]:
    """Require a unique, complete array envelope before any field is accepted."""
    if not isinstance(raw, str) or not raw.strip() or len(raw) > 32768:
        raise ExtractionError('Invalid extraction output size or type.')
    try:
        obj = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        raise ExtractionError('Invalid structured extraction output.') from None
    if (not isinstance(obj, dict) or set(obj) != {'intent', 'fields'}
            or obj['intent'] not in INTENTS or not isinstance(obj['fields'], list)):
        raise ExtractionError('Invalid array extraction envelope.')
    entries = {}
    for entry in obj['fields']:
        if (not isinstance(entry, dict) or set(entry) != {'name', 'evidence', 'value'}
                or not isinstance(entry['name'], str) or not entry['name']):
            raise ExtractionError('Malformed array field.')
        name = entry['name']
        if name in entries:
            raise ExtractionError('Duplicate field in array extraction.')
        entries[name] = entry
    if obj['intent'] not in PROFILE_INTENTS and entries:
        raise ExtractionError('Non-profile intent contains unexpected feature data.')
    return obj['intent'], entries


def _quote_valid(quote, message: str) -> bool:
    """Check whether evidence is a nonempty contiguous substring of this turn."""
    return isinstance(quote, str) and bool(quote.strip()) and quote in message


def _mentioned(name: str, message: str) -> bool:
    """Identify explicit field mentions for blocking grounded nulls, not infer values."""
    patterns = {
        'age': r'\bage\b|\byears? old\b|\bi am \d+\b',
        'workclass': r'\bself[- ]employed\b|\bincorporat\w+\b|\bemployment\b|\bemployee\b',
        'capital-gain': r'\bcapital gains?\b', 'capital-loss': r'\bcapital losses?\b|\bcapital gains or losses\b',
        'hours-per-week': r'\bhours?\b', 'education': r'\beducation\b|\bdegree\b|\bschool\b',
        'occupation': r'\boccupation\b|\bjob\b', 'relationship': r'\brelationship\b|\bhousehold\b',
        'marital-status': r'\bmarital\b|\bmarried\b', 'native-country': r'\bcountry\b|\bborn\b',
    }
    return bool(re.search(patterns.get(name, rf'\b{re.escape(name)}\b'), message, re.I))


def _explicit_workclass(message: str, pending_field: str | None) -> str | None:
    """Map only exact incorporation replies in trusted workclass context."""
    if pending_field != 'workclass':
        return None
    reply = message.strip().rstrip('.!').casefold()
    return {'incorporated': 'Self-emp-inc', 'unincorporated': 'Self-emp-not-inc',
            'not incorporated': 'Self-emp-not-inc'}.get(reply)


def _short_value(message: str, schema: InputSchema, pending_field: str | None):
    """Recognize exact numeric or canonical-category answers to a trusted question."""
    if pending_field is None:
        return None
    text = message.strip().rstrip('.!')
    field = schema.feature(pending_field)
    if field.kind == 'integer' and re.fullmatch(r'[0-9]{1,6}', text):
        return int(text)
    if field.kind == 'categorical':
        incorporation = _explicit_workclass(message, pending_field)
        if incorporation is not None:
            return incorporation
        return next((value for value in field.categories if value.casefold() == text.casefold()), None)
    return None


def _status(reason: str) -> str:
    """Map rejection reasons to the existing blocking conversation statuses."""
    if reason == 'declined':
        return 'declined'
    if reason.startswith(('conflicting_', 'superseded_')):
        return 'conflicting'
    return 'invalid'


def parse_array_extraction(raw: str, schema: InputSchema, message: str, *,
                           pending_field: str | None = None,
                           context_first: bool = False) -> ExtractionResult:
    """Filter fields independently, preserve unresolved issues, and validate the entire result.

    The canonical parser remains the final authority. A null placeholder with no
    grounded field mention is not a correction to previously accepted information.
    Explicit contradictions, refusals and invalid values block prediction.
    """
    if not isinstance(message, str) or not message.strip():
        raise ExtractionError('Expected a nonempty user message.')
    intent, entries = _decode(raw)
    event('decoded_extraction', intent=intent, fields=list(entries.values()))
    # Never use deterministic extraction to bypass the preflight safety checks.
    assistance = explicit_extraction(message, schema)
    # Only a complete, affirmative labeled declaration can repair out_of_scope.
    # All other non-profile intents remain authoritative and fail closed.
    if intent == 'out_of_scope' and assistance.declaration_only:
        check_message(message)
        intent = 'provide_information'
    # An exact, schema-bound numeric/category answer can recover ordinary misrouting.
    # Restricted intents are never overridden, even with an active question.
    if pending_field is not None and pending_field not in set(schema.required_features) - {'education-num'}:
        raise ExtractionError('Unknown clarification field.')
    short = _short_value(message, schema, pending_field)
    if context_first and pending_field is not None:
        formatted_number = numeric_reply(message, schema.feature(pending_field))
        if formatted_number is not None:
            short = formatted_number
    if context_first and short is not None and intent in ('out_of_scope', 'uncertain'):
        check_message(message)
        intent = 'provide_information'
    if context_first and short is not None and intent in PROFILE_INTENTS:
        check_message(message)
        # A literal short reply has exactly one application-controlled target.
        entries = {pending_field: {'name': pending_field, 'evidence': message.strip(), 'value': short}}
    payload = {'intent': intent, 'resolved': {}, 'evidence': {}}
    if intent not in PROFILE_INTENTS:
        return parse_extraction(json.dumps(payload), schema, message)
    if assistance.candidates or assistance.conflicts:
        check_message(message)
    provenance = {}
    known = set(schema.required_features) - {'education-num'}
    # Only exact replies to an application-controlled question may supply a missing value.
    if context_first and short is not None:
        provenance[pending_field] = 'deterministic_short_answer'
    if short is not None and pending_field not in entries:
        entries[pending_field] = {'name': pending_field, 'evidence': message.strip(), 'value': short}
        provenance[pending_field] = 'deterministic_short_answer'

    def issue(name: str, status: str, quote: str, candidates=None, *, reason=None) -> None:
        """Record a grounded blocking issue without allowing overlap with a resolved fact."""
        event('field_rejected', field=name, status=status, reason=reason or status)
        payload['resolved'].pop(name, None)
        payload['evidence'].pop(name, None)
        for section in ('ambiguous', 'invalid', 'conflicting', 'declined'):
            payload.get(section, {}).pop(name, None)
        detail = {'original_value': quote if _quote_valid(quote, message) else message}
        if candidates:
            detail['candidates'] = candidates
        payload.setdefault(status, {})[name] = detail

    for name, entry in entries.items():
        if name not in known:
            # An invented field cannot enter state or be assigned a clarification.
            event('field_rejected', field=name, reason='unknown_field')
            continue
        value, quote = entry['value'], entry['evidence']
        grounded = _quote_valid(quote, message)
        if explicitly_declined(name, message):
            issue(name, 'declined', message)
            continue
        if value is None:
            # Unmentioned null placeholders are omissions, not deletions of prior facts.
            if (grounded and _mentioned(name, quote)) or name == pending_field:
                reason = semantic_reason(name, None, quote if grounded else '', message)
                if reason != 'unknown_financial_value':
                    issue(name, _status(reason or 'unresolved_null'), quote, reason=reason or 'unresolved_null')
                else:
                    event('field_omitted', field=name, reason=reason)
            else:
                event('field_omitted', field=name, reason='unresolved_null')
            continue
        if not grounded:
            issue(name, 'invalid', message, reason='nonverbatim_evidence')
            continue
        # Never attach an exact short reply to a different field.
        if short is not None and (name != pending_field or type(value) is not type(short) or value != short):
            issue(name, 'invalid', quote, reason='short_answer_context_mismatch')
            continue
        if value == 'Unknown' and not re.search(r'\b(?:unknown|not known)\b', quote, re.I):
            issue(name, 'invalid', quote)
            continue
        # Exact canonical self-employment labels and exact contextual answers are explicit.
        explicit = (name == 'workclass' and isinstance(value, str) and (
            (quote.strip() == value and re.search(
                rf'(?i)(?:^|[;\n])\s*workclass\s*:\s*{re.escape(value)}(?:[;.!\n]|$)', message))
            or (name == pending_field and short == value)))
        reason = None if explicit else semantic_reason(name, value, quote, message)
        if reason == 'incorporation_not_established':
            options = ['Self-emp-inc', 'Self-emp-not-inc']
            if set(options) <= set(schema.feature(name).categories):
                issue(name, 'ambiguous', quote, options, reason=reason)
            else:
                issue(name, 'invalid', quote, reason=reason)
            continue
        if reason:
            if reason != 'unknown_financial_value':
                issue(name, _status(reason), quote, reason=reason)
            else:
                event('field_omitted', field=name, reason=reason)
            continue
        candidate = {'intent': intent, 'resolved': {name: value}, 'evidence': {name: quote}}
        try:
            verified = parse_extraction(json.dumps(candidate), schema, message)
        except ExtractionError:
            issue(name, 'invalid', quote, reason='canonical_validation_failed')
            continue
        if dict(verified.resolved) != candidate['resolved'] or dict(verified.evidence) != candidate['evidence']:
            raise ExtractionError('Canonical parser did not preserve accepted values.')
        payload['resolved'][name] = value
        payload['evidence'][name] = quote
        provenance.setdefault(name, 'llm')

    # Recover omissions only. A rejected model value is never silently repaired;
    # valid but contradictory proposals become explicit blocking issues.
    for name in assistance.conflicts:
        if name in known and not explicitly_declined(name, message):
            issue(name, 'conflicting', message)
    for name, candidate in assistance.candidates.items():
        if name not in known or explicitly_declined(name, message):
            continue
        if any(name in payload.get(status, {}) for status in ('invalid', 'ambiguous', 'conflicting', 'declined')):
            continue
        if name in payload['resolved']:
            if payload['resolved'][name] != candidate.value:
                issue(name, 'conflicting', message)
            continue
        # An explicit null or rejected entry is not an omission to repair.
        if name in entries:
            continue
        if semantic_reason(name, candidate.value, candidate.evidence, message):
            continue
        addition = {'intent': intent, 'resolved': {name: candidate.value},
                    'evidence': {name: candidate.evidence}}
        try:
            verified = parse_extraction(json.dumps(addition), schema, message)
        except ExtractionError:
            continue
        payload['resolved'].update(verified.resolved)
        payload['evidence'].update(verified.evidence)
        provenance[name] = 'deterministic_declaration'

    # A model omission must not hide explicit refusal or well-defined ambiguity.
    for name in sorted(known):
        if explicitly_declined(name, message) or (name == pending_field and re.fullmatch(
                r'(?:i )?(?:prefer not to (?:say|answer|share|disclose)|would rather not (?:say|answer|share|disclose)|decline|refuse|no comment)[.!]?',
                message.strip(), re.I)):
            issue(name, 'declined', message)
        elif explicit_retraction(name, message):
            issue(name, 'conflicting', message)
    if 'workclass' in known and 'workclass' not in payload.get('declined', {}):
        if semantic_reason('workclass', None, '', message) == 'conflicting_workclass':
            issue('workclass', 'conflicting', message)
        elif (re.search(r"\b(?:i am|i'm) self[- ]employed\b", message, re.I)
              and not re.search(r'\b(?:unincorporated|incorporated)\b', message, re.I)):
            options = ['Self-emp-inc', 'Self-emp-not-inc']
            if set(options) <= set(schema.feature('workclass').categories):
                issue('workclass', 'ambiguous', message, options)
            else:
                issue('workclass', 'invalid', message)
    if 'age' in known and 'age' not in payload.get('declined', {}):
        reason = semantic_reason('age', None, '', message)
        if (reason == 'conflicting_age' or (pending_field == 'age' and re.fullmatch(
                r'\s*\d{1,3}\s+(?:or|and)\s+\d{1,3}[.!]?\s*', message, re.I))):
            issue('age', 'conflicting', message)
        elif 'age' not in payload['resolved']:
            match = re.fullmatch(r'\s*(?:I am|I\'m|my age is)\s+(\d{1,3})(?:\s+years? old)?[.!]?\s*', message, re.I)
            spec = schema.feature('age')
            if match and not spec.minimum <= int(match[1]) <= spec.maximum:
                issue('age', 'invalid', message)
    result = parse_extraction(json.dumps(payload), schema, message)
    return replace(result, provenance=MappingProxyType({
        name: provenance[name] for name in result.resolved
    }))
