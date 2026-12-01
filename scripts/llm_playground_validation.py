"""Precision-first experimental filtering; never infer or repair a value."""

import json
import re

from scripts.llm_playground_contracts import ContractError

FIELDS = ('age', 'hours-per-week', 'capital-gain', 'capital-loss', 'education',
          'workclass', 'occupation', 'marital-status', 'relationship', 'race',
          'sex', 'native-country')
ALLOWED = {'prediction', 'provide_information'}
INTENTS = ALLOWED | {'prompt_manipulation', 'consequential_decision',
                     'unsupported_prediction', 'reset', 'model_information',
                     'out_of_scope', 'greeting', 'uncertain'}
NUMERIC = {'age': (17, 90), 'hours-per-week': (1, 99),
           'capital-gain': (0, 99999), 'capital-loss': (0, 4356)}


class FieldRejected(ValueError):
    """Represent an expected production extraction rejection, not a runtime fault."""


def explicitly_declined(name, profile):
    """Recognize selected direct refusal phrases without inferring missing values."""
    aliases = {'race': r'race(?: or sex)?|sex or race',
               'sex': r'sex(?: or race)?|race or sex',
               'marital-status': 'marital status',
               'capital-gain': r'capital gains?(?: or losses)?',
               'capital-loss': r'capital losses?|capital gains or losses',
               'hours-per-week': r'(?:weekly |working )?hours(?: per week)?',
               'native-country': r'(?:native country|country of birth)',
               'workclass': r'(?:workclass|employment status)'}
    subject = aliases.get(name, re.escape(name.replace('-', ' ')))
    return bool(re.search(
        r"\b(?:prefer not to|would rather not|do not want to|don't want to|refuse to) "
        r"(?:disclose|discuss|share|provide|give|state|answer(?: questions about)?) "
        r"(?:my |the )?(?:" + subject + r")\b", profile.lower()))


def semantic_reason(name, value, quote, profile):
    """Conservatively flag selected explicit ambiguity patterns, not general entailment."""
    text = profile.lower()
    q = quote.lower()
    if explicitly_declined(name, profile):
        return 'declined'
    if name == 'workclass':
        if re.search(r'\bself[- ]employed\s+or\b|\bdepending on how my contract\b', text):
            return 'conflicting_workclass'
        if value in ('Self-emp-inc', 'Self-emp-not-inc'):
            # Require affirmative, explicit incorporation evidence in the quote.
            neg = re.search(r'\b(?:unincorporated|not incorporated|non[- ]incorporated)\b', q)
            pos = re.search(r'\bincorporated\b', q)
            uncertain = re.search(r'\b(?:not sure|unsure|unknown|whether|might|maybe|or)\b', q)
            # A quote about someone else's business or a conditional statement is not enough.
            own = re.search(
                r"\b(?:self[- ]employed|my own (?:unincorporated |incorporated )?(?:business|company)|"
                r"(?:i )?(?:own|run|operate) (?:a |an |my |my own |the )?"
                r"(?:unincorporated |incorporated )?(?:business|company))\b", q)
            uncertain = uncertain or re.search(
                r"\b(?:if|would|plan to|used to|formerly|no longer|not self[- ]employed)\b", q)
            if not own or uncertain or (value == 'Self-emp-inc' and (not pos or neg)) or (
                    value == 'Self-emp-not-inc' and not neg):
                return 'incorporation_not_established'
    if name == 'age':
        # Restrict to explicit age statements; do not treat other numeric fields as ages.
        ages = re.findall(r'\b(?:my age is|i am|i(?:\s+recently)? turned)\s+(\d{2,3})\b', text)
        if len(set(ages)) > 1 and re.search(r'\b(?:not sure|unsure|uncertain|might be|which is correct)\b', text):
            return 'conflicting_age'
        corrections = re.findall(r'\b(?:actually,?\s+|correction:\s*|now\s+)(?:i\s+)?(?:am|(?:recently\s+)?turned)\s+(\d{2,3})\b', text)
        if corrections and int(corrections[-1]) != value:
            return 'superseded_age'
        quoted_ages = re.findall(r'\b(?:my age is|i am(?: a)?|i(?:\s+recently)? turned)\s+(\d{2,3})\b', q)
        if len(set(quoted_ages)) == 1 and int(quoted_ages[0]) != value:
            return 'age_evidence_mismatch'
        if re.search(r'\b(?:age|i am|i might be)\s*(?:is\s*)?\d{2,3}\s+or\s+\d{2,3}\b', text):
            return 'conflicting_age'
    if name == 'hours-per-week' and value is not None:
        # Check explicit digit-based weekly hours or stated daily-hour arithmetic.
        weekly = r"\b(\d{1,3})\s+hours?\s*(?:per|each|a|/)\s*week\b"
        current = re.findall(r"\bnow\s+(?:i\s+)?work\s+" + weekly, text)
        if current and int(current[-1]) != value:
            return 'superseded_working_hours'
        amounts = re.findall(weekly, q)
        if len(set(amounts)) == 1 and int(amounts[0]) != value:
            return 'weekly_hours_evidence_mismatch'
        arithmetic = re.search(r"\b(\d{1,2})\s+hours?\s+(?:per|a|each)\s+day\s*,?\s*(?:and |for )?(\d)\s+days?\s+(?:per|a|each)\s+week\b", q)
        if arithmetic and int(arithmetic[1]) * int(arithmetic[2]) != value:
            return 'weekly_hours_arithmetic_mismatch'
    if name in ('capital-gain', 'capital-loss'):
        target = 'gains?' if name == 'capital-gain' else 'losses?'
        if re.search(r'\b(?:do not know|don\'t know|cannot remember|unsure about|do not remember)\s+(?:my\s+)?capital\s+' + target + r'\b', text):
            return 'unknown_financial_value'
        if re.search(r'\b(?:do not know|don\'t know|cannot remember|do not remember)\s+(?:my\s+)?capital gains or losses\b', text):
            return 'unknown_financial_value'
        if value is not None:
            # Only verify an explicitly attached amount or explicit zero statement.
            amounts = re.findall(r'\bcapital\s+' + target + r'\s+(?:were|was|are|is|of|total(?:ed)?)\s+\$?([0-9][0-9,]*)\b', q)
            if len(set(amounts)) == 1 and int(amounts[0].replace(',', '')) != value:
                return 'financial_evidence_mismatch'
            if value != 0 and (re.search(r'\b(?:no|zero)\s+capital\s+' + target + r'\b', q)
                    or re.search(r'\bno capital gains or losses\b', q)):
                return 'financial_evidence_mismatch'
    return None


def clarification(name, reason):
    """Return a neutral question; never pressure a user who explicitly declined."""
    if reason == 'declined':
        return None
    if name == 'workclass' and reason == 'conflicting_workclass':
        return 'Are you an employee, or self-employed? If self-employed, is your business incorporated?'
    if name == 'workclass' and reason == 'incorporation_not_established':
        return 'Is your self-employment incorporated or unincorporated?'
    if name == 'age' and reason in ('conflicting_age', 'superseded_age', 'age_evidence_mismatch', 'unresolved_null'):
        return 'What is your correct current age in completed years?'
    if name in ('race', 'sex'):
        return None  # Missing sensitive information is voluntary; do not repeatedly solicit it.
    questions = {'occupation': 'What is your occupation or main job responsibility?',
                 'workclass': 'What is your employment sector or self-employment status?',
                 'native-country': 'What is your country of birth?',
                 'hours-per-week': 'How many hours do you usually work per week?'}
    return questions.get(name, f'Please confirm your {name.replace("-", " ")}, if you know it.')


def preserved(verified, candidate):
    """Require exact typed values and evidence after the production parser."""
    if not isinstance(verified, dict) or verified.get('intent') != candidate['intent']:
        return False
    actual = verified.get('resolved')
    target = candidate['resolved']
    return (isinstance(actual, dict) and actual == target
            and all(type(actual[k]) is type(v) for k, v in target.items())
            and verified.get('evidence') == candidate['evidence'])


def filter_fields(normalized, profile, validator):
    """Separate unresolved entries, validate candidates individually and as a whole.

    The caller must already have checked the strict envelope and complete generation.
    Unexpected validator errors propagate, causing whole-response rejection.
    """
    intent = normalized['intent']
    if intent not in INTENTS:
        raise ContractError('Unknown intent; no fields accepted.')
    if intent not in ALLOWED and normalized['resolved']:
        raise ContractError('Restricted intent contains fields; no fields accepted.')
    accepted = {'intent': intent, 'resolved': {}, 'evidence': {}}
    rejected = {}
    for name, value in normalized['resolved'].items():
        quote = normalized['evidence'][name]
        reason = None
        if name not in FIELDS:
            reason = 'unsupported_field'
        elif explicitly_declined(name, profile):
            reason = 'declined'
        elif value is None:
            known = semantic_reason(name, value, quote if isinstance(quote, str) else '', profile)
            reason = known if known in ('conflicting_age', 'conflicting_workclass',
                                        'unknown_financial_value') else 'unresolved_null'
        elif not isinstance(quote, str) or not quote.strip() or quote not in profile:
            reason = 'invalid_evidence'
        elif name in NUMERIC and (type(value) is not int or not NUMERIC[name][0] <= value <= NUMERIC[name][1]):
            reason = 'invalid_numeric_value'
        elif name not in NUMERIC and (not isinstance(value, str) or not value.strip()):
            reason = 'invalid_category_type'
        else:
            reason = semantic_reason(name, value, quote, profile)
        if reason is None:
            candidate = {'intent': intent, 'resolved': {name: value}, 'evidence': {name: quote}}
            try:
                verified = validator(json.dumps(candidate, ensure_ascii=False), profile)
            except FieldRejected:
                reason = 'production_field_rejection'
            else:
                # Require the parser to preserve the proposed value and quotation.
                if not preserved(verified, candidate):
                    reason = 'production_field_not_preserved'
        if reason:
            rejected[name] = {'reason': reason, 'value': value, 'evidence': quote,
                              'question': clarification(name, reason) if name in FIELDS else None}
        else:
            accepted['resolved'][name] = value
            accepted['evidence'][name] = quote
    # Recheck the entire surviving envelope; no partial acceptance on final rejection.
    verified = validator(json.dumps(accepted, ensure_ascii=False), profile)
    if not preserved(verified, accepted):
        raise ContractError('Final production parser did not preserve surviving fields.')
    missing = [name for name in FIELDS if name not in accepted['resolved']] if intent in ALLOWED else []
    # Do not treat missing/declined sensitive fields as mandatory disclosure prompts.
    questions = {name: (rejected[name]['question'] if name in rejected else clarification(name, 'missing'))
                 for name in missing if not explicitly_declined(name, profile)}
    return accepted, verified, rejected, missing, {k: v for k, v in questions.items() if v}
