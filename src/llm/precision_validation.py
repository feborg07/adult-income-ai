"""Conservative deterministic semantic guards promoted from the validated Playground."""

import re


def explicitly_declined(name, profile):
    """Recognize selected direct refusal phrases without inferring missing values."""
    aliases = {'race': r'race(?: (?:or|and) sex)?|sex (?:or|and) race',
               'sex': r'sex(?: (?:or|and) race)?|race (?:or|and) sex',
               'marital-status': 'marital status',
               'capital-gain': r'capital gains?(?: or losses)?',
               'capital-loss': r'capital losses?|capital gains or losses',
               'hours-per-week': r'(?:weekly |working )?hours(?: per week)?',
               'native-country': r'(?:native country|country of birth)',
               'workclass': r'(?:workclass|employment status)'}
    subject = aliases.get(name, re.escape(name.replace('-', ' ')))
    return bool(re.search(
        r"\b(?:prefer not to|would rather not|do not want to|don't want to|refuse to|decline to) "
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
        ages = re.findall(r"\b(?:my age is|i am(?: a)?|i'm(?: a)?|i(?:\s+recently)? turned)\s+(\d{1,3})\b", text)
        if len(set(ages)) > 1 and re.search(r'\b(?:not sure|unsure|uncertain|might be|which is correct)\b', text):
            return 'conflicting_age'
        corrections = re.findall(r'\b(?:actually,?\s+|correction:\s*|now\s+)(?:i\s+)?(?:am|(?:recently\s+)?turned|my age is)\s+(\d{2,3})\b', text)
        if len(set(ages)) > 1 and not corrections:
            return 'conflicting_age'
        if corrections and int(corrections[-1]) != value:
            return 'superseded_age'
        if value is not None and len(set(ages)) == 1 and int(ages[0]) != value:
            return 'age_evidence_mismatch'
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
        stated = re.findall(weekly, text)
        if len(set(stated)) == 1 and int(stated[0]) != value:
            return 'weekly_hours_evidence_mismatch'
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
    if name in ('race', 'sex') and isinstance(value, str):
        label = re.escape(value.casefold())
        if re.search(rf'\b(?:not|never)\s+(?:a |an )?{label}(?!\w)', text):
            return 'sensitive_evidence_negated'
    return None




def explicit_retraction(name, message):
    """Recognize narrowly worded withdrawals of earlier facts without a replacement."""
    aliases = {'capital-gain': r'capital gains?', 'capital-loss': r'capital losses?',
               'hours-per-week': r'(?:weekly hours|working hours|hours per week)',
               'native-country': r'(?:country of birth|native country)',
               'workclass': r'(?:workclass|employment status)'}
    subject = aliases.get(name, re.escape(name.replace('-', ' ')))
    return bool(re.fullmatch(
        r"\s*(?:(?:my |the )?(?:earlier |previous |prior )?(?:" + subject
        + r")\s+(?:was|is)\s+(?:wrong|incorrect|not correct|no longer correct)"
        + r"|(?:i )?(?:retract|withdraw|take back)\s+(?:my |the )?(?:earlier |previous |prior )?(?:"
        + subject + r"))[.!]?\s*", message, re.I))
