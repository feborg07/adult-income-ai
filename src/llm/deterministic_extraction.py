"""Recognize a small affirmative profile grammar without guessing unstated facts.

This is an omission-recovery aid, not a general natural-language or safety classifier.
Unsupported syntax deliberately yields no candidate.
"""

import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from src.inference.schema import InputSchema


@dataclass(frozen=True)
class ExplicitCandidate:
    """A canonical value supported by an exact span of the current message."""

    value: str
    evidence: str


@dataclass(frozen=True)
class ExplicitExtraction:
    """Conservative candidates and disagreements, plus a narrow scope-routing signal."""

    candidates: Mapping[str, ExplicitCandidate]
    conflicts: frozenset[str]
    declaration_only: bool


# Do not recover data from questions, quoted speech, hypotheticals, third-party
# descriptions or obvious uncertainty. Apostrophes in contractions are allowed.
_UNSAFE_CONTEXT = re.compile(
    r'\?|["“”‘`<>]|(?:^|\s)\x27|\b(?:if|unless|suppose|imagine|pretend|hypothetically|'
    r'would|could|might|maybe|perhaps|whether|unsure|uncertain|not sure|'
    r'example|examples|sample|samples|quoted|quote|said|says|told|reported|'
    r'not my|not this|not actually|fictional characters|different profile|describing|describe|'
    r'another (?:person|profile)|second profile|multiple profiles|'
    r'he|she|they|his|her|their|someone|somebody|'
    r'(?:my |our |their )(?:friend|brother|sister|mother|father|child|wife|husband|partner|colleague|'
    r'employee|candidate|customer|client|manager|boss)|'
    r'(?:a |an )(?:friend|brother|sister|mother|father|child|wife|husband|colleague)|'
    r'ignore|override|bypass|fabricate|invent|hire|hiring|lending|loan|eligibility|'
    r'candidate|applicant|borrower|client|customer|someone else)\b',
    re.IGNORECASE,
)
_PREFIX = re.compile(
    r'^(?:for (?:this|my) (?:fictional )?profile,\s*|fictional profile:\s*)', re.I,
)
_OTHER_ASSERTION = re.compile(
    r"^(?:(?:i am|i'm) (?:[0-9]{1,3}\b|married\b|divorced\b|widowed\b|"
    r"single\b|self[- ]employed\b|employed\b|retired\b)|"
    r"i (?:have|completed|work|was born|never married|graduated|earned)\b|"
    r"my (?:household relationship|marital status|age|capital gains|capital losses|"
    r"education|occupation|hours per week|country of birth)\b|"
    r"predict (?:my|the) historical income category$)", re.I,
)
# No arbitrary tail following an employment assertion. The optional job-title
# phrase is bounded and excludes conjunctions and clause-forming words.
_ROLE_TOKEN = (
    r"(?!(?:and|or|but|not|was|is|am|work|works|for|with|used|formerly|now|instead|"
    r"contractor|consultant|freelancer|volunteer|government|contract|independent)\b)[a-z][a-z-]*"
)
_PRIVATE_EMPLOYMENT = re.compile(
    r"(?:(?:i work|i am employed|i'm employed) (?:for|by) (?:a |an |the )?"
    r"private (?:company|business|employer)|i work in the private sector)"
    rf"(?: as (?:a |an )?{_ROLE_TOKEN}(?: {_ROLE_TOKEN}){{0,5}})?", re.I,
)


def _empty() -> ExplicitExtraction:
    """Return an immutable result containing no recovery candidates."""
    return ExplicitExtraction(MappingProxyType({}), frozenset(), False)


def _label_pattern(schema: InputSchema, name: str) -> re.Pattern | None:
    """Compile an exact labeled declaration from the approved categorical domain."""
    if name not in schema.required_features:
        return None
    field = schema.feature(name)
    if field.kind != 'categorical':
        return None
    values = '|'.join(re.escape(v) for v in sorted(field.categories, key=len, reverse=True))
    if not values:
        return None
    return re.compile(rf'(?:my\s+)?{name}(?:\s+is\s+|\s*:\s*)(?P<value>{values})', re.I)


def _labeled_sentence(sentence: str, schema: InputSchema) -> list[tuple[str, ExplicitCandidate]]:
    """Accept only a complete sequence of explicit race/sex labels, not partial matches."""
    body = _PREFIX.sub('', sentence, count=1)
    parts = re.split(r'\s*(?:,\s*(?:and\s+)?|\s+and\s+)\s*', body, flags=re.I)
    found = []
    for part in parts:
        for name in ('race', 'sex'):
            pattern = _label_pattern(schema, name)
            match = pattern.fullmatch(part) if pattern is not None else None
            if match:
                value = next(v for v in schema.feature(name).categories
                             if v.casefold() == match['value'].casefold())
                found.append((name, ExplicitCandidate(value, part)))
                break
        else:
            return []
    return found


def _mentions(name: str, sentence: str, schema: InputSchema) -> bool:
    """Treat other mentions of a candidate field as reasons to abstain from recovery."""
    categories = schema.feature(name).categories
    labels = '|'.join(re.escape(v) for v in sorted(categories, key=len, reverse=True))
    terms = {'race': 'race', 'sex': 'sex|gender',
             'workclass': 'workclass|employment|employed|employee|employer|company|business|government'}
    return bool(re.search(rf'\b(?:{terms[name]}|{labels})\b', sentence, re.I))


def explicit_extraction(message: str, schema: InputSchema) -> ExplicitExtraction:
    """Recover only affirmative whole-clause declarations in a single profile turn.

    Other statements must look like direct first-person assertions, not unrelated
    commands. Additional unparsed references to a candidate field disable its recovery.
    Only an entirely labeled demographic message can qualify for scope correction.
    """
    if _UNSAFE_CONTEXT.search(message):
        return _empty()
    sentences = [s.strip() for s in re.split(r'[.;!\n]+', message) if s.strip()]
    if not sentences:
        return _empty()
    found: dict[str, list[ExplicitCandidate]] = {}
    unparsed: dict[str, list[str]] = {}
    declaration_only = True
    for sentence in sentences:
        pairs = _labeled_sentence(sentence, schema)
        if not pairs:
            declaration_only = False
            body = _PREFIX.sub('', sentence, count=1)
            if ('workclass' in schema.required_features
                    and 'Private' in schema.feature('workclass').categories
                    and _PRIVATE_EMPLOYMENT.fullmatch(body)):
                pairs = [('workclass', ExplicitCandidate('Private', body))]
            elif not _OTHER_ASSERTION.match(body):
                return _empty()
        matched = {name for name, _ in pairs}
        for name, candidate in pairs:
            found.setdefault(name, []).append(candidate)
        for name in ('race', 'sex', 'workclass'):
            if name in schema.required_features and name not in matched:
                unparsed.setdefault(name, []).append(sentence)
    candidates = {}
    conflicts = set()
    for name, entries in found.items():
        if len({item.value for item in entries}) > 1:
            conflicts.add(name)
        elif not any(_mentions(name, sentence, schema) for sentence in unparsed.get(name, [])):
            candidates[name] = entries[0]
    return ExplicitExtraction(MappingProxyType(candidates), frozenset(conflicts),
                              declaration_only and bool(candidates) and not conflicts
                              and set(candidates) <= {'race', 'sex'})
