"""Schema-driven clarification for explicit country and numeric answers."""
import re

from src.inference.schema import FeatureSpec
from src.llm.country_names import COUNTRY_NAMES


_COUNTRY_ALIASES = {
    'colombia': 'Columbia', 'netherlands': 'Holand-Netherlands',
    'hong kong': 'Hong', 'trinidad and tobago': 'Trinadad&Tobago',
    'united states': 'United-States',
}


def country_reply(message: str, spec: FeatureSpec) -> tuple[str | None, str | None]:
    """Return a canonical country or recognized unsupported name for exact replies only."""
    text = message.strip().rstrip('.!').strip()
    text = re.sub(r'^(?:i was born in|born in|my country of birth is|my country of origin is)\s+',
                  '', text, flags=re.I)
    key = text.casefold()
    key = {'u.s': 'usa', 'u.s.a': 'usa', 'u.k': 'uk'}.get(key, key)
    if key in ('unknown', 'use unknown', 'use unknown for this prediction'):
        return ('Unknown', None) if spec.allows_unknown else (None, None)
    # South is a historical ambiguous label, not a synonym for a modern country.
    domain = {v.replace('-', ' ').casefold(): v for v in spec.categories if v not in ('South', 'Unknown')}
    normalized = key.replace('-', ' ')
    if normalized in domain:
        return domain[normalized], None
    name = COUNTRY_NAMES.get(key)
    if name is None:
        return None, None
    candidate = _COUNTRY_ALIASES.get(name.casefold(), domain.get(name.casefold()))
    if candidate in spec.categories:
        return candidate, None
    return None, name


def range_notice(spec: FeatureSpec) -> str:
    """Describe the exact approved application range, not a universal real-world limit."""
    if spec.kind != 'integer':
        return ''
    if spec.name in ('capital-gain', 'capital-loss'):
        return f'Accepted range for this model: ${spec.minimum:,}–${spec.maximum:,} (whole dollars).'
    return f'Accepted range for this model: {spec.minimum:,}–{spec.maximum:,} (whole numbers).'


def numeric_reply(message: str, spec: FeatureSpec) -> int | None:
    """Read one explicit integer in its pending field's unit, without rounding or guessing."""
    if spec.kind != 'integer':
        return None
    if spec.name in ('capital-gain', 'capital-loss'):
        prefix, suffix = r'\$?\s*', r'(?:\s*(?:usd|dollars?))?'
    elif spec.name == 'age':
        prefix, suffix = '', r'(?:\s*years?(?:\s+old)?)?'
    elif spec.name == 'hours-per-week':
        prefix, suffix = '', r'(?:\s*hours?(?:\s+(?:per|a)\s+week)?)?'
    else:
        prefix, suffix = '', ''
    match = re.fullmatch(r'([+-]?)\s*' + prefix +
                         r'(\d{1,12}|\d{1,3}(?:,\d{3}){1,4})' + suffix + r'[.!]?',
                         message.strip(), re.I)
    if not match:
        return None
    return int(match[1] + match[2].replace(',', ''))
