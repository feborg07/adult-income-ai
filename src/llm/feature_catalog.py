"""Shared educational feature terminology; canonical inference values stay unchanged."""

import re
from functools import partial
from types import MappingProxyType

# Labels are presentation only. Definitions guide extraction, not model retraining.
CATEGORIES = MappingProxyType({
    'occupation': {
        'Adm-clerical': ('Administrative and office work', 'Receptionist, secretary, office clerk'),
        'Armed-Forces': ('Military service', 'Active military personnel'),
        'Craft-repair': ('Skilled trades and repair', 'Electrician, plumber, carpenter, mechanic'),
        'Exec-managerial': ('Management and leadership', 'Executive, department manager, director'),
        'Farming-fishing': ('Agriculture and fishing', 'Farmer, farm worker, fisher'),
        'Handlers-cleaners': ('Manual handling and cleaning', 'Material handler, janitor, cleaner'),
        'Machine-op-inspct': ('Machine operation and inspection', 'Factory machine operator, production inspector'),
        'Other-service': ('General service work', 'Waiter, barber, cook, bartender'),
        'Priv-house-serv': ('Private household services', 'Domestic worker employed by a household'),
        'Prof-specialty': ('Specialized professional work', 'Teacher, physician, engineer, software developer, accountant'),
        'Protective-serv': ('Public safety and security', 'Police officer, firefighter, security guard'),
        'Sales': ('Sales and retail', 'Sales representative, cashier, salesperson'),
        'Tech-support': ('Technical support', 'Help desk technician, IT support technician'),
        'Transport-moving': ('Transportation and vehicle operation', 'Bus driver, truck driver, taxi driver, delivery driver'),
        'Unknown': ('Unknown or not reported', 'Only when explicitly unknown'),
    },
    'workclass': {
        'Private': ('Private-sector employee', 'Employee of a private business or nongovernmental organization'),
        'Federal-gov': ('Federal government employee', 'Employee of national or federal government'),
        'State-gov': ('State government employee', 'Employee of state government'),
        'Local-gov': ('Local government employee', 'Employee of a city, county or municipality'),
        'Self-emp-inc': ('Self-employed, incorporated', 'Own incorporated business'),
        'Self-emp-not-inc': ('Self-employed, unincorporated', 'Own explicitly unincorporated business'),
        'Without-pay': ('Working without pay', 'Works in a job without pay'),
        'Never-worked': ('Never employed', 'Has never worked'),
        'Unknown': ('Unknown or not reported', 'Only when explicitly unknown'),
    },
    'education': {
        'Preschool': ('Preschool', 'Preschool'), '1st-4th': ('Grades 1–4', 'Highest completed grade 1–4'),
        '5th-6th': ('Grades 5–6', 'Highest completed grade 5–6'),
        '7th-8th': ('Grades 7–8', 'Highest completed grade 7–8'),
        '9th': ('Grade 9', 'Completed ninth grade'), '10th': ('Grade 10', 'Completed tenth grade'),
        '11th': ('Grade 11', 'Completed eleventh grade'),
        '12th': ('Grade 12 (not high school graduate)', 'Twelfth grade without diploma'),
        'HS-grad': ('High school graduate', 'Completed high school diploma'),
        'Some-college': ('Some college, no degree', 'College attendance without completed degree'),
        'Assoc-voc': ('Vocational associate degree', 'Occupational or career-oriented associate degree'),
        'Assoc-acdm': ('Academic associate degree', 'Academic or transfer-oriented associate degree'),
        'Bachelors': ("Bachelor's degree", 'Completed bachelor degree'),
        'Masters': ("Master's degree", 'Completed master degree'),
        'Prof-school': ('Professional school degree', 'Completed professional degree such as JD or MD'),
        'Doctorate': ('Doctorate', 'Completed doctoral degree such as PhD'),
    },
    'marital-status': {
        'Married-civ-spouse': ('Married, civilian spouse', 'Married to a civilian spouse present in household'),
        'Married-AF-spouse': ('Married, Armed Forces spouse', 'Married to a spouse in the Armed Forces'),
        'Married-spouse-absent': ('Married, spouse absent', 'Married with spouse absent'),
        'Divorced': ('Divorced', 'Marriage ended by divorce'),
        'Never-married': ('Never married', 'Never married'),
        'Separated': ('Separated', 'Separated from spouse'),
        'Widowed': ('Widowed', 'Spouse deceased'),
    },
    'relationship': {
        'Husband': ('Husband in a married-couple household', 'Reported as the husband in the historical household classification'),
        'Wife': ('Wife in a married-couple household', 'Reported as the wife in the historical household classification'),
        'Own-child': ('Child of the main household member', 'Own child of the person used as the household reference'),
        'Other-relative': ('Other family relative in the household', 'For example, a sibling or another relative of the main household member'),
        'Not-in-family': ('Not part of a family household', 'For example, living alone or with unrelated people; use the reported historical category if known'),
        'Unmarried': ('Unmarried household member (historical category)', 'A separate historical household relationship category; being single alone does not establish this category'),
    },
    'race': {
        'White': ('White', 'Explicit self-report only'), 'Black': ('Black', 'Explicit self-report only'),
        'Asian-Pac-Islander': ('Asian or Pacific Islander', 'Explicit self-report only'),
        'Amer-Indian-Eskimo': ('American Indian or Alaska Native (historical category)', 'Explicit self-report only'),
        'Other': ('Other', 'Explicit self-report only'),
    },
    'sex': {'Female': ('Female', 'Explicit self-report only'), 'Male': ('Male', 'Explicit self-report only')},
    'native-country': {
        'Columbia': ('Colombia', 'Historical dataset spelling'),
        'Holand-Netherlands': ('Netherlands', 'Historical dataset spelling'),
        'Hong': ('Hong Kong', 'Historical dataset label'),
        'Outlying-US(Guam-USVI-etc)': ('Outlying US territories (Guam, US Virgin Islands, etc.)', 'Historical dataset label'),
        'South': ('South (historical dataset label)', 'Do not guess the meaning of ambiguous geographic input'),
        'Trinadad&Tobago': ('Trinidad and Tobago', 'Historical dataset spelling'),
        'Unknown': ('Unknown / country not represented', 'Not reported or explicitly selected when the country is not represented in the fitted model; not a claim that the birth country is unknown'),
    },
})

FEATURES = MappingProxyType({
    'age': ('Age', 'Your age in completed years for the profile (17–90).', 'How old are you, in completed years?'),
    'education': ('Education', 'Your highest completed level of education, not the level you are currently studying.', 'What is your highest completed level of education?'),
    'occupation': ('Occupation', 'The kind of work you do or your main job duties, not who employs you. For example, a bus driver is in transportation.', 'What do you do for a living, or what are your main job duties?'),
    'workclass': ('Employment type', 'Who employs you or how you work: private sector, government, self-employment, unpaid work or never employed. Your job title alone does not determine this.', 'Who do you work for, or are you self-employed? If self-employed, is your business incorporated?'),
    'hours-per-week': ('Weekly working hours', 'The number of hours you usually work each week, between 1 and 99.', 'How many hours do you usually work per week?'),
    'marital-status': ('Marital status', 'Your marital status, including whether a spouse is absent or in the Armed Forces where applicable.', 'What is your marital status? Include spouse details if applicable.'),
    'relationship': ('Household relationship', 'This describes your role in your household, not just whether you are married. The main household member is the person used as the reference for recording relationships. For example, you might be a husband, wife, child, another relative, or someone living outside a family household. The historical unmarried category is separate; being single alone does not establish it.', 'What best describes your role in the household where you live (for example, husband, wife, child, another relative, or living alone)?'),
    'capital-gain': ('Capital gains', 'A gain from selling an asset such as shares or property for more than its cost basis, rather than wages or ordinary business revenue. For example, buying shares for $1,000 and selling them for $1,200 gives a $200 gain in this simplified example. For this historical profile, enter the recorded gain in U.S. dollars (0–99,999), not the full sale price. Enter zero only if there were no gains. If you do not know, say so.', 'How much profit did you make from selling investments or other assets, such as shares or property, for this profile? Enter a whole-dollar amount in U.S. dollars, or 0 if none.'),
    'capital-loss': ('Capital losses', 'A loss from selling an asset such as shares or property for less than its cost basis, rather than ordinary expenses or lost wages. For example, buying shares for $1,000 and selling them for $800 gives a $200 loss in this simplified example. For this historical profile, enter the recorded loss as a positive amount in U.S. dollars (0–4,356), not the full sale price. Enter zero only if there were no losses. If you do not know, say so.', 'How much money did you lose from selling investments or other assets, such as shares or property, for less than their cost? Enter the loss for this profile as a positive whole-dollar amount in U.S. dollars, or 0 if none.'),
    'native-country': ('Country of birth or origin', 'Your reported birth country or origin in the historical dataset, not your current residence or citizenship alone. Not all countries are represented. If yours is missing, I will explain the available options.', 'What is your country of birth or origin?'),
    'race': ('Race', 'A historical census race category voluntarily supplied for your profile. I never infer it from names, nationality or appearance. You may decline.', 'Which historical race category would you voluntarily report for your profile?'),
    'sex': ('Sex', 'The historical dataset records Female or Male. This is not a complete representation of sex or gender identity. You may decline; I never infer this value.', 'Which historical sex category would you voluntarily report for your profile?'),
})


def display_label(field: str, value: object) -> str:
    """Render a canonical value without changing the stored category."""
    if not isinstance(value, str):
        return str(value)
    entry = CATEGORIES.get(field, {}).get(value)
    return entry[0] if entry else value.replace('-', ' ') if field == 'native-country' else value


def category_formatter(field: str):
    """Return a stable formatter for a Streamlit canonical category selector."""
    return partial(display_label, field)


def semantic_prompt() -> str:
    """Supply compact meanings for ambiguous categories without modifying the frozen base."""
    lines = ['FEATURE SEMANTICS: Map the meaning of the current user evidence to the canonical labels. '
             'Examples are guidance, not evidence. Do not guess between plausible categories. '
             'Occupation is job duties; workclass is employer/ownership. Never infer one from the other. '
             'Academic and vocational associate degrees differ; unspecified associate degree is ambiguous. '
             'Never infer spouse type, household relationship, race, sex or birthplace from proxies.']
    for field in ('occupation', 'workclass', 'education', 'marital-status', 'relationship'):
        lines.append(field + ': ' + '; '.join(f'{key} = {label} ({meaning})' for key, (label, meaning) in CATEGORIES[field].items()))
    lines.append('Historical country spellings: Colombia -> Columbia; Netherlands -> Holand-Netherlands; '
                 'Hong Kong -> Hong; Trinidad and Tobago -> Trinadad&Tobago. '
                 'Never infer a country from residence or guess what South means. '
                 'Race and sex must be voluntarily and explicitly supplied, never inferred.')
    lines.append('Capital gains/losses: recorded asset-sale gain/loss amounts, not wages or ordinary expenses; do not infer zero. '
                 'Feature-definition questions are model_information and supply no profile facts.')
    return '\n'.join(lines)


# Restrict deterministic help to standalone questions; mixed requests use normal scope handling.
_HELP = re.compile(r"(?:what (?:do you (?:mean|me) by|does|is|are)|what's|explain|define|can you explain|could you explain)\s+(?:the meaning of\s+)?(?:my\s+|the\s+)?(.+?)(?:\s+(?:mean|exactly|please))*[?.!]*", re.I)
_ALIASES = {'capital gain': 'capital-gain', 'capital gains': 'capital-gain', 'capital loss': 'capital-loss', 'capital losses': 'capital-loss', 'employment': 'workclass', 'employment type': 'workclass', 'work class': 'workclass', 'job': 'occupation', 'profession': 'occupation', 'weekly hours': 'hours-per-week', 'working hours': 'hours-per-week', 'household relationship': 'relationship', 'household reference person': 'relationship', 'country of birth': 'native-country', 'country of origin': 'native-country', 'highest completed education': 'education'}


def explanation(message: str, pending: str | None = None) -> str | None:
    """Answer a standalone feature question without interpreting it as profile data."""
    text = message.strip().casefold()
    if pending in FEATURES and re.fullmatch(r'what do you mean(?: exactly)?[?.!]*', text):
        name = pending
    else:
        match = _HELP.fullmatch(text)
        if not match:
            return None
        term = match[1].strip().replace('-', ' ')
        name = _ALIASES.get(term, term.replace(' ', '-'))
    if name not in FEATURES:
        return None
    label, definition, _ = FEATURES[name]
    return f'By {label.lower()}, I mean: {definition}'
