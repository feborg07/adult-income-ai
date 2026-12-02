"""Render a schema-driven, editable profile review before classification."""
from typing import Any

from src.app.components import FIELDS

from src.llm.feature_catalog import FEATURES, category_formatter, display_label


def education_label(value: str) -> str:
    """Retain the existing education formatter API."""
    return display_label('education', value)


def render_review(st: Any, review: Any) -> tuple[str, dict] | None:
    """Return the complete typed payload only after an explicit form confirmation."""
    state = review.state
    st.subheader('Review your profile')
    st.write('Please check the information collected from our conversation. '
             'You can correct any field before the prediction is made.')
    st.caption('Use fictional or voluntarily supplied information. You may stop '
               'or start a new conversation without confirming.')
    values = {}
    # Each new token starts a fresh form without retained approval or edits.
    with st.form(key=f'profile_review_{review.token}', clear_on_submit=False):
        for name, label in FIELDS:
            spec = state.schema.feature(name)
            current = state.resolved[name]
            key = f'review_{review.token}_{name}'
            if spec.kind == 'integer':
                values[name] = st.number_input(label, min_value=spec.minimum,
                                               max_value=spec.maximum, value=current,
                                               step=1, key=key, help=FEATURES[name][1])
            else:
                values[name] = st.selectbox(label, options=spec.categories,
                                            index=spec.categories.index(current),
                                            format_func=category_formatter(name),
                                            key=key, help=FEATURES[name][1])
        approved = st.checkbox('I have reviewed and confirmed all 12 profile fields.',
                               key=f'review_approved_{review.token}')
        submitted = st.form_submit_button('Confirm profile and predict')
    if submitted and not approved:
        st.warning('Please check the confirmation box before running the prediction.')
    if submitted and approved:
        return review.token, values
    return None


def render_guided_form(st: Any, state: Any, revision: int) -> dict | None:
    """Collect every field explicitly, prefilling only unblocked conversational values."""
    st.subheader('Guided profile form')
    st.write('Complete or correct the information below. You can use a fictional profile, '
             'leave any field blank and stop without making a prediction.')
    values = {}
    with st.form(key=f'guided_profile_{revision}', clear_on_submit=False):
        for name, label in FIELDS:
            spec = state.schema.feature(name)
            current = state.resolved.get(name) if name not in state.issues else None
            key = f'guided_{revision}_{name}'
            if spec.kind == 'integer':
                values[name] = st.number_input(label, min_value=spec.minimum,
                                               max_value=spec.maximum, value=current,
                                               step=1, key=key, help=FEATURES[name][1])
            else:
                index = spec.categories.index(current) if current in spec.categories else None
                values[name] = st.selectbox(label, options=spec.categories, index=index,
                                            format_func=category_formatter(name), key=key,
                                            help=FEATURES[name][1], placeholder='Select an option')
        submitted = st.form_submit_button('Review profile')
    if not submitted:
        return None
    if any(value is None for value in values.values()):
        st.warning('Please complete all 12 fields before opening the review. You may stop at any time.')
        return None
    return values
