"""Read-only glossary backed by the approved input schema and semantic catalog."""
from src.llm.feature_catalog import CATEGORIES, FEATURES, display_label
from src.llm.domain_guidance import range_notice


def glossary_entries(state):
    """Return every independent feature and its allowed categories, without profile data."""
    entries = {}
    for field, (label, definition, _) in FEATURES.items():
        spec = state.schema.feature(field)
        categories = []
        if spec.kind != 'integer':
            for value in spec.categories:
                detail = CATEGORIES.get(field, {}).get(value)
                meaning = detail[1] if detail else 'Reported birth country or origin in the historical dataset.'
                categories.append((display_label(field, value), meaning))
        if spec.kind == "integer":
            definition += " " + range_notice(spec)
        elif field == "native-country":
            definition += " Some birth countries are not represented in the historical vocabulary."
            if spec.allows_unknown:
                definition += " You may explicitly select Unknown if your country is not represented."
        entries[field] = (label, definition, tuple(categories))
    return entries


def render_glossary(st, state):
    """Display a searchable-by-selection reference without altering conversation state."""
    with st.expander('Feature guide — what do these questions mean?'):
        if state is None:
            st.caption('Feature guide unavailable.')
            return
        entries = glossary_entries(state)
        field = st.selectbox('Choose a feature to learn about', tuple(entries),
                             format_func=lambda key: entries[key][0], key='feature_glossary_field')
        label, definition, categories = entries[field]
        st.markdown(f'**{label}**')
        st.write(definition)
        if categories:
            st.markdown('**Available categories**')
            for category, meaning in categories:
                st.write(f'**{category}:** {meaning}')
        st.caption('Historical educational profile only. Unknown is not the same as zero; '
                   'you can decline to share personal details.')
