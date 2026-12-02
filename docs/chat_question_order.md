# Chat question order — employment last

The default review-required chat asks for employment only after the other independent inputs are resolved. Declined information remains respected and other blocking issues are prioritized. Already supplied features are not asked again. Employment may still be supplied in any earlier message. Historical autonomous diagnostic runs retain their old ordering.

## Employment menu

Options 1–8 explicitly select schema-valid canonical values, with no extra generation. Option 9 (not sure) keeps the field unresolved and asks for clarification. Numbers outside the menu are rejected without changing any unrelated feature. The confirmation gate and three-attempt guided-form fallback remain active. Options unavailable in a fitted schema are not displayed; the archived approved schema supports all eight categories. Unknown can still be supplied as text where supported, but uncertainty is not automatically mapped to Unknown.

## Tests

`python -m pytest tests/test_app_employment_last.py -q`

The v2 MVP workload retains 100 conversations and 290 turns, adjusts expected question order, and exercises numbered employment choices. The original v1 fixture and historical results are retained. The batch runner now defaults to v2. Live Ollama and Streamlit runtime verification require the user's environment.
