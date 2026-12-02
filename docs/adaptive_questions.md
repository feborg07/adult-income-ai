# Adaptive clarification menus

The chat-first application asks ordinary questions before showing numbered options. If a pending categorical answer is ambiguous, invalid, unrecognized, or cannot be processed, the next clarification provides readable choices from the approved domain. Employment remains last. Menus cover education, occupation, marital status, household relationship, race, sex and employment. Country of origin remains open-ended; numerical fields continue to request a single number. The guided form remains available after three unsuccessful attempts.

A numbered answer is bound to the exact menu persisted in the current session. It is a direct user selection, not LLM-generated evidence; the allowed category is checked against the schema, and the final canonical input validator and explicit profile confirmation remain mandatory. Demographic menus include a decline choice. Unknown or unsure answers are not automatically imputed. Existing benchmark mode retains its question order and rendering.

Verification: 15 new tests passed, and the broader offline LLM/application run passed 716 tests, four skipped and seven deselected. Nine application integration tests were excluded because Streamlit or the approved DVC reference was unavailable. Live Ollama and browser acceptance must be verified locally. No model, extraction prompt or reference artifact changes.

Install these replacement files over the employment-last update, run `python -m pytest tests/test_app_adaptive_questions.py -q`, then restart Streamlit.
