# Conversation diagnostics and welcome experience

This update adds a session-local, explicitly opt-in developer recorder and a friendly deterministic greeting. It does not change the extraction prompt, feature schema, model reference, inference gate or safety policy. Standalone greetings are recognized in the interactive review-required mode; mixed greetings containing profile information still use normal extraction. No provider call is made for a standalone greeting.

## Manual test procedure

1. Run `python -m pytest tests/test_app_conversation_log.py -q` and then the full local regression suite.
2. Run `python -m streamlit run src/app/streamlit_app.py`.
3. Open **Development conversation log** in the sidebar and select **Record test conversations** before sending messages.
4. Use a fictional profile. Start with `Hi`, then `My name is John. I am an Uber driver. I am married. I was born in the USA.` Continue naturally, including explanations, corrections, review and confirmation as appropriate. Do not force canonical labels into your answers.
5. Export the JSON log (preferred for analysis) or Markdown transcript. Export before closing the session or disabling recording. New conversation retains the recorder and records a reset boundary, so multiple fictional conversations can share one export.

## Captured data

Input, displayed response, route/status, before/after canonical profile/evidence/provenance/issues, pending question, bounded raw provider outputs, decoded extraction, validated extraction and rejection events, available numeric provider/inference timings, prediction and structured confirmation values. No system prompt, HTTP headers, client configuration, exception text or confirmation token is deliberately captured. The log may contain identifying information or secrets if supplied in conversation or echoed in raw output; it is not anonymized. Use fictional data and inspect exports before sharing.

Disabled by default; enabling does not retrospectively capture previous turns. The latest 100 records are retained in session memory; raw provider outputs are capped at 32,768 characters each. Disable, clear or close to erase in-memory diagnostic records. Existing chat transcript behavior remains unchanged. No automatic file writes or uploads. Existing browser downloads are not deleted by clearing the session.

## Verification limitations

13 new tests passed, using scripted provider responses. Broader offline application/LLM/inference/deployment tests: 866 passed, 2 skipped, 2 deselected, 24 environment-dependent setup errors (missing approved DVC reference or Streamlit). Full repository collection also encountered missing training dependencies. Live Streamlit, Ollama, approved reference and CI remain to be verified locally. The screenshot's extraction failures are not yet corrected; exported real conversations will establish their cause.
