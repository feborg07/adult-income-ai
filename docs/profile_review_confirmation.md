# Adult Income AI — Human-confirmed MVP inference

## Decision

Freeze the existing Qwen 3.5 4B hybrid evidence-first extraction architecture. The original live 23-turn benchmark passed 23/23 with 100% observed field precision and recall. The independent 34-turn suite passed 27/34 (79.41%), with 97.89% cumulative field precision and recall and 3/6 expected prediction matches. Those independent results did not satisfy the originally proposed autonomous-quality gates. They remain part of the project record; no results or expected answers have been changed. Further LLM optimization is deferred in favor of supervised profile collection and explicit confirmation before inference for the first educational release.

## Production workflow

1. Collect the profile through the existing natural-language interface, hybrid extraction, precision-first validation, and stateful clarification.
2. A complete, valid profile produces a `review` turn, not a prediction. Outstanding conflicts, declines, invalid values and missing inputs still block the review.
3. Streamlit presents all twelve independent fields. Numeric inputs use the approved schema bounds; categorical selectors use the fitted vocabulary. The academic and vocational associate degree labels are distinct.
4. The user may correct any field in the form. Form submission requires both an explicit confirmation checkbox and the **Confirm profile and predict** button. The form is not a new LLM request.
5. The orchestrator checks the current session's single-use review token against the immutable state snapshot, validates all twelve fields, derives `education-num` deterministically, records structured-edit provenance, and invokes the existing verified XGBoost service only after successful confirmation.
6. The grounded response generator presents the result. **Review or edit profile** hides the current prediction and opens a fresh review. New chat turns, reset, scope interruptions and errors invalidate the previous approval. A rejected or failed prediction never displays a stale prediction as current.

A review token is a server-side interaction guard, not an authentication or authorization credential. The existing session lock and shared inference lock still apply. The existing scope restrictions, voluntary disclosure, and approved model integrity checks are unchanged. Confirmation helps catch semantic extraction errors but cannot guarantee truthful or correct inputs; this remains an educational historical classifier, not a consequential decision system.

## Compatibility and intentional decisions

- The default `Application` and `ConversationOrchestrator` require review. The Streamlit controller does not expose an option to disable it. The developer CLI exposes `:confirm` and `:review`; corrections may also be made through chat.
- The historical autonomous benchmarks explicitly construct the orchestrator with `require_review=False`, preserving their original fixture expectations and ability to measure extraction independently. This option is for trusted diagnostics and regression tests, not the user-facing application. Their results must not be represented as confirmation-workflow acceptance.
- Reviewed production profiles are re-confirmed even on repeated requests; cached predictions are invalidated when starting a new review or turn. Historical diagnostic cache behavior is unchanged. This conservatively avoids stale approval. No additional LLM extraction call is required for the form.
- All twelve fields must be present and issue-free before opening the review; the form does not bypass missing-data or refusal handling. The user may stop or reset without confirming. A new profile must be independently reviewed.
- No changes to the prompt, model selection, runtime configuration, approved reference, inference service, data pipeline or safety classifier. Existing Docker allowlist already includes the new application module.

## Verification and installation

Extract the replacement ZIP into the project root, preserving its paths. Run:

```bash
python -m pytest tests/test_app_profile_review.py -q
python -m pytest tests/ -q
python -m streamlit run src/app/streamlit_app.py
```

The focused suite includes 28 passing tests in the available environment and one actual Streamlit AppTest skipped because Streamlit is not installed in that environment. Tests cover the default inference gate, exact structured correction, canonical education-code derivation, invalid forms, missing or declined values, stale or reused tokens, cross-session tokens, reset and scope invalidation, failed inference, transcript lifecycle, the approval checkbox and button, and exact parity with a disposable fitted XGBoost reference. The separate actual Streamlit AppTest exercises form edits and reset when the dependency is installed.

Expanded offline regression: **834 passed, 2 skipped, 6 deselected**. Nine pre-existing application integration tests were excluded from that successful run because the approved DVC reference and/or Streamlit dependency are unavailable. The approved-reference tests must run locally/CI against the real DVC artifact; no synthetic reference substitutes for the actual approval check. Browser runtime, live Ollama interaction with the review workflow, CI, and Docker smoke verification remain pending. The report does not claim autonomous held-out acceptance or new production runtime performance.

Manual MVP acceptance: submit a complete fictional profile; verify no prediction is displayed before confirmation. Correct a field, confirm the form, and compare the result against direct validated inference. Reopen the review, verify the previous current prediction disappears and the checkbox is reset, then confirm the corrected profile. Reset or close the session and verify no active profile or prediction remains. Test incomplete/declined data and restricted requests; none may trigger inference.
