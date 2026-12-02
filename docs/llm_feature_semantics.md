# Semantic feature guidance and user-facing terminology

## Purpose

This MVP usability update makes the conversational interface easier to use without changing the approved Adult Income feature contract, dataset, trained XGBoost reference, decision threshold, or confirmation gate.

## Design

- `src/llm/feature_catalog.py` is the shared terminology catalog for all twelve independently supplied profile fields. It contains human-readable field labels, definitions, direct questions, and categorical meanings and examples. Historical dataset categories remain canonical internally. Country names use readable labels, with special handling of historical spelling and ambiguous labels.
- `src/llm/array_extraction.py` appends concise semantic guidance to the frozen evidence-first extraction prompt. Occupation is the kind of work performed; workclass is the employer or employment arrangement. Examples such as bus driver → `Transport-moving` guide the LLM, not the inference pipeline. Academic and vocational associate degrees are distinguished. Ambiguous cases must not be guessed; race and sex remain explicit, voluntary disclosures only. The frozen base prompt file and output contract remain unchanged. The effective production prompt changes, so earlier live benchmark results are not acceptance evidence for this new prompt.
- `src/llm/clarification.py` addresses users directly and formats category options with display labels. The review form (`src/app/review.py`) uses the same labels and per-field help text while returning canonical values. `src/app/components.py` shares the field labels for progress display.
- `src/llm/orchestrator.py` recognizes standalone feature-definition questions after the existing safety preflight. Definitions are deterministic and do not call Ollama or XGBoost. Pending clarification context is retained and the original question is repeated when appropriate. If a user asks for help during review, the review is regenerated with a fresh confirmation token; no prediction is made. Mixed requests are not automatically classified as help. The canonical final validator and one-use confirmation requirement remain authoritative.

## Example interactions

- "What do you do for a living, or what are your main job duties?" → "I'm a bus driver." → the semantic prompt guides the LLM toward `Transport-moving` (Transportation and vehicle operation). The profile review lets the user correct this selection before inference.
- "What do you mean by capital loss exactly?" → a plain-language explanation of an asset sale below its cost basis, a simplified $200 loss example, and the historical dataset amount requirement. The current clarification is then repeated if appropriate.
- "What is workclass?" → the employment arrangement, not the occupation; no employment arrangement is inferred merely from a job title.

The examples in the catalog are illustrative rather than an exhaustive occupational crosswalk. There is no new profession-specific hardcoded inference rule. The assistant addresses the user directly ("you/your") and explains its own questions using "I". Users can still provide fictional profiles.

## Verification

- The existing application confirmation, extraction, replay, safety, conversation, inference and response tests were included in an expanded offline regression run: **828 passed, 2 skipped, 7 deselected**. Nine tests in `tests/test_app_integration.py` were excluded from that run because the approved DVC reference was not present; an earlier attempted run of that file failed at reference setup. The 19 new semantic-catalog test cases cover canonical domain compatibility, readable labels, prompt augmentation, contextual definitions, state preservation, fresh review tokens, safety preflight and scripted occupation extraction. Two existing clarification assertions were updated to test displayed labels rather than raw internal categories. This is not a complete repository test-suite result.
- The bus-driver extraction test uses a scripted provider response and the real parser. Live Qwen extraction accuracy and latency remain unverified. Streamlit and the approved DVC reference must be tested in the user's environment. The additional prompt text may increase prompt processing time. No retraining or new dependencies are required; the existing Docker source allowlists already include the new Python module.

## Local acceptance

1. Extract the replacement ZIP into the project root.
2. Run `python -m pytest tests/test_llm_feature_catalog.py -q` and `python -m pytest tests/ -q` with the approved reference and runtime dependencies installed.
3. Launch `python -m streamlit run src/app/streamlit_app.py`. Use a fictional profile, try "bus driver" as an occupation, ask for a capital-loss explanation, and verify the editable form displays friendly labels and submits only after confirmation.
4. Rerun the original diagnostic benchmark with `python -m scripts.verify_llm_live --model qwen3.5:4b --output reports/llm/production_semantic_catalog.json`. Compare with the earlier hybrid run; the effective prompt has changed. The diagnostic harness retains its historical automatic-inference mode; the production UI retains mandatory confirmation.
