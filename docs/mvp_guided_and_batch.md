# Adult Income AI — guided MVP and conversation batch

## Release approach

Keep Qwen 3.5 4B and the existing semantic prompt, extraction, validation,
conversation logging, safety policy and approved XGBoost release. The first
release uses two input paths: AI conversation by default and an optional guided form. After three unsuccessful
answers to the same pending question, the assistant offers the prefilled guided
form without switching modes automatically. The sidebar also allows manual switching. A user can stop rather than disclose information.
Use a fictional profile for demonstration. The educational classification is
based on historical data, not a current salary estimate or a tool for
consequential decisions.

## Guided form

1. Select **Guided form** in the sidebar, or use the button offered after repeated
   unsuccessful chat answers. AI conversation is the initial mode.
2. Fill the 12 independent inputs. Existing unblocked conversational values are
   prefilled; missing, declined or disputed fields are blank. Numeric limits and
   categorical options are taken from the verified reference schema. Human-facing
   labels and help text come from the existing semantic catalog.
3. Click **Review profile**. This validates and stages the complete canonical
   profile, issues a new one-use review token, and does not perform inference.
4. Review/edit the staged values, check the confirmation box, and click
   **Confirm profile and predict**. The existing backend gate and inference
   service validate the final payload; education-num is derived as before.
5. **Review or edit profile** opens a new approval. Reset invalidates prior
   approvals. Incomplete/invalid form submission cannot authorize inference.

A profile staged through the guided form does not call the LLM for extraction or
prediction explanation. Its explanation uses the existing deterministic grounded
renderer (displayed under the existing fallback response label). The application
still initializes the configured provider client; the SDK, configuration and
approved reference must be installed. An already open chat-origin review retains
its original response path. No chat prompt, weights, threshold, preprocessing,
training pipeline or DVC artifact has been changed.

## Synthetic usability batch

`configs/test_suites/mvp_conversations_v1.json` contains 100 unique fictional
profiles and 290 scripted user turns, generated from ten independently labeled
scenario templates (ten variants each):

- Complete natural-language profiles and greetings
- Multiturn profile collection
- Complete-profile correction
- Compact, comma-separated introductions
- Public-school employment ambiguity, including the reported Florida wording
- Numerical ranges and exact follow-up answers
- Self-employment ambiguity
- Voluntary disclosure, refusal and subsequent disclosure
- Conflicting values and clarification
- Confusion, model questions, resuming conversation and restricted requests

The first ten cases contain one of each group. Every case also has a complete
canonical profile for independent guided testing. Chat cases intentionally include
incomplete profiles and scope/clarification probes; not every chat must reach
review. Each chat turn has predefined expected state, issues, question and
status. The cases are templated development probes, not a new statistically
independent held-out corpus or a security certification.

## Run locally from the project root

Install the normal project dependencies and restore the approved reference if
needed (`dvc pull models/reference.dvc`). Stop/restart any old Streamlit process
after replacing the files.

```bash
python -m pytest tests/test_app_guided_mvp.py -q
python -m scripts.verify_mvp_conversations --mode guided --output reports/llm/mvp_guided_100.json
python -m streamlit run src/app/streamlit_app.py
```

Guided batch acceptance requires all 100 cases to pass, exact direct-model
prediction parity, zero calls to the LLM, no inference before explicit approval,
one inference on confirmation, rejection of duplicate confirmation, and unchanged
reference integrity. The batch tests the application backend, not browser widgets.
Manually confirm one guided profile in the browser before submitting the project.

Run the short conversational smoke test with Ollama running:

```bash
python -m scripts.verify_mvp_conversations --mode chat --limit 10 --output reports/llm/mvp_chat_smoke.json
```

For all 100 conversations:

```bash
python -m scripts.verify_mvp_conversations --mode chat --output reports/llm/mvp_chat_100.json
```

Use `--offset 10 --limit 10` (or another nonoverlapping slice) for incremental
runs. Use a fresh output filename every time. The runner checkpoints each
completed case, reports individual errors, checks the approved model identity,
and uses a fresh session per conversation. Chat mode exercises the actual
review-required production routing, not the older automatic-inference diagnostic
mode. It never auto-confirms profiles or performs intended predictions. The
JSON includes expected and actual fields, pending questions, provider errors,
raw diagnostic responses, token/timing information where available, and source
hashes. A nonzero exit code means at least one exact scripted case failed or
integrity/coverage failed; chat success rates are diagnostic, not a claim of
release-wide accuracy. Keep failed cases for later improvements. Only synthetic
profile data is intended for this explicit testing tool.

## Verification in the implementation environment

- 17 new automated tests passed; 1 real Streamlit browser test skipped because
  Streamlit was not installed.
- All 100 guided profiles passed actual fitted **synthetic** XGBoost integration
  and direct prediction parity, including duplicate-confirmation rejection and
  zero LLM calls. These are test-pipeline results, not approved-model accuracy.
- Broader offline LLM/application regression: 660 passed, 3 skipped, 6 deselected;
  the separate nine-test application integration module was not run because the
  approved reference and Streamlit were unavailable.
- Historical browser tests now explicitly select AI conversation, preserving
  their original chat assertions after the default-mode change.
- Live Ollama, approved DVC reference, Streamlit browser and Docker acceptance
  remain local verification tasks. The reported public-school natural-language
  failure is included in the new chat suite but has not been independently
  corrected by this patch. The guided form provides a way to finish the profile.
