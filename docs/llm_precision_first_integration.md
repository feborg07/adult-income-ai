# Adult Income AI — Phase 6 production integration candidate

## Installation and scope

This replacement package is based on `adult-income-ai_phase-06(1).zip`. Extract it into the repository root, allowing replacement of the listed files. No deletions are required. The approved reference model, inference service, prediction response schema, existing safety preflight, fixed benchmark cases, Playground source and README are unchanged.

The production default now uses `qwen3.5:4b` from the existing configuration, generic Ollama JSON format, and the frozen `v3.0-array-evidence-first` base prompt. The base prompt SHA-256 is `9fc3effc4e76e3f637c71e9fadce18cfc46ef701439a07d08c97a5c7ce10879b`. Production adds a short safety suffix to preserve the previous one-profile, restricted-intent, privacy and sensitive-feature instructions. The system and user messages remain separate. Trusted pending-field context is appended to the system message only; no previous user facts are sent. This request layout differs from the winning combined-message Playground experiment and requires live verification.

## Validation and conversation behavior

- Strict envelope validation rejects malformed JSON, duplicate keys and fields, unexpected top-level structure, unsupported intents with data, nonstandard constants and incomplete generic-JSON generations.
- Independently validate returned fields with the actual canonical production parser and conservative deterministic semantic guards. Unknown field names are discarded. Invalid values or quotations become blocking issues on their corresponding known fields; no incorrect values are repaired.
- Null placeholders without a grounded field mention are not treated as deletions of earlier state. Explicit contradictions, recognized retractions and refusals become blocking issues. Explicit financial uncertainty blocks an earlier accepted amount. A declined field removes its prior value and evidence.
- When the model omits an exact literal reply to a trusted pending question, the application can deterministically interpret an integer, an exact canonical category or an explicit incorporation reply in workclass context. A mismatched proposed value is still rejected rather than corrected. These rules do not establish general natural-language entailment.
- Revalidate the complete surviving envelope through the unchanged canonical parser. Existing conversation state and inference gates remain in force; a blocked field prevents prediction and clears the cached prediction on an accepted incomplete turn.
- Clarifications acknowledge newly accepted facts, vary the acknowledgment according to conversation progress, ask one targeted question, and do not pressure someone to disclose declined information. A newly complete profile receives a brief thank-you before the unchanged grounded response. No extra LLM calls are used for acknowledgments.
- The historical legacy extraction mode is available only through explicit Python constructor selection; it is retained for existing contract-specific regression tests. The normal application composition selects the new default. The app and realistic conversational integration tests have been migrated to the array format. CLI diagnostics now inspect the actual generic JSON production path. Docker copies the single frozen prompt under its deny-by-default allowlist.

## Verification performed in the preparation environment

- Replayed the ten archived evidence-first raw outputs through the actual production parser with the archived exported domains: 55/55 accepted fields correct; 55/56 expected fields retained (100% accepted precision, 98.21% recall, 99.10% F1). Nine of ten resolved-field sets match exactly; Test 4 still needs occupation. Explicit blocking issues are preserved separately, including declines and conflicting workclass/age. This is archived-output replay, not a fresh model-generation test.
- 50 new production tests passed, including replay, malformed envelopes, null handling, exact contextual replies, retraction, refusal, safety, generic JSON, conversational acknowledgments, and fitted synthetic XGBoost prediction parity.
- The selected offline LLM, application unit, deployment, and inference suite reported 707 passed, one skipped and six deselected. Nine additional application integration tests were excluded from this successful run because the approved DVC model files are absent from the source archive. The attempted reference-dependent integration runs failed at reference loading, not at an evaluated assertion. The real SDK test was skipped because Ollama SDK was absent. The preparation environment uses Python 3.13 rather than the project's pinned CI Python 3.11; the full pinned-environment suite, CI, Streamlit AppTest against the approved model, live Ollama generation and Docker runtime acceptance remain outstanding.

## Local verification commands (run from repository root)

```bash
# Restore trusted artifacts if not already available.
dvc pull data/raw.dvc models/reference.dvc

# Production-specific deterministic tests.
python -m pytest tests/test_llm_precision_first.py -q

# Complete regression suite in the project environment.
python -m pytest tests/ -q

# Original 23-turn live benchmark, with unchanged expected cases.
python -m scripts.verify_llm_live --model qwen3.5:4b --output reports/llm/production_precision_first.json

# Optional independent diagnostic probes of the original benchmark.
python -m scripts.diagnose_llm_live --model qwen3.5:4b --output reports/llm/production_precision_first_diagnostics.json
```

Review the actual live report before changing the prompt or committing the production candidate. The independent held-out suite and final conversational acceptance are still required. Neither 100% development-suite precision nor scripted integration establishes universal reliability.
