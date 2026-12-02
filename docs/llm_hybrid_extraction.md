# Production hybrid extraction — targeted remediation

## Motivation and selected architecture

The production diagnostics recorded three failed independent extraction probes: two explicit demographic omissions, one omitted private-sector employment category, and a false out-of-scope classification when demographics were supplied. The resulting omissions propagated across eight cumulative conversation turns. The previous live baseline was 15/23 conversational turns, 20/23 independent probes, 100% accepted precision and 1/5 completed predictions.

Keep Qwen 3.5 4B, the frozen `v3.0-array-evidence-first` prompt with its existing production safety suffix, generic JSON mode, canonical schema, precision-first filter, approved XGBoost inference, clarification state and prediction gate unchanged. The new module only supplements extraction with conservative explicit-declaration matching.

## Behavior

- Match affirmative, complete demographic declarations against the active inference schema's categorical vocabulary; never infer race or sex from proxies. Recover affirmative first-person private employment declarations in a small supported grammar. Other fields remain LLM-driven or use the pre-existing trusted short-answer logic.
- Abstain on unsupported syntax, potential reported speech, questions, negations, uncertainty, additional unparsed references to a candidate field, third-party context and ambiguous contractor/consultant/freelancer/volunteer descriptions. These are deliberately narrow pattern checks, not general entailment or safety guarantees.
- Require the LLM envelope to decode successfully. Only fill omitted entries; do not repair rejected or null entries. Contradictory supported declarations and disagreements with otherwise valid LLM proposals block the field. Refusals and the existing semantic checks retain precedence.
- Recover an `out_of_scope` response only when the complete user message is an unambiguous sequence of supported demographic declarations. Do not override other non-profile intents, preflight safety interruptions or malformed envelopes. The existing prediction gate still requires a complete validated educational profile.
- Validate every recovered value against the same semantic guard and canonical parser, with a verbatim evidence span. No additional LLM extraction calls are made. A newly completed profile can trigger the existing response-generation call.
- Record accepted field provenance (`llm`, `deterministic_declaration`, `deterministic_short_answer`) in the extraction result and conversation state. Legacy/canonical-only results without a source label use `canonical_parser` in state. Remove provenance when a refused field is removed; a prior conflicting value remains blocked, as before. The synthetic diagnostics include raw and validated intent and per-field provenance. No production transcript persistence or telemetry is introduced.

## Files and verification

Install this delta over the previous precision-first production integration. The update does not replace the Dockerfile, prompt, model files, README or original benchmark. The new Python module matches the existing restricted Docker source allowlist.

The replay fixture contains verbatim extraction responses from `production_precision_diagnostics.json` (source hash and timestamp included), not manually improved responses. Both original 23-turn sequences are replayed. The independent replay verifies 42/42 expected fields and 23/23 intents/probes. The cumulative replay verifies all 23 expected turns, 5/5 structured predictions against a disposable fitted synthetic XGBoost model, cache behavior, 100% expected cumulative state/field parity and no unexpected predictions. The response-generation text in the cumulative replay is scripted from the actual allowed response schema, including newly reachable predictions; the extraction outputs are archived. These are offline regression results, not live acceptance.

The new regression module contains 90 passing cases, including separate unseen affirmative/negative declarations, conflict handling, refusal, invalid/null entries, protected intent routing and state provenance. The expanded offline selection produced 797 passed, 1 skipped, 6 approved-reference cases deselected. The supplied Git archive lacks the DVC model and dataset; the broader suite is not the complete local regression suite. The app integration suite requiring the approved model was not run here. Python 3.11 grammar compatibility and archive integrity were checked; flake8 was unavailable in the working environment.

## Local acceptance commands

```bash
python -m pytest tests/test_llm_hybrid_extraction.py -q
python -m pytest tests/ -q
python -m scripts.verify_llm_live --model qwen3.5:4b --output reports/llm/production_hybrid.json
```

If the live benchmark fails, run the unchanged synthetic diagnostics (with the new provenance reporting):

```bash
python -m scripts.diagnose_llm_live --model qwen3.5:4b --output reports/llm/production_hybrid_diagnostics.json
```

Use new output filenames if those reports already exist. Do not tune the prompt or benchmark expectations before this comparison. Live Ollama and approved-model prediction parity, independent held-out profiles, full CI and deployment acceptance remain pending. The observed perfect replay precision is not a claim of universal semantic accuracy.
