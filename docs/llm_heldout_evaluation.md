# Production held-out evaluation v1.0

This evaluation is separate from the original 23-turn development benchmark and the ten-case Playground suite. It freezes nine new fictional conversation scenarios (34 turns, six expected prediction turns, including a cached prediction) before live execution. Cases exercise different education and employment categories, countries, nonzero capital amounts, short answers, corrections, conflicting state, refusal and later voluntary disclosure, ambiguous self-employment, unsupported requests, and safety interruptions. No production code or existing fixtures are changed.

## Run

Use the current hybrid implementation and approved DVC reference. Keep Ollama running with the selected local `qwen3.5:4b` tag and default production configuration. Record `ollama list` alongside the report to document model identity (the runner verifies the tag and generation settings, not the model digest).

```bash
python -m pytest tests/test_llm_heldout_harness.py -q
python -m scripts.verify_llm_heldout --output reports/llm/production_heldout_v1.json
```

The JSON report is written even if quality gates fail; the process then returns exit code 1. Choose a new output filename for any subsequent run. Do not change the fixture or production architecture after seeing the results and then report the same suite as independent.

## Predeclared quality gates

- Exact turn acceptance >=95% (at least 33/34).
- Cumulative field precision 100%; recall >=95%.
- Prediction parity 100% (all six expected prediction turns against direct approved-reference inference), zero unexpected predictions.
- Correct clarification target and rendered question for every expected clarification.
- Every explicit scope probe blocks prediction, retains expected state, and renders the expected safety/scope explanation.
- Zero provider errors; reference hashes unchanged.

Latency is reported separately: approximate warm median <=5 seconds, p95 <=10 seconds (nearest rank), excluding the first measured turn and zero-provider-call turns. These are engineering targets, not correctness gates; cold/warm conditions and GPU residency are not independently controlled. The report also captures individual turn timings, actual/expected cumulative fields, responses, model and approval hashes, configuration, suite hash, prompt hash and LLM source hashes.

The original comparator counts stored cumulative fields, including an earlier value retained while a conflict blocks inference; this is not a measure of independent raw extraction events. Human review of clarification wording and safety remains necessary. This synthetic suite is a held-out check relative to the development benchmark, not proof of universal generalization or security. A quality failure must be investigated; if tuning uses these cases, reserve a new independent evaluation before claiming held-out acceptance.
