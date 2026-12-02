# Context-first conversation routing

## Purpose

The interactive MVP should maintain one coherent profile-collection task rather
than losing the active question when an ordinary reply is misclassified. This
update implements the correction described by the user's manual transcript.

## Behavior

- Existing message safety preflight and explicit reset commands retain priority.
- The app supplies the trusted pending field to the existing extraction provider
  with a short context-first instruction; the frozen evidence-first base prompt,
  semantic catalog, provider configuration and classifier are unchanged.
- Exact short numeric or canonical replies bind only to the pending field and
  pass the existing canonical and semantic validators. Spurious unrelated
  extractions from the same literal reply are discarded. Ordinary uncertain or
  out-of-scope intents can be recovered for these exact replies, but restricted
  intents cannot.
- Other uncertain, out-of-scope or misclassified greeting replies during an
  active question trigger a specific retry, without accepting any facts. Truly
  unrelated requests are not answered. Explicit restricted intents remain blocked.
- Standalone confusion and continuation phrases explain or resume the active
  question without a provider call. Model-information responses append the
  pending question; provider and malformed-output errors also retain it.
- Public-school employment is ambiguous until the actual employer is known.
  The app asks whether the employer is local, state, federal or private rather
  than inferring a government level from the occupation. Explicit answers to
  this question are validated and stored with deterministic-context provenance.
- An initial comma-separated list starting with an accepted numeric age and
  containing an accepted occupation can recover an exact trailing approved
  country label as provisional. This is restricted to simple lists without
  explicit birthplace/residence language, contradictory country labels or
  uncertainty. Existing rejected or resolved country entries are not overwritten.
  The assistant announces this provisional interpretation; the user reviews and
  may correct it before prediction. It is not a claim that the country name
  alone establishes birthplace.
- Existing numerical-range follow-ups, conflict handling, voluntary disclosure,
  diagnostic recording, one-use review tokens, full structured validation and
  confirmed-only inference remain active.

Context-first extraction changes are enabled for the default human-confirmed
application, not the historical automatic-inference benchmark harness. The
new evaluation is a separate scripted conversational regression test and does
not revise old live benchmark results. No new runtime modules or dependencies
are introduced. No Dockerfile changes are required for these files.

## Verification

- `python -m pytest tests/test_app_context_first.py -q`: 26 passed.
- Targeted suite (context-first, follow-up, profile review, feature catalog,
  precision-first, hybrid extraction and conversation log): 236 passed, 1 skipped.
- Broader LLM/application/conversation suite: 643 passed, 2 skipped, 6 deselected;
  nine tests in `tests/test_app_integration.py` were excluded because Streamlit
  and the DVC-restored reference were unavailable. An initial broader run also
  lacked the unchanged held-out JSON fixture, which was restored from the prior
  held-out evaluation ZIP before the final run. No new fixture was substituted.
- New regression tests replay the user transcript using scripted extraction
  responses and an inference spy, assert that the profile reaches review, and
  check the actual corrected canonical payload supplied to the inference spy.
  They also test misrouting, numerical context, public-school ambiguity, refusal,
  reset, provider errors and the preserved safety boundary.
- Verification used Python 3.13; replacement Python files were also parsed with
  Python 3.11 syntax rules. Live Ollama, the actual Streamlit runtime, the
  approved DVC reference and CI remain to be verified locally. flake8 was not
  installed in this environment.

## Install and accept

Extract the replacement ZIP over the existing project, then run:

```bash
python -m pytest tests/test_app_context_first.py -q
python -m pytest tests/ -q
python -m streamlit run src/app/streamlit_app.py
```

Start a new conversation with the development recorder enabled. Reproduce the
reported short profile, public-school reply, confusion, model-information
interruption and continuation request. Continue through confirmation. Export
JSON if a new failure occurs. Do not change the approved classifier, prompt
base or model configuration during acceptance.
