# Historical input-domain guidance

## Authoritative contract

Numeric bounds come from `src/inference/schema.py`, and categorical choices come from the loaded reference's fitted `InputSchema`. The archived approved schema in `tests/fixtures/llm_playground_evidence_first_replay.json` was used for offline checks because the DVC reference binary is not present in this environment.

| Independent input | Accepted domain |
|---|---|
| Age | Integers 17–90 |
| Weekly working hours | Integers 1–99 |
| Capital gains | Whole U.S. dollars, 0–99,999 |
| Capital losses | Whole U.S. dollars, 0–4,356 |
| Education | 16 categories |
| Occupation | 15 categories, including Unknown |
| Employment type | 9 categories, including Unknown |
| Marital status | 7 categories |
| Household relationship | 6 categories |
| Country of birth or origin | 42 categories, including Unknown |
| Race | 5 categories, voluntary disclosure |
| Sex | 2 categories, voluntary disclosure |

The redundant education-num input is derived from education (1–16); it is not a thirteenth user question. Unknown is only allowed for occupation, employment type and country when present in the fitted schema. Missing and declined values remain distinct from zero and Unknown.

## Changes

- Pending country questions recognize exact country names, common aliases (including Brasil/Brazil and USA), and historical spelling variants. Recognized countries outside the fitted vocabulary are explained rather than treated as incomprehensible. The user may explicitly select Unknown if the reference supports it, provide a different country, or stop. No country is automatically substituted. The country-name recognition table was prepared from pycountry 24.6.1 ISO country names and selected aliases; no runtime dependency is added. It is not the model vocabulary, and it does not recognize every language, nationality or free-form expression.
- Numeric questions and glossary entries show the limits of the loaded schema. Explicit out-of-range standalone numeric replies become blocking issues without a provider call. Valid formatted integer replies can use the existing contextual extraction path; existing restricted-intent checks still apply. No value is clipped or silently rounded. These bounds are application policy based on observed historical data, not limits on real-world financial values.
- The model and inference schema are unchanged. The guided form and final mandatory user confirmation still use the canonical validator. A loss of $5,000 is not accepted, while a gain of $5,000 is within range. Users should not misstate real data to fit the limits.

## Verification

39 new domain-guidance tests passed. The broader selected LLM, application and schema suite passed 888 tests, with 4 skipped and 9 deselected. Nine application integration tests were excluded from the final run because the approved DVC reference or Streamlit runtime was unavailable. An initial broader run encountered these environment errors and a form-help assertion mismatch; the unnecessary form-help change was reverted, and the selected suite passed. Live Ollama, Streamlit browser and actual fitted reference acceptance remain local tasks.

```bash
python -m pytest tests/test_app_domain_guidance.py -q
python -m streamlit run src/app/streamlit_app.py
```
