# Feature guide and clearer clarification questions

## User-facing changes

- The sidebar now includes **Feature guide — what do these questions mean?**. Choose any of the 12 independent features to see its definition and every allowed categorical value in the approved schema. No personal data, inference, or Ollama call is involved in displaying the guide.
- Household relationship is framed as the person's role in the household; the follow-up explains the main household member and shows human-readable numbered categories. Historical categories remain distinct from marital status. Living alone or being unmarried does not automatically establish a canonical relationship value.
- Capital gains and losses are explained as gains or losses from selling assets, with simplified $200 examples. The requested amount is the gain or loss, not the asset's entire sale price, wages or ordinary expenses. Zero means none, not unknown. Losses are entered as nonnegative amounts.
- Standalone confusion phrases such as `I didn't understand`, `I don't understand the question`, and the observed misspelling `I don't understand the quesion` are answered deterministically before extraction. The pending question remains active. These interruptions do not consume failed-answer attempts.

## Scope and verification

The base extraction prompt, model artifacts, canonical category values, confirmation gate, employment-last question order and guided-form fallback are preserved. The relationship definitions supplied by the semantic catalog are clearer, so the effective semantic prompt text for that feature changes. No new provider call or dependency is introduced.

Targeted regression tests: 11 new tests passed. Broader LLM/application offline run: 799 passed, 1 skipped, 11 deselected; application integration module excluded (nine cases). An initial broader attempt encountered six approved-reference loading errors because that DVC artifact is unavailable here. Streamlit runtime and live Ollama acceptance remain to be verified locally.

Install by extracting the update over the current project root, then run:

```bash
python -m pytest tests/test_app_feature_glossary.py -q
python -m streamlit run src/app/streamlit_app.py
```
