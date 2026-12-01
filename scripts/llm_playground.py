"""Developer-only Streamlit playground; never invokes income prediction."""

import json
import sys
from pathlib import Path

import streamlit as st

# Streamlit runs this file directly, so expose the project root for imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import llm_playground_core as core  # noqa: E402
from scripts import llm_playground_batch as batch  # noqa: E402
from scripts.llm_playground_validation import FieldRejected  # noqa: E402


def reference_schema():
    """Load the approved reference schema for diagnostic use."""
    from src.inference.service import load_reference
    return load_reference().schema


def production_format():
    """Build the actual production JSON schema from the approved reference."""
    from src.llm.extraction_schema import build_extraction_schema
    return build_extraction_schema(reference_schema())


def validator_for(schema, precision_first=False):
    """Adapt the actual parser to a JSON-friendly diagnostic display."""
    from src.llm.extraction_schema import parse_extraction

    def validate(raw, profile):
        """Validate only against the current message; never merge or predict."""
        try:
            result = parse_extraction(raw, schema, profile)
        except Exception as exc:
            # Only expected parser rejections may be isolated to a field.
            # Unexpected runtime errors must fail the whole response.
            if precision_first and type(exc).__name__ == "ExtractionError":
                raise FieldRejected(str(exc)) from exc
            raise
        return {"intent": result.intent, "resolved": dict(result.resolved),
                "evidence": dict(result.evidence),
                "missing": list(result.missing),
                "issues": {key: str(value) for key, value in result.issues.items()}}

    return validate


def show_turn(turn):
    """Display request, raw content, validation and runtime telemetry."""
    st.markdown("**Raw response**")
    st.code(turn["inspection"]["raw"], language="json")
    info = turn["inspection"]
    st.write("Validation:", info["validation"])
    if info.get("adapter_error"):
        st.error(info["adapter_error"])
    if info.get("normalized_json") is not None:
        with st.expander("Adapted production-contract JSON"):
            st.json(info["normalized_json"])
    if info.get("validation_mode") == "precision_first":
        with st.expander("Precision-first filtering and clarification", expanded=True):
            st.json({key: info.get(key) for key in ("filtered_json", "rejected_fields",
                    "unresolved_fields", "clarification_questions")})
            if info.get("next_clarification"):
                st.write("Suggested next clarification:", info["next_clarification"])
    if info["validated"] is not None:
        st.json(info["validated"])
    if info["json_error"]:
        st.warning(info["json_error"])
    if turn["metrics"].get("done_reason") == "length":
        st.warning("Generation reached its output limit.")
    st.json(turn["metrics"])
    with st.expander("Exact API request"):
        st.json(turn["request"])
    with st.expander("Raw API response"):
        st.json(turn["response"])
    st.download_button("Export this experiment", json.dumps(turn, indent=2,
                       default=str), file_name="playground_result.json",
                       mime="application/json", key="download_" + str(turn["id"]))


def show_batch(config, prompt, layout, mode, validate, output_contract, preset_version=None,
               validation_mode="strict"):
    """Render independent batch execution and reload persisted reports."""
    st.header("Batch experiments")
    st.info("Every case uses the current instructions and sidebar settings. "
            "Conversation history is always disabled in batch mode.")
    version = st.text_input("Prompt version label",
                            preset_version or config.get({"legacy": "prompt_version", "paired": "paired_prompt_version",
                                        "array": "array_prompt_version"}[output_contract], "custom"),
                            key="batch_version_" + output_contract + "_" + (preset_version or "default"))
    source = st.radio("Test suite source", ["Included regression suite", "Upload JSON", "Manual JSON"])
    raw = batch.SUITE.read_text(encoding="utf-8")
    if source == "Upload JSON":
        uploaded = st.file_uploader("Test suite", type=["json"])
        try:
            raw = uploaded.getvalue().decode("utf-8-sig") if uploaded else ""
        except UnicodeError:
            st.error("Upload a UTF-8 JSON file.")
            raw = ""
    elif source == "Manual JSON":
        raw = st.text_area("Edit suite JSON", raw, height=250)
    suite = None
    if raw:
        try:
            suite = batch.validate_suite(json.loads(raw))
            st.write(f"{len(suite['cases'])} cases loaded")
            st.dataframe([{"id": c["id"], "name": c["name"],
                           "expected fields": len(c["expected"]["resolved"]) if c.get("expected") is not None else None}
                          for c in suite["cases"]])
        except (ValueError, TypeError) as exc:
            st.error(str(exc))
    if st.button("Run all experiments", type="primary", disabled=suite is None):
        bar = st.progress(0)
        status = st.empty()

        def update(completed, total, item):
            """Update progress only after the case is saved."""
            bar.progress(completed / total)
            status.write(f"{completed}/{total}: {item['case']['name']} — {item['score']['status']}")

        try:
            schema = production_format() if mode in ("full", "reduced", "paired_schema") else None
            validator = validator_for(reference_schema(), validation_mode == "precision_first") if validate else None
            run, path = batch.run_batch(suite, config, prompt, layout, mode,
                                        schema, validator, version, progress=update,
                                        output_contract=output_contract, validation_mode=validation_mode)
            st.session_state["last_batch_id"] = run["run_id"]
            st.success(f"Saved to {path}")
        except Exception as exc:
            st.error(f"Batch stopped: {type(exc).__name__}: {exc}. Completed cases remain on disk.")
    # Read disk reports, including those from earlier Streamlit sessions.
    paths = sorted(batch.ROOT.glob("*/batch.json"), reverse=True)
    if not paths:
        return
    ids = [p.parent.name for p in paths]
    latest = st.session_state.get("last_batch_id")
    selected = st.selectbox("Saved batch", ids, index=ids.index(latest) if latest in ids else 0)
    try:
        run = json.loads((batch.ROOT / selected / "batch.json").read_text(encoding="utf-8"))
        report = batch.summary(run)
        st.caption(f"Prompt: {run['prompt_version']} | Model: {run['config']['model']} | "
                   f"Contract: {run.get('output_contract', 'legacy')} | "
                   f"Validation: {run.get('validation_mode', 'strict')}")
        st.write({k: report[k] for k in ("planned", "completed", "pass", "fail", "error", "unscored")})
        if "accepted_micro" in report:
            st.write("Accepted field metrics", report["accepted_micro"])
            st.write("Raw extraction metrics (before filtering)", report["raw_micro"])
        st.dataframe(report["rows"])
        st.download_button("Export batch ZIP", batch.zip_report(run), selected + ".zip", "application/zip")
        st.download_button("Export consolidated JSON", json.dumps(run, indent=2), selected + ".json", "application/json")
        st.download_button("Export summary CSV", batch.csv_report(run), selected + ".csv", "text/csv")
        for item in run["experiments"]:
            with st.expander(f"{item['case']['id']} — {item['score']['status']}"):
                st.json(item)
    except Exception as exc:
        st.error(f"Cannot read saved batch: {type(exc).__name__}: {exc}")


def main():
    """Render a separate, local-only developer interface with isolated history."""
    st.set_page_config(page_title="LLM Playground", layout="wide")
    st.title("Adult Income AI — LLM Playground")
    st.warning("Local development only. Fictional profiles only. No income "
               "prediction, production conversation state or safety acceptance.")
    defaults = core.load_config()
    if "turns" not in st.session_state:
        st.session_state.turns = []
    if "playground_prompt" not in st.session_state:
        st.session_state.playground_prompt = defaults["prompt"]
    with st.sidebar:
        st.header("Experiment settings")
        model = st.text_input("Local model", defaults["model"])
        temperature = st.slider("Temperature", 0.0, 2.0,
                                float(defaults["temperature"]), 0.1)
        context = st.number_input("Context tokens", 512, 32768,
                                  defaults["context_tokens"], step=512)
        output = st.number_input("Output tokens", 64, 8192,
                                 defaults["max_output_tokens"], step=64)
        think = st.checkbox("Thinking", defaults["think"])
        layout = st.selectbox("Message layout", ["combined", "system"],
                              index=["combined", "system"].index(defaults["layout"]))
        output_contract = st.radio("Output contract", ["legacy", "paired", "array"],
                                   index=["legacy", "paired", "array"].index(defaults.get("default_output_contract", "legacy")),
                                   format_func=lambda value: {
                                       "legacy": "Legacy — resolved + evidence",
                                       "paired": "Experimental — paired fields",
                                       "array": "Experimental — field array"
                                   }[value])
        prompt_key = {"legacy": "playground_prompt", "paired": "playground_paired_prompt",
                      "array": "playground_array_prompt"}[output_contract]
        configured_prompt = defaults[{"legacy": "prompt", "paired": "paired_prompt",
                                      "array": "array_prompt"}[output_contract]]
        preset_version = None
        if output_contract == "array":
            # Keep the control and candidate editors independent.
            preset_version = st.selectbox("Array prompt preset", [
                defaults["array_prompt_version"],
                defaults["array_evidence_first_prompt_version"],
            ], index=1 if defaults.get("default_array_preset") == defaults["array_evidence_first_prompt_version"] else 0)
            if preset_version == defaults["array_evidence_first_prompt_version"]:
                prompt_key = "playground_array_evidence_first_prompt"
                configured_prompt = defaults["array_evidence_first_prompt"]
        if prompt_key not in st.session_state:
            st.session_state[prompt_key] = configured_prompt
        modes = {"legacy": ["none", "json", "full", "reduced"],
                 "paired": ["none", "json", "paired_schema"],
                 "array": ["none", "json"]}[output_contract]
        mode = st.selectbox("Output format", modes,
                            index=modes.index(defaults["format"] if defaults["format"] in modes else "json"),
                            key="enforcement_" + output_contract)
        history = st.checkbox("Include previous turns", defaults["history"])
        validate = st.checkbox("Run production parser", defaults["validate"])
        validation_mode = "strict"
        if output_contract == "array" and validate:
            validation_mode = st.radio("Validation strategy", ["strict", "precision_first"],
                index=1 if defaults.get("default_validation_mode") == "precision_first" else 0,
                format_func=lambda value: {"strict": "Strict — whole response",
                    "precision_first": "Precision-first — field filtering"}[value])
            if validation_mode == "precision_first":
                st.caption("Nulls and rejected fields remain unresolved. No prediction or conversation-state update.")
        if st.button("Clear conversation and results"):
            st.session_state.turns = []
        if st.button("Restore configured prompt"):
            st.session_state[prompt_key] = configured_prompt
        if st.button("Load production prompt", disabled=output_contract != "legacy"):
            try:
                from src.llm.prompts import build_extraction_prompt
                st.session_state.playground_prompt = build_extraction_prompt(
                    reference_schema())
            except Exception as exc:
                st.error(f"Cannot load production prompt: {type(exc).__name__}")
    prompt = st.text_area("Editable instructions", height=280,
                          key=prompt_key)
    config = {**defaults, "model": model, "temperature": temperature,
              "context_tokens": context, "max_output_tokens": output,
              "think": think}
    testing = st.radio("Testing mode", ["Individual", "Batch"], horizontal=True)
    if testing == "Batch":
        show_batch(config, prompt, layout, mode, validate, output_contract, preset_version, validation_mode)
        return
    profile = st.text_area("Fictional user message", defaults["profile"], height=130)
    if st.session_state.turns:
        st.download_button("Export all individual experiments",
                           json.dumps(st.session_state.turns, indent=2),
                           "playground_experiments.json", "application/json")
    signature = json.dumps([config, prompt, layout, mode, validate, history, output_contract, validation_mode],
                           sort_keys=True)
    if st.button("Send to Ollama", type="primary"):
        if not model or "cloud" in model.lower() or ":" not in model:
            st.error("Use an explicitly tagged local model, not a cloud model.")
        elif not profile.strip():
            st.error("Enter a fictional message.")
        else:
            try:
                # Do not mix historical messages across changed settings.
                previous = []
                if history:
                    for turn in reversed(st.session_state.turns):
                        if turn["signature"] != signature:
                            break
                        previous.insert(0, turn)
                messages = []
                for turn in previous:
                    if turn["metrics"].get("done") is True and turn["metrics"].get(
                            "done_reason") != "length":
                        messages.extend([turn["request"]["messages"][-1],
                                         {"role": "assistant", "content":
                                          turn["inspection"]["raw"]}])
                schema = production_format() if mode in ("full", "reduced", "paired_schema") else None
                validator = validator_for(reference_schema(), validation_mode == "precision_first") if validate else None
                request = core.make_request(config, prompt, profile, layout,
                                            mode, schema, messages, output_contract=output_contract)
                with st.spinner("Generating local response..."):
                    response = core.call_ollama(request, defaults["timeout_seconds"])
                inspection = core.inspect_response(response, profile, validator, output_contract, validation_mode)
                st.session_state.turns.append({
                    "id": len(st.session_state.turns), "signature": signature,
                    "profile": profile, "output_contract": output_contract,
                    "request": request, "response": response,
                    "inspection": inspection, "metrics": core.summarize(response)})
            except Exception as exc:
                st.error(f"Experiment failed: {type(exc).__name__}. "
                         "Check local Ollama and approved reference availability.")
    for turn in reversed(st.session_state.turns):
        with st.container(border=True):
            st.caption(f"Experiment {turn['id'] + 1}")
            st.text(turn["profile"])
            show_turn(turn)


if __name__ == "__main__":
    main()
