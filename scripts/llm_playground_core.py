"""Local-only experimental request construction and inspection; no inference."""

import json
from pathlib import Path
from typing import Any

import httpx

from scripts.llm_playground_contracts import parse_paired, build_paired_schema, parse_array
from scripts.llm_playground_validation import filter_fields

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "llm_playground.json"
URL = "http://127.0.0.1:11434/api/chat"


def load_config() -> dict[str, Any]:
    """Read editable playground defaults from disk."""
    return json.loads(CONFIG.read_text(encoding="utf-8"))


def make_request(config, prompt, profile, layout, mode, schema=None,
                 history=(), output_contract="legacy"):
    """Build a standalone Ollama request with explicit experimental controls."""
    if output_contract not in ("legacy", "paired", "array"):
        raise ValueError("Unsupported output contract")
    if output_contract == "paired" and mode not in ("json", "none", "paired_schema"):
        raise ValueError("Paired output requires generic JSON, paired_schema or no enforcement.")
    if output_contract == "array" and mode not in ("json", "none"):
        raise ValueError("Array output requires generic JSON or no enforcement.")
    if mode == "paired_schema" and output_contract != "paired":
        raise ValueError("Paired schema requires paired output.")
    if layout == "combined":
        messages = [*history, {
            "role": "user", "content": prompt + " Profile: " + profile
        }]
    elif layout == "system":
        messages = [{"role": "system", "content": prompt}, *history,
                    {"role": "user", "content": profile}]
    else:
        raise ValueError("Unsupported message layout")
    request = {
        "model": config["model"], "messages": messages,
        "stream": False, "think": config["think"],
        "options": {"temperature": config["temperature"],
                    "num_ctx": config["context_tokens"],
                    "num_predict": config["max_output_tokens"]},
    }
    if mode == "json":
        request["format"] = "json"
    elif mode == "paired_schema":
        if not isinstance(schema, dict):
            raise ValueError("A production schema is required")
        request["format"] = build_paired_schema(schema)
    elif mode in ("full", "reduced"):
        if not isinstance(schema, dict):
            raise ValueError("A production schema is required")
        if mode == "reduced":
            # Copy only the envelope; preserve the original schema unchanged.
            schema = {**schema, "properties": {
                key: schema["properties"][key]
                for key in ("intent", "resolved", "evidence")
            }}
        request["format"] = schema
    elif mode != "none":
        raise ValueError("Unsupported format mode")
    return request


def call_ollama(request, timeout):
    """Submit one local non-streaming request without proxies or redirects."""
    with httpx.Client(trust_env=False, follow_redirects=False,
                      timeout=timeout) as client:
        response = client.post(URL, json=request)
        response.raise_for_status()
        result = response.json()
    if not isinstance(result, dict) or not isinstance(
            result.get("message", {}).get("content"), str):
        raise ValueError("Unexpected Ollama response structure")
    return result


def summarize(result):
    """Convert optional Ollama nanosecond telemetry into seconds."""
    return {
        "done": result.get("done"), "done_reason": result.get("done_reason"),
        "input_tokens": result.get("prompt_eval_count"),
        "cached_input_tokens": result.get("prompt_eval_cached_count"),
        "output_tokens": result.get("eval_count"),
        **{key + "_seconds": result[key] / 1e9
           for key in ("total_duration", "load_duration",
                       "prompt_eval_duration", "eval_duration")
           if isinstance(result.get(key), (int, float))},
    }


def inspect_response(result, profile, validator=None, output_contract="legacy",
                     validation_mode="strict"):
    """Inspect raw JSON and optionally invoke the real extraction parser."""
    if validation_mode not in ("strict", "precision_first"):
        raise ValueError("Unsupported validation mode")
    if validation_mode == "precision_first" and (output_contract != "array" or validator is None):
        raise ValueError("Precision-first validation requires array output and the production parser.")
    raw = result["message"]["content"]
    inspection = {"raw": raw, "json": None, "json_error": None,
                  "validation": "not requested", "validated": None}
    try:
        inspection["json"] = json.loads(raw)
    except ValueError as exc:
        inspection["json_error"] = str(exc)
    if validation_mode == "precision_first":
        inspection.update(validation_mode=validation_mode, filtered_json=None,
                          rejected_fields={}, unresolved_fields=[], clarification_questions={},
                          next_clarification=None)
    validation_raw = raw
    if output_contract in ("paired", "array"):
        inspection.update(output_contract=output_contract, normalized_json=None,
                          adapter_error=None)
        try:
            normalized = (parse_paired if output_contract == "paired" else parse_array)(raw)
            validation_raw = json.dumps(normalized, ensure_ascii=False, allow_nan=False)
            inspection["normalized_json"] = normalized
        except (ValueError, TypeError) as exc:
            inspection["adapter_error"] = str(exc)
            inspection["validation"] = f"rejected: {output_contract} contract: " + str(exc)
            return inspection
    elif output_contract != "legacy":
        raise ValueError("Unsupported output contract")
    if validator is not None:
        if result.get("done") is not True or result.get("done_reason") == "length" or (
                validation_mode == "precision_first" and result.get("done_reason") != "stop"):
            inspection["validation"] = "not run: incomplete generation"
        else:
            try:
                if validation_mode == "precision_first":
                    filtered, verified, rejected, missing, questions = filter_fields(
                        inspection["normalized_json"], profile, validator)
                    inspection.update(filtered_json=filtered, validated=verified,
                                      rejected_fields=rejected, unresolved_fields=missing,
                                      clarification_questions=questions,
                                      next_clarification=next((questions[name] for name in rejected
                                          if name in questions), next(iter(questions.values()), None)))
                else:
                    inspection["validated"] = validator(validation_raw, profile)
                inspection["validation"] = "accepted"
            except Exception as exc:
                # Diagnostic only: never turn rejection into accepted state.
                inspection["validation"] = f"rejected: {type(exc).__name__}: {exc}"
    return inspection
