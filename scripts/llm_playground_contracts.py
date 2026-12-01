"""Experimental output contracts; no semantic repair or production changes."""

import json
from copy import deepcopy


class ContractError(ValueError):
    """Signal malformed experimental output without dropping any fields."""


def _unique_object(pairs):
    """Reject duplicate JSON keys at every nesting level."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ContractError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    """Reject nonstandard JSON numeric constants."""
    raise ContractError(f"Invalid JSON constant: {value}")


def parse_paired(raw):
    """Parse strict JSON and unpack paired fields into the legacy contract.

    Preserve values, field names and evidence exactly. Type, domain, intent
    and semantic checks remain the responsibility of the production parser.
    """
    obj = json.loads(raw, object_pairs_hook=_unique_object,
                     parse_constant=_reject_constant)
    if not isinstance(obj, dict) or set(obj) != {"intent", "fields"}:
        raise ContractError("Expected exactly intent and fields.")
    if not isinstance(obj["intent"], str) or not isinstance(obj["fields"], dict):
        raise ContractError("Expected a string intent and an object fields.")
    resolved, evidence = {}, {}
    for name, entry in obj["fields"].items():
        if not isinstance(entry, dict) or set(entry) != {"value", "evidence"}:
            raise ContractError(f"{name}: expected exactly value and evidence.")
        # Do not normalize, omit, repair or fabricate any returned content.
        resolved[name] = entry["value"]
        evidence[name] = entry["evidence"]
    return {"intent": obj["intent"], "resolved": resolved, "evidence": evidence}


def build_paired_schema(production_schema):
    """Derive optional paired fields with approved domains and required evidence."""
    props = production_schema["properties"]
    values = props["resolved"]["properties"]
    quotes = props["evidence"]["properties"]
    fields = {}
    # The paired prompt deliberately excludes the derived education code.
    for name, domain in values.items():
        if name == "education-num":
            continue
        fields[name] = {
            "type": "object",
            "properties": {"value": deepcopy(domain),
                           "evidence": deepcopy(quotes[name])},
            "required": ["value", "evidence"],
            "additionalProperties": False,
        }
    return {
        "type": "object",
        "properties": {"intent": deepcopy(props["intent"]),
                       "fields": {"type": "object", "properties": fields,
                                  "additionalProperties": False}},
        "required": ["intent", "fields"],
        "additionalProperties": False,
    }


def parse_array(raw):
    """Convert a strict field array to the existing production envelope losslessly."""
    obj = json.loads(raw, object_pairs_hook=_unique_object,
                     parse_constant=_reject_constant)
    if not isinstance(obj, dict) or set(obj) != {"intent", "fields"}:
        raise ContractError("Expected exactly intent and fields.")
    if not isinstance(obj["intent"], str) or not isinstance(obj["fields"], list):
        raise ContractError("Expected a string intent and an array of fields.")
    resolved, evidence = {}, {}
    for entry in obj["fields"]:
        if not isinstance(entry, dict) or set(entry) != {"name", "value", "evidence"}:
            raise ContractError("Expected exactly name, value and evidence.")
        name = entry["name"]
        if not isinstance(name, str) or not name:
            raise ContractError("Expected a nonempty string field name.")
        if name in resolved:
            raise ContractError(f"Duplicate field name: {name}")
        # Preserve unsupported values for the unchanged production validator.
        resolved[name] = entry["value"]
        evidence[name] = entry["evidence"]
    return {"intent": obj["intent"], "resolved": resolved, "evidence": evidence}
