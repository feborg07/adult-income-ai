"""Offline checks for optional paired schema generation and batch integration."""
import copy
import json

import pytest

from scripts import llm_playground_core as core
from scripts import llm_playground_batch as batch
from scripts.llm_playground_contracts import build_paired_schema


@pytest.fixture
def production_schema():
    """Provide representative approved domains without loading model artifacts."""
    domains = {"age": {"type": "integer", "minimum": 17, "maximum": 90},
               "education-num": {"type": "integer", "minimum": 1, "maximum": 16},
               "workclass": {"type": "string", "enum": ["Private", "Self-emp-inc"]}}
    return {"properties": {"intent": {"type": "string", "enum": ["prediction", "provide_information", "reset"]},
                           "resolved": {"properties": domains},
                           "evidence": {"properties": {name: {"type": "string", "minLength": 1} for name in domains}}}}


def test_schema_shape_and_copy(production_schema):
    """Require paired entries but leave each profile field optional."""
    original = copy.deepcopy(production_schema)
    schema = build_paired_schema(production_schema)
    assert schema["required"] == ["intent", "fields"]
    assert schema["additionalProperties"] is False
    fields = schema["properties"]["fields"]
    assert not fields.get("required")
    assert fields["additionalProperties"] is False
    assert set(fields["properties"]) == {"age", "workclass"}
    for name, entry in fields["properties"].items():
        assert entry["required"] == ["value", "evidence"]
        assert entry["additionalProperties"] is False
        assert entry["properties"]["value"] == original["properties"]["resolved"]["properties"][name]
        assert entry["properties"]["evidence"] == {"type": "string", "minLength": 1}
    fields["properties"]["workclass"]["properties"]["value"]["enum"].append("invented")
    assert production_schema == original


def test_schema_request_only_changes_format(production_schema):
    """Hold prompt, messages and generation settings fixed across modes."""
    config = core.load_config()
    args = (config, config["paired_prompt"], "I am 42", "combined")
    baseline = core.make_request(*args, "json", output_contract="paired")
    candidate = core.make_request(*args, "paired_schema", production_schema, output_contract="paired")
    assert candidate.pop("format") == build_paired_schema(production_schema)
    baseline.pop("format")
    assert candidate == baseline


@pytest.mark.parametrize("contract,schema", [("legacy", {}), ("paired", None)])
def test_invalid_configuration(contract, schema):
    """Reject incompatible modes and absent source schemas."""
    with pytest.raises(ValueError):
        core.make_request(core.load_config(), "prompt", "profile", "combined", "paired_schema", schema, output_contract=contract)


def test_schema_batch(production_schema, tmp_path):
    """Send the derived schema, validate adapted data and persist exact requests."""
    config = core.load_config()
    suite = {"suite_name": "schema_test", "cases": [{"id": "test_age", "name": "Age", "profile": "I am 42", "expected": {"intent": "provide_information", "resolved": {"age": 42}}}]}
    def caller(request, timeout):
        """Simulate a response from the local model with enforced pairs."""
        assert request["format"] == build_paired_schema(production_schema)
        return {"done": True, "done_reason": "stop", "message": {"content": '{"intent":"provide_information","fields":{"age":{"value":42,"evidence":"I am 42"}}}'}}
    def validator(raw, profile):
        """Confirm the unchanged production-shaped contract."""
        assert profile == "I am 42"
        assert json.loads(raw) == {"intent": "provide_information", "resolved": {"age": 42}, "evidence": {"age": "I am 42"}}
        return json.loads(raw)
    run, path = batch.run_batch(suite, config, config["paired_prompt"], "combined", "paired_schema", production_schema, validator, root=tmp_path, caller=caller, output_contract="paired")
    assert run["format"] == "paired_schema"
    assert run["experiments"][0]["score"]["status"] == "pass"
    assert json.loads((path / "batch.json").read_text()) == run
