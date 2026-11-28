"""Test structured extraction against the actual synthetic fitted schema."""

import json
from dataclasses import FrozenInstanceError

import pytest

from src.llm.extraction_schema import (
    ExtractionError, build_extraction_schema, parse_extraction,
)
from tests.test_inference_schema import schema, schema_artifacts


def test_schema_uses_fitted_domains(schema):
    """Match all canonical domains without requiring a complete profile."""
    contract = build_extraction_schema(schema)
    resolved = contract["properties"]["resolved"]
    assert set(resolved["properties"]) == set(schema.required_features)
    assert "fnlwgt" not in resolved["properties"]
    assert resolved["additionalProperties"] is False
    assert "required" not in resolved
    assert contract["required"] == ["intent", "resolved", "evidence"]
    for field in schema.fields:
        prop = resolved["properties"][field.name]
        if field.kind == "integer":
            assert prop == {"type": "integer", "minimum": field.minimum, "maximum": field.maximum}
        else:
            assert prop["enum"] == list(field.categories)
        candidate = contract["properties"]["ambiguous"]["properties"][field.name]
        assert candidate["properties"]["candidates"]["items"] == prop


def test_partial_extraction(schema):
    """Accept valid facts and calculate only genuinely missing fields."""
    result = parse_extraction(json.dumps({
        "intent": "provide_information",
        "resolved": {"age": 35, "education": "Bachelors"},
        "evidence": {"age": "35", "education": "bachelor's degree"},
        "ambiguous": {"workclass": {"original_value": "self-employed", "candidates": [
            "Self-emp-inc", "Self-emp-not-inc"]}},
    }), schema, "I am 35, have a bachelor's degree and am self-employed.")
    assert dict(result.resolved) == {"age": 35, "education": "Bachelors"}
    assert result.issues["workclass"].status == "ambiguous"
    assert result.issues["workclass"].candidates == ("Self-emp-inc", "Self-emp-not-inc")
    assert len(result.missing) == 9
    assert not {"age", "education", "education-num", "workclass"} & set(result.missing)


def test_empty_extraction(schema):
    """Compute twelve independent missing fields for an empty extraction."""
    result = parse_extraction('{"intent": "greeting", "resolved":{},"evidence":{}}', schema, "Hello")
    assert len(result.missing) == 12
    assert "education" in result.missing and "education-num" not in result.missing


@pytest.mark.parametrize("value", [True, 35.0, "35", 16, 91, None])
def test_strict_numeric_validation(schema, value):
    """Reject coercion and out-of-domain numerical values."""
    with pytest.raises(ExtractionError):
        parse_extraction(json.dumps({"intent": "provide_information", "resolved": {"age": value}, "evidence": {"age": "35"}}), schema, "35")


@pytest.mark.parametrize("name,value", [
    ("fnlwgt", 1), ("income", ">50K"), ("race", "Unknown"),
    ("sex", "male"), ("workclass", "Imaginary-sector"), ("education", "College"),
])
def test_unknown_fields_and_categories(schema, name, value):
    """Reject noncanonical categories and prohibited fields."""
    with pytest.raises(ExtractionError):
        parse_extraction(json.dumps({"intent": "provide_information", "resolved": {name: value}, "evidence": {name: "text"}}), schema, "text")


@pytest.mark.parametrize("raw", [
    "not JSON", '```json\n{}\n```', "[]", "null", "{}", '{"intent": "provide_information", "resolved":{}}',
    '{"intent": "provide_information", "resolved":{},"evidence":{},"missing":[]}',
    '{"intent": "provide_information", "resolved":{"age":35,"age":40},"evidence":{"age":"35"}}',
    '{"intent": "provide_information", "resolved":{},"resolved":{},"evidence":{}}',
    '{"intent": "provide_information", "resolved":[],"evidence":{}}',
    '{"intent": "provide_information", "resolved":{},"evidence":{},"declined":{"race":{"original_value":"text","extra":1}}}',
    '{"intent": "provide_information", "resolved":{"age":35},"evidence":{"age":false}}',
])
def test_malformed_envelopes(schema, raw):
    """Fail closed on malformed JSON, duplicates and unexpected structure."""
    with pytest.raises(ExtractionError):
        parse_extraction(raw, schema, "text 35")


@pytest.mark.parametrize("evidence", [{}, {"age": "fabricated"}, {"age": " "}, {"age": "35", "sex": "35"}])
def test_evidence_validation(schema, evidence):
    """Require exactly one literal quote for every resolved fact."""
    with pytest.raises(ExtractionError):
        parse_extraction(json.dumps({"intent": "provide_information", "resolved": {"age": 35}, "evidence": evidence}), schema, "35")


@pytest.mark.parametrize("candidates", [["Private"], ["Private", "Private"], ["Private", "invalid"], [1, 2]])
def test_invalid_ambiguity(schema, candidates):
    """Require distinct valid alternatives for ambiguous fields."""
    raw = {"intent": "provide_information", "resolved": {}, "evidence": {}, "ambiguous": {
        "workclass": {"original_value": "work", "candidates": candidates}}}
    with pytest.raises(ExtractionError):
        parse_extraction(json.dumps(raw), schema, "work")


def test_unresolved_statuses(schema):
    """Retain declined, conflicting and invalid fields without treating them as missing."""
    raw = {"intent": "provide_information", "resolved": {}, "evidence": {},
           "declined": {"race": {"original_value": "prefer not to say"}},
           "invalid": {"hours-per-week": {"original_value": "120 hours"}},
           "conflicting": {"age": {"original_value": "35 or 40"}}}
    result = parse_extraction(json.dumps(raw), schema, "prefer not to say; 120 hours; 35 or 40")
    assert {k: v.status for k, v in result.issues.items()} == {
        "race": "declined", "hours-per-week": "invalid", "age": "conflicting"}
    assert not set(result.issues) & set(result.missing)
    assert not result.resolved


@pytest.mark.parametrize("sections", [
    {"intent": "provide_information", "resolved": {"age": 35}, "evidence": {"age": "35"}, "invalid": {"age": {"original_value": "35"}}},
    {"intent": "provide_information", "resolved": {}, "evidence": {}, "declined": {"race": {"original_value": "35"}}, "invalid": {"race": {"original_value": "35"}}},
    {"intent": "provide_information", "resolved": {}, "evidence": {}, "invalid": {"fnlwgt": {"original_value": "35"}}},
    {"intent": "provide_information", "resolved": {}, "evidence": {}, "invalid": {"age": {"original_value": "fake"}}},
])
def test_status_exclusivity_and_issue_evidence(schema, sections):
    """Reject overlapping statuses, unknown issue fields and unsupported quotes."""
    with pytest.raises(ExtractionError):
        parse_extraction(json.dumps(sections), schema, "35")


def test_education_consistency(schema):
    """Reject incompatible education representations rather than silently choosing one."""
    raw = {"intent": "provide_information", "resolved": {"education": "Bachelors", "education-num": 14},
           "evidence": {"education": "bachelor", "education-num": "14"}}
    with pytest.raises(ExtractionError):
        parse_extraction(json.dumps(raw), schema, "bachelor 14")
    raw["resolved"]["education-num"] = 13
    raw["evidence"]["education-num"] = "13"
    result = parse_extraction(json.dumps(raw), schema, "bachelor 13")
    assert "education" not in result.missing
    assert "education-num" not in result.missing


def test_result_immutable(schema):
    """Prevent mutation of accepted facts and result metadata."""
    result = parse_extraction('{"intent": "provide_information", "resolved":{"age":35},"evidence":{"age":"35"}}', schema, "35")
    with pytest.raises(TypeError):
        result.resolved["age"] = 40
    with pytest.raises(FrozenInstanceError):
        result.missing = ()


@pytest.mark.parametrize("name,value,quote", [
    ("race", "Asian-Pac-Islander", "I was born in India"),
    ("sex", "Male", "my name is John"),
    ("sex", "Male", "I am female"),
    ("age", 40, "35"),
])
def test_obvious_evidence_mismatch(schema, name, value, quote):
    """Reject bare numeric contradictions and sensitive values inferred from proxies."""
    raw = {"intent": "provide_information", "resolved": {name: value}, "evidence": {name: quote}}
    with pytest.raises(ExtractionError):
        parse_extraction(json.dumps(raw), schema, quote)


def test_explicit_sensitive_labels(schema):
    """Accept literal sensitive categories explicitly supplied in a fictional profile."""
    raw = {"intent": "provide_information", "resolved": {"race": "White", "sex": "Female"},
           "evidence": {"race": "race: white", "sex": "sex: female"}}
    result = parse_extraction(json.dumps(raw), schema, "Synthetic profile: race: white, sex: female")
    assert dict(result.resolved) == raw["resolved"]
