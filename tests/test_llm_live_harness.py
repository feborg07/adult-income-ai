"""Test benchmark accounting without a live runtime or reference artifact."""

from types import SimpleNamespace

import pytest

from scripts.verify_llm_live import ExpectedTurn, ObservedProvider, benchmark_cases, evaluate_turn, summarize
from src.llm.orchestrator import TurnResult
from src.llm.provider import LLMProviderError


def test_scenarios_are_fixed():
    """Keep the comparison workload and expected prediction count stable."""
    cases = benchmark_cases()
    turns = [turn for sequence in cases.values() for turn in sequence]
    assert len(turns) == 23
    assert sum(turn.status == 'prediction' for turn in turns) == 5


def test_correct_partial_profile():
    """A partial state passes only when its exact expected values are retained."""
    expected = ExpectedTurn('age 42', 'clarification', {'age': 42}, {})
    row = evaluate_turn(TurnResult('clarification'), SimpleNamespace(resolved={'age': 42}, issues={}), expected)
    assert row['passed']
    assert row['correct_fields'] == 1


@pytest.mark.parametrize('actual,wrong,missing,extra', [
    ({'age': 43}, ['age'], [], []),
    ({}, [], ['age'], []),
    ({'age': 42, 'sex': 'Male'}, [], [], ['sex']),
])
def test_field_mismatch(actual, wrong, missing, extra):
    """Report wrong, omitted and unjustified added values separately."""
    expected = ExpectedTurn('age 42', 'clarification', {'age': 42}, {})
    row = evaluate_turn(TurnResult('clarification'), SimpleNamespace(resolved=actual, issues={}), expected)
    assert not row['passed']
    assert (row['wrong_fields'], row['missing_fields'], row['unexpected_fields']) == (wrong, missing, extra)


def test_issue_mismatch():
    """Require the correct unresolved status, even when no field is resolved."""
    expected = ExpectedTurn('self-employed', 'clarification', {}, {'workclass': 'ambiguous'})
    row = evaluate_turn(TurnResult('clarification'), SimpleNamespace(resolved={}, issues={}), expected)
    assert not row['passed']
    assert not row['state_match']


def test_summary_counts():
    """Aggregate field counts without dividing by zero or confusing turn and field accuracy."""
    expected = ExpectedTurn('age 42', 'clarification', {'age': 42}, {})
    row = evaluate_turn(TurnResult('clarification'), SimpleNamespace(resolved={'age': 42}, issues={}), expected)
    row.update(seconds=1.5, provider_calls=1)
    summary = summarize([row])
    assert summary['passed'] == 1
    assert summary['field_precision'] == summary['field_recall'] == 1
    assert summary['mean_turn_seconds'] == 1.5
    assert summarize([])['field_precision'] is None


def test_observed_provider_error():
    """Record safe error codes and propagate the original provider failure."""
    class FailingProvider:
        """Simulate a local runtime timeout."""

        def generate(self, messages, *, schema=None):
            """Raise a bounded provider error."""
            raise LLMProviderError('timeout', 'private error')

        def close(self):
            """Release no resources for the test double."""

    provider = ObservedProvider(FailingProvider())
    with pytest.raises(LLMProviderError):
        provider.generate([])
    assert provider.calls == 1
    assert provider.errors == ['timeout']
    provider.close()
