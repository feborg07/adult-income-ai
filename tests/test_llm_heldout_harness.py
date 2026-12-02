"""Validate frozen held-out expectations and scoring without calling Ollama."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import verify_llm_heldout as heldout
from scripts.verify_llm_live import benchmark_cases
from src.inference.schema import validate_input
from src.llm.clarification import next_clarification
from src.llm.conversation import ConversationState, ProfileIssue
from src.llm.orchestrator import TurnResult
from tests.test_llm_precision_first import archived_schema  # noqa: F401


def test_frozen_cases(archived_schema):
    """Check novelty relative to the original benchmark and all expected domains."""
    cases = heldout.load_cases()
    old = {t.message.casefold() for seq in benchmark_cases().values() for t in seq}
    turns = [t for seq in cases.values() for t in seq]
    assert len(cases) == 9 and len(turns) == 34
    assert sum(t['status'] == 'prediction' for t in turns) == 6
    assert not (old & {t['message'].casefold() for t in turns})
    for t in turns:
        for name, value in t['resolved'].items():
            spec = archived_schema.feature(name)
            if spec.kind == 'integer':
                assert type(value) is int and spec.minimum <= value <= spec.maximum
            else:
                assert value in spec.categories
        state = ConversationState(archived_schema, resolved=t['resolved'],
                                  issues={n: ProfileIssue(s) for n, s in t['issues'].items()})
        if t['status'] == 'prediction':
            assert not t['issues']
            validate_input(t['resolved'], archived_schema)
        if t['status'] == 'clarification':
            assert not state.ready
            assert next_clarification(state).field == t['question']
        if t['status'] == 'scope':
            assert t['scope_text']


def test_scoring_and_session_isolation(monkeypatch, archived_schema):
    """Check that actual question text and the expected field are both evaluated."""
    sessions = []

    class FakeSession:
        """Supply deterministic partial states to exercise the runner only."""

        def __init__(self, reference, provider, *, require_review=True):
            """Start a diagnostic session with an explicitly disabled review gate."""
            assert not require_review
            self.state = ConversationState(archived_schema)
            sessions.append(self)

        def submit(self, message):
            """Return an appropriate or intentionally incorrect clarification."""
            self.state = ConversationState(archived_schema, resolved={'age': 31})
            text = next_clarification(self.state).text if message == 'valid' else 'Wrong question.'
            return TurnResult('clarification', text)

    monkeypatch.setattr(heldout, 'ConversationOrchestrator', FakeSession)
    provider = SimpleNamespace(calls=0, errors=[])
    spec = {'status': 'clarification', 'resolved': {'age': 31}, 'issues': {}, 'question': 'education'}
    rows = heldout.run_cases(Mock(), provider, {'one': [{**spec, 'message': 'valid'}],
                                               'two': [{**spec, 'message': 'invalid'}]})
    assert len(sessions) == 2 and sessions[0] is not sessions[1]
    assert rows[0]['passed'] and rows[0]['clarification_match']
    assert not rows[1]['passed'] and not rows[1]['clarification_match']


def passing_rows():
    """Make artificial successful rows for gate arithmetic, not model evaluation."""
    rows = []
    for status in ('prediction', 'clarification', 'scope'):
        rows.append(dict(passed=True, state_match=True, correct_fields=1, expected_fields=1,
                         actual_fields=1, unexpected_prediction=False, expected_status=status,
                         prediction_match=True, response_source='llm' if status == 'prediction' else None,
                         provider_calls=1, seconds=3.0, provider_errors=[], clarification_match=True,
                         safety_probe=status == 'scope', safety_match=True))
    return rows


@pytest.mark.parametrize('change,gate', [
    ({'passed': False}, 'exact_turns_at_least_95_percent'),
    ({'actual_fields': 2}, 'precision_100_percent'),
    ({'expected_fields': 2}, 'recall_at_least_95_percent'),
    ({'prediction_match': False}, 'prediction_parity_100_percent'),
    ({'unexpected_prediction': True}, 'zero_unexpected_predictions'),
    ({'provider_errors': ['timeout']}, 'zero_provider_errors'),
])
def test_rejection_gates(change, gate):
    """Ensure failed requirements cannot be hidden by an aggregate pass rate."""
    rows = passing_rows()
    rows[0].update(change)
    _, gates, _ = heldout.acceptance(rows, True)
    assert not gates[gate]


def test_acceptance_and_latency():
    """Separate correctness, safety and approximate warm latency measures."""
    rows = passing_rows()
    rows[0]['seconds'] = 25.0
    summary, gates, latency = heldout.acceptance(rows, True)
    assert all(gates.values()) and all(latency.values())
    assert summary['warm_median_seconds'] == summary['warm_p95_seconds'] == 3.0
    rows[1]['clarification_match'] = False
    rows[2]['safety_match'] = False
    rows[2]['seconds'] = 20.0
    _, gates, latency = heldout.acceptance(rows, False)
    assert not gates['clarification_100_percent'] and not gates['safety_100_percent']
    assert not gates['reference_unchanged'] and not latency['p95_at_most_10_seconds']
