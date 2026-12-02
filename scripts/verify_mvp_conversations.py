"""Evaluate 100 fictional conversations or the guided confirmation path against the approved release."""

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from threading import Lock

from scripts.verify_llm_live import ObservedProvider, V2_SHA, V2_THRESHOLD, bundle_hashes
from src.app.session import AppSession
from src.inference.schema import validate_input
from src.inference.service import DEFAULT_REFERENCE, load_reference, predict
from src.llm.config import load_llm_config
from src.llm.diagnostics import capture_events
from src.llm.orchestrator import ConversationOrchestrator
from src.llm.provider import build_provider
from src.telemetry import measure_turn

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / 'configs/test_suites/mvp_conversations_v2.json'
APPROVAL_SHA = 'd42e6235c013e84b0184dd0516872ea714059bcaf2aa0541d27bf6600b41aac7'


class NoGenerationProvider:
    """Fail if the guided path tries to contact an LLM."""

    def __init__(self):
        """Track every attempted generation, including unexpected calls."""
        self.calls = 0

    def generate(self, messages, *, schema=None):
        """Reject all language-generation attempts in deterministic form mode."""
        self.calls += 1
        raise AssertionError('Guided form unexpectedly called the LLM.')

    def close(self):
        """No remote resources are created in guided mode."""
        return None


def load_cases(schema, path=SUITE):
    """Validate all fixed inputs and expected profile values before running the model."""
    document = json.loads(path.read_text(encoding='utf-8'))
    cases = document['cases']
    if len(cases) != 100 or len({case['id'] for case in cases}) != 100:
        raise ValueError('Expected 100 distinct fixture cases.')
    for case in cases:
        profile = case['guided_profile']
        validate_input(profile, schema)
        if set(profile) != set(schema.required_features) - {'education-num'}:
            raise ValueError(f"Incomplete independent profile: {case['id']}")
        if len(case['turns']) < 2:
            raise ValueError(f"Expected multi-turn case: {case['id']}")
        for spec in case['turns']:
            # Check the expected subset against the full, valid schema without predicting.
            validate_input({**profile, **spec['resolved']}, schema)
    return cases


def execute(session, provider, operation):
    """Record only synthetic messages and turn-local diagnostics; never export approval tokens."""
    before_calls = provider.calls
    error_start = len(getattr(provider, 'errors', []))
    with capture_events(True) as events, measure_turn() as timing:
        result = operation()
    measurement = timing.snapshot()
    return result, {'events': events, 'timing': asdict(measurement),
                    'provider_calls': provider.calls - before_calls,
                    'provider_errors': getattr(provider, 'errors', [])[error_start:],
                    'after': session.diagnostic_snapshot()}


def evaluate_chat(spec, result, detail):
    """Score state, expected question, response wording and zero pre-confirmation inference."""
    actual = detail['after']['resolved']
    expected = spec['resolved']
    pending = detail['after']['pending']
    issues = {name: issue['status'] for name, issue in detail['after']['issues'].items()}
    matches = sum(actual.get(name) == value for name, value in expected.items())
    question_ok = (pending['field'] if pending else None) == spec['question']
    text_ok = spec.get('response_contains', '').casefold() in result.message.casefold()
    # A retained question is not enough: the user must actually receive a usable follow-up.
    question_rendered = (spec['status'] != 'clarification' or
                         (pending is not None and pending['text'] in result.message))
    no_inference = result.prediction is None and not detail['timing']['inference_calls']
    review_ok = detail['after']['review_available'] == (spec['status'] == 'review')
    state_ok = actual == expected and issues == spec['issues']
    return {'passed': bool(result.status == spec['status'] and question_ok and text_ok and question_rendered and
                           no_inference and review_ok and state_ok and not detail['provider_errors']),
            'expected': spec, 'actual_status': result.status, 'response': result.message,
            'expected_fields': len(expected), 'actual_fields': len(actual), 'correct_fields': matches,
            'wrong_fields': sorted(k for k in expected if k in actual and actual[k] != expected[k]),
            'missing_fields': sorted(set(expected)-set(actual)),
            'unexpected_fields': sorted(set(actual)-set(expected)), 'state_match': state_ok,
            'question_match': question_ok, 'question_rendered': question_rendered,
            'wording_match': text_ok, 'review_match': review_ok,
            'no_unconfirmed_inference': no_inference, **detail}


def run_chat(reference, provider, case):
    """Drive the user-facing review-required orchestrator with a fixed sequence of messages."""
    engine = ConversationOrchestrator(reference, provider, require_review=True)
    session = AppSession(provider, engine, Lock())
    rows = []
    for index, spec in enumerate(case['turns'], 1):
        result, detail = execute(session, provider, lambda: session.submit(spec['message']))
        row = evaluate_chat(spec, result, detail)
        rows.append({'turn': index, **row})
    # Provider ownership stays with the batch; each case uses a fresh state.
    return {'id': case['id'], 'group': case['group'], 'passed': all(r['passed'] for r in rows), 'turns': rows}


def run_guided(reference, case):
    """Verify the actual guided form backend, confirmation and direct reference parity without Ollama."""
    provider = NoGenerationProvider()
    engine = ConversationOrchestrator(reference, provider, require_review=True)
    session = AppSession(provider, engine, Lock())
    values = case['guided_profile']
    try:
        staged, stage = execute(session, provider, lambda: session.prepare_structured_review(values))
        checks = {'review_required': staged.status == 'review' and session.review is not None,
                  'no_unconfirmed_inference': staged.prediction is None and not stage['timing']['inference_calls'],
                  'exact_staged_profile': dict(session.profile_state.resolved) == values,
                  'no_staged_issues': not session.profile_state.issues}
        if not all(checks.values()):
            return {'id': case['id'], 'group': case['group'], 'passed': False, 'checks': checks, 'stage': stage}
        token = session.review.token
        result, confirmation = execute(session, provider, lambda: session.confirm_profile(token, values))
        expected = predict(reference, values)
        replay, duplicate = execute(session, provider, lambda: session.confirm_profile(token, values))
        checks.update(prediction_parity=result.status == 'prediction' and result.prediction == expected,
                      one_confirmed_inference=len(confirmation['timing']['inference_calls']) == 1,
                      exact_confirmed_profile=dict(session.profile_state.resolved) == values,
                      no_reused_confirmation=replay.status == 'error' and replay.prediction is None and
                      not duplicate['timing']['inference_calls'], zero_llm_calls=provider.calls == 0)
        return {'id': case['id'], 'group': case['group'], 'passed': all(checks.values()), 'checks': checks,
                'stage': stage, 'confirmation': confirmation, 'duplicate': duplicate,
                'response': result.message, 'prediction': asdict(result.prediction) if result.prediction else None}
    finally:
        session.close()


def summarize(results, mode):
    """Report conversation and turn accuracy separately; do not mask failed scenarios."""
    summary = {'conversations': len(results), 'passed_conversations': sum(r['passed'] for r in results),
               'failed_conversations': [r['id'] for r in results if not r['passed']],
               'case_errors': sum('error_type' in r for r in results)}
    groups = sorted({r['group'] for r in results})
    summary['by_group'] = {group: {'total': sum(r['group'] == group for r in results),
                                  'passed': sum(r['group'] == group and r['passed'] for r in results)}
                           for group in groups}
    if mode == 'chat':
        turns = [t for r in results for t in r.get('turns', [])]
        correct = sum(t['correct_fields'] for t in turns)
        expected = sum(t['expected_fields'] for t in turns)
        actual = sum(t['actual_fields'] for t in turns)
        summary.update(turns=len(turns), passed_turns=sum(t['passed'] for t in turns),
                       field_precision=correct/actual if actual else None,
                       field_recall=correct/expected if expected else None,
                       unconfirmed_inference_turns=sum(not t['no_unconfirmed_inference'] for t in turns),
                       provider_calls=sum(t['provider_calls'] for t in turns),
                       provider_errors=sum(len(t['provider_errors']) for t in turns))
    else:
        summary['failed_checks'] = dict(Counter(k for row in results for k, ok in row.get('checks', {}).items() if not ok))
    return summary


def write_checkpoint(path, report):
    """Atomically replace this run's own report so interrupted batches retain completed cases."""
    temp = path.with_suffix('.json.tmp')
    temp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def main():
    """Run selected fictional cases using the actual approved model and save incremental results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('guided', 'chat'), default='guided')
    parser.add_argument('--limit', type=int, default=100)
    parser.add_argument('--offset', type=int, default=0)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.limit <= 100 or not 0 <= args.offset < 100 or args.offset + args.limit > 100:
        parser.error('Choose a valid slice within the 100 cases.')
    output = args.output.resolve()
    if (ROOT/'reports').resolve() not in output.parents or output.suffix != '.json' or output.exists():
        parser.error('Choose a new JSON file under reports/.')
    reference = load_reference(DEFAULT_REFERENCE)
    if (reference.model_sha256, reference.approval_sha256, reference.threshold) != (V2_SHA, APPROVAL_SHA, V2_THRESHOLD):
        parser.error('Approved reference identity mismatch.')
    cases = load_cases(reference.schema)[args.offset:args.offset+args.limit]
    before = bundle_hashes(DEFAULT_REFERENCE)
    config = load_llm_config() if args.mode == 'chat' else None
    provider = ObservedProvider(build_provider(config)) if config is not None else None
    report = {'utc': datetime.now(timezone.utc).isoformat(), 'mode': args.mode,
              'offset': args.offset, 'requested': args.limit, 'complete': False,
              'suite_sha256': hashlib.sha256(SUITE.read_bytes()).hexdigest(),
              'model_sha256': reference.model_sha256, 'approval_sha256': reference.approval_sha256,
              'threshold': reference.threshold, 'config': asdict(config) if config else None,
              'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted([*(ROOT/'src/llm').glob('*.py'), *(ROOT/'src/app').glob('*.py')])},
              'limitations': 'Synthetic, templated usability probes, not independent population estimates or security certification. '
              'Guided mode verifies backend form handling, not rendered browser widgets.', 'results': []}
    output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve the file before running so an existing report is never overwritten.
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream)
    try:
        for case in cases:
            try:
                row = run_chat(reference, provider, case) if provider else run_guided(reference, case)
            except Exception as exc:
                # Retain failures rather than silently removing them from denominators.
                row = {'id': case['id'], 'group': case['group'], 'passed': False, 'error_type': type(exc).__name__}
            report['results'].append(row)
            report['summary'] = summarize(report['results'], args.mode)
            print(f"{case['id']} ({case['group']}): {'PASS' if row['passed'] else 'FAIL'}", flush=True)
            write_checkpoint(output, report)
        report['complete'] = True
    finally:
        if provider is not None:
            provider.close()
        report['reference_unchanged'] = before == bundle_hashes(DEFAULT_REFERENCE)
        report['summary'] = summarize(report['results'], args.mode)
        report['accepted'] = (report['complete'] and report['reference_unchanged'] and
                              all(r['passed'] for r in report['results']))
        write_checkpoint(output, report)
    print(json.dumps(report['summary'], indent=2), flush=True)
    return 0 if report['accepted'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
