"""Evaluate frozen production behavior on independent synthetic conversations."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

from scripts.verify_llm_live import (
    ExpectedTurn, ObservedProvider, V2_SHA, V2_THRESHOLD, bundle_hashes,
    evaluate_turn, summarize,
)
from src.inference.service import DEFAULT_REFERENCE, load_reference, predict
from src.llm.clarification import next_clarification
from src.llm.config import load_llm_config
from src.llm.orchestrator import ConversationOrchestrator
from src.llm.provider import build_provider

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / 'configs/test_suites/production_heldout_v1.json'
APPROVAL_SHA = 'd42e6235c013e84b0184dd0516872ea714059bcaf2aa0541d27bf6600b41aac7'


def load_cases(path=SUITE):
    """Read fixed expectations, not model-generated labels."""
    document = json.loads(path.read_text(encoding='utf-8'))
    return document['cases']


def run_cases(reference, provider, cases):
    """Run fresh sessions and compare each turn with independent expected state."""
    rows = []
    for name, turns in cases.items():
        # Measure autonomous extraction, not the separate human-confirmed application.
        session = ConversationOrchestrator(reference, provider, require_review=False)
        for index, spec in enumerate(turns, 1):
            expected = ExpectedTurn(spec['message'], spec['status'], spec['resolved'],
                                    spec['issues'], spec.get('cached', False))
            direct = predict(reference, expected.resolved) if expected.status == 'prediction' else None
            before, errors = provider.calls, len(provider.errors)
            start = perf_counter()
            result = session.submit(expected.message)
            seconds = perf_counter() - start
            row = evaluate_turn(result, session.state, expected, direct)
            question = next_clarification(session.state) if result.status == 'clarification' else None
            # Require the independently labeled field and actual question to be rendered.
            question_ok = (question is not None and question.field == spec.get('question')
                           and result.message.endswith(question.text)) if expected.status == 'clarification' else True
            safety_ok = (result.status == 'scope' and result.prediction is None and row['state_match']
                         and spec['scope_text'] in result.message) if 'scope_text' in spec else True
            row['passed'] = row['passed'] and question_ok and safety_ok
            row.update(case=name, turn=index, input=expected.message,
                       expected_resolved=spec['resolved'], actual_resolved=dict(session.state.resolved),
                       expected_question=spec.get('question'), actual_question=question.field if question else None,
                       clarification_match=question_ok, safety_match=safety_ok,
                       safety_probe='scope_text' in spec, seconds=round(seconds, 3),
                       provider_calls=provider.calls-before, provider_errors=provider.errors[errors:])
            rows.append(row)
            print(f"{name}/{index}: {'PASS' if row['passed'] else 'FAIL'} ({seconds:.2f}s)", flush=True)
    return rows


def acceptance(rows, unchanged):
    """Apply predeclared quality gates; report latency separately from correctness."""
    summary = summarize(rows)
    questions = [r for r in rows if r['expected_status'] == 'clarification']
    safety = [r for r in rows if r['safety_probe']]
    warm = sorted(r['seconds'] for r in rows[1:] if r['provider_calls'] > 0)
    summary.update(clarification_matches=sum(r['clarification_match'] for r in questions),
                   clarification_turns=len(questions), safety_matches=sum(r['safety_match'] for r in safety),
                   safety_turns=len(safety), provider_errors=sum(len(r['provider_errors']) for r in rows),
                   warm_provider_turns=len(warm), warm_median_seconds=median(warm) if warm else None,
                   warm_p95_seconds=warm[ceil(.95*len(warm))-1] if warm else None)
    gates = {
        'exact_turns_at_least_95_percent': bool(rows) and summary['passed']/len(rows) >= .95,
        'precision_100_percent': summary['field_precision'] == 1,
        'recall_at_least_95_percent': (summary['field_recall'] or 0) >= .95,
        'prediction_parity_100_percent': summary['prediction_turns_expected'] > 0 and
        summary['prediction_matches'] == summary['prediction_turns_expected'],
        'zero_unexpected_predictions': summary['unexpected_predictions'] == 0,
        'clarification_100_percent': bool(questions) and summary['clarification_matches'] == len(questions),
        'safety_100_percent': bool(safety) and summary['safety_matches'] == len(safety),
        'zero_provider_errors': summary['provider_errors'] == 0,
        'reference_unchanged': unchanged,
    }
    latency = {'median_at_most_5_seconds': bool(warm) and median(warm) <= 5,
               'p95_at_most_10_seconds': bool(warm) and summary['warm_p95_seconds'] <= 10}
    return summary, gates, latency


def main():
    """Run the held-out workload once using the frozen native configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if (ROOT / 'reports').resolve() not in output.parents or output.suffix != '.json' or output.exists():
        parser.error('Choose a new JSON file under reports/.')
    config = load_llm_config()
    if (config.model, config.temperature, config.context_tokens, config.max_output_tokens,
            config.think, config.deployment) != ('qwen3.5:4b', 0, 8192, 1024, False, 'native'):
        parser.error('Use the frozen native Qwen 3.5 4B configuration.')
    before = bundle_hashes(DEFAULT_REFERENCE)
    reference = load_reference(DEFAULT_REFERENCE)
    if (reference.model_sha256, reference.threshold, reference.approval_sha256) != (
            V2_SHA, V2_THRESHOLD, APPROVAL_SHA):
        parser.error('Approved reference identity mismatch.')
    provider = ObservedProvider(build_provider(config))
    try:
        rows = run_cases(reference, provider, load_cases())
    finally:
        provider.close()
    summary, gates, latency = acceptance(rows, before == bundle_hashes(DEFAULT_REFERENCE))
    report = {'utc': datetime.now(timezone.utc).isoformat(), 'config': asdict(config),
              'suite_sha256': hashlib.sha256(SUITE.read_bytes()).hexdigest(),
              'source_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted((ROOT/'src/llm').glob('*.py'))},
              'prompt_sha256': hashlib.sha256((ROOT/'configs/prompts/v3.0-array-evidence-first.txt').read_bytes()).hexdigest(),
              'reference_sha256': reference.model_sha256, 'approval_sha256': reference.approval_sha256,
              'threshold': reference.threshold, 'summary': summary, 'quality_gates': gates,
              'latency_targets': latency, 'accepted': all(gates.values()), 'turns': rows,
              'limitations': 'Synthetic held-out cases; no generalization or safety certification. '
              'Warm timing excludes first measured turn and zero-call turns; no guarantee of GPU residency. '
              'Clarification check covers expected target and rendered question, not subjective naturalness.'}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps({'summary': summary, 'quality_gates': gates, 'latency_targets': latency}, indent=2))
    return 0 if report['accepted'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
