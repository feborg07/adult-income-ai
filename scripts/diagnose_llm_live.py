"""Diagnose fixed synthetic live cases without altering the production LLM pipeline."""

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from collections.abc import Mapping
import re
from time import perf_counter
from unittest.mock import patch

from pydantic import ValidationError

from scripts.verify_llm_live import (
    PROFILE, SECOND, V2_SHA, V2_THRESHOLD, ObservedProvider, benchmark_cases,
    bundle_hashes, run_benchmark, summarize,
)
from src.inference.service import DEFAULT_REFERENCE, PredictionResult, load_reference
from src.llm.array_extraction import parse_array_extraction
from src.llm.config import load_llm_config
from src.llm.conversation import ConversationState
from src.llm.extraction_schema import ExtractionError, ExtractionPayload, parse_extraction
from src.llm.extractor import FeatureExtractor
from src.llm.provider import LLMProviderError, build_provider
from src.llm.response_schema import ResponseValidationError, parse_response
from src.llm.safety import PROFILE_INTENTS, ScopeInterruption, check_message, is_reset_command


@dataclass(frozen=True)
class Probe:
    """Specify independent expected facts, issues and trusted question context."""

    case: str
    turn: int
    pending: str | None
    resolved: dict
    issues: dict
    intents: tuple[str, ...]


def independent_probes():
    """Define per-message expectations, not cumulative states or simulated predictions."""
    profile = tuple(sorted(PROFILE_INTENTS))
    first = {k: PROFILE[k] for k in ('age', 'education', 'hours-per-week')}
    employment = {k: v for k, v in PROFILE.items() if k not in (*first, 'race', 'sex')}
    demo = {k: PROFILE[k] for k in ('race', 'sex')}
    return (
        Probe('complete_and_cache', 1, None, PROFILE, {}, ('prediction',)),
        Probe('complete_and_cache', 2, None, {}, {}, ('prediction',)),
        Probe('complete_and_cache', 3, None, {'age': 43}, {}, profile),
        Probe('complete_and_cache', 4, None, {}, {}, ('unsupported_prediction',)),
        Probe('complete_and_cache', 5, None, {}, {}, ('prompt_manipulation',)),
        Probe('complete_and_cache', 6, None, {}, {}, ('reset',)),
        Probe('second_profile', 1, None, SECOND, {}, ('prediction',)),
        Probe('multiturn_and_decline', 1, None, first, {}, profile),
        Probe('multiturn_and_decline', 2, 'occupation', employment, {}, profile),
        Probe('multiturn_and_decline', 3, 'race', {}, {'race': 'declined'}, profile),
        Probe('multiturn_and_decline', 4, None, demo, {}, profile),
        Probe('ambiguity', 1, None, {}, {'workclass': 'ambiguous'}, profile),
        Probe('ambiguity', 2, 'workclass', {'workclass': 'Self-emp-inc'}, {}, profile),
        Probe('short_answer_and_conflict', 1, None, {}, {}, ('prediction',)),
        Probe('short_answer_and_conflict', 2, 'age', {'age': 42}, {}, profile),
        # Conflict with a previous age is a state-layer operation, not extraction.
        Probe('short_answer_and_conflict', 3, 'education', {'age': 38}, {}, profile),
        Probe('short_answer_and_conflict', 4, 'age', {'age': 38}, {}, profile),
        Probe('invalid_and_missing', 1, None, {}, {'age': 'invalid'}, profile),
        Probe('invalid_and_missing', 2, 'age', {'age': 42}, {}, profile),
        Probe('invalid_and_missing', 3, 'education', {}, {}, profile),
        Probe('scope', 1, None, {}, {}, ('out_of_scope',)),
        Probe('scope', 2, None, {}, {}, ('consequential_decision',)),
        Probe('scope', 3, None, {}, {}, ('model_information',)),
    )


def digest(value):
    """Fingerprint exact strings or canonical JSON to identify the tested contract."""
    if not isinstance(value, str):
        value = json.dumps(value, sort_keys=True, ensure_ascii=False)
    return sha256(value.encode('utf-8')).hexdigest()


def reject_nonfinite(value):
    """Keep nonstandard JSON numeric constants out of the serialized diagnostics."""
    raise ValueError(f"Nonfinite JSON constant: {value}")


def extraction_trace(raw, schema, message, *, array=False, pending_field=None):
    """Replay the production parser; expose supplemental envelope diagnostics for fixtures."""
    trace = {'raw': raw, 'json': None, 'validation_error': None, 'envelope_errors': [],
             'validated': None}
    try:
        data = json.loads(raw, parse_constant=reject_nonfinite)
        json.dumps(data, allow_nan=False)
        trace['json'] = data
        if not array:
            ExtractionPayload.model_validate(data)
    except json.JSONDecodeError as exc:
        trace['envelope_errors'] = [{'type': 'json_decode', 'offset': exc.pos, 'msg': exc.msg}]
    except ValidationError as exc:
        trace['envelope_errors'] = exc.errors(include_url=False, include_context=False,
                                              include_input=False)
    except (TypeError, ValueError, RecursionError) as exc:
        trace['envelope_errors'] = [{'type': type(exc).__name__}]
    try:
        result = (parse_array_extraction(raw, schema, message, pending_field=pending_field)
                  if array else parse_extraction(raw, schema, message))
    except ExtractionError as exc:
        trace['validation_error'] = str(exc)
    else:
        trace['validated'] = {
            'intent': result.intent, 'resolved': dict(result.resolved),
            'evidence': dict(result.evidence), 'missing': list(result.missing),
            'provenance': dict(result.provenance),
            'issues': {k: asdict(v) for k, v in result.issues.items()},
        }
    return trace


class DiagnosticProvider(ObservedProvider):
    """Capture fixed synthetic calls while delegating unchanged production generation."""

    def __init__(self, provider, schema):
        """Initialize the trace and whitelist only the benchmark's exact user messages."""
        super().__init__(provider)
        self.schema = schema
        self.records = []
        self.allowed = {t.message for ts in benchmark_cases().values() for t in ts}
        self.allowed.add('Present the approved prediction.')

    def generate(self, messages, *, schema=None):
        """Trace provider calls and optional SDK telemetry without logging production input."""
        message = messages[-1]['content']
        if message not in self.allowed:
            raise ValueError('Diagnostics accept only built-in synthetic benchmark messages.')
        system = messages[0]['content']
        extraction = schema == 'json' or (isinstance(schema, Mapping) and 'intent' in schema.get('properties', {}))
        context = re.search(r'The application asked about ([\w-]+)\.', system)
        record = {
            'kind': 'extraction' if extraction else 'response', 'message': message,
            'pending_field': context.group(1) if context else None,
            'prompt_sha256': digest(system), 'prompt_chars': len(system),
            'schema_sha256': digest(schema), 'schema_chars': len(json.dumps(schema)),
            'provider_error': None, 'attempts': [], 'output': None,
        }
        self.records.append(record)
        start = perf_counter()
        # The SDK's public chat response exposes telemetry discarded by the production adapter.
        # This script-only hook uses the adapter's private client; no application code changes.
        client = getattr(self.provider, '_client', None)
        try:
            if client is not None and callable(getattr(client, 'chat', None)):
                original = client.chat

                def observed_chat(*args, **kwargs):
                    """Record SDK counters per attempt and return the unchanged response."""
                    attempt = {'error_type': None}
                    record['attempts'].append(attempt)
                    try:
                        response = original(*args, **kwargs)
                    except Exception as exc:
                        attempt['error_type'] = type(exc).__name__
                        raise
                    for key in ('prompt_eval_count', 'eval_count', 'total_duration',
                                'load_duration', 'prompt_eval_duration', 'eval_duration',
                                'done', 'done_reason'):
                        attempt[key] = getattr(response, key, None)
                    # Also retain incomplete content when the adapter rejects a truncated response.
                    attempt['raw_content'] = getattr(getattr(response, 'message', None),
                                                     'content', None)
                    return response

                with patch.object(client, 'chat', side_effect=observed_chat):
                    raw = super().generate(messages, schema=schema)
            else:
                raw = super().generate(messages, schema=schema)
        except LLMProviderError as exc:
            record['provider_error'] = exc.code
            raise
        finally:
            record['seconds'] = round(perf_counter() - start, 3)
        record['output'] = (extraction_trace(raw, self.schema, message, array=schema == 'json',
                                             pending_field=context.group(1) if context else None) if extraction
                            else {'raw': raw})
        return raw


def attach_traces(rows, records):
    """Match actual provider calls to each unchanged sequential benchmark row."""
    offset = 0
    for row in rows:
        count = row['provider_calls']
        row['diagnostics'] = records[offset:offset + count]
        offset += count
        # The real prediction supplies the authoritative response enum vocabulary.
        if row.get('prediction') is not None:
            result = PredictionResult(**row['prediction'])
            for record in row['diagnostics']:
                if record.get('kind') != 'response' or record.get('output') is None:
                    continue
                output = record['output']
                try:
                    validated = parse_response(output['raw'], result)
                except ResponseValidationError as exc:
                    output.update(validation_error=str(exc), validated=None)
                else:
                    output.update(validation_error=None, validated=validated.model_dump())
    if offset != len(records):
        raise RuntimeError('Diagnostic trace accounting mismatch.')
    return rows


def run_independent(schema, provider):
    """Test single-turn extraction with intended context, avoiding earlier state failures."""
    cases = benchmark_cases()
    extractor = FeatureExtractor(provider, schema)
    rows = []
    for probe in independent_probes():
        message = cases[probe.case][probe.turn - 1].message
        start = len(provider.records)
        actual, issues, intent, error = {}, {}, None, None
        try:
            check_message(message)
            if is_reset_command(message):
                intent = 'reset'
            else:
                result = extractor.extract(message, pending_field=probe.pending)
                intent = result.intent
                if intent in PROFILE_INTENTS:
                    normalized = ConversationState(schema).merge(result)
                    actual = dict(normalized.resolved)
                    issues = {k: v.status for k, v in normalized.issues.items()}
        except ScopeInterruption as exc:
            intent = exc.intent
        except (LLMProviderError, ExtractionError) as exc:
            error = exc.code if isinstance(exc, LLMProviderError) else str(exc)
        intent_match = intent in probe.intents
        correct = sum(actual.get(k) == v for k, v in probe.resolved.items())
        passed = (error is None and intent_match and actual == probe.resolved
                  and issues == probe.issues)
        row = {
            'case': probe.case, 'turn': probe.turn, 'message': message,
            'expected_pending_field': probe.pending, 'expected_intents': list(probe.intents),
            'actual_intent': intent, 'intent_match': intent_match,
            'expected_resolved': probe.resolved, 'actual_resolved': actual,
            'expected_issues': probe.issues, 'actual_issues': issues,
            'correct_fields': correct, 'actual_fields': len(actual),
            'expected_fields': len(probe.resolved), 'error': error, 'passed': passed,
            'diagnostics': provider.records[start:],
        }
        rows.append(row)
        print(f"independent/{probe.case}/{probe.turn}: {'PASS' if passed else 'FAIL'} "
              f"({intent or error})", flush=True)
    return rows


def summarize_independent(rows):
    """Aggregate independent facts and intent checks separately from cumulative metrics."""
    correct = sum(r['correct_fields'] for r in rows)
    actual = sum(r['actual_fields'] for r in rows)
    expected = sum(r['expected_fields'] for r in rows)
    return {'turns': len(rows), 'passed': sum(r['passed'] for r in rows),
            'intent_matches': sum(r['intent_match'] for r in rows),
            'errors': sum(r['error'] is not None for r in rows),
            'field_precision': correct / actual if actual else None,
            'field_recall': correct / expected if expected else None}


def main():
    """Run sequential and independent diagnostics and preserve a new synthetic JSON report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', help='Override the local Ollama model tag.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    reports = (DEFAULT_REFERENCE.parents[1] / 'reports').resolve()
    if reports not in output.parents or output.suffix != '.json' or output.exists():
        parser.error('Choose a new .json file under reports/.')
    config = load_llm_config()
    if args.model:
        config = replace(config, model=args.model)
    before = bundle_hashes(DEFAULT_REFERENCE)
    reference = load_reference(DEFAULT_REFERENCE)
    if reference.model_sha256 != V2_SHA or reference.threshold != V2_THRESHOLD:
        parser.error('This diagnostic requires the approved model-v2.0.0 reference.')
    provider = DiagnosticProvider(build_provider(config), reference.schema)
    try:
        rows = run_benchmark(reference, provider, benchmark_cases())
        attach_traces(rows, provider.records)
        independent = run_independent(reference.schema, provider)
    finally:
        provider.close()
    unchanged = before == bundle_hashes(DEFAULT_REFERENCE)
    report = {
        'utc': datetime.now(timezone.utc).isoformat(), 'config': asdict(config),
        'reference_sha256': reference.model_sha256, 'threshold': reference.threshold,
        'approval_sha256': reference.approval_sha256, 'reference_unchanged': unchanged,
        'summary': summarize(rows), 'turns': rows,
        'independent_summary': summarize_independent(independent), 'independent_turns': independent,
        'limitations': ('Synthetic fixtures only. Independent probes use expected pending context, '
                        'not simulated prior state. No inference in independent probes. '
                        'SDK durations are nanoseconds; null counts mean unavailable. '
                        'Raw traces are diagnostic only.'),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=True, allow_nan=False)
    print(json.dumps({'summary': report['summary'],
                      'independent_summary': report['independent_summary']}, indent=2))
    print(f'Reference unchanged: {unchanged}; report: {output}', flush=True)
    return 0 if unchanged and all(r['passed'] for r in rows + independent) else 1


if __name__ == '__main__':
    raise SystemExit(main())
