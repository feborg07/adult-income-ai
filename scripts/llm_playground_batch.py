"""Sequential, isolated playground experiments and durable local reports."""

import csv
import io
import json
import re
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from scripts import llm_playground_core as core

ROOT = core.ROOT / 'temp' / 'experiments'
SUITE = core.ROOT / 'configs' / 'test_suites' / 'extraction_regression.json'


def validate_suite(suite):
    """Reject malformed cases and unsafe or duplicate file identifiers."""
    if not isinstance(suite, dict) or not isinstance(suite.get('suite_name'), str):
        raise ValueError('A suite_name string is required.')
    cases = suite.get('cases')
    if not isinstance(cases, list) or not cases or len(cases) > 500:
        raise ValueError('Provide between 1 and 500 cases.')
    seen = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError('Each case must be an object.')
        key = case.get('id', '')
        if not isinstance(key, str) or not re.fullmatch(r'test_[A-Za-z0-9_-]{1,64}', key) or key.lower() in seen:
            raise ValueError('Case IDs must be unique and start with test_.')
        seen.add(key.lower())
        for field in ('name', 'profile'):
            if not isinstance(case.get(field), str) or not case[field].strip():
                raise ValueError(f'{key}: missing {field}.')
        expected = case.get('expected')
        if expected is not None:
            if not isinstance(expected, dict) or not isinstance(expected.get('intent'), str) or not isinstance(expected.get('resolved'), dict):
                raise ValueError(f'{key}: expected requires intent and resolved.')
            if any(type(v) not in (str, int) for v in expected['resolved'].values()):
                raise ValueError(f'{key}: expected values must be strings or integers.')
    return suite


def _score_raw(case, inspection, metrics, require_validation):
    """Score exact typed values and literal evidence, not semantic entailment."""
    obj = (inspection.get('normalized_json')
           if inspection.get('output_contract') in ('paired', 'array')
           else inspection.get('json'))
    valid = isinstance(obj, dict) and isinstance(obj.get('resolved'), dict) and isinstance(obj.get('evidence'), dict) and isinstance(obj.get('intent'), str)
    actual = obj['resolved'] if valid else {}
    evidence = obj['evidence'] if valid else {}
    literal = {k for k,v in evidence.items() if isinstance(v,str) and v and v in case['profile']}
    evidence_ok = valid and set(actual) == set(evidence) == literal
    complete = metrics.get('done') is True and metrics.get('done_reason') == 'stop'
    validation_ok = not require_validation or inspection.get('validation') == 'accepted'
    expected = case.get('expected')
    result = {'evidence_exact': evidence_ok, 'literal_quotes':len(literal), 'evidence_count':len(evidence), 'actual_fields':len(actual), 'complete':complete, 'validation':inspection.get('validation'), 'precision':None,'recall':None,'intent_match':None,'field_exact':None,'correct_fields':None,'expected_fields':None,'missing_fields':[], 'unexpected_fields':[], 'incorrect_fields':[]}
    if expected is None:
        result['status'] = 'unscored' if valid and complete and evidence_ok and validation_ok else 'fail'
        return result
    target = expected['resolved']
    correct = {k for k,v in target.items() if k in actual and type(actual[k]) is type(v) and actual[k] == v}
    field_exact = set(target) == set(actual) == correct
    intent_match = valid and obj['intent'] == expected['intent']
    result.update(correct_fields=len(correct), expected_fields=len(target), precision=len(correct)/len(actual) if actual else (1.0 if not target else 0.0), recall=len(correct)/len(target) if target else 1.0, field_exact=field_exact, intent_match=intent_match, missing_fields=sorted(set(target)-set(actual)), unexpected_fields=sorted(set(actual)-set(target)), incorrect_fields=sorted((set(target)&set(actual))-correct))
    if not valid:
        result.update(precision=None, recall=None, field_exact=False)
    result['status'] = 'pass' if valid and complete and evidence_ok and validation_ok and field_exact and intent_match else 'fail'
    return result


def score(case, inspection, metrics, require_validation):
    """Keep raw extraction metrics separate from validated precision-first scores."""
    if inspection.get('validation_mode') != 'precision_first':
        return _score_raw(case, inspection, metrics, require_validation)
    raw = _score_raw(case, inspection, metrics, False)
    # Rejected or incomplete envelopes have no accepted extraction.
    validated = inspection.get('filtered_json') if inspection.get('validation') == 'accepted' else None
    accepted = _score_raw(case, {'json': validated, 'validation': inspection.get('validation')},
                          metrics, True)
    accepted['raw_score'] = raw
    accepted['accepted_score_basis'] = 'final production-parser output'
    accepted['raw_score_basis'] = 'unfiltered normalized LLM output'
    accepted['rejected_count'] = len(inspection.get('rejected_fields', {}))
    accepted['unresolved_count'] = len(inspection.get('unresolved_fields', []))
    return accepted


def write_json(path, obj):
    """Atomically replace a JSON report after fully writing its temporary file."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str)+'\n', encoding='utf-8')
    tmp.replace(path)


def summary(run):
    """Summarize completed cases and distinguish failures from transport errors."""
    rows = []
    for item in run['experiments']:
        s = item['score']
        rows.append({'id':item['case']['id'], 'name':item['case']['name'], **{k:s.get(k) for k in ('status','precision','recall','correct_fields','expected_fields','actual_fields','intent_match','evidence_exact','validation')}, **{k:item.get('metrics',{}).get(k) for k in ('input_tokens','cached_input_tokens','output_tokens','total_duration_seconds','load_duration_seconds','eval_duration_seconds')},'error':item.get('error'), **{'raw_'+k:s.get('raw_score',{}).get(k) for k in ('precision','recall','correct_fields','expected_fields','actual_fields','intent_match','evidence_exact')}, 'rejected_count':s.get('rejected_count'), 'unresolved_count':s.get('unresolved_count')})
    counts = {s:sum(r['status']==s for r in rows) for s in ('pass','fail','error','unscored')}
    result = {'run_id':run['run_id'],'suite_name':run['suite_name'],'planned':run['planned'],'completed':len(rows), **counts,'rows':rows}
    if run.get('validation_mode') == 'precision_first':
        for label, prefix in (('accepted_micro', ''), ('raw_micro', 'raw_')):
            correct = sum(r.get(prefix+'correct_fields') or 0 for r in rows)
            # Count expected values from every completed case, even rejected envelopes.
            expected = sum(len(item['case']['expected']['resolved']) for item in run['experiments']
                           if item['case'].get('expected') is not None)
            # Exclude unscored cases' field counts from denominators.
            returned = sum(r.get(prefix+'actual_fields') or 0 for r, item in zip(rows, run['experiments'])
                           if item['case'].get('expected') is not None)
            result[label] = {'correct_fields': correct, 'returned_fields': returned,
                             'expected_fields': expected,
                             'precision': correct/returned if returned else None,
                             'recall': correct/expected if expected else None,
                             'f1': 2*correct/(returned+expected) if returned+expected else None}
    return result


def csv_report(run):
    """Produce a CSV summary without embedding raw fictional profiles."""
    rows = summary(run)['rows']
    stream = io.StringIO(newline='')
    if rows:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            # Neutralize spreadsheet formula prefixes in user-supplied labels/errors.
            writer.writerow({k: "'"+v if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')) else v for k,v in row.items()})
    return stream.getvalue()


def save_run(path, run):
    """Persist consolidated state and summaries after each completed experiment."""
    write_json(path/'batch.json', run)
    write_json(path/'summary.json', summary(run))
    tmp = path/'summary.csv.tmp'
    tmp.write_bytes(csv_report(run).encode('utf-8'))
    tmp.replace(path/'summary.csv')


def run_batch(suite, config, prompt, layout, mode, schema=None, validator=None,
              version='experimental', root=ROOT, progress=None, caller=None,
              output_contract='legacy', validation_mode='strict'):
    """Execute each case independently, persisting successes and errors immediately."""
    validate_suite(suite)
    if validation_mode not in ('strict', 'precision_first') or (
            validation_mode == 'precision_first' and (output_contract != 'array' or validator is None)):
        raise ValueError('Precision-first validation requires array output and the production parser.')
    if not prompt.strip() or not config.get('model') or ':' not in config['model'] or 'cloud' in config['model'].lower():
        raise ValueError('Use nonempty instructions and an explicitly tagged local model.')
    if output_contract not in ("legacy", "paired", "array") or (
            output_contract == "paired" and mode not in ("json", "none", "paired_schema")):
        raise ValueError("Incompatible output contract or enforcement mode.")
    if output_contract == "array" and mode not in ("json", "none"):
        raise ValueError("Array output requires generic JSON or no enforcement.")
    if mode == "paired_schema":
        if output_contract != "paired":
            raise ValueError("Paired schema requires paired output.")
        # Fail before creating a run when schema configuration is invalid.
        core.build_paired_schema(schema)
    caller = caller or core.call_ollama
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:10]
    path = Path(root)/run_id
    path.mkdir(parents=True, exist_ok=False)
    run = {'run_id':run_id,'suite_name':suite['suite_name'],'planned':len(suite['cases']),'prompt_version':version,'output_contract':output_contract,'prompt':prompt,'config':{k:v for k,v in config.items() if k not in ('profile','prompt','paired_prompt','array_prompt')},'layout':layout,'format':mode,'validation_enabled':validator is not None,'validation_mode':validation_mode,'history':False,'suite':suite,'experiments':[]}
    save_run(path, run)
    for case in suite['cases']:
        item = {'case':case}
        try:
            request = core.make_request(config,prompt,case['profile'],layout,mode,schema,
                                        output_contract=output_contract)
            item['request'] = request
            response = caller(request,config['timeout_seconds'])
            item['response'] = response
            item['inspection'] = core.inspect_response(response,case['profile'],validator,output_contract,validation_mode)
            item['metrics'] = core.summarize(response)
            item['score'] = score(case,item['inspection'],item['metrics'],validator is not None)
        except Exception as exc:
            item['error'] = f'{type(exc).__name__}: {exc}'
            item['score'] = {'status':'error'}
        write_json(path/(case['id']+'.json'),item)
        run['experiments'].append(item)
        save_run(path,run)
        if progress:
            progress(len(run['experiments']),len(suite['cases']),item)
    return run,path


def zip_report(run):
    """Bundle individual experiment JSON, consolidated JSON and summary CSV."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as archive:
        for item in run['experiments']:
            archive.writestr(item['case']['id']+'.json',json.dumps(item,indent=2,ensure_ascii=False,default=str))
        archive.writestr('batch.json',json.dumps(run,indent=2,ensure_ascii=False,default=str))
        archive.writestr('summary.json',json.dumps(summary(run),indent=2))
        archive.writestr('summary.csv',csv_report(run))
    return buf.getvalue()
