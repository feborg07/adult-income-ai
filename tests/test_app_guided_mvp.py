"""Verify guided entry, confirmation and the fixed synthetic usability workload."""

import json
from contextlib import nullcontext
from threading import Lock
from unittest.mock import Mock

import pandas as pd
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

from scripts.verify_mvp_conversations import (
    SUITE, NoGenerationProvider, load_cases, run_guided, run_chat, summarize,
)
from src.app.components import initial_messages, submit_guided_form, submit_confirmation
from src.app.conversation_log import ConversationLog
from src.app.review import render_guided_form
from src.app.session import AppSession
from src.data.preprocess import FEATURE_COLUMNS, PreprocessingConfig, build_preprocessor
from src.inference.schema import EDUCATION_TO_NUMBER, build_input_schema, validate_input
from src.inference.service import LoadedReference, load_reference, predict
from src.llm import orchestrator
from tests.test_app_profile_review import runtime, complete, provide  # noqa: F401
from tests.test_inference_schema import schema, schema_artifacts  # noqa: F401
from tests.test_inference_service import release  # noqa: F401
from tests.test_llm_precision_first import archived_schema  # noqa: F401


def test_fixed_suite_is_unique_and_valid(archived_schema):
    """Validate all 100 complete profiles, dialogue turns and canonical values."""
    cases = load_cases(archived_schema)
    assert len({c['id'] for c in cases}) == 100
    assert len({json.dumps(c['guided_profile'], sort_keys=True) for c in cases}) == 100
    assert len({tuple(t['message'] for t in c['turns']) for c in cases}) == 100
    assert len({c['group'] for c in cases[:10]}) == 10
    assert sum(len(c['turns']) for c in cases) == 290
    assert any('public school in Florida' in t['message'] for c in cases for t in c['turns'])
    for case in cases:
        assert len(case['guided_profile']) == 12
        for spec in case['turns']:
            assert spec['status'] in ('clarification', 'scope', 'review')
            assert set(spec['resolved']) <= set(case['guided_profile'])
            assert set(spec['issues']) <= set(case['guided_profile'])
            assert spec['question'] is None or spec['question'] in case['guided_profile']


@pytest.fixture(scope='module')
def synthetic_reference():
    """Fit a disposable pipeline on fictional fixtures solely for integration verification."""
    cases = json.loads(SUITE.read_text(encoding='utf-8'))['cases']
    profiles = [c['guided_profile'] for c in cases]
    raw = pd.DataFrame([{**p, 'education-num': EDUCATION_TO_NUMBER[p['education']],
                         'fnlwgt': 100000 + i} for i, p in enumerate(profiles)])[FEATURE_COLUMNS]
    prep = build_preprocessor(PreprocessingConfig(excluded_features=('fnlwgt',)))
    matrix = prep.fit_transform(raw)
    names = list(prep.get_feature_names_out())
    adapter = FunctionTransformer(pd.DataFrame, kw_args={'columns': names},
                                  validate=False, feature_names_out='one-to-one')
    named = pd.DataFrame(matrix, columns=names)
    adapter.fit(named)
    clf = XGBClassifier(n_estimators=2, max_depth=2, n_jobs=1, random_state=42)
    # Arbitrary synthetic labels test plumbing, not classification performance.
    clf.fit(named, [i % 2 for i in range(len(raw))])
    model = Pipeline([('preprocess', prep), ('feature_names', adapter), ('classifier', clf)])
    schema = build_input_schema(model, {'required_features': [c for c in FEATURE_COLUMNS if c != 'fnlwgt']})
    return LoadedReference(model, schema, .3635956048965454, 1, 'xgboost', 'baseline',
                           'no_fnlwgt', 'a' * 64, 'b' * 64)


def test_all_100_guided_profiles_real_synthetic_model(synthetic_reference):
    """Confirm 100 distinct profiles and compare actual fitted XGBoost results exactly."""
    cases = load_cases(synthetic_reference.schema)
    results = [run_guided(synthetic_reference, case) for case in cases]
    assert all(row['passed'] for row in results), [r for r in results if not r['passed']]
    assert summarize(results, 'guided')['passed_conversations'] == 100
    assert all(row['checks']['zero_llm_calls'] for row in results)


def test_complete_form_requires_fresh_confirmation(runtime):
    """Permit explicit entry without prior chat or provider calls; infer only once confirmed."""
    engine, provider, classifier, values = runtime
    result = engine.prepare_structured_review(values)
    assert result.status == 'review' and result.prediction is None
    assert dict(engine.state.resolved) == values and set(engine.state.provenance.values()) == {'user_form'}
    token = engine.review.token
    provider.generate.assert_not_called()
    classifier.assert_not_called()
    corrected = {**values, 'education': 'Assoc-acdm'}
    assert engine.confirm_profile(token, corrected).status == 'prediction'
    classifier.assert_called_once_with(engine._reference, validate_input(corrected, engine.state.schema))
    assert engine.confirm_profile(token, corrected).status == 'error'
    provider.generate.assert_not_called()
    assert classifier.call_count == 1


@pytest.mark.parametrize('invalid', ['missing', 'extra', 'boolean', 'category', 'range', 'none', 'derived'])
def test_invalid_form_revokes_previous_token(runtime, invalid):
    """Reject incomplete or noncanonical form payloads and invalidate stale review approval."""
    engine, provider, classifier, values = runtime
    old = complete(runtime)
    bad = dict(values)
    if invalid == 'missing':
        bad.pop('age')
    elif invalid == 'extra':
        bad['fnlwgt'] = 100000
    elif invalid == 'boolean':
        bad['age'] = True
    elif invalid == 'category':
        bad['occupation'] = 'not a category'
    elif invalid == 'range':
        bad['hours-per-week'] = 100
    elif invalid == 'none':
        bad['sex'] = None
    else:
        bad['education-num'] = 11
    state = engine.state
    assert engine.prepare_structured_review(bad).status == 'error'
    assert engine.state is state and engine.review is None
    assert engine.confirm_profile(old, values).status == 'error'
    classifier.assert_not_called()
    assert provider.generate.call_count == 1


def test_switch_from_incomplete_chat_to_form(runtime):
    """Replace incomplete extraction and a blocking issue with explicit structured entries."""
    engine, provider, classifier, values = runtime
    partial = {k: v for k, v in values.items() if k not in ('workclass', 'race')}
    assert provide(engine, provider, partial).status == 'clarification'
    provide(engine, provider, message='I prefer not to disclose race.')
    assert not engine.state.ready and 'race' in engine.state.issues
    assert engine.prepare_structured_review(values).status == 'review'
    assert not engine.state.issues and engine.pending_question is None
    assert engine.confirm_profile(engine.review.token, values).status == 'prediction'
    assert provider.generate.call_count == 2
    classifier.assert_called_once()


def test_guided_review_reopen_and_reset(runtime):
    """Keep guided edits deterministic and reject old tokens after reset."""
    engine, provider, classifier, values = runtime
    assert engine.prepare_structured_review(values).status == 'review'
    token = engine.review.token
    assert engine.confirm_profile(token, values).status == 'prediction'
    assert engine.reopen_review().status == 'review'
    other = engine.review.token
    assert token != other
    assert engine.confirm_profile(other, {**values, 'age': 45}).status == 'prediction'
    assert engine.reopen_review().status == 'review'
    stale = engine.review.token
    engine.reset()
    assert engine.confirm_profile(stale, values).status == 'error'
    assert not engine.state.resolved
    assert classifier.call_count == 2
    provider.generate.assert_not_called()


def test_guided_isolated_sessions(runtime):
    """Prevent confirmation tokens from crossing user sessions."""
    engine, provider, classifier, values = runtime
    other = orchestrator.ConversationOrchestrator(engine._reference, provider)
    engine.prepare_structured_review(values)
    other.prepare_structured_review(values)
    assert other.confirm_profile(engine.review.token, values).status == 'error'
    classifier.assert_not_called()


def test_guided_form_no_hidden_defaults(runtime):
    """Leave all missing inputs blank until explicitly supplied, including demographic categories."""
    engine, _, classifier, _ = runtime
    st = Mock()
    st.form.return_value = nullcontext()
    st.number_input.return_value = None
    st.selectbox.return_value = None
    st.form_submit_button.return_value = True
    assert render_guided_form(st, engine.state, 0) is None
    assert all(c.kwargs['value'] is None for c in st.number_input.call_args_list)
    assert all(c.kwargs['index'] is None for c in st.selectbox.call_args_list)
    st.warning.assert_called_once()
    classifier.assert_not_called()


def test_form_prefill_and_blocked_values(runtime):
    """Prefill accepted state but never preselect an unresolved or declined value."""
    engine, provider, classifier, values = runtime
    provide(engine, provider, {'age': 40})
    provide(engine, provider, {'age': 45}, message='Age 45.')
    assert engine.state.issues['age'].status == 'conflicting'
    st = Mock()
    st.form.return_value = nullcontext()
    st.number_input.side_effect = lambda *a, **kw: kw['value']
    st.selectbox.side_effect = lambda *a, **kw: None if kw['index'] is None else kw['options'][kw['index']]
    st.form_submit_button.return_value = False
    assert render_guided_form(st, engine.state, 1) is None
    age = next(c for c in st.number_input.call_args_list if c.args[0] == 'Age')
    assert age.kwargs['value'] is None
    classifier.assert_not_called()


def test_guided_component_and_opt_in_log(runtime):
    """Record structured entry and confirmation only on opt-in, without exporting approval tokens."""
    engine, provider, classifier, values = runtime
    session = AppSession(provider, engine, Lock())
    recorder = ConversationLog()
    recorder.configure(True)
    messages = submit_guided_form(session, initial_messages(), values, recorder)
    assert messages[-1].status == 'review' and session.latest_result.prediction is None
    token = session.review.token
    messages = submit_confirmation(session, messages, token, values, recorder)
    assert messages[-1].status == 'prediction'
    assert [r['action'] for r in recorder.records] == ['guided_form', 'confirmation']
    assert token not in recorder.json_export()
    assert recorder.records[0]['input'] == values
    classifier.assert_called_once()
    provider.generate.assert_not_called()
    session.close()


def test_batch_chat_uses_review_mode_and_raw_diagnostics(runtime):
    """Measure live-compatible chat behavior without allowing pre-confirmation inference."""
    from scripts.verify_llm_live import ObservedProvider

    engine, provider, classifier, values = runtime
    profile_text = '; '.join(f'{k}: {v}' for k, v in values.items())
    provider.generate.return_value = json.dumps({'intent': 'provide_information', 'fields': [
        {'name': k, 'evidence': str(v), 'value': v} for k, v in values.items()]})
    case = {'id': 'synthetic_smoke', 'group': 'review', 'turns': [
        {'message': 'Hi', 'status': 'scope', 'resolved': {}, 'issues': {}, 'question': None},
        {'message': profile_text, 'status': 'review', 'resolved': values, 'issues': {}, 'question': None}]}
    row = run_chat(engine._reference, ObservedProvider(provider), case)
    assert row['passed']
    assert row['turns'][0]['provider_calls'] == 0
    assert row['turns'][1]['provider_calls'] == 1
    assert any(e['kind'] == 'provider_output' for e in row['turns'][1]['events'])
    assert summarize([row], 'chat')['unconfirmed_inference_turns'] == 0
    classifier.assert_not_called()


def test_guided_actual_browser(release, monkeypatch):
    """Exercise real Streamlit selection and two-step confirmation using a fitted test release."""
    st = pytest.importorskip('streamlit')
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    import src.app.controller as controller_module
    from src.app.controller import ApplicationController
    from tests.test_conversation import complete_values

    reference = load_reference(release[0])
    values = complete_values(reference.schema)
    provider = NoGenerationProvider()
    controller = ApplicationController(orchestrator.Application(release[0]), lambda: provider)
    monkeypatch.setattr(controller_module, 'build_controller', lambda: controller)
    st.cache_resource.clear()
    path = Path(__file__).resolve().parents[1] / 'src/app/streamlit_app.py'
    try:
        app = AppTest.from_file(str(path), default_timeout=30).run()
        assert not app.exception and not app.error and not app.metric
        assert app.radio(key='adult_income_input_mode').value == 'AI conversation'
        app.radio(key='adult_income_input_mode').set_value('Guided form').run()
        next(b for b in app.button if b.label == 'Review profile').click().run()
        assert not app.metric and app.warning
        for field, value in values.items():
            key = f'guided_0_{field}'
            if reference.schema.feature(field).kind == 'integer':
                app.number_input(key=key).set_value(value)
            else:
                app.selectbox(key=key).select(value)
        next(b for b in app.button if b.label == 'Review profile').click().run()
        assert not app.exception and not app.error and not app.metric
        session = app.session_state['adult_income_session']
        token = session.review.token
        assert dict(session.profile_state.resolved) == values
        app.checkbox(key=f'review_approved_{token}').check()
        next(b for b in app.button if b.label == 'Confirm profile and predict').click().run()
        assert not app.exception and not app.error and app.metric
        assert session.latest_result.prediction == predict(reference, values)
        assert provider.calls == 0
        session.close()
    finally:
        st.cache_resource.clear()
