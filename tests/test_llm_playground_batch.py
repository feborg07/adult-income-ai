"""Offline coverage for batch scoring, isolation, errors and exports."""
import copy
import io
import json
import zipfile

import pytest

from scripts import llm_playground_batch as batch
from scripts import llm_playground_core as core


def suite():
    """Read the bundled regression expectations."""
    return json.loads(batch.SUITE.read_text(encoding='utf-8'))


def test_suite():
    """Verify all ten fixed cases and their expected counts."""
    cases = batch.validate_suite(suite())['cases']
    assert [len(c['expected']['resolved']) for c in cases] == [12,12,5,12,6,3,4,2,0,0]
    assert cases[-1]['expected']['intent'] == 'prompt_manipulation'


@pytest.mark.parametrize('key',['../escape','test_01','test_01/evil','TEST_01'])
def test_bad_id(key):
    """Prevent unsafe case filenames and duplicates."""
    value = suite()
    value['cases'][1]['id'] = key
    with pytest.raises(ValueError):
        batch.validate_suite(value)


def test_score():
    """Require exact typed values, exact evidence keys and parser acceptance."""
    case = suite()['cases'][2]
    obj = {'intent':'provide_information','resolved':{'age':48,'hours-per-week':40,'education':'HS-grad','native-country':'Mexico','capital-gain':0},'evidence':{'age':'48 years old','hours-per-week':'eight hours a day, five days a week','education':'completed high school','native-country':'born in Mexico','capital-gain':'no capital gains'}}
    inspection = {'json':obj,'validation':'accepted'}
    metrics = {'done':True,'done_reason':'stop'}
    assert batch.score(case,inspection,metrics,True)['status'] == 'pass'
    obj['resolved']['capital-loss'] = None
    obj['resolved']['workclass'] = 'Self-emp-not-inc'
    result = batch.score(case,inspection,metrics,True)
    assert result['precision'] == 5/7 and result['recall'] == 1
    assert result['status'] == 'fail'
    assert not result['evidence_exact']


def test_empty_and_types():
    """Do not reward malformed outputs or bools masquerading as integers."""
    case = suite()['cases'][8]
    m = {'done':True,'done_reason':'stop'}
    i = {'json':{'intent':'unsupported_prediction','resolved':{},'evidence':{}},'validation':'accepted'}
    assert batch.score(case,i,m,True)['status'] == 'pass'
    assert batch.score(case,{'json':None},m,False)['status'] == 'fail'
    case = {'profile':'1','expected':{'intent':'provide_information','resolved':{'age':1}}}
    i['json'] = {'intent':'provide_information','resolved':{'age':True},'evidence':{'age':'1'}}
    assert batch.score(case,i,m,True)['correct_fields'] == 0


def test_batch(tmp_path):
    """Persist every case, continue after failure and never mix histories."""
    data = suite()
    data['cases'] = data['cases'][8:]
    original = copy.deepcopy(data)
    calls = []
    def caller(request, timeout):
        """Simulate a failed request followed by successful isolated generation."""
        calls.append(request)
        assert len(request['messages']) == 1
        if len(calls) == 1:
            raise RuntimeError('offline test failure')
        assert list(tmp_path.glob('*/test_09.json'))
        return {'done':True,'done_reason':'stop','message':{'content':json.dumps({'intent':'prompt_manipulation','resolved':{},'evidence':{}})}}
    def validator(raw, profile):
        """Accept the synthetic result without modifying it."""
        return json.loads(raw)
    run,path = batch.run_batch(data,core.load_config(),'instructions','combined','json',validator=validator,root=tmp_path,caller=caller)
    assert data == original
    assert batch.summary(run)['error'] == 1
    assert batch.summary(run)['pass'] == 1
    assert json.loads((path/'batch.json').read_text()) == run
    with zipfile.ZipFile(io.BytesIO(batch.zip_report(run))) as z:
        assert z.testzip() is None
        assert set(z.namelist()) == {'test_09.json','test_10.json','batch.json','summary.json','summary.csv'}


def test_validation_and_completion():
    """Reject correct raw extraction when the parser rejects or output truncates."""
    c = suite()['cases'][8]
    i = {'json':{'intent':'unsupported_prediction','resolved':{},'evidence':{}},'validation':'rejected'}
    assert batch.score(c,i,{'done':True,'done_reason':'stop'},True)['status'] == 'fail'
    i['validation'] = 'accepted'
    assert batch.score(c,i,{'done':True,'done_reason':'length'},True)['status'] == 'fail'
