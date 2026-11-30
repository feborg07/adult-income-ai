"""Exercise deployment provisioning and Compose boundaries without Docker or AWS."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'deployment_provision', ROOT / 'docker/provision_reference.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.fixture
def restore(tmp_path, monkeypatch):
    """Create a synthetic bundle and mock only the DVC download."""
    root = tmp_path / 'checkout'
    volume = tmp_path / 'volume'
    source = root / 'models/reference'
    evidence = source / 'evaluation'
    evidence.mkdir(parents=True)
    pointer = {'outs': [{'md5': MODULE.DIRECTORY_HASH, 'size': 1722665,
                        'nfiles': 11, 'hash': 'md5', 'path': 'reference'}]}
    (source.parent / 'reference.dvc').write_text(yaml.safe_dump(pointer))
    model = b'synthetic-model'
    model_hash = hashlib.sha256(model).hexdigest()
    monkeypatch.setattr(MODULE, 'MODEL_HASH', model_hash)
    (source / 'best_model_pipeline.joblib').write_bytes(model)
    metadata = dict(model_sha256=model_hash, approval_sha256=MODULE.APPROVAL_HASH,
                    decision_threshold=MODULE.THRESHOLD, model_family='xgboost',
                    representation='no_fnlwgt')
    (source / 'best_model_metadata.json').write_text(json.dumps(metadata))
    files = {}
    for index in range(8):
        name = f'evidence-{index}.json'
        payload = b'{}'
        (evidence / name).write_bytes(payload)
        files[name] = hashlib.sha256(payload).hexdigest()
    manifest = dict(model_sha256=model_hash, approval_sha256=MODULE.APPROVAL_HASH,
                    files=files)
    (evidence / 'manifest.json').write_text(json.dumps(manifest))
    calls = []
    monkeypatch.setattr(MODULE.subprocess, 'run', lambda *a, **kw: calls.append((a, kw)))
    return root, volume, calls


def test_restore_and_reuse(restore):
    """Restore once, then reuse the verified volume without downloading again."""
    root, volume, calls = restore
    MODULE.provision(root, volume)
    MODULE.provision(root, volume)
    assert len(calls) == 1
    assert (volume / 'reference/best_model_pipeline.joblib').is_file()
    assert (volume / 'reference/best_model_pipeline.joblib').stat().st_mode & 0o444


def test_modified_model_fails_closed(restore):
    """Reject changed model bytes without overwriting the cached reference."""
    root, volume, calls = restore
    MODULE.provision(root, volume)
    model = volume / 'reference/best_model_pipeline.joblib'
    model.write_bytes(b'tampered')
    with pytest.raises(ValueError, match='Model hash mismatch'):
        MODULE.provision(root, volume)
    assert len(calls) == 1


def test_modified_evidence_fails_closed(restore):
    """Reject a corrupted evaluation artifact."""
    root, volume, _ = restore
    MODULE.provision(root, volume)
    (volume / 'reference/evaluation/evidence-0.json').write_text('{"changed":true}')
    with pytest.raises(ValueError, match='Evaluation file hashes mismatch'):
        MODULE.provision(root, volume)


def test_wrong_pointer_rejected_before_download(restore):
    """Reject any reference pointer outside the approved release."""
    root, volume, calls = restore
    (root / 'models/reference.dvc').write_text('outs: []')
    with pytest.raises(ValueError, match='Unexpected reference DVC pointer'):
        MODULE.provision(root, volume)
    assert not calls


def test_partial_volume_rejected(restore):
    """Do not silently overwrite an incomplete or interrupted installation."""
    root, volume, calls = restore
    (volume / 'reference').mkdir(parents=True)
    with pytest.raises(ValueError, match='Invalid reference receipt'):
        MODULE.provision(root, volume)
    assert not calls


def test_compose_security_boundaries():
    """Check the local-only UI, private API and read-only model mount."""
    config = yaml.safe_load((ROOT / 'compose.yaml').read_text())
    services = config['services']
    app = services['app']
    assert app['ports'] == ['127.0.0.1:8501:8501']
    assert 'ports' not in services['ollama']
    assert config['networks']['runtime']['internal'] is True
    assert app['networks'] == ['runtime', 'frontend']
    assert 'frontend' not in services['ollama']['networks']
    assert 'frontend' not in services['provision']['networks']
    assert app['volumes'][0]['read_only'] is True
    assert app['volumes'][0]['target'] == '/app/models'
    assert app['depends_on']['provision']['condition'] == 'service_completed_successfully'
    assert app['depends_on']['ollama']['condition'] == 'service_healthy'
    assert services['ollama']['environment']['OLLAMA_NO_CLOUD'] == '1'
