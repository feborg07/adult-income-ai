"""Restore a pinned reference bundle into a deployment-owned persistent volume."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import yaml

ROOT = Path('/restore')
VOLUME = Path('/artifacts')
RELEASE = 'model-v2.0.0'
DIRECTORY_HASH = 'e703f19395b273ce15a09d941f48a871.dir'
MODEL_HASH = 'e3d91ddbef536965481f3b614ee44c55f1f7960290849688e9d178a7f35a2711'
APPROVAL_HASH = 'd42e6235c013e84b0184dd0516872ea714059bcaf2aa0541d27bf6600b41aac7'
THRESHOLD = 0.3635956048965454


def require(condition, message):
    """Fail closed if a deployment invariant does not hold."""
    if not condition:
        raise ValueError(message)


def digest(path, algorithm='sha256'):
    """Hash file bytes without deserialization."""
    return hashlib.new(algorithm, path.read_bytes()).hexdigest()


def verify_pointer(root):
    """Require the committed pointer to identify the explicitly approved bundle."""
    pointer = yaml.safe_load((root / 'models/reference.dvc').read_text())
    require(pointer == {'outs': [{'md5': DIRECTORY_HASH, 'size': 1722665,
                                  'nfiles': 11, 'hash': 'md5', 'path': 'reference'}]},
            'Unexpected reference DVC pointer')


def snapshot(directory):
    """Produce a deterministic manifest of regular files, rejecting links."""
    require(directory.is_dir() and not directory.is_symlink(), 'Unsafe reference directory')
    result = {}
    for path in sorted(directory.rglob('*')):
        require(not path.is_symlink(), 'Reference contains a symbolic link')
        if path.is_file():
            result[path.relative_to(directory).as_posix()] = digest(path)
        else:
            require(path.is_dir(), 'Reference contains a special file')
    return result


def verify_identity(directory):
    """Check pinned model identity, metadata and all evaluation manifest hashes."""
    files = snapshot(directory)
    require(len(files) == 11, 'Unexpected reference file count')
    require(files.get('best_model_pipeline.joblib') == MODEL_HASH, 'Model hash mismatch')
    metadata = json.loads((directory / 'best_model_metadata.json').read_text())
    require(metadata['model_sha256'] == MODEL_HASH, 'Metadata model identity mismatch')
    require(metadata['approval_sha256'] == APPROVAL_HASH, 'Approval identity mismatch')
    require(metadata['decision_threshold'] == THRESHOLD, 'Decision threshold mismatch')
    require(metadata['model_family'] == 'xgboost', 'Unexpected classifier')
    require(metadata['representation'] == 'no_fnlwgt', 'Unexpected representation')
    manifest = json.loads((directory / 'evaluation/manifest.json').read_text())
    require(manifest['approval_sha256'] == APPROVAL_HASH, 'Manifest approval mismatch')
    require(manifest['model_sha256'] == MODEL_HASH, 'Manifest model mismatch')
    expected = {'evaluation/' + name: value for name, value in manifest['files'].items()}
    actual = {name: value for name, value in files.items()
              if name.startswith('evaluation/') and name != 'evaluation/manifest.json'}
    require(expected == actual, 'Evaluation file hashes mismatch')
    return files


def provision(root=ROOT, volume=VOLUME):
    """Restore the pinned bundle once; reuse only a byte-verified cached release."""
    verify_pointer(root)
    target = volume / 'reference'
    receipt = volume / (RELEASE + '.json')
    volume.mkdir(parents=True, exist_ok=True)
    # Never overwrite a mounted release: a damaged volume requires explicit recovery.
    if target.exists() or receipt.exists() or target.is_symlink() or receipt.is_symlink():
        require(not receipt.is_symlink() and receipt.is_file(), 'Invalid reference receipt')
        require(verify_identity(target) == json.loads(receipt.read_text()),
                'Cached reference differs from its original receipt')
        print('Verified cached reference:', RELEASE, flush=True)
        return
    # DVC operates in image-local storage, never in the source checkout or live volume.
    subprocess.run([sys.executable, '-m', 'dvc', 'pull',
                    'models/reference.dvc'], cwd=root, check=True)
    source = root / 'models/reference'
    expected = verify_identity(source)
    with tempfile.TemporaryDirectory(prefix='.stage-', dir=volume) as temp:
        staged = Path(temp) / RELEASE
        shutil.copytree(source, staged)
        require(verify_identity(staged) == expected, 'Staging changed reference bytes')
        # Grant the non-root application read access, never write access.
        staged.chmod(0o755)
        for path in staged.rglob('*'):
            path.chmod(0o755 if path.is_dir() else 0o644)
        staged.rename(target)
        staged_receipt = Path(temp) / 'receipt.json'
        staged_receipt.write_text(json.dumps(expected, sort_keys=True))
        staged_receipt.chmod(0o644)
        staged_receipt.rename(receipt)
    print('Restored approved reference:', RELEASE, flush=True)


if __name__ == '__main__':
    provision()
