"""Preflight the approved reference in the application runtime before serving."""

import hashlib
import json
from pathlib import Path

from src.inference.service import load_reference
from scripts.manage_reference import reference_metadata

MODEL_HASH = 'e3d91ddbef536965481f3b614ee44c55f1f7960290849688e9d178a7f35a2711'
APPROVAL_HASH = 'd42e6235c013e84b0184dd0516872ea714059bcaf2aa0541d27bf6600b41aac7'
THRESHOLD = 0.3635956048965454


def verify_reference(directory=Path('/app/models/reference')):
    """Pin the approved identities before invoking existing full integrity checks."""
    metadata = json.loads((directory / 'best_model_metadata.json').read_text())
    if (metadata['model_sha256'] != MODEL_HASH
            or metadata['approval_sha256'] != APPROVAL_HASH
            or metadata['decision_threshold'] != THRESHOLD):
        raise ValueError('Unexpected deployment reference identity')
    payload = (directory / 'best_model_pipeline.joblib').read_bytes()
    if hashlib.sha256(payload).hexdigest() != MODEL_HASH:
        raise ValueError('Unexpected deployment model bytes')
    reference_metadata(directory, require_bundle=True)
    reference = load_reference(directory)
    if (reference.model_sha256 != MODEL_HASH or reference.approval_sha256 != APPROVAL_HASH
            or reference.threshold != THRESHOLD):
        raise ValueError('Loaded deployment reference identity mismatch')
    print('Approved reference preflight passed.', flush=True)


if __name__ == '__main__':
    verify_reference()
