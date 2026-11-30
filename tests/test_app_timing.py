"""Verify timing units and failure behavior without a live provider."""

import importlib.util
from pathlib import Path
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'app_timing', ROOT / 'src/app/timing.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_elapsed(monkeypatch):
    """Measure elapsed wall time with a deterministic clock."""
    monkeypatch.setattr(MODULE, 'perf_counter', Mock(side_effect=[2, 5]))
    with MODULE.measure_elapsed() as timing:
        assert timing.seconds is None
    assert timing.seconds == 3


def test_elapsed_on_failure(monkeypatch):
    """Keep failure timing while preserving the original exception."""
    monkeypatch.setattr(MODULE, 'perf_counter', Mock(side_effect=[2, 5]))
    with pytest.raises(RuntimeError):
        with MODULE.measure_elapsed() as timing:
            raise RuntimeError('synthetic failure')
    assert timing.seconds == 3


def test_provider_timing():
    """Convert nanoseconds and retain counts without copying message text."""
    result = MODULE.ProviderTiming.from_response({
        'total_duration': 6_000_000_000, 'load_duration': 1_000_000_000,
        'prompt_eval_duration': 3_000_000_000, 'eval_duration': 2_000_000_000,
        'prompt_eval_count': 2174, 'eval_count': 57, 'message': 'private',
    })
    assert result == MODULE.ProviderTiming(6, 1, 3, 2, 2174, 57)
    assert 'private' not in repr(result)


def test_missing_invalid_metrics():
    """Do not report missing, negative or malformed values as zero."""
    result = MODULE.ProviderTiming.from_response({
        'total_duration': -1, 'eval_duration': float('nan'),
        'prompt_eval_count': True, 'eval_count': '57',
        'load_duration': 0,
    })
    assert result == MODULE.ProviderTiming(load_seconds=0)
