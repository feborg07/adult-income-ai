"""Test deployment selection without a live Docker daemon."""

import importlib.util
from pathlib import Path
import subprocess
from unittest.mock import Mock

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'start_deployment', ROOT / 'scripts/start_deployment.py')
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.mark.parametrize('mode,available,expected', [
    ('auto', True, True), ('auto', False, False),
    ('cpu', True, False), ('gpu', True, True),
])
def test_select_mode(monkeypatch, mode, available, expected):
    """Select the requested mode and avoid probing in explicit CPU mode."""
    probe = Mock(return_value=available)
    runner = Mock()
    monkeypatch.setattr(MODULE, 'gpu_available', probe)
    monkeypatch.setattr(MODULE, 'run', runner)
    assert MODULE.launch(mode) is expected
    assert probe.call_count == (0 if mode == 'cpu' else 1)
    command = runner.call_args.args[0]
    assert ('compose.gpu.yaml' in command) is expected
    assert command[-3:] == ['up', '-d', '--build']


def test_explicit_gpu_failure(monkeypatch):
    """Reject unavailable GPU in strict GPU mode without starting services."""
    runner = Mock()
    monkeypatch.setattr(MODULE, 'run', runner)
    monkeypatch.setattr(MODULE, 'gpu_available', lambda: False)
    with pytest.raises(RuntimeError, match='GPU probe failed'):
        MODULE.launch('gpu')
    assert all('up' not in call.args[0] for call in runner.call_args_list)


@pytest.mark.parametrize('code,output,expected', [
    (0, 'GPU 0: NVIDIA GeForce GTX 1060', True),
    (0, '', False), (1, '', False),
])
def test_probe(monkeypatch, code, output, expected):
    """Require successful NVIDIA enumeration inside the configured image."""
    runner = Mock(return_value=subprocess.CompletedProcess([], code, output))
    monkeypatch.setattr(MODULE, 'run', runner)
    assert MODULE.gpu_available() is expected
    assert runner.call_args.args[0][-4:] == [
        '--entrypoint', 'nvidia-smi', 'ollama', '-L']


def test_probe_timeout(monkeypatch):
    """Allow CPU selection when the hardware probe exceeds its deadline."""
    monkeypatch.setattr(MODULE, 'run', Mock(
        side_effect=subprocess.TimeoutExpired('docker', 180)))
    assert MODULE.gpu_available() is False


def test_startup_error_not_retried(monkeypatch):
    """Preserve startup failures instead of masking them with fallback."""
    runner = Mock(side_effect=[None, None, None,
                               subprocess.CalledProcessError(1, 'up')])
    monkeypatch.setattr(MODULE, 'run', runner)
    monkeypatch.setattr(MODULE, 'gpu_available', lambda: True)
    with pytest.raises(subprocess.CalledProcessError):
        MODULE.launch()
    assert runner.call_count == 4


def test_gpu_override_only_changes_ollama():
    """Grant devices only to Ollama and keep the base CPU-compatible."""
    base = yaml.safe_load((ROOT / 'compose.yaml').read_text())
    gpu = yaml.safe_load((ROOT / 'compose.gpu.yaml').read_text())
    assert 'deploy' not in base['services']['ollama']
    assert set(gpu['services']) == {'ollama'}
    device = gpu['services']['ollama']['deploy']['resources'][
        'reservations']['devices'][0]
    assert device == dict(driver='nvidia', count='all', capabilities=['gpu'])
