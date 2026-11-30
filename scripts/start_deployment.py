"""Launch the local deployment with optional NVIDIA device access."""

import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def compose_command(gpu=False):
    """Return explicit Compose files, independent of the caller's directory."""
    command = ['docker', 'compose', '-f', 'compose.yaml']
    if gpu:
        command += ['-f', 'compose.gpu.yaml']
    return command


def run(command, **kwargs):
    """Execute a command from the repository root without a shell."""
    return subprocess.run(command, cwd=ROOT, **kwargs)


def gpu_available():
    """Probe NVIDIA access in the actual configured Ollama image."""
    command = compose_command(True) + [
        'run', '--rm', '--no-deps', '-T', '--entrypoint',
        'nvidia-smi', 'ollama', '-L',
    ]
    # Visibility is not proof of CUDA kernel compatibility.
    try:
        result = run(command, capture_output=True, text=True, timeout=180)
    except subprocess.TimeoutExpired:
        print('GPU probe timed out; GPU access is unverified.', flush=True)
        return False
    if result.returncode != 0:
        print('GPU probe failed; GPU access is unverified.', flush=True)
        return False
    return any(line.startswith('GPU ') for line in result.stdout.splitlines())


def launch(mode='auto'):
    """Select a deployment; never retry unrelated startup failures as CPU."""
    if mode not in ('auto', 'cpu', 'gpu'):
        raise ValueError('Unsupported deployment mode.')
    # Fail early on daemon or base configuration errors.
    run(['docker', 'info', '--format', '{{.ServerVersion}}'], check=True)
    run(compose_command() + ['config', '--quiet'], check=True)
    gpu = False
    if mode != 'cpu':
        run(compose_command(True) + ['config', '--quiet'], check=True)
        gpu = gpu_available()
        if mode == 'gpu' and not gpu:
            raise RuntimeError('GPU mode requested but the GPU probe failed.')
    print('Deployment mode: ' + ('GPU-enabled' if gpu else 'CPU'), flush=True)
    # Compose reconciles device reservations when switching modes.
    run(compose_command(gpu) + ['up', '-d', '--build'], check=True)
    return gpu


def main():
    """Parse the requested mode and report startup failures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['auto', 'cpu', 'gpu'], default='auto')
    args = parser.parse_args()
    try:
        launch(args.mode)
    except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
        parser.exit(1, f'Deployment failed: {exc}\n')


if __name__ == '__main__':
    main()
