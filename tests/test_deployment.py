"""Static regression checks for the application deployment contract."""

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]


def _pins(path):
    """Read exact direct dependency pins without interpreting comments."""
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([\w.-]+)==([^\s#]+)\s*(?:#.*)?", line.strip())
        if match:
            name, version = match.groups()
            result[re.sub(r"[-_.]+", "-", name.lower())] = version
    return result


def test_runtime_pins_match_development():
    """Prevent runtime dependency versions diverging from development pins."""
    runtime = _pins(ROOT / "requirements-runtime.txt")
    development = _pins(ROOT / "requirements.txt")
    assert runtime
    assert all(development.get(name) == version
               for name, version in runtime.items())


def test_runtime_dependencies_are_pinned():
    """Require exact pins for every declared direct runtime dependency."""
    path = ROOT / "requirements-runtime.txt"
    lines = [line for line in path.read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    assert len(_pins(path)) == len(lines)


def test_training_dependencies_are_excluded():
    """Keep the runtime dependency set independent of offline ML workflows."""
    runtime = _pins(ROOT / "requirements-runtime.txt")
    excluded = {"mlflow", "optuna", "catboost", "lightgbm", "evidently",
                "dvc", "dvc-s3", "pytest", "flake8", "jupyterlab"}
    assert excluded.isdisjoint(runtime)


def test_required_runtime_dependencies_present():
    """Retain model deserialization and application dependencies."""
    runtime = _pins(ROOT / "requirements-runtime.txt")
    required = {"numpy", "pandas", "scipy", "scikit-learn", "joblib",
                "xgboost", "pyyaml", "ollama", "httpx", "pydantic",
                "streamlit"}
    assert required <= runtime.keys()


def test_build_context_uses_allowlist():
    """Guard the deny-by-default build context and narrow configuration scope."""
    path = ROOT / ".dockerignore"
    rules = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    assert rules[0] == "**"
    assert "!configs/llm.yml" in rules
    assert "!.streamlit/config.toml" in rules
    assert not any(rule.startswith(("!models/", "!data/", "!.dvc/", "!.env"))
                   for rule in rules)


def test_dockerfile_runs_non_root():
    """Prevent accidental removal of the non-root runtime boundary."""
    source = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    users = re.findall(r"^USER\s+(.+)$", source, flags=re.MULTILINE)
    assert users and users[-1] == "10001:10001"
    assert "--server.address=0.0.0.0" in source
    assert "--browser.gatherUsageStats=false" in source


def test_shared_telemetry_is_in_build_context():
    """Retain the shared timing module in the deny-by-default runtime image."""
    assert '!src/telemetry.py' in (ROOT / '.dockerignore').read_text().splitlines()
