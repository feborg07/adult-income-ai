"""Configuration and local-runtime safety tests."""

from dataclasses import replace

import pytest
import yaml

from src.llm.config import DEFAULT_CONFIG, LLMConfigError, load_llm_config


def test_default_config():
    """Load the repository defaults without environment overrides."""
    config = load_llm_config(environ={})
    assert config.runtime == "ollama"
    assert config.model == "qwen3.5:4b"
    assert config.host == "http://127.0.0.1:11434"
    assert config.temperature == 0


def test_environment_overrides():
    """Select a different local model and port without editing YAML."""
    config = load_llm_config(environ={
        "ADULT_INCOME_LLM_MODEL": "qwen3.5:9b",
        "ADULT_INCOME_OLLAMA_HOST": "http://localhost:12345",
    })
    assert config.model == "qwen3.5:9b"
    assert config.host == "http://localhost:12345"


@pytest.mark.parametrize("host", [
    "https://ollama.com", "http://10.0.0.1:11434", "http://localhost:0",
    "http://127.0.0.1:11434/path", "http://secret@localhost:11434",
    "http://localhost:11434?secret=token", "http://localhost", 123,
])
def test_reject_nonlocal_or_invalid_host(host):
    """Reject remote hosts, malformed URLs and embedded credentials."""
    with pytest.raises(LLMConfigError, match="loopback") as error:
        replace(load_llm_config(environ={}), host=host)
    assert "secret" not in str(error.value)


@pytest.mark.parametrize("host", ["http://localhost:11434", "http://[::1]:11434"])
def test_accept_loopback_variants(host):
    """Allow explicit IPv6 and localhost loopback endpoints."""
    assert replace(load_llm_config(environ={}), host=host).host == host


@pytest.mark.parametrize("field,value", [
    ("runtime", "transformers"), ("model", "qwen3.5"),
    ("model", "gpt-oss:120b-cloud"), ("model", "example:cloud"),
    ("model", ""), ("timeout_seconds", 0), ("timeout_seconds", float("inf")),
    ("max_retries", True), ("max_retries", 4), ("retry_delay_seconds", -1),
    ("temperature", float("nan")), ("temperature", -0.1),
    ("context_tokens", 100), ("max_output_tokens", 8192), ("think", "auto"),
])
def test_reject_invalid_config(field, value):
    """Reject unsupported or unbounded execution settings."""
    with pytest.raises(LLMConfigError):
        replace(load_llm_config(environ={}), **{field: value})


@pytest.mark.parametrize("change", ["missing", "extra", "invalid_yaml", "not_mapping"])
def test_reject_malformed_config_file(tmp_path, change):
    """Fail safely on malformed or incompatible configuration files."""
    path = tmp_path / "llm.yml"
    data = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    if change == "missing":
        del data["model"]
    elif change == "extra":
        data["api_key"] = "private"
    elif change == "invalid_yaml":
        data = None
    if change == "invalid_yaml":
        path.write_text("model: [", encoding="utf-8")
    else:
        path.write_text(yaml.safe_dump([] if change == "not_mapping" else data), encoding="utf-8")
    with pytest.raises(LLMConfigError) as error:
        load_llm_config(path, environ={})
    assert "private" not in str(error.value)


def test_missing_config_file(tmp_path):
    """Return a safe configuration error when the file is missing."""
    with pytest.raises(LLMConfigError, match="Unable to read"):
        load_llm_config(tmp_path / "absent.yml", environ={})


def test_docker_endpoint_requires_explicit_mode():
    """Reject the Compose endpoint unless Docker mode is selected."""
    with pytest.raises(LLMConfigError):
        load_llm_config(environ={"ADULT_INCOME_OLLAMA_HOST": "http://ollama:11434"})


def test_docker_endpoint_accepted():
    """Accept the exact internal Compose service URL in Docker mode."""
    config = load_llm_config(environ={
        "ADULT_INCOME_DEPLOYMENT": "docker",
        "ADULT_INCOME_OLLAMA_HOST": "http://ollama:11434",
    })
    assert config.host == "http://ollama:11434"
    assert config.deployment == "docker"


@pytest.mark.parametrize("host", [
    "http://localhost:11434", "http://127.0.0.1:11434",
    "http://ollama:12345", "https://ollama:11434",
    "http://ollama:11434/", "http://ollama:11434/path",
    "http://ollama:11434?token=secret", "http://ollama:11434#fragment",
    "http://secret@ollama:11434", "http://ollama.example:11434",
    "http://10.0.0.1:11434", "http://host.docker.internal:11434",
    "http://ollama:11434\n", "http://ollama:11434?", 123,
])
def test_docker_rejects_other_endpoints(host):
    """Reject every endpoint other than the exact Compose URL in Docker mode."""
    with pytest.raises(LLMConfigError) as error:
        load_llm_config(environ={
            "ADULT_INCOME_DEPLOYMENT": "docker",
            "ADULT_INCOME_OLLAMA_HOST": host,
        })
    assert "secret" not in str(error.value)


@pytest.mark.parametrize("mode", ["", "Docker", "remote", "production", " docker "])
def test_reject_unknown_deployment_mode(mode):
    """Reject unrecognized deployment modes instead of silently falling back."""
    with pytest.raises(LLMConfigError):
        load_llm_config(environ={"ADULT_INCOME_DEPLOYMENT": mode})


def test_deployment_mode_cannot_be_set_in_yaml(tmp_path):
    """Keep the deployment mode an explicit process-level setting."""
    values = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    values["deployment"] = "docker"
    path = tmp_path / "llm.yml"
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    with pytest.raises(LLMConfigError):
        load_llm_config(path, environ={})


def test_docker_mode_requires_endpoint_override():
    """Do not silently use the native loopback default inside Docker."""
    with pytest.raises(LLMConfigError):
        load_llm_config(environ={"ADULT_INCOME_DEPLOYMENT": "docker"})


def test_explicit_native_mode():
    """Preserve native mode and its default loopback endpoint."""
    config = load_llm_config(environ={"ADULT_INCOME_DEPLOYMENT": "native"})
    assert config.deployment == "native"
    assert config.host == "http://127.0.0.1:11434"
