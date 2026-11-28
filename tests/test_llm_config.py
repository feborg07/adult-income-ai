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
