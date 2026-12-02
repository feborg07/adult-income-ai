"""Deterministic tests for the Ollama runtime adapter and its failure policy."""

from dataclasses import replace
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock
import sys

import httpx
import pytest

from src.llm.config import load_llm_config
from src.llm.provider import LLMProviderError, build_provider


MESSAGES = [{"role": "user", "content": "Synthetic test profile."}]


class FakeResponseError(Exception):
    """Simulate the Ollama SDK's public error contract."""

    def __init__(self, status_code):
        """Retain the status while simulating a potentially private error body."""
        super().__init__("private provider response")
        self.status_code = status_code


def response(content="result", *, done=True, reason="stop"):
    """Build a synthetic response shaped like Ollama's ChatResponse."""
    return SimpleNamespace(message=SimpleNamespace(content=content), done=done, done_reason=reason)


@pytest.fixture
def fake_sdk(monkeypatch):
    """Replace the external SDK with a deterministic client double."""
    module = ModuleType("ollama")
    client = Mock()
    client.chat.return_value = response()
    module.Client = Mock(return_value=client)
    module.ResponseError = FakeResponseError
    monkeypatch.setitem(sys.modules, "ollama", module)
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    monkeypatch.setattr("src.llm.ollama_provider.sleep", Mock())
    return module, client


def make_provider(**overrides):
    """Create a provider using validated defaults and optional test settings."""
    return build_provider(replace(load_llm_config(environ={}), **overrides))


def test_client_options(fake_sdk):
    """Disable redirects and environment proxies; use explicit local URL and timeout."""
    sdk, _ = fake_sdk
    provider = make_provider()
    sdk.Client.assert_called_once_with(
        host="http://127.0.0.1:11434", timeout=180,
        trust_env=False, follow_redirects=False,
    )
    provider.close()
    sdk.Client.return_value.close.assert_called_once_with()


def test_text_generation(fake_sdk):
    """Return provider text with controlled generation options."""
    _, client = fake_sdk
    assert make_provider().generate(MESSAGES) == "result"
    client.chat.assert_called_once_with(
        model="qwen3.5:4b", messages=MESSAGES, stream=False, format=None,
        options={"temperature": 0, "num_ctx": 8192, "num_predict": 1024},
        think=False,
    )


def test_structured_generation(fake_sdk):
    """Forward JSON Schema and model selection without embedding domain logic."""
    _, client = fake_sdk
    schema = {"type": "object", "properties": {"age": {"type": "integer"}}}
    client.chat.return_value = response(' {"age": 35} ')
    provider = make_provider(model="qwen3.5:9b")
    assert provider.generate(MESSAGES, schema=schema) == '{"age": 35}'
    assert client.chat.call_args.kwargs["format"] == schema
    assert client.chat.call_args.kwargs["model"] == "qwen3.5:9b"


@pytest.mark.parametrize("messages", [[], [{"role": "tool", "content": "x"}],
    [{"role": "user", "content": " "}], [{"role": "user", "content": 1}],
    [{"role": "user", "content": "x", "extra": "x"}]])
def test_invalid_messages(fake_sdk, messages):
    """Reject malformed messages before making an SDK call."""
    _, client = fake_sdk
    with pytest.raises(LLMProviderError) as error:
        make_provider().generate(messages)
    assert error.value.code == "invalid_request"
    client.chat.assert_not_called()


def test_invalid_schema(fake_sdk):
    """Reject formats other than generic JSON, a mapping, or None."""
    _, client = fake_sdk
    with pytest.raises(LLMProviderError) as error:
        make_provider().generate(MESSAGES, schema="xml")
    assert error.value.code == "invalid_request"
    client.chat.assert_not_called()


@pytest.mark.parametrize("bad_response", [response(""), response(None),
    response(done=False), response(reason="length"), None])
def test_invalid_responses(fake_sdk, bad_response):
    """Reject empty, incomplete, truncated and malformed provider outputs."""
    _, client = fake_sdk
    client.chat.return_value = bad_response
    with pytest.raises(LLMProviderError) as error:
        make_provider().generate(MESSAGES)
    assert error.value.code == "invalid_response"
    assert client.chat.call_count == 1


@pytest.mark.parametrize("failure,code", [
    (ConnectionError("private"), "connection_error"),
    (httpx.ConnectTimeout("private"), "connection_error"),
    (FakeResponseError(503), "runtime_busy"), (FakeResponseError(429), "runtime_busy"),
])
def test_retry_transient_failure(fake_sdk, failure, code):
    """Recover from transient failures but stop after the configured retry limit."""
    _, client = fake_sdk
    client.chat.side_effect = [failure, response()]
    assert make_provider().generate(MESSAGES) == "result"
    assert client.chat.call_count == 2
    client.chat.reset_mock()
    client.chat.side_effect = failure
    with pytest.raises(LLMProviderError) as error:
        make_provider().generate(MESSAGES)
    assert error.value.code == code
    assert "private" not in str(error.value)
    assert client.chat.call_count == 2


@pytest.mark.parametrize("failure,code", [
    (FakeResponseError(404), "model_unavailable"),
    (FakeResponseError(401), "runtime_error"),
    (FakeResponseError(307), "runtime_error"),
    (httpx.ReadTimeout("private"), "timeout"),
    (httpx.ReadError("private"), "transport_error"),
    (ValueError("private"), "invalid_response"),
])
def test_nonretryable_failure(fake_sdk, failure, code):
    """Map permanent or potentially duplicate-execution failures to safe errors."""
    _, client = fake_sdk
    client.chat.side_effect = failure
    with pytest.raises(LLMProviderError) as error:
        make_provider().generate(MESSAGES)
    assert error.value.code == code
    assert "private" not in str(error.value)
    assert client.chat.call_count == 1


def test_no_retries_when_disabled(fake_sdk):
    """Honor a zero-retry configuration."""
    _, client = fake_sdk
    client.chat.side_effect = ConnectionError()
    with pytest.raises(LLMProviderError):
        make_provider(max_retries=0).generate(MESSAGES)
    assert client.chat.call_count == 1


def test_refuse_ambient_api_key(fake_sdk, monkeypatch):
    """Prevent the SDK from automatically forwarding a cloud credential."""
    sdk, _ = fake_sdk
    monkeypatch.setenv("OLLAMA_API_KEY", "private-key")
    with pytest.raises(LLMProviderError) as error:
        make_provider()
    assert error.value.code == "credential_config"
    assert "private-key" not in str(error.value)
    sdk.Client.assert_not_called()


def test_missing_dependency(monkeypatch):
    """Report a missing SDK without requiring it for importing the contract."""
    monkeypatch.setitem(sys.modules, "ollama", None)
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    with pytest.raises(LLMProviderError) as error:
        make_provider()
    assert error.value.code == "dependency_missing"


def test_real_sdk_request_contract(monkeypatch):
    """Exercise the installed SDK against an in-memory HTTP transport, not a live LLM."""
    import json

    ollama = pytest.importorskip("ollama")
    real_client = ollama.Client
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    seen = []

    def handler(request):
        """Capture the actual SDK request and return a valid API response."""
        seen.append(request)
        return httpx.Response(200, json={
            "model": "qwen3.5:4b", "created_at": "2026-11-28T00:00:00Z",
            "done": True, "done_reason": "stop",
            "message": {"role": "assistant", "content": '{"age":35}'},
            "total_duration": 6_000_000_000, "prompt_eval_count": 2174,
        })

    def client_factory(**kwargs):
        """Inject the test transport while retaining the actual SDK serialization."""
        return real_client(transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(ollama, "Client", client_factory)
    provider = make_provider()
    schema = {"type": "object", "properties": {"age": {"type": "integer"}}}
    from src.telemetry import measure_turn
    try:
        with measure_turn() as turn:
            assert provider.generate(MESSAGES, schema=schema) == '{"age":35}'
        call, = turn.snapshot().provider_calls
        assert call.metrics.total_seconds == 6
        assert call.metrics.prompt_tokens == 2174
    finally:
        provider.close()
    assert len(seen) == 1
    assert str(seen[0].url) == "http://127.0.0.1:11434/api/chat"
    assert "authorization" not in seen[0].headers
    assert json.loads(seen[0].content)["format"] == schema


def test_numeric_telemetry_with_retry(fake_sdk):
    """Record one logical request including retry and final runtime metrics."""
    from src.telemetry import measure_turn, ProviderTiming

    _, client = fake_sdk
    valid = response()
    valid.total_duration = 6_000_000_000
    valid.load_duration = 1_000_000_000
    valid.prompt_eval_duration = 3_000_000_000
    valid.eval_duration = 2_000_000_000
    valid.prompt_eval_count = 2174
    valid.eval_count = 57
    client.chat.side_effect = [ConnectionError('private'), valid]
    with measure_turn() as turn:
        assert make_provider().generate(MESSAGES) == 'result'
    call, = turn.snapshot().provider_calls
    assert call.succeeded and call.attempts == 2
    assert call.seconds >= 0
    assert call.metrics == ProviderTiming(6, 1, 3, 2, 2174, 57)
    assert 'private' not in repr(call)


def test_failed_provider_telemetry(fake_sdk):
    """Keep failure duration and attempt count without inventing runtime metrics."""
    from src.telemetry import measure_turn

    _, client = fake_sdk
    client.chat.side_effect = httpx.ReadTimeout('private')
    with measure_turn() as turn:
        with pytest.raises(LLMProviderError):
            make_provider().generate(MESSAGES)
    call, = turn.snapshot().provider_calls
    assert not call.succeeded and call.attempts == 1 and call.metrics is None
    assert 'private' not in repr(call)
