"""Verify timing units and failure behavior without a live provider."""

from unittest.mock import Mock

import pytest

from src import telemetry as MODULE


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
        'load_duration': 0, 'prompt_eval_duration': 10 ** 400,
    })
    assert result == MODULE.ProviderTiming(load_seconds=0)


def test_turn_records_multiple_operations_and_failures(monkeypatch):
    """Measure each call and failed inference without losing the turn duration."""
    monkeypatch.setattr(MODULE, 'perf_counter', Mock(side_effect=range(8)))
    with MODULE.measure_turn() as turn:
        with MODULE.measure_provider() as call:
            call.attempts = 2
        with MODULE.measure_provider() as call:
            call.attempts = 1
        with pytest.raises(RuntimeError):
            with MODULE.measure_inference():
                raise RuntimeError('synthetic')
    assert turn.snapshot() == MODULE.TurnTiming(
        7, (MODULE.ProviderCall(1, True, 2), MODULE.ProviderCall(1, True, 1)),
        (MODULE.InferenceCall(1, False),))


def test_scope_restoration_and_thread_isolation():
    """Prevent independent turns or nested scopes from collecting each other's calls."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    barrier = Barrier(2)

    def collect(attempts):
        """Collect concurrent and nested operations within one thread."""
        with MODULE.measure_turn() as outer:
            barrier.wait(timeout=5)
            with MODULE.measure_turn() as inner:
                with MODULE.measure_provider() as call:
                    call.attempts = 99
            assert inner.snapshot().provider_calls[0].attempts == 99
            with MODULE.measure_provider() as call:
                call.attempts = attempts
        return outer.snapshot()

    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(collect, (1, 2))
    assert [c.attempts for c in first.provider_calls] == [1]
    assert [c.attempts for c in second.provider_calls] == [2]
    with MODULE.measure_turn() as fresh:
        pass
    assert not fresh.snapshot().provider_calls


def test_transcript_timing_survives_rerender_and_reset(monkeypatch):
    """Store each duration on its own message and discard it on reset."""
    from types import SimpleNamespace
    from src.app.components import initial_messages, submit_message, render_chat_message

    monkeypatch.setattr(MODULE, 'perf_counter', Mock(side_effect=[0, 3, 4, 6]))
    session = Mock()
    session.submit.return_value = SimpleNamespace(status='clarification',
                                                   message='reply', response_source=None)
    messages = submit_message(session, initial_messages(), 'hello')
    assert messages[-1].timing.seconds == 3
    assert messages[-2].timing is None
    ui = Mock()
    from unittest.mock import MagicMock
    ui.chat_message.return_value = MagicMock()
    render_chat_message(ui, messages[-1])
    render_chat_message(ui, messages[-1])
    assert ui.caption.call_count == 4
    ui.caption.assert_any_call('Response time: 3.00 s')
    session.submit.assert_called_once_with('hello')
    session.submit.return_value.status = 'reset'
    reset = submit_message(session, messages, 'reset')
    assert len(reset) == 2 and reset[-1].timing.seconds == 2
    assert reset[0].timing is None


def test_failed_turn_does_not_reuse_telemetry():
    """Retain only current failure timing and never expose exception details."""
    from src.app.components import initial_messages, submit_message, SAFE_ERROR

    session = Mock()
    session.submit.side_effect = RuntimeError('private')
    messages = submit_message(session, initial_messages(), 'hello')
    assert messages[-1].text == SAFE_ERROR
    assert messages[-1].timing.seconds >= 0
    assert not messages[-1].timing.provider_calls
    assert not messages[-1].timing.inference_calls


def test_render_numeric_details():
    """Render measured metrics, including zero, while omitting unavailable fields."""
    from unittest.mock import MagicMock
    from src.app.components import render_timing

    ui = MagicMock()
    render_timing(ui, MODULE.TurnTiming(5, (
        MODULE.ProviderCall(4, True, 2, MODULE.ProviderTiming(
            load_seconds=0, prompt_seconds=2, output_tokens=57)),
        MODULE.ProviderCall(0.5, False, 1),),
        (MODULE.InferenceCall(0.01, True),)))
    ui.caption.assert_called_once_with('Response time: 5.00 s')
    lines = [call.args[0] for call in ui.text.call_args_list]
    assert 'LLM request time: 4.500 s' in lines
    assert 'Model loading: 0.000 s' in lines
    assert 'Generated tokens: 57' in lines
    assert 'XGBoost inference service: 0.010000 s (completed)' in lines
    assert not any(line.startswith('Runtime total:') for line in lines)
