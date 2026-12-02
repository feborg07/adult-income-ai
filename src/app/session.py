"""Framework-independent ownership of a single conversational session."""
from dataclasses import replace
from threading import Lock
from typing import Any

from src.app.chat_fallback import ChatFallback, GUIDED_OFFER
from src.llm.diagnostics import event
from src.llm.orchestrator import TurnResult


class SessionBusyError(RuntimeError):
    """Indicate that a session already has an operation in progress."""


class AppSession:
    """Own one provider, one orchestrator and the latest displayable result."""

    def __init__(self, provider: Any, orchestrator: Any, turn_lock: Any):
        """Initialize isolated state and retain the shared execution lock."""
        self._provider = provider
        self._orchestrator = orchestrator
        self._turn_lock = turn_lock
        self._lock = Lock()
        self._closed = False
        self._fallback = ChatFallback()
        self.latest_result = None

    @property
    def closed(self) -> bool:
        """Return whether this session has been closed."""
        return self._closed

    def _acquire(self) -> None:
        """Reject overlapping operations and use after closure."""
        if not self._lock.acquire(blocking=False):
            raise SessionBusyError('A session operation is already in progress.')
        if self._closed:
            self._lock.release()
            raise RuntimeError('The session is closed.')

    def submit(self, message: str) -> Any:
        """Delegate a turn without retaining stale predictions on failure."""
        self._acquire()
        try:
            self.latest_result = None
            # Serialize turns across sessions until shared-resource concurrency is verified.
            with self._turn_lock:
                before = self._orchestrator.pending_question
                result = self._orchestrator.submit(message)
                if isinstance(result, TurnResult) and self._fallback.observe(
                        before, self._orchestrator.pending_question, result.status, message):
                    result = replace(result, message=result.message + "\n\n" + GUIDED_OFFER)
                    event("guided_form_suggested", field=self._fallback.field,
                          attempts=self._fallback.attempts)
            self.latest_result = result
            return result
        finally:
            self._lock.release()

    @property
    def guided_form_suggested(self) -> bool:
        """Expose whether the current question has reached the fallback threshold."""
        self._acquire()
        try:
            return self._fallback.suggested
        finally:
            self._lock.release()

    @property
    def review(self) -> Any:
        """Return the current authoritative review snapshot under the session lock."""
        self._acquire()
        try:
            return self._orchestrator.review
        finally:
            self._lock.release()

    def prepare_structured_review(self, values: Any) -> Any:
        """Stage an explicitly submitted form under the normal session lock."""
        self._acquire()
        try:
            self.latest_result = None
            with self._turn_lock:
                result = self._orchestrator.prepare_structured_review(values)
            if result.status == "review":
                self._fallback.reset()
            self.latest_result = result
            return result
        finally:
            self._lock.release()

    def confirm_profile(self, token: str, values: Any) -> Any:
        """Submit explicit structured confirmation without passing through the LLM."""
        self._acquire()
        try:
            self.latest_result = None
            with self._turn_lock:
                result = self._orchestrator.confirm_profile(token, values)
            self.latest_result = result
            return result
        finally:
            self._lock.release()

    def reopen_review(self) -> Any:
        """Hide the old prediction and request a new review before any edit."""
        self._acquire()
        try:
            self.latest_result = None
            result = self._orchestrator.reopen_review()
            self.latest_result = result
            return result
        finally:
            self._lock.release()

    def reset(self) -> None:
        """Reset the authoritative profile and clear the displayed result."""
        self._acquire()
        try:
            self.latest_result = None
            self._orchestrator.reset()
            self._fallback.reset()
        finally:
            self._lock.release()

    def close(self) -> None:
        """Release the provider once and discard conversational references."""
        if not self._lock.acquire(blocking=False):
            raise SessionBusyError('A session operation is already in progress.')
        try:
            if self._closed:
                return
            self._closed = True
            self._fallback.reset()
            self.latest_result = None
            provider = self._provider
            self._provider = None
            self._orchestrator = None
            provider.close()
        finally:
            self._lock.release()

    @property
    def profile_state(self) -> Any:
        """Expose the engine's immutable snapshot without copying profile values."""
        self._acquire()
        try:
            # Support the documented state snapshot through the engine or session.
            state = getattr(self._orchestrator, 'state', None)
            if state is None:
                session = getattr(self._orchestrator, 'session', None)
                state = getattr(session, 'state', None)
            return state
        finally:
            self._lock.release()

    def diagnostic_snapshot(self) -> dict:
        """Return only profile facts and pending context under the session lock."""
        self._acquire()
        try:
            engine = self._orchestrator
            state = engine.state
            pending = engine.pending_question
            return {'resolved': dict(state.resolved), 'evidence': dict(state.evidence),
                    'provenance': dict(state.provenance),
                    'issues': {k: {'status': v.status, 'candidates': list(v.candidates)}
                               for k, v in state.issues.items()},
                    'pending': {'field': pending.field, 'status': pending.status,
                                'text': pending.text} if pending else None,
                    'ready': state.ready, 'review_available': engine.review is not None}
        finally:
            self._lock.release()
