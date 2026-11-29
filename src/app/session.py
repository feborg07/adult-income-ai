"""Framework-independent ownership of a single conversational session."""
from threading import Lock
from typing import Any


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
                result = self._orchestrator.submit(message)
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
