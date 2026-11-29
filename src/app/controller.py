"""Application composition without a dependency on Streamlit."""
from threading import Lock
from typing import Any, Callable

from src.app.session import AppSession


class ApplicationController:
    """Share the approved application while constructing isolated sessions."""

    def __init__(self, application: Any, provider_factory: Callable[[], Any]):
        """Retain the existing application and an injectable provider factory."""
        self._application = application
        self._provider_factory = provider_factory
        self._turn_lock = Lock()

    def new_session(self) -> AppSession:
        """Create a provider and orchestrator; clean up on initialization failure."""
        provider = self._provider_factory()
        try:
            orchestrator = self._application.new_session(provider)
        except Exception:
            # Cleanup must not obscure the original initialization failure.
            try:
                provider.close()
            except Exception:
                pass
            raise
        return AppSession(provider, orchestrator, self._turn_lock)


def build_controller() -> ApplicationController:
    """Compose the existing production application and configured LLM factory."""
    from src.llm.config import load_llm_config
    from src.llm.orchestrator import Application
    from src.llm.provider import build_provider

    config = load_llm_config()
    application = Application()
    return ApplicationController(application, lambda: build_provider(config))
