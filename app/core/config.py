"""
Application configuration singleton.

Holds runtime state that is shared across the API server and the
CrewManager: OpenAI credentials, selected model, and conversation
history.  Thread-safe via a simple lock on mutable fields.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from typing import Optional

from crewai import LLM


@dataclass
class AppConfig:
    """
    Central configuration object.  Instantiated once in ``main.py``
    and injected into both the API server and the CrewManager.
    """

    _api_key: Optional[str] = field(default=None, repr=False)
    _model: str = "gpt-4o-mini"
    _conversation_history: list[dict] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # ── API key / model ─────────────────────────────────────────────

    @property
    def api_key(self) -> Optional[str]:
        return self._api_key or os.environ.get("OPENAI_API_KEY")

    @api_key.setter
    def api_key(self, value: str) -> None:
        with self._lock:
            self._api_key = value

    @property
    def model(self) -> str:
        return self._model

    @model.setter
    def model(self, value: str) -> None:
        with self._lock:
            self._model = value

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    @property
    def config_source(self) -> str:
        if self._api_key:
            return "runtime"
        if os.environ.get("OPENAI_API_KEY"):
            return "env"
        return "none"

    # ── LLM factory ─────────────────────────────────────────────────

    def build_llm(self) -> LLM:
        """Return a configured ``crewai.LLM`` instance."""
        key = self.api_key
        if not key:
            raise RuntimeError(
                "OpenAI API key not configured. "
                "Use POST /api/configure or set OPENAI_API_KEY env var."
            )
        return LLM(model=f"openai/{self._model}", api_key=key)

    # ── Conversation history ────────────────────────────────────────

    @property
    def conversation_history(self) -> list[dict]:
        with self._lock:
            return list(self._conversation_history)

    def append_history(self, entry: dict) -> None:
        with self._lock:
            self._conversation_history.append(entry)

    def clear_history(self) -> None:
        with self._lock:
            self._conversation_history.clear()

    @property
    def history_count(self) -> int:
        with self._lock:
            return len(self._conversation_history)