"""
BaseAgent — abstract base class for all banking agents.

Every concrete agent must implement:
  • ``_build_agent()`` — return a ``crewai.Agent``
  • ``build_task()``   — return a ``crewai.Task`` for a given message

The base class provides shared utilities (field extraction, metadata)
and enforces a consistent interface that the CrewManager relies on.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from crewai import Agent, Task, LLM

from app.core.policy_store import PolicyStore


class BaseAgent(ABC):
    """
    Abstract banking agent.

    Parameters
    ----------
    llm : crewai.LLM
        The language model instance to use.
    policy_store : PolicyStore
        Shared policy knowledge base.
    """

    # Subclasses should override these for display metadata.
    NAME: str = "BaseAgent"
    ICON: str = "🤖"
    DESCRIPTION: str = ""

    def __init__(self, llm: LLM, policy_store: PolicyStore) -> None:
        self._llm = llm
        self._policy_store = policy_store
        self._agent: Agent = self._build_agent()

    # ── Abstract interface ──────────────────────────────────────────

    @abstractmethod
    def _build_agent(self) -> Agent:
        """Construct and return the ``crewai.Agent``."""
        ...

    @abstractmethod
    def build_task(
        self,
        message: str,
        customer_id: Optional[str] = None,
        context: Optional[list[Task]] = None,
    ) -> Task:
        """
        Build a ``crewai.Task`` for a specific customer message.

        Parameters
        ----------
        message : str
            The customer's raw message text.
        customer_id : str, optional
            Customer identifier.
        context : list[Task], optional
            Previous tasks whose output this task depends on.
        """
        ...

    # ── Public accessors ────────────────────────────────────────────

    @property
    def agent(self) -> Agent:
        """Return the underlying ``crewai.Agent``."""
        return self._agent

    @property
    def metadata(self) -> dict:
        """Return display metadata for the API ``/agents`` endpoint."""
        return {
            "name": self.NAME,
            "icon": self.ICON,
            "role": self.DESCRIPTION,
        }

    # ── Shared helpers ──────────────────────────────────────────────

    @staticmethod
    def extract_field(text: str, field_name: str, default: str = "") -> str:
        """
        Pull a ``FIELD_NAME: value`` line from agent output text.
        """
        for line in text.split("\n"):
            if field_name.upper() in line.upper():
                parts = line.split(":", 1)
                if len(parts) == 2:
                    return parts[1].strip().strip("*[]").strip()
        return default

    @staticmethod
    def _context_line(customer_id: Optional[str]) -> str:
        return (
            f"\nCustomer ID: {customer_id}"
            if customer_id
            else "\nCustomer ID: Anonymous"
        )