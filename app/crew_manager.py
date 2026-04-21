"""
CrewManager — the single orchestrator that owns every agent.

Instantiates all four agent objects in ``__init__`` and exposes a
``process_message()`` method that assembles their tasks into a
CrewAI sequential crew, kicks it off, and returns parsed results.
"""

from __future__ import annotations

from typing import Optional

from crewai import Crew, Process

from app.core.config import AppConfig
from app.core.policy_store import PolicyStore
from app.agents.intent_classifier import IntentClassifierAgent
from app.agents.policy_advisor import PolicyAdvisorAgent
from app.agents.response_drafter import ResponseDrafterAgent
from app.agents.risk_manager import RiskManagerAgent
from app.agents.base_agent import BaseAgent


class CrewManager:
    """
    Orchestrates the multi-agent banking pipeline.

    Parameters
    ----------
    config : AppConfig
        Application configuration (API key, model, history).
    policy_store : PolicyStore
        The shared policy knowledge base.
    """

    def __init__(self, config: AppConfig, policy_store: PolicyStore) -> None:
        self._config = config
        self._policy_store = policy_store

        # Agents are instantiated here (lazily rebuilt when the LLM
        # config changes via ``_rebuild_agents``).
        self._agents: dict[str, BaseAgent] = {}
        self._agents_built_for: Optional[str] = None  # tracks model+key hash

    # ── Agent lifecycle ─────────────────────────────────────────────

    def _rebuild_agents(self) -> None:
        """(Re)build all four agent instances with the current LLM."""
        llm = self._config.build_llm()
        ps = self._policy_store

        self._agents = {
            "classifier": IntentClassifierAgent(llm, ps),
            "policy":     PolicyAdvisorAgent(llm, ps),
            "drafter":    ResponseDrafterAgent(llm, ps),
            "risk":       RiskManagerAgent(llm, ps),
        }
        self._agents_built_for = self._config_fingerprint

    @property
    def _config_fingerprint(self) -> str:
        """Simple hash so we know when to rebuild."""
        key = self._config.api_key or ""
        return f"{key[:8]}:{self._config.model}"

    def _ensure_agents(self) -> None:
        """Rebuild agents if the config has changed since last build."""
        if self._agents_built_for != self._config_fingerprint:
            self._rebuild_agents()

    # ── Public API ──────────────────────────────────────────────────

    @property
    def agent_metadata(self) -> list[dict]:
        """Return display metadata for all agents."""
        self._ensure_agents()
        return [a.metadata for a in self._agents.values()]

    def process_message(
        self,
        message: str,
        customer_id: Optional[str] = None,
    ) -> dict:
        """
        Run the full 4-agent pipeline on a customer message.

        Returns a dict with keys:
            intent, risk_level, escalated, response,
            agent_reasoning, processing_agents
        """
        self._ensure_agents()

        classifier = self._agents["classifier"]
        policy = self._agents["policy"]
        drafter = self._agents["drafter"]
        risk = self._agents["risk"]

        # ── Build tasks with dependency chain ───────────────────────
        classify_task = classifier.build_task(message, customer_id)
        policy_task = policy.build_task(
            message, customer_id, context=[classify_task]
        )
        draft_task = drafter.build_task(
            message, customer_id, context=[classify_task, policy_task]
        )
        risk_task = risk.build_task(
            message,
            customer_id,
            context=[classify_task, policy_task, draft_task],
        )

        # ── Assemble and kick off the crew ──────────────────────────
        crew = Crew(
            agents=[a.agent for a in self._agents.values()],
            tasks=[classify_task, policy_task, draft_task, risk_task],
            process=Process.sequential,
            verbose=False,
        )
        crew.kickoff()

        # ── Parse outputs ───────────────────────────────────────────
        raw = {
            "classification": classify_task.output.raw if classify_task.output else "",
            "policy_analysis": policy_task.output.raw if policy_task.output else "",
            "drafted_response": draft_task.output.raw if draft_task.output else "",
            "risk_assessment": risk_task.output.raw if risk_task.output else "",
        }

        intent = BaseAgent.extract_field(raw["classification"], "INTENT", "GENERAL")
        risk_level = BaseAgent.extract_field(raw["risk_assessment"], "FINAL_RISK", "LOW")
        escalate = (
            BaseAgent.extract_field(raw["risk_assessment"], "ESCALATE", "NO")
            .upper()
            .strip()
            == "YES"
        )

        return {
            "intent": intent,
            "risk_level": risk_level,
            "escalated": escalate,
            "response": raw["drafted_response"],
            "agent_reasoning": raw,
            "processing_agents": [
                classifier.NAME,
                policy.NAME,
                drafter.NAME,
                risk.NAME,
            ],
        }