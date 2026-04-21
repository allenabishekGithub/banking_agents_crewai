"""
ResponseDrafterAgent — drafts the customer-facing response,
following per-category response guidelines and global rules.
"""

from __future__ import annotations

from typing import Optional

from crewai import Agent, Task

from .base_agent import BaseAgent


class ResponseDrafterAgent(BaseAgent):
    NAME = "Response Drafting Agent"
    ICON = "✍️"
    DESCRIPTION = "Crafts professional, empathetic customer-facing responses"

    # ── Agent construction ──────────────────────────────────────────

    def _build_agent(self) -> Agent:
        guidelines_text = self._policy_store.get_response_guidelines()
        global_text = self._policy_store.get_global_comm_privacy()

        return Agent(
            role="Customer Response Specialist",
            goal=(
                "Draft a professional, empathetic, and accurate response to the "
                "customer's banking query. The response MUST follow the bank's "
                "specific response guidelines for the detected intent category. "
                "Use the mandated tone, include required elements, and exclude "
                "restricted information. Keep responses under 200 words."
            ),
            backstory=(
                "You are an award-winning customer experience specialist. Your "
                "responses follow the bank's strict response guidelines for each "
                "category.\n\n"
                "RESPONSE GUIDELINES BY INTENT:\n"
                f"{guidelines_text}\n\n"
                "GLOBAL COMMUNICATION & PRIVACY RULES:\n"
                f"{global_text}\n\n"
                "CRITICAL: Never share internal policy IDs, rule references, or "
                "agent reasoning with the customer. The response must sound "
                "natural and human."
            ),
            llm=self._llm,
            verbose=False,
            allow_delegation=False,
        )

    # ── Task construction ───────────────────────────────────────────

    def build_task(
        self,
        message: str,
        customer_id: Optional[str] = None,
        context: Optional[list[Task]] = None,
    ) -> Task:
        ctx = self._context_line(customer_id)
        return Task(
            description=(
                f"Using the intent classification and policy analysis, draft a "
                f"professional customer response.\n\n"
                f"CUSTOMER MESSAGE: \"{message}\"{ctx}\n\n"
                f"Requirements:\n"
                f"- Acknowledge the customer's concern empathetically\n"
                f"- Provide accurate information within policy bounds\n"
                f"- Include clear next steps\n"
                f"- Use professional but warm tone\n"
                f"- Keep response concise (under 200 words)\n"
                f"- Do NOT share internal policy details or agent reasoning\n\n"
                f"Provide ONLY the customer-facing response text, nothing else."
            ),
            expected_output=(
                "A polished, customer-facing response message ready to send."
            ),
            agent=self._agent,
            context=context or [],
        )