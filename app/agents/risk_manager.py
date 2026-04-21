"""
RiskManagerAgent — evaluates risk level and makes the final
escalation decision using the bank's risk thresholds.
"""

from __future__ import annotations

from typing import Optional

from crewai import Agent, Task

from .base_agent import BaseAgent


class RiskManagerAgent(BaseAgent):
    NAME = "Risk & Escalation Agent"
    ICON = "🛡️"
    DESCRIPTION = "Assesses risk levels and determines if human escalation is needed"

    # ── Agent construction ──────────────────────────────────────────

    def _build_agent(self) -> Agent:
        risk_context = self._policy_store.get_risk_context()
        return Agent(
            role="Risk Assessment & Escalation Manager",
            goal=(
                "Evaluate the overall risk level of the customer interaction and "
                "decide whether escalation to a human agent is required. Use the "
                "bank's SPECIFIC risk thresholds, auto-escalation keywords, and "
                "escalation paths. Match any dollar amounts mentioned against the "
                "amount thresholds. Check for auto-escalate keywords. Check if "
                "the applicable policy rules are marked as auto_resolve=false "
                "(requiring escalation)."
            ),
            backstory=(
                "You are the Head of Banking Risk Operations. You make escalation "
                "decisions based strictly on the bank's documented risk thresholds "
                "and escalation policies — not guesswork.\n\n"
                f"{risk_context}"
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
                f"Review the entire interaction analysis and make a final risk "
                f"and escalation decision.\n\n"
                f"CUSTOMER MESSAGE: \"{message}\"{ctx}\n\n"
                f"Consider all previous agent analyses and provide:\n"
                f"FINAL_RISK: [LOW|MEDIUM|HIGH|CRITICAL]\n"
                f"ESCALATE: [YES|NO]\n"
                f"ESCALATION_REASON: [reason if escalating, 'N/A' if not]\n"
                f"ESCALATION_TEAM: [which team if escalating: "
                f"FRAUD_TEAM|SENIOR_SUPPORT|LOAN_OFFICER|COMPLIANCE|N/A]\n"
                f"URGENCY: [ROUTINE|PRIORITY|IMMEDIATE]\n"
                f"RECOMMENDED_FOLLOWUP: [any follow-up actions needed]"
            ),
            expected_output=(
                "A structured risk assessment with FINAL_RISK, ESCALATE, "
                "ESCALATION_REASON, ESCALATION_TEAM, URGENCY, and "
                "RECOMMENDED_FOLLOWUP fields."
            ),
            agent=self._agent,
            context=context or [],
        )