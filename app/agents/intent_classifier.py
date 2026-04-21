"""
IntentClassifierAgent — classifies customer messages into
FRAUD / TRANSACTION / LOAN / CARD / GENERAL with a risk score.
"""

from __future__ import annotations

from typing import Optional

from crewai import Agent, Task

from .base_agent import BaseAgent


class IntentClassifierAgent(BaseAgent):
    NAME = "Intent Classification Agent"
    ICON = "🎯"
    DESCRIPTION = "Classifies customer messages into FRAUD, TRANSACTION, LOAN, CARD, or GENERAL"

    # ── Agent construction ──────────────────────────────────────────

    def _build_agent(self) -> Agent:
        policy_summary = self._policy_store.get_all_formatted()
        return Agent(
            role="Intent Classification Specialist",
            goal=(
                "Accurately classify the customer's banking message into one of "
                "these categories: "
                "FRAUD (suspicious activity, unauthorized transactions, stolen cards), "
                "TRANSACTION (payment issues, transfer problems, failed transactions, balance inquiries), "
                "LOAN (loan applications, EMI payments, interest rates, pre-approvals), "
                "CARD (card activation, blocking, replacement, limit changes), "
                "GENERAL (account info, branch details, document requests, other queries). "
                "Also assign a preliminary risk score: LOW, MEDIUM, or HIGH."
            ),
            backstory=(
                "You are a veteran banking operations analyst with 15 years of "
                "experience in customer intent recognition. You have processed "
                "over 1 million customer messages and can instantly recognize the "
                "nuances between a simple query and a potential fraud alert. You "
                "never miss a fraud signal and you never misclassify — lives and "
                "livelihoods depend on your accuracy.\n\n"
                "You are deeply familiar with ALL of the bank's policies and use "
                "them to guide your classification. Here is the full policy "
                "reference:\n\n"
                f"{policy_summary}"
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
                f"Analyze the following customer banking message and classify "
                f"its intent.\n\n"
                f"CUSTOMER MESSAGE: \"{message}\"{ctx}\n\n"
                f"Provide your classification in this exact format:\n"
                f"INTENT: [FRAUD|TRANSACTION|LOAN|CARD|GENERAL]\n"
                f"RISK_SCORE: [LOW|MEDIUM|HIGH]\n"
                f"CONFIDENCE: [percentage]\n"
                f"KEY_SIGNALS: [comma-separated signals that led to your classification]\n"
                f"SUMMARY: [one-line summary of the customer's core need]"
            ),
            expected_output=(
                "A structured classification with INTENT, RISK_SCORE, "
                "CONFIDENCE, KEY_SIGNALS, and SUMMARY fields."
            ),
            agent=self._agent,
        )