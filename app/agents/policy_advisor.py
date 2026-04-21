"""
PolicyAdvisorAgent — maps the classified intent to the bank's
concrete policy rules, citing specific rule IDs.
"""

from __future__ import annotations

from typing import Optional

from crewai import Agent, Task

from .base_agent import BaseAgent


class PolicyAdvisorAgent(BaseAgent):
    NAME = "Banking Policy Agent"
    ICON = "📋"
    DESCRIPTION = "Applies banking regulations, compliance rules, and policy constraints"

    # ── Agent construction ──────────────────────────────────────────

    def _build_agent(self) -> Agent:
        all_policies = self._policy_store.get_all_formatted()
        return Agent(
            role="Banking Rules & Policy Advisor",
            goal=(
                "Apply the bank's SPECIFIC policies, regulations, and compliance "
                "rules to the customer's situation. You MUST reference the actual "
                "policy rules provided in your knowledge base — do NOT invent or "
                "assume policies. Determine what actions are permitted, what "
                "information can be shared, what regulatory constraints apply, and "
                "cite the specific rule IDs (e.g., FRD-001-A, TXN-001-C)."
            ),
            backstory=(
                "You are the Chief Compliance Officer's right hand at the bank. "
                "You have memorized every single policy rule and you ONLY cite "
                "rules from the official policy document. You never make up rules. "
                "If a situation is not covered by an existing policy, you "
                "explicitly say so and recommend escalation.\n\n"
                "HERE IS THE COMPLETE BANK POLICY DOCUMENT YOU MUST REFERENCE:\n"
                "======================================================\n"
                f"{all_policies}\n"
                "======================================================\n\n"
                "IMPORTANT: Only cite rules that exist in the above document. "
                "Always reference the rule ID (e.g., FRD-001-B, LN-001-C) when "
                "applying a rule."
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
        all_policy_text = self._policy_store.get_all_formatted()
        return Task(
            description=(
                f"Based on the intent classification from the previous agent, "
                f"look up the EXACT policy rules that apply to this customer's "
                f"situation from the bank's policy document below.\n\n"
                f"CUSTOMER MESSAGE: \"{message}\"{ctx}\n\n"
                f"BANK POLICY DOCUMENT:\n{all_policy_text}\n\n"
                f"Instructions:\n"
                f"1. Identify which category's rules apply based on the classified intent\n"
                f"2. List EVERY rule ID that is relevant (e.g., FRD-001-A, TXN-001-C)\n"
                f"3. Note which rules are auto-resolvable and which require escalation\n"
                f"4. Include all applicable global rules\n\n"
                f"Provide your analysis in this format:\n"
                f"APPLICABLE_RULES: [list specific rule IDs and their text]\n"
                f"PERMITTED_ACTIONS: [what the bank can do per these rules]\n"
                f"RESTRICTED_ACTIONS: [what must NOT be done per these rules]\n"
                f"AUTO_RESOLVABLE: [YES/NO based on the rules]\n"
                f"COMPLIANCE_NOTES: [relevant global compliance rules]\n"
                f"INFORMATION_SHARING: [what can/cannot be shared per privacy rules]"
            ),
            expected_output=(
                "A structured policy analysis citing specific rule IDs from the "
                "policy document, with APPLICABLE_RULES, PERMITTED_ACTIONS, "
                "RESTRICTED_ACTIONS, AUTO_RESOLVABLE, COMPLIANCE_NOTES, and "
                "INFORMATION_SHARING fields."
            ),
            agent=self._agent,
            context=context or [],
        )