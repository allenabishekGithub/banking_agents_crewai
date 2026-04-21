"""
PolicyStore — read/write/format the banking policy knowledge base.

This class encapsulates ALL policy I/O and formatting so that agents
and the API server never touch the JSON file directly.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Optional


CATEGORIES = ("fraud", "transaction", "loan", "card", "general")


class PolicyStore:
    """Thread-safe wrapper around ``policies.json``."""

    def __init__(self, path: Optional[str] = None) -> None:
        self._path = path or os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "policies.json"
        )
        self._lock = threading.Lock()

    # ── Raw I/O ─────────────────────────────────────────────────────

    def load(self) -> dict:
        """Load the full policy dict from disk."""
        with self._lock:
            try:
                with open(self._path, "r") as fh:
                    return json.load(fh)
            except FileNotFoundError:
                return {"error": "policies.json not found"}

    def save(self, policies: dict) -> None:
        """Persist the full policy dict to disk."""
        with self._lock:
            with open(self._path, "w") as fh:
                json.dump(policies, fh, indent=2)

    # ── Formatting helpers (used by agents) ─────────────────────────

    def get_all_formatted(self) -> str:
        """Return ALL rules + global rules as a formatted string."""
        policies = self.load()
        sections: list[str] = []

        for key in CATEGORIES:
            cat = policies.get(key)
            if not cat:
                continue
            sections.append(
                f"\n=== {cat.get('title', key.upper())} ==="
            )
            for rule in cat.get("rules", []):
                sections.append(f"  [{rule['id']}] {rule['rule']}")

        global_rules = policies.get("global_rules", {})
        if global_rules:
            sections.append("\n=== GLOBAL RULES ===")
            for category, rules_list in global_rules.items():
                sections.append(
                    f"  [{category.upper().replace('_', ' ')}]"
                )
                for r in rules_list:
                    sections.append(f"    • {r}")

        return "\n".join(sections)

    def get_for_intent(self, intent: str) -> str:
        """Return intent-specific rules + global rules + risk thresholds."""
        policies = self.load()
        key = intent.lower().strip()
        sections: list[str] = []

        # ── Category-specific ──
        cat = policies.get(key)
        if cat:
            sections.append(
                f"=== {cat.get('title', key.upper())} "
                f"(Policy {cat.get('policy_id', 'N/A')}) ==="
            )
            for rule in cat.get("rules", []):
                flag = (
                    "[AUTO-RESOLVABLE]"
                    if rule.get("auto_resolve")
                    else "[REQUIRES ESCALATION]"
                )
                sections.append(
                    f"  [{rule['id']}] (Severity: {rule['severity']}) {flag}\n"
                    f"    → {rule['rule']}"
                )
            esc = cat.get("escalation", {})
            if esc:
                sections.append(
                    f"\n  ESCALATION: Team={esc.get('team','N/A')}, "
                    f"SLA={esc.get('sla_minutes','N/A')} min, "
                    f"Channel={esc.get('channel','N/A')}"
                )
            guide = cat.get("response_guidelines", {})
            if guide:
                sections.append(f"\n  RESPONSE TONE: {guide.get('tone','N/A')}")
                sections.append(f"  MUST INCLUDE: {', '.join(guide.get('must_include', []))}")
                sections.append(f"  MUST NOT INCLUDE: {', '.join(guide.get('must_not_include', []))}")
                sections.append(f"  OPENING TEMPLATE: \"{guide.get('template_opening','')}\"")

        # ── Global rules ──
        global_rules = policies.get("global_rules", {})
        if global_rules:
            sections.append("\n=== GLOBAL RULES (Apply to ALL interactions) ===")
            for category, rules_list in global_rules.items():
                sections.append(f"\n  [{category.upper().replace('_', ' ')}]")
                for r in rules_list:
                    sections.append(f"    • {r}")

        # ── Risk thresholds ──
        risk = policies.get("risk_thresholds", {})
        if risk:
            sections.append("\n=== RISK THRESHOLDS ===")
            sections.append(
                f"  Auto-escalate keywords: "
                f"{', '.join(risk.get('auto_escalate_keywords', []))}"
            )
            for level, t in risk.get("amount_thresholds", {}).items():
                lo = f"${t.get('min', 0):,}" if t.get("min") else "$0"
                hi = f" - ${t['max']:,}" if t.get("max") else "+"
                sections.append(f"  {level.upper()}: {lo}{hi} → Risk={t['risk']}")
            if risk.get("fraud_indicators"):
                sections.append("  Fraud indicators:")
                for fi in risk["fraud_indicators"]:
                    sections.append(f"    ⚠ {fi}")

        return "\n".join(sections)

    def get_response_guidelines(self) -> str:
        """Return per-category response guidelines for the Drafter."""
        policies = self.load()
        lines: list[str] = []
        for key in CATEGORIES:
            cat = policies.get(key, {})
            guide = cat.get("response_guidelines", {})
            if guide:
                lines.append(
                    f"  If intent is {key.upper()}:\n"
                    f"    Tone: {guide.get('tone', 'N/A')}\n"
                    f"    Must include: {', '.join(guide.get('must_include', []))}\n"
                    f"    Must NOT include: {', '.join(guide.get('must_not_include', []))}\n"
                    f"    Opening: \"{guide.get('template_opening', '')}\""
                )
        return "\n".join(lines)

    def get_global_comm_privacy(self) -> str:
        """Communication + data-privacy global rules for the Drafter."""
        policies = self.load()
        gr = policies.get("global_rules", {})
        rules = gr.get("communication", []) + gr.get("data_privacy", [])
        return "\n".join(f"  • {r}" for r in rules)

    def get_risk_context(self) -> str:
        """Risk thresholds, escalation paths, non-auto rules for the Risk agent."""
        policies = self.load()

        # Risk thresholds
        risk = policies.get("risk_thresholds", {})
        parts: list[str] = []
        if risk:
            parts.append("RISK THRESHOLDS:")
            parts.append(
                f"  Auto-escalate keywords: "
                f"{', '.join(risk.get('auto_escalate_keywords', []))}"
            )
            for level, t in risk.get("amount_thresholds", {}).items():
                lo = f"${t.get('min',0):,}" if t.get("min") else "$0"
                hi = f" - ${t['max']:,}" if t.get("max") else "+"
                parts.append(f"  {level.upper()}: {lo}{hi} → Risk={t['risk']}")
            parts.append("  Fraud indicators:")
            for fi in risk.get("fraud_indicators", []):
                parts.append(f"    ⚠ {fi}")

        # Escalation paths per category
        parts.append("\nESCALATION PATHS:")
        for key in CATEGORIES:
            esc = policies.get(key, {}).get("escalation", {})
            if esc:
                parts.append(
                    f"  {key.upper()}: Team={esc.get('team','N/A')}, "
                    f"SLA={esc.get('sla_minutes','N/A')} min, "
                    f"Channel={esc.get('channel','N/A')}"
                )

        # Non-auto-resolvable rules
        parts.append("\nRULES THAT REQUIRE HUMAN ESCALATION (auto_resolve=false):")
        for key in CATEGORIES:
            for rule in policies.get(key, {}).get("rules", []):
                if not rule.get("auto_resolve", True):
                    parts.append(f"  [{rule['id']}] {rule['rule'][:120]}...")

        # Compliance global rules
        parts.append("\nGLOBAL COMPLIANCE RULES:")
        for r in policies.get("global_rules", {}).get("compliance", []):
            parts.append(f"  • {r}")

        return "\n".join(parts)

    # ── CRUD helpers (used by API routes) ────────────────────────────

    def add_or_update_rule(
        self,
        category: str,
        rule_id: str,
        rule_text: str,
        severity: str = "MEDIUM",
        auto_resolve: bool = False,
    ) -> dict:
        policies = self.load()
        cat = category.lower()
        if cat not in policies:
            raise KeyError(f"Category '{cat}' not found")

        rules_list = policies[cat].get("rules", [])
        new_rule = {
            "id": rule_id,
            "rule": rule_text,
            "severity": severity.upper(),
            "auto_resolve": auto_resolve,
        }

        idx = next(
            (i for i, r in enumerate(rules_list) if r["id"] == rule_id), None
        )
        if idx is not None:
            rules_list[idx] = new_rule
            action = "updated"
        else:
            rules_list.append(new_rule)
            action = "added"

        policies[cat]["rules"] = rules_list
        self.save(policies)
        return {"status": action, "rule_id": rule_id, "category": cat, "total_rules": len(rules_list)}

    def delete_rule(self, category: str, rule_id: str) -> dict:
        policies = self.load()
        cat = category.lower()
        if cat not in policies:
            raise KeyError(f"Category '{cat}' not found")

        rules = policies[cat].get("rules", [])
        before = len(rules)
        policies[cat]["rules"] = [r for r in rules if r["id"] != rule_id]
        if len(policies[cat]["rules"]) == before:
            raise KeyError(f"Rule '{rule_id}' not found")

        self.save(policies)
        return {"status": "deleted", "rule_id": rule_id}

    def add_global_rule(self, category: str, rule_text: str) -> dict:
        policies = self.load()
        cat = category.lower().replace(" ", "_")
        gr = policies.setdefault("global_rules", {})
        gr.setdefault(cat, []).append(rule_text)
        self.save(policies)
        return {"status": "added", "category": cat, "total_rules": len(gr[cat])}

    def total_rules(self) -> int:
        policies = self.load()
        return sum(
            len(policies.get(c, {}).get("rules", []))
            for c in CATEGORIES
        )