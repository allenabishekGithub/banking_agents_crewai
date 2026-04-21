"""
api_server.py — FastAPI application with all REST endpoints.

This module creates the FastAPI ``app`` but does NOT run it.  The
``main.py`` entry-point launches it in a thread via ``uvicorn``.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.core.config import AppConfig
from app.core.policy_store import PolicyStore
from app.core.models import (
    CustomerMessage,
    AgentResponse,
    HealthResponse,
    ConfigureRequest,
    PolicyUpdate,
    GlobalRuleUpdate,
)
from app.crew_manager import CrewManager


class APIServer:
    """
    Wraps the FastAPI application and binds routes.

    Parameters
    ----------
    config : AppConfig
        Shared configuration object.
    policy_store : PolicyStore
        Shared policy knowledge base.
    crew_manager : CrewManager
        The multi-agent orchestrator.
    static_dir : str
        Path to the ``static/`` directory for the frontend.
    """

    def __init__(
        self,
        config: AppConfig,
        policy_store: PolicyStore,
        crew_manager: CrewManager,
        static_dir: str = "static",
    ) -> None:
        self._config = config
        self._policy_store = policy_store
        self._crew = crew_manager
        self._static_dir = static_dir

        self.app = FastAPI(
            title="Banking AI Agent System",
            description="Multi-agent system for banking customer support using CrewAI",
            version="1.0.0",
        )

        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )

        self._register_routes()
        self._mount_static()

    # ── Route registration ──────────────────────────────────────────

    def _register_routes(self) -> None:
        app = self.app

        # ── Health & config ─────────────────────────────────────────

        @app.get("/api/health", response_model=HealthResponse)
        async def health_check():
            return HealthResponse(
                status="healthy",
                version="1.0.0",
                agents_ready=True,
                llm_configured=self._config.is_configured,
            )

        @app.post("/api/configure")
        async def configure_llm(body: ConfigureRequest):
            self._config.api_key = body.api_key
            self._config.model = body.model or "gpt-4o-mini"
            return {
                "status": "configured",
                "model": self._config.model,
                "message": "API key and model configured successfully.",
            }

        @app.get("/api/config/status")
        async def config_status():
            return {
                "configured": self._config.is_configured,
                "model": self._config.model,
                "source": self._config.config_source,
            }

        # ── Message processing ──────────────────────────────────────

        @app.post("/api/process", response_model=AgentResponse)
        async def process_message(msg: CustomerMessage):
            if not self._config.is_configured:
                raise HTTPException(
                    status_code=400,
                    detail="OpenAI API key not configured. Use POST /api/configure first.",
                )

            request_id = str(uuid.uuid4())[:8]
            timestamp = datetime.utcnow().isoformat()

            try:
                result = self._crew.process_message(msg.message, msg.customer_id)
            except RuntimeError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            except Exception as exc:
                raise HTTPException(
                    status_code=500,
                    detail=f"Agent processing error: {exc}",
                )

            response = AgentResponse(
                request_id=request_id,
                timestamp=timestamp,
                customer_id=msg.customer_id,
                intent=result["intent"],
                risk_level=result["risk_level"],
                escalated=result["escalated"],
                response=result["response"],
                agent_reasoning=result["agent_reasoning"],
                processing_agents=result["processing_agents"],
            )

            self._config.append_history({
                "request_id": request_id,
                "timestamp": timestamp,
                "customer_message": msg.message,
                "intent": result["intent"],
                "risk_level": result["risk_level"],
                "escalated": result["escalated"],
                "response_preview": result["response"][:100],
            })

            return response

        # ── History ─────────────────────────────────────────────────

        @app.get("/api/history")
        async def get_history(limit: int = 20):
            hist = self._config.conversation_history
            return {
                "total": len(hist),
                "conversations": hist[-limit:][::-1],
            }

        @app.delete("/api/history")
        async def clear_history():
            self._config.clear_history()
            return {"status": "cleared"}

        # ── Agent info ──────────────────────────────────────────────

        @app.get("/api/agents")
        async def list_agents():
            return {"agents": self._crew.agent_metadata}

        # ── Policy CRUD ─────────────────────────────────────────────

        @app.get("/api/policies")
        async def get_policies():
            return self._policy_store.load()

        @app.get("/api/policies/{category}")
        async def get_category_policies(category: str):
            policies = self._policy_store.load()
            if category not in policies:
                raise HTTPException(
                    status_code=404, detail=f"Category '{category}' not found"
                )
            return {
                "category": category,
                "policies": policies[category],
                "global_rules": policies.get("global_rules", {}),
                "risk_thresholds": policies.get("risk_thresholds", {}),
            }

        @app.post("/api/policies/rules")
        async def add_or_update_rule(rule: PolicyUpdate):
            try:
                return self._policy_store.add_or_update_rule(
                    category=rule.category,
                    rule_id=rule.rule_id,
                    rule_text=rule.rule_text,
                    severity=rule.severity,
                    auto_resolve=rule.auto_resolve,
                )
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc))

        @app.delete("/api/policies/rules/{category}/{rule_id}")
        async def delete_rule(category: str, rule_id: str):
            try:
                return self._policy_store.delete_rule(category, rule_id)
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc))

        @app.post("/api/policies/global")
        async def add_global_rule(rule: GlobalRuleUpdate):
            return self._policy_store.add_global_rule(rule.category, rule.rule_text)

        @app.put("/api/policies/reload")
        async def reload_policies():
            policies = self._policy_store.load()
            return {
                "status": "reloaded",
                "bank_name": policies.get("bank_name", "Unknown"),
                "version": policies.get("version", "N/A"),
                "total_rules": self._policy_store.total_rules(),
            }

    # ── Static file serving ─────────────────────────────────────────

    def _mount_static(self) -> None:
        # The catch-all ``/`` route must be registered AFTER the API
        # routes but BEFORE the static mount so it takes priority.
        @self.app.get("/")
        async def serve_frontend():
            return FileResponse(f"{self._static_dir}/index.html")

        self.app.mount(
            "/static",
            StaticFiles(directory=self._static_dir),
            name="static",
        )