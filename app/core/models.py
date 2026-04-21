"""
Pydantic request / response models shared by the API server.
"""

from typing import Optional
from pydantic import BaseModel, Field


class CustomerMessage(BaseModel):
    """Incoming customer banking message."""

    message: str = Field(..., min_length=1, max_length=2000)
    customer_id: Optional[str] = Field(default=None)
    channel: Optional[str] = Field(default="web")


class AgentResponse(BaseModel):
    """Full response returned after multi-agent processing."""

    request_id: str
    timestamp: str
    customer_id: Optional[str]
    intent: str
    risk_level: str
    escalated: bool
    response: str
    agent_reasoning: dict
    processing_agents: list[str]


class HealthResponse(BaseModel):
    status: str
    version: str
    agents_ready: bool
    llm_configured: bool


class ConfigureRequest(BaseModel):
    api_key: str = Field(..., min_length=10)
    model: Optional[str] = Field(default="gpt-4o-mini")


class PolicyUpdate(BaseModel):
    """Add or update one category rule."""

    category: str = Field(..., description="fraud, transaction, loan, card, general")
    rule_id: str = Field(..., description="e.g. FRD-001-H")
    rule_text: str
    severity: str = Field(default="MEDIUM")
    auto_resolve: bool = Field(default=False)


class GlobalRuleUpdate(BaseModel):
    """Add a global rule."""

    category: str = Field(
        ..., description="data_privacy, authentication, communication, compliance"
    )
    rule_text: str