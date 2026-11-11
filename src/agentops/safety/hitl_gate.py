"""Human-In-The-Loop (HITL) safety interception gate and approval lifecycle."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field

from agentops.core.state import WorkflowState, WorkflowStatus


class ApprovalStatus(str, Enum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


class PendingApproval(BaseModel):
    approval_token: str = Field(default_factory=lambda: str(uuid.uuid4()))
    workflow_id: str
    node_id: str
    action_name: str
    risk_score: float
    risk_reasons: list[str]
    proposed_payload: Dict[str, Any]
    status: ApprovalStatus = ApprovalStatus.PENDING
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    resolved_at: Optional[datetime] = None
    resolver_id: Optional[str] = None
    rejection_reason: Optional[str] = None


class HITLInterceptionException(Exception):
    """Raised to halt workflow execution pending human approval."""
    def __init__(self, approval: PendingApproval):
        super().__init__(f"Workflow halted: Action '{approval.action_name}' requires human approval.")
        self.approval = approval


class HITLSafetyGate:
    """Interception gate assessing action blast radius and managing human sign-offs."""

    HIGH_RISK_PATTERNS = {
        "DROP_TABLE": 1.0,
        "EXECUTE_SHELL": 0.95,
        "FINANCIAL_TRANSFER": 0.90,
        "DELETE_DATA": 0.85,
        "MODIFY_PRODUCTION_CONFIG": 0.80,
        "SEND_EXTERNAL_EMAIL": 0.75,
        "WRITE_DATABASE": 0.60,
        "READ_FILE": 0.10,
    }

    def __init__(self, risk_threshold: float = 0.70):
        self.risk_threshold = risk_threshold
        self.pending_store: Dict[str, PendingApproval] = {}

    def assess_action_risk(self, action_name: str, payload: Dict[str, Any]) -> tuple[float, list[str]]:
        """Compute blast-radius risk score and reasons."""
        score = 0.0
        reasons = []

        # Exact or pattern match on action name
        upper_action = action_name.upper()
        for pattern, pattern_score in self.HIGH_RISK_PATTERNS.items():
            if pattern in upper_action:
                score = max(score, pattern_score)
                reasons.append(f"Action matches critical pattern '{pattern}' (base risk {pattern_score})")

        # Value-based financial or volume risk
        if "amount_usd" in payload:
            amount = float(payload.get("amount_usd", 0))
            if amount > 10000:
                score = max(score, 0.95)
                reasons.append(f"Financial transaction value (${amount:,.2f}) exceeds $10k auto-approval limit.")
            elif amount > 1000:
                score = max(score, 0.80)
                reasons.append(f"Financial transaction value (${amount:,.2f}) exceeds $1k safety threshold.")

        if not reasons:
            reasons.append("Standard non-privileged operation.")

        return min(1.0, score), reasons

    def check_and_intercept(
        self,
        workflow_state: WorkflowState,
        node_id: str,
        action_name: str,
        payload: Dict[str, Any]
    ) -> None:
        """Check if action triggers the gate; halt workflow if risk exceeds threshold."""
        risk_score, reasons = self.assess_action_risk(action_name, payload)

        if risk_score >= self.risk_threshold:
            approval = PendingApproval(
                workflow_id=workflow_state.workflow_id,
                node_id=node_id,
                action_name=action_name,
                risk_score=risk_score,
                risk_reasons=reasons,
                proposed_payload=payload,
            )
            self.pending_store[approval.approval_token] = approval

            # Update workflow state
            workflow_state.status = WorkflowStatus.PAUSED_HITL
            workflow_state.pending_approval = approval.model_dump()
            workflow_state.log_event(
                "HITL_GATE_TRIGGERED",
                node_id=node_id,
                token=approval.approval_token,
                risk_score=risk_score,
                reasons=reasons,
            )
            raise HITLInterceptionException(approval)

    def resolve_approval(
        self,
        token: str,
        approved: bool,
        operator_id: str,
        reason: Optional[str] = None
    ) -> PendingApproval:
        """Resolve a pending gate token."""
        if token not in self.pending_store:
            raise KeyError(f"Approval token '{token}' not found.")

        approval = self.pending_store[token]
        if approval.status != ApprovalStatus.PENDING:
            raise ValueError(f"Approval token is already resolved with status {approval.status.value}")

        approval.status = ApprovalStatus.APPROVED if approved else ApprovalStatus.REJECTED
        approval.resolved_at = datetime.now(timezone.utc)
        approval.resolver_id = operator_id
        approval.rejection_reason = reason if not approved else None

        return approval
