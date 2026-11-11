"""State management and lifecycle primitives for workflow executions."""

from __future__ import annotations

import copy
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class WorkflowStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    PAUSED_HITL = "PAUSED_HITL"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class NodeStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"


class StateEvent(BaseModel):
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    event_type: str
    node_id: Optional[str] = None
    details: Dict[str, Any] = Field(default_factory=dict)


class WorkflowState(BaseModel):
    workflow_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    status: WorkflowStatus = WorkflowStatus.PENDING
    data: Dict[str, Any] = Field(default_factory=dict)
    node_statuses: Dict[str, NodeStatus] = Field(default_factory=dict)
    node_outputs: Dict[str, Any] = Field(default_factory=dict)
    events: List[StateEvent] = Field(default_factory=list)
    pending_approval: Optional[Dict[str, Any]] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    def update_data(self, key: str, value: Any) -> None:
        """Update a key in workflow state with copy-on-write semantics."""
        self.data[key] = copy.deepcopy(value)
        self.updated_at = datetime.now(timezone.utc)

    def log_event(self, event_type: str, node_id: Optional[str] = None, **details: Any) -> None:
        """Append an event to the immutable execution log."""
        event = StateEvent(event_type=event_type, node_id=node_id, details=details)
        self.events.append(event)
        self.updated_at = datetime.now(timezone.utc)

    def set_node_status(self, node_id: str, status: NodeStatus, output: Optional[Any] = None) -> None:
        """Update node status and record its execution output."""
        self.node_statuses[node_id] = status
        if output is not None:
            self.node_outputs[node_id] = copy.deepcopy(output)
        self.log_event("NODE_STATUS_CHANGE", node_id=node_id, status=status.value)
