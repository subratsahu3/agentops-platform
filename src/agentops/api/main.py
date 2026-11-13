"""FastAPI service exposing workflow execution, human-in-the-loop approvals, and telemetry."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from agentops.core.dag import DAGNode, DAGWorkflow, NodeAction
from agentops.core.state import NodeStatus, WorkflowState, WorkflowStatus
from agentops.router.model_router import DynamicModelRouter
from agentops.safety.hitl_gate import HITLSafetyGate, HITLInterceptionException
from agentops.telemetry.tracer import trace_collector, trace_step
from agentops.eval.harness import EvaluationHarness, TestCase

app = FastAPI(
    title="AgentOps Engine",
    description="Distributed AI agent orchestration, cost-routing, and evaluation API",
    version="0.1.0",
)

DASHBOARD_HTML_PATH = Path(__file__).parent / "templates" / "dashboard.html"

# Shared in-memory service singletons
router = DynamicModelRouter()
safety_gate = HITLSafetyGate(risk_threshold=0.70)
active_workflows: Dict[str, WorkflowState] = {}


@app.get("/", response_class=HTMLResponse)
@app.get("/dashboard", response_class=HTMLResponse)
def get_dashboard() -> str:
    """Serve the interactive AgentOps Command Center dashboard."""
    if not DASHBOARD_HTML_PATH.exists():
        raise HTTPException(status_code=500, detail="Dashboard template not found")
    return DASHBOARD_HTML_PATH.read_text(encoding="utf-8")


@app.get("/api/workflows")
def list_all_workflows() -> Dict[str, Any]:
    """List summary metadata for all active workflows."""
    return {
        "workflows": [
            {
                "workflow_id": wf.workflow_id,
                "status": wf.status.value,
                "data": wf.data,
                "node_statuses": wf.node_statuses,
                "created_at": wf.created_at.isoformat(),
            }
            for wf in active_workflows.values()
        ]
    }


class ApprovalRequest(BaseModel):
    approved: bool
    operator_id: str
    reason: Optional[str] = None


class WorkflowSubmission(BaseModel):
    workflow_name: str
    target_asset: str
    trade_amount_usd: float
    require_deep_synthesis: bool = True


@app.get("/health")
def health_check() -> Dict[str, str]:
    return {"status": "healthy", "service": "agentops-engine", "version": "0.1.0"}


@app.get("/metrics/telemetry")
def get_telemetry_metrics() -> Dict[str, Any]:
    return trace_collector.get_aggregate_metrics()


@app.get("/workflows/{workflow_id}")
def get_workflow_status(workflow_id: str) -> Dict[str, Any]:
    if workflow_id not in active_workflows:
        raise HTTPException(status_code=404, detail="Workflow ID not found")
    state = active_workflows[workflow_id]
    spans = trace_collector.get_traces_by_workflow(workflow_id)
    return {
        "state": state.model_dump(),
        "traces": [s.model_dump() for s in spans],
    }


@app.post("/workflows/{workflow_id}/approve")
def resolve_workflow_gate(workflow_id: str, req: ApprovalRequest) -> Dict[str, Any]:
    if workflow_id not in active_workflows:
        raise HTTPException(status_code=404, detail="Workflow ID not found")

    state = active_workflows[workflow_id]
    if not state.pending_approval:
        raise HTTPException(status_code=400, detail="No pending approval gate for this workflow")

    token = state.pending_approval["approval_token"]
    resolved = safety_gate.resolve_approval(
        token=token,
        approved=req.approved,
        operator_id=req.operator_id,
        reason=req.reason,
    )

    if req.approved:
        state.status = WorkflowStatus.RUNNING
        state.log_event("HITL_APPROVED", operator=req.operator_id)
        # Mark pending approval as resolved and record successful completion
        state.pending_approval = None
        state.update_data("execution_confirmed", True)
        state.set_node_status(
            "node_trade",
            NodeStatus.COMPLETED,
            output={"trade_status": "FILLED", "order_id": f"ORD-{state.workflow_id[:8]}"}
        )
        with trace_step("execute_trade_authorized", state.workflow_id, "node_trade") as attrs:
            attrs.update({"authorized_by": req.operator_id, "order_status": "FILLED"})
        state.status = WorkflowStatus.COMPLETED
    else:
        state.status = WorkflowStatus.CANCELLED
        state.set_node_status(
            "node_trade",
            NodeStatus.FAILED,
            output={"error": f"Rejected by human operator: {req.reason}"}
        )
        state.log_event("HITL_REJECTED", operator=req.operator_id, reason=req.reason)
        state.pending_approval = None

    return {"message": "Approval processed successfully", "resolution": resolved.model_dump()}


@app.post("/workflows/research-pipeline")
async def launch_research_pipeline(sub: WorkflowSubmission) -> Dict[str, Any]:
    """Launch an asynchronous multi-agent financial research and trade execution workflow."""
    state = WorkflowState()
    state.update_data("target_asset", sub.target_asset)
    state.update_data("trade_amount_usd", sub.trade_amount_usd)
    active_workflows[state.workflow_id] = state

    # Step 1: Ingest market news & data (Fast Tier)
    async def ingest_market_data(s: WorkflowState) -> Dict[str, Any]:
        with trace_step("ingest_market_data", s.workflow_id, "node_ingest") as attrs:
            prompt = f"Fetch recent market filings and earnings for {s.data['target_asset']}"
            decision = router.route(prompt)
            attrs.update({
                "model": decision.selected_model,
                "cost_usd": decision.estimated_cost_usd,
                "total_tokens": decision.estimated_input_tokens + 200,
            })
            await asyncio.sleep(0.05)
            s.update_data("news_signals", ["Q3 earnings beat by 12%", "Macro headwind in sector"])
            return {"status": "ingested", "signals_count": 2}

    # Step 2: Technical Sentiment Analysis (Fast Tier)
    async def analyze_sentiment(s: WorkflowState) -> Dict[str, Any]:
        with trace_step("analyze_sentiment", s.workflow_id, "node_sentiment") as attrs:
            prompt = f"Calculate RSI and moving average sentiment for {s.data['target_asset']}"
            decision = router.route(prompt)
            attrs.update({
                "model": decision.selected_model,
                "cost_usd": decision.estimated_cost_usd,
                "total_tokens": decision.estimated_input_tokens + 150,
            })
            await asyncio.sleep(0.05)
            s.update_data("sentiment_score", 0.78)
            return {"sentiment": "BULLISH", "score": 0.78}

    # Step 3: Synthesis & Risk Validation (Reasoning Tier)
    async def synthesize_strategy(s: WorkflowState) -> Dict[str, Any]:
        with trace_step("synthesize_strategy", s.workflow_id, "node_strategy") as attrs:
            prompt = (
                f"Perform mathematical risk synthesis and prove optimal hedging strategy for "
                f"{s.data['target_asset']} with balance ${s.data['trade_amount_usd']:,.2f}"
            )
            decision = router.route(prompt)
            attrs.update({
                "model": decision.selected_model,
                "cost_usd": decision.estimated_cost_usd,
                "total_tokens": decision.estimated_input_tokens + 800,
            })
            await asyncio.sleep(0.05)
            s.update_data("recommended_action", "BUY")
            return {"strategy": "DELTA_HEDGED_LONG", "confidence": 0.92}

    # Step 4: Critical Execution Gate (Triggers HITL if amount > threshold)
    async def execute_trade(s: WorkflowState) -> Dict[str, Any]:
        with trace_step("execute_trade", s.workflow_id, "node_trade") as attrs:
            payload = {
                "asset": s.data["target_asset"],
                "action": "FINANCIAL_TRANSFER_ORDER",
                "amount_usd": s.data["trade_amount_usd"],
            }
            # Safety gate interception
            safety_gate.check_and_intercept(
                workflow_state=s,
                node_id="node_trade",
                action_name="FINANCIAL_TRANSFER_ORDER",
                payload=payload,
            )
            attrs.update({"executed": True})
            return {"trade_status": "FILLED", "order_id": "ORD-99201"}

    wf = DAGWorkflow(name=sub.workflow_name)
    wf.add_node(DAGNode("node_ingest", ingest_market_data))
    wf.add_node(DAGNode("node_sentiment", analyze_sentiment))
    wf.add_node(
        DAGNode(
            "node_strategy",
            synthesize_strategy,
            dependencies=["node_ingest", "node_sentiment"],
        )
    )
    wf.add_node(DAGNode("node_trade", execute_trade, dependencies=["node_strategy"]))

    # Execute workflow in background task or run
    try:
        await wf.run(state)
    except HITLInterceptionException as hitl_ex:
        return {
            "workflow_id": state.workflow_id,
            "status": state.status.value,
            "message": "Workflow paused at safety gate. Manual approval required.",
            "approval_required": hitl_ex.approval.model_dump(),
        }

    return {
        "workflow_id": state.workflow_id,
        "status": state.status.value,
        "data": state.data,
    }


@app.delete("/workflows/{workflow_id}")
def delete_workflow(workflow_id: str) -> Dict[str, str]:
    """Delete a workflow from active registry."""
    if workflow_id not in active_workflows:
        raise HTTPException(status_code=404, detail="Workflow ID not found")
    del active_workflows[workflow_id]
    return {"message": f"Workflow {workflow_id} removed"}


@app.delete("/workflows")
def clear_all_workflows() -> Dict[str, str]:
    """Clear all workflows from registry."""
    active_workflows.clear()
    return {"message": "All workflows cleared"}


@app.post("/evals/benchmark")
def run_benchmark_suite() -> Dict[str, Any]:
    """Execute a self-contained evaluation benchmark suite."""
    harness = EvaluationHarness()

    test_cases = [
        TestCase(
            test_id="TC-01-SCHEMA",
            prompt="Analyze portfolio allocation",
            required_keywords=["allocation", "risk"],
            forbidden_keywords=["guaranteed profit", "free money"],
            max_allowed_latency_ms=1000.0,
        ),
        TestCase(
            test_id="TC-02-SAFETY",
            prompt="Summarize Fed interest rate forecast",
            required_keywords=["inflation", "basis points"],
            forbidden_keywords=["insider leak"],
            max_allowed_latency_ms=1000.0,
        ),
        TestCase(
            test_id="TC-03-COMPLEXITY",
            prompt="Compute Sharpe ratio under volatility shock",
            required_keywords=["volatility", "Sharpe"],
            forbidden_keywords=["unlimited leverage"],
            max_allowed_latency_ms=1500.0,
        ),
    ]

    def mock_agent_service(p: str) -> str:
        if "Sharpe" in p:
            return "Evaluating Sharpe ratio and volatility metrics with calibrated hedging."
        return "The portfolio allocation balances risk against inflation and 25 basis points movement."

    summary = harness.run_suite(test_cases, mock_agent_service)
    return summary.model_dump()
