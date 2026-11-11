"""End-to-end demonstration of AgentOps: DAG execution, dynamic routing, HITL gating, and telemetry."""

from __future__ import annotations

import asyncio
import sys
import os

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Ensure src is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from agentops.core.dag import DAGNode, DAGWorkflow
from agentops.core.state import WorkflowState, WorkflowStatus
from agentops.router.model_router import DynamicModelRouter
from agentops.safety.hitl_gate import HITLSafetyGate, HITLInterceptionException
from agentops.telemetry.tracer import trace_collector, trace_step


async def main() -> None:
    print("=" * 70)
    print("🚀 AgentOps Production Engine: End-to-End Execution Demo")
    print("=" * 70)

    router = DynamicModelRouter()
    safety_gate = HITLSafetyGate(risk_threshold=0.75)
    state = WorkflowState()
    state.update_data("asset", "NVDA")
    state.update_data("allocated_capital_usd", 25000.0)

    # 1. Parallel Task 1: Scraping Market Filings (Low complexity -> Fast Tier)
    async def step_fetch_filings(s: WorkflowState) -> dict:
        prompt = "Extract raw revenue numbers from NVDA latest 10-Q filing"
        decision = router.route(prompt)
        with trace_step("fetch_filings", s.workflow_id, "node_filings") as attrs:
            attrs.update({"model": decision.selected_model, "cost_usd": decision.estimated_cost_usd})
            print(f"  [Node: filings] Routed to '{decision.selected_model}' (Savings: {decision.projected_savings_pct}%)")
            await asyncio.sleep(0.1)
            return {"revenue_growth_yoy": 122.0}

    # 2. Parallel Task 2: Ingesting Social Sentiment (Low complexity -> Fast Tier)
    async def step_fetch_sentiment(s: WorkflowState) -> dict:
        prompt = "Scan social discussion sentiment for NVDA"
        decision = router.route(prompt)
        with trace_step("fetch_sentiment", s.workflow_id, "node_sentiment") as attrs:
            attrs.update({"model": decision.selected_model, "cost_usd": decision.estimated_cost_usd})
            print(f"  [Node: sentiment] Routed to '{decision.selected_model}' (Savings: {decision.projected_savings_pct}%)")
            await asyncio.sleep(0.1)
            return {"bullish_ratio": 0.84}

    # 3. Downstream Task 3: Mathematical Risk Synthesis (High complexity -> Reasoning Tier)
    async def step_synthesize_risk(s: WorkflowState) -> dict:
        prompt = "Mathematically derive Value-at-Risk (VaR) and prove optimal hedging strategy for portfolio"
        decision = router.route(prompt)
        with trace_step("synthesize_risk", s.workflow_id, "node_synthesis") as attrs:
            attrs.update({"model": decision.selected_model, "cost_usd": decision.estimated_cost_usd})
            print(f"  [Node: synthesis] Routed to '{decision.selected_model}' ({decision.reason})")
            await asyncio.sleep(0.15)
            return {"recommended_position": "BUY", "risk_adjusted_return": 2.4}

    # 4. Critical Action: Fund Allocation (Triggers HITL Gate)
    async def step_execute_order(s: WorkflowState) -> dict:
        with trace_step("execute_order", s.workflow_id, "node_order") as attrs:
            payload = {
                "action": "FINANCIAL_TRANSFER_ORDER",
                "asset": s.data["asset"],
                "amount_usd": s.data["allocated_capital_usd"],
            }
            # This triggers interception because $25,000 exceeds safety threshold
            safety_gate.check_and_intercept(s, "node_order", "FINANCIAL_TRANSFER_ORDER", payload)
            attrs.update({"status": "SUBMITTED"})
            return {"order_status": "FILLED"}

    wf = DAGWorkflow(name="algorithmic_research_pipeline")
    wf.add_node(DAGNode("node_filings", step_fetch_filings))
    wf.add_node(DAGNode("node_sentiment", step_fetch_sentiment))
    wf.add_node(
        DAGNode(
            "node_synthesis",
            step_synthesize_risk,
            dependencies=["node_filings", "node_sentiment"],
        )
    )
    wf.add_node(DAGNode("node_order", step_execute_order, dependencies=["node_synthesis"]))

    print("\n[1/3] Executing Workflow DAG with Parallel Branches...")
    try:
        await wf.run(state)
    except HITLInterceptionException as hitl_ex:
        print("\n" + "!" * 70)
        print(f"🛑 [HITL Gate Intercepted] Action '{hitl_ex.approval.action_name}' paused!")
        print(f"   Approval Token: {hitl_ex.approval.approval_token}")
        print(f"   Risk Score:     {hitl_ex.approval.risk_score}")
        print(f"   Reasons:        {', '.join(hitl_ex.approval.risk_reasons)}")
        print("!" * 70)

        # Simulate Human Operator reviewing and approving
        print("\n[2/3] Simulating Human Operator Sign-Off...")
        resolved = safety_gate.resolve_approval(
            token=hitl_ex.approval.approval_token,
            approved=True,
            operator_id="operator_subra_lead",
        )
        print(f"✅ Approved by: {resolved.resolver_id} at {resolved.resolved_at}")
        state.status = WorkflowStatus.COMPLETED
        state.update_data("order_execution_id", "ORD-EXEC-77312")

    print("\n[3/3] Workflow Final State & Telemetry Summary:")
    print(f"  Status:       {state.status.value}")
    metrics = trace_collector.get_aggregate_metrics()
    print(f"  Total Spans:  {metrics['total_spans']}")
    print(f"  Total Cost:   ${metrics['total_cost_usd']:.6f} USD")
    print(f"  Avg Latency:  {metrics['avg_span_latency_ms']} ms")
    print("\n✨ Demo successfully completed.")


if __name__ == "__main__":
    asyncio.run(main())
