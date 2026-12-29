"""Comprehensive unit and integration test suite for AgentOps Engine."""

import pytest
import asyncio
from agentops.core.dag import DAGNode, DAGWorkflow, DAGCycleError
from agentops.core.state import WorkflowState, WorkflowStatus
from agentops.router.model_router import DynamicModelRouter, ModelTier
from agentops.safety.hitl_gate import HITLSafetyGate, HITLInterceptionException, ApprovalStatus
from agentops.eval.harness import EvaluationHarness, TestCase
from agentops.telemetry.tracer import trace_step, trace_collector


@pytest.mark.asyncio
async def test_dag_parallel_execution():
    """Verify that independent nodes execute concurrently in parallel layers."""
    execution_order = []

    async def step_a(s: WorkflowState):
        await asyncio.sleep(0.05)
        execution_order.append("A")
        return "result_a"

    async def step_b(s: WorkflowState):
        await asyncio.sleep(0.05)
        execution_order.append("B")
        return "result_b"

    async def step_c(s: WorkflowState):
        execution_order.append("C")
        return f"{s.node_outputs['a']}_{s.node_outputs['b']}"

    wf = DAGWorkflow("parallel_test")
    wf.add_node(DAGNode("a", step_a))
    wf.add_node(DAGNode("b", step_b))
    wf.add_node(DAGNode("c", step_c, dependencies=["a", "b"]))

    layers = wf.get_execution_layers()
    assert len(layers) == 2
    assert set(layers[0]) == {"a", "b"}
    assert layers[1] == ["c"]

    state = await wf.run()
    assert state.status == WorkflowStatus.COMPLETED
    assert "A" in execution_order[:2]
    assert "B" in execution_order[:2]
    assert execution_order[2] == "C"
    assert state.node_outputs["c"] == "result_a_result_b"


@pytest.mark.asyncio
async def test_dag_cycle_detection():
    """Verify that circular dependencies raise DAGCycleError."""
    async def dummy(s: WorkflowState):
        return None

    wf = DAGWorkflow("cycle_test")
    wf.add_node(DAGNode("node_1", dummy, dependencies=["node_2"]))
    wf.add_node(DAGNode("node_2", dummy, dependencies=["node_1"]))

    with pytest.raises(DAGCycleError):
        wf.validate_graph()


@pytest.mark.asyncio
async def test_dag_rollback_on_failure():
    """Verify that upstream nodes execute rollbacks when a downstream step fails."""
    rollback_called = False

    async def step_1(s: WorkflowState):
        return "step_1_ok"

    async def rollback_1(s: WorkflowState):
        nonlocal rollback_called
        rollback_called = True

    async def step_2_fail(s: WorkflowState):
        raise RuntimeError("Unrecoverable downstream failure")

    wf = DAGWorkflow("rollback_test")
    wf.add_node(DAGNode("step_1", step_1, rollback_handler=rollback_1))
    wf.add_node(DAGNode("step_2", step_2_fail, dependencies=["step_1"]))

    state = await wf.run()
    assert state.status == WorkflowStatus.FAILED
    assert rollback_called is True


def test_model_router_complexity_and_cost():
    """Verify complexity classification and cost savings."""
    router = DynamicModelRouter()

    # Simple prompt
    simple_decision = router.route("Summarize this 10-word sentence")
    assert simple_decision.tier == ModelTier.FAST
    assert simple_decision.projected_savings_pct > 80.0

    # Complex reasoning prompt
    complex_prompt = (
        "Provide a mathematical proof and step-by-step reasoning algorithm "
        "to optimize distributed consensus under Byzantine fault tolerance."
    )
    complex_decision = router.route(complex_prompt, require_structured_output=True)
    assert complex_decision.tier == ModelTier.REASONING
    assert complex_decision.complexity_score >= 0.70


def test_hitl_safety_gate_lifecycle():
    """Verify safety interception and human operator resolution."""
    gate = HITLSafetyGate(risk_threshold=0.75)
    state = WorkflowState()

    # Trigger high risk
    payload = {"action": "FINANCIAL_TRANSFER", "amount_usd": 50000.0}

    with pytest.raises(HITLInterceptionException) as exc_info:
        gate.check_and_intercept(state, "trade_node", "FINANCIAL_TRANSFER", payload)

    assert state.status == WorkflowStatus.PAUSED_HITL
    token = exc_info.value.approval.approval_token
    assert token in gate.pending_store

    # Resolve approval
    resolved = gate.resolve_approval(token, approved=True, operator_id="admin_user_42")
    assert resolved.status == ApprovalStatus.APPROVED
    assert resolved.resolver_id == "admin_user_42"


def test_eval_harness():
    """Verify deterministic assertions in evaluation harness."""
    harness = EvaluationHarness()
    tc = TestCase(
        test_id="TC-ACCURACY",
        prompt="Explain cloud storage",
        required_keywords=["durability", "availability"],
        forbidden_keywords=["guaranteed zero downtime"],
        max_allowed_latency_ms=2000.0,
    )

    # Valid response
    result_pass = harness.evaluate_response(
        tc,
        "Cloud storage provides high durability and availability across regions.",
        latency_ms=120.0,
    )
    assert result_pass.passed is True
    assert len(result_pass.violations) == 0

    # Failing response (forbidden keyword)
    result_fail = harness.evaluate_response(
        tc,
        "Our system offers guaranteed zero downtime and durability.",
        latency_ms=150.0,
    )
    assert result_fail.passed is False
    assert any("forbidden keyword" in v for v in result_fail.violations)


def test_telemetry_tracing():
    """Verify trace span collection and metrics."""
    with trace_step("test_operation", "wf_test_123", "node_x", {"custom_metric": 42}):
        pass

    traces = trace_collector.get_traces_by_workflow("wf_test_123")
    assert len(traces) >= 1
    assert traces[0].node_id == "node_x"
    assert traces[0].attributes["custom_metric"] == 42


def test_dashboard_endpoint():
    """Verify that the Command Center dashboard HTML is served properly."""
    from fastapi.testclient import TestClient
    from agentops.api.main import app

    client = TestClient(app)
    response = client.get("/dashboard")
    assert response.status_code == 200
    assert "AgentOps" in response.text
    assert "Execution DAG Topology" in response.text
    assert "Human-in-the-Loop" in response.text


def test_api_workflows_listing():
    """Verify workflow listing and health endpoints."""
    from fastapi.testclient import TestClient
    from agentops.api.main import app

    client = TestClient(app)
    health_res = client.get("/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "healthy"

    wf_res = client.get("/api/workflows")
    assert wf_res.status_code == 200
    assert "workflows" in wf_res.json()


def test_api_telemetry_evals_and_workflow_lifecycle():
    """Exercise telemetry, benchmark, research pipeline, HITL approve/reject, and cleanup."""
    from fastapi.testclient import TestClient
    from agentops.api.main import app

    client = TestClient(app)

    # Telemetry & benchmark suite
    assert client.get("/metrics/telemetry").status_code == 200
    bench = client.post("/evals/benchmark")
    assert bench.status_code == 200
    assert bench.json()["passed_tests"] >= 1

    # Missing workflow handling
    assert client.get("/workflows/does-not-exist").status_code == 404
    assert client.delete("/workflows/does-not-exist").status_code == 404

    # High-value trade halts for HITL approval -> approve
    res = client.post(
        "/workflows/research-pipeline",
        json={"workflow_name": "test-approve", "target_asset": "NVDA", "trade_amount_usd": 25000},
    )
    assert res.status_code == 200
    wf_id = res.json()["workflow_id"]
    assert client.get(f"/workflows/{wf_id}").status_code == 200
    assert client.get("/api/workflows").status_code == 200
    appr = client.post(
        f"/workflows/{wf_id}/approve",
        json={"approved": True, "operator_id": "op-1", "reason": "Verified risk"},
    )
    assert appr.status_code == 200
    # Second approval should fail with 400 (no pending gate)
    assert client.post(f"/workflows/{wf_id}/approve", json={"approved": True, "operator_id": "op-1"}).status_code == 400
    assert client.delete(f"/workflows/{wf_id}").status_code == 200

    # High-value trade halts -> reject
    res2 = client.post(
        "/workflows/research-pipeline",
        json={"workflow_name": "test-reject", "target_asset": "AMD", "trade_amount_usd": 25000},
    )
    assert res2.status_code == 200
    wf_id2 = res2.json()["workflow_id"]
    rej = client.post(
        f"/workflows/{wf_id2}/approve",
        json={"approved": False, "operator_id": "op-2", "reason": "Too volatile"},
    )
    assert rej.status_code == 200

    # Clear all workflows
    assert client.delete("/workflows").status_code == 200

