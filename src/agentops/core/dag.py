"""Directed Acyclic Graph (DAG) workflow engine with parallel async execution and rollback."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable, Coroutine, Dict, List, Optional, Set
from pydantic import BaseModel, Field

from agentops.core.state import NodeStatus, WorkflowState, WorkflowStatus

logger = logging.getLogger("agentops.dag")


class DAGCycleError(Exception):
    """Raised when circular dependencies are detected in the workflow graph."""
    pass


class DAGExecutionError(Exception):
    """Raised when a non-recoverable execution error occurs."""
    pass


class NodeAction(BaseModel):
    name: str
    risk_score: float = Field(default=0.0, ge=0.0, le=1.0)
    timeout_seconds: float = 30.0
    max_retries: int = 2
    retry_delay_seconds: float = 1.0


class DAGNode:
    def __init__(
        self,
        node_id: str,
        handler: Callable[[WorkflowState], Coroutine[Any, Any, Any]],
        dependencies: Optional[List[str]] = None,
        action_metadata: Optional[NodeAction] = None,
        rollback_handler: Optional[Callable[[WorkflowState], Coroutine[Any, Any, None]]] = None,
    ):
        self.node_id = node_id
        self.handler = handler
        self.dependencies = dependencies or []
        self.metadata = action_metadata or NodeAction(name=node_id)
        self.rollback_handler = rollback_handler


class DAGWorkflow:
    def __init__(self, name: str):
        self.name = name
        self.nodes: Dict[str, DAGNode] = {}

    def add_node(self, node: DAGNode) -> DAGWorkflow:
        if node.node_id in self.nodes:
            raise ValueError(f"Duplicate node ID: {node.node_id}")
        self.nodes[node.node_id] = node
        return self

    def validate_graph(self) -> None:
        """Verify graph integrity: missing dependencies and circular loops."""
        all_ids = set(self.nodes.keys())
        for node in self.nodes.values():
            for dep in node.dependencies:
                if dep not in all_ids:
                    raise ValueError(f"Node '{node.node_id}' depends on non-existent node '{dep}'")

        # Cycle detection using Kahn's algorithm
        in_degrees = {k: 0 for k in self.nodes}
        for node in self.nodes.values():
            for dep in node.dependencies:
                # dep -> node.node_id
                in_degrees[node.node_id] += 1

        queue = [k for k, deg in in_degrees.items() if deg == 0]
        visited_count = 0

        # Build forward adjacency list
        adj: Dict[str, List[str]] = {k: [] for k in self.nodes}
        for node in self.nodes.values():
            for dep in node.dependencies:
                adj[dep].append(node.node_id)

        while queue:
            curr = queue.pop(0)
            visited_count += 1
            for neighbor in adj[curr]:
                in_degrees[neighbor] -= 1
                if in_degrees[neighbor] == 0:
                    queue.append(neighbor)

        if visited_count != len(self.nodes):
            raise DAGCycleError("Cyclic dependency detected in workflow DAG definition.")

    def get_execution_layers(self) -> List[List[str]]:
        """Compute parallel execution layers based on topological dependencies."""
        self.validate_graph()
        layers: List[List[str]] = []
        resolved: Set[str] = set()
        remaining = dict(self.nodes)

        while remaining:
            current_layer = [
                node_id
                for node_id, node in remaining.items()
                if all(dep in resolved for dep in node.dependencies)
            ]
            if not current_layer:
                raise DAGCycleError("Unable to resolve topological execution layers.")

            layers.append(current_layer)
            for node_id in current_layer:
                resolved.add(node_id)
                del remaining[node_id]

        return layers

    async def execute_node_with_retry(self, node: DAGNode, state: WorkflowState) -> Any:
        retries = 0
        last_error = None

        while retries <= node.metadata.max_retries:
            try:
                state.set_node_status(node.node_id, NodeStatus.RUNNING)
                coro = node.handler(state)
                output = await asyncio.wait_for(coro, timeout=node.metadata.timeout_seconds)
                state.set_node_status(node.node_id, NodeStatus.COMPLETED, output=output)
                return output
            except Exception as e:
                # If this is a safety pause, re-raise immediately without consuming retry attempts
                if e.__class__.__name__ == "HITLInterceptionException":
                    raise e

                last_error = e
                retries += 1
                state.log_event("NODE_RETRY", node_id=node.node_id, attempt=retries, error=str(e))
                if retries <= node.metadata.max_retries:
                    delay = node.metadata.retry_delay_seconds * (2 ** (retries - 1))
                    await asyncio.sleep(delay)

        state.set_node_status(node.node_id, NodeStatus.FAILED, output={"error": str(last_error)})
        raise DAGExecutionError(f"Node '{node.node_id}' failed after {retries} attempts: {last_error}")

    async def run(self, state: Optional[WorkflowState] = None) -> WorkflowState:
        """Run workflow DAG with layer-by-layer async parallelism."""
        if state is None:
            state = WorkflowState()

        layers = self.get_execution_layers()
        state.status = WorkflowStatus.RUNNING
        state.log_event("WORKFLOW_STARTED", workflow_name=self.name)

        completed_nodes: List[DAGNode] = []

        try:
            for layer in layers:
                tasks = []
                for node_id in layer:
                    node = self.nodes[node_id]
                    tasks.append(self.execute_node_with_retry(node, state))

                # Execute independent layer nodes in parallel
                results = await asyncio.gather(*tasks, return_exceptions=True)

                for node_id, res in zip(layer, results):
                    node = self.nodes[node_id]
                    if isinstance(res, Exception):
                        if res.__class__.__name__ == "HITLInterceptionException":
                            # Pause workflow state and re-raise to caller
                            state.status = WorkflowStatus.PAUSED_HITL
                            raise res

                        state.status = WorkflowStatus.FAILED
                        state.log_event("WORKFLOW_FAILED", failed_node=node_id, error=str(res))
                        # Execute rollbacks in reverse topological order
                        await self._execute_rollbacks(completed_nodes, state)
                        return state
                    completed_nodes.append(node)

            state.status = WorkflowStatus.COMPLETED
            state.log_event("WORKFLOW_COMPLETED")
            return state

        except Exception as e:
            if e.__class__.__name__ == "HITLInterceptionException":
                raise e
            state.status = WorkflowStatus.FAILED
            state.log_event("WORKFLOW_CRASHED", error=str(e))
            await self._execute_rollbacks(completed_nodes, state)
            return state

    async def _execute_rollbacks(self, completed_nodes: List[DAGNode], state: WorkflowState) -> None:
        """Roll back completed actions in reverse order on downstream failure."""
        for node in reversed(completed_nodes):
            if node.rollback_handler:
                try:
                    state.log_event("ROLLBACK_STARTED", node_id=node.node_id)
                    await node.rollback_handler(state)
                    state.log_event("ROLLBACK_COMPLETED", node_id=node.node_id)
                except Exception as rollback_err:
                    state.log_event("ROLLBACK_FAILED", node_id=node.node_id, error=str(rollback_err))
