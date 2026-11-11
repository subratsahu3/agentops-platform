"""Performance and cost-optimization benchmark runner for AgentOps Engine."""

from __future__ import annotations

import random
import sys
import os
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from agentops.router.model_router import DynamicModelRouter
from agentops.eval.harness import EvaluationHarness, TestCase


def run_routing_benchmarks(sample_size: int = 250) -> None:
    print("\n" + "=" * 65)
    print(f"📊 Running Dynamic Cost Router Benchmark (N={sample_size} runs)")
    print("=" * 65)

    router = DynamicModelRouter()

    prompts_dataset = [
        ("Summarize the meeting notes into 3 bullets", False),
        ("Extract invoice numbers and totals from receipt text", True),
        ("Translate user query into SQL select statement", True),
        ("Prove convergence of the stochastic gradient descent algorithm", True),
        ("Perform comprehensive security audit on smart contract bytecode", True),
        ("Classify customer review as positive, neutral, or negative", False),
        ("Format JSON output according to target schema", True),
        ("Draft a welcoming greeting message to new team member", False),
    ]

    total_baseline_cost = 0.0
    total_routed_cost = 0.0
    tier_distribution = {"FAST": 0, "BALANCED": 0, "REASONING": 0}
    latencies = []

    for _ in range(sample_size):
        prompt, structured = random.choice(prompts_dataset)
        start = time.perf_counter()
        decision = router.route(prompt, require_structured_output=structured)
        elapsed_us = (time.perf_counter() - start) * 1_000_000.0

        latencies.append(elapsed_us)
        tier_distribution[decision.tier.value] += 1
        total_baseline_cost += decision.baseline_frontier_cost_usd
        total_routed_cost += decision.estimated_cost_usd

    latencies.sort()
    p50 = latencies[int(len(latencies) * 0.50)]
    p90 = latencies[int(len(latencies) * 0.90)]
    p99 = latencies[int(len(latencies) * 0.99)]

    savings_pct = (
        ((total_baseline_cost - total_routed_cost) / total_baseline_cost) * 100.0
        if total_baseline_cost > 0 else 0.0
    )

    print(f"  Routing Overhead (p50):        {p50:.1f} µs")
    print(f"  Routing Overhead (p90):        {p90:.1f} µs")
    print(f"  Routing Overhead (p99):        {p99:.1f} µs")
    print("-" * 65)
    print("  Tier Distribution:")
    for tier, count in tier_distribution.items():
        pct = (count / sample_size) * 100.0
        print(f"    - {tier:<12}: {count:>4} ({pct:>5.1f}%)")
    print("-" * 65)
    print(f"  Frontier Baseline Cost:       ${total_baseline_cost:.4f} USD")
    print(f"  AgentOps Routed Cost:         ${total_routed_cost:.4f} USD")
    print(f"  💰 Cost Reduction:             {savings_pct:.2f}%")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    run_routing_benchmarks()
