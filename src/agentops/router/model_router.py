"""Dynamic Model Router: Intelligent complexity scoring, cost estimation, and fallback routing."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ModelTier(str, Enum):
    FAST = "FAST"          # Low latency, lowest cost (e.g. Flash, Haiku, Mini)
    BALANCED = "BALANCED"  # General production standard (e.g. Sonnet, GPT-4o)
    REASONING = "REASONING"# Multi-step reasoning, mathematical derivations (e.g. o1, Pro)


@dataclass
class ModelProfile:
    name: str
    tier: ModelTier
    cost_per_1k_input_tokens: float
    cost_per_1k_output_tokens: float
    avg_latency_ms: float
    max_context_tokens: int


# Default pricing catalog (USD per 1K tokens)
DEFAULT_MODELS: Dict[str, ModelProfile] = {
    "flash-tier": ModelProfile(
        name="flash-tier",
        tier=ModelTier.FAST,
        cost_per_1k_input_tokens=0.00015,
        cost_per_1k_output_tokens=0.00060,
        avg_latency_ms=250.0,
        max_context_tokens=128000,
    ),
    "balanced-tier": ModelProfile(
        name="balanced-tier",
        tier=ModelTier.BALANCED,
        cost_per_1k_input_tokens=0.0025,
        cost_per_1k_output_tokens=0.010,
        avg_latency_ms=750.0,
        max_context_tokens=128000,
    ),
    "reasoning-tier": ModelProfile(
        name="reasoning-tier",
        tier=ModelTier.REASONING,
        cost_per_1k_input_tokens=0.015,
        cost_per_1k_output_tokens=0.060,
        avg_latency_ms=3200.0,
        max_context_tokens=200000,
    ),
}


class RoutingDecision(BaseModel):
    selected_model: str
    tier: ModelTier
    complexity_score: float = Field(ge=0.0, le=1.0)
    estimated_input_tokens: int
    estimated_cost_usd: float
    baseline_frontier_cost_usd: float
    projected_savings_pct: float
    reason: str


class DynamicModelRouter:
    """Evaluates task requirements and routes prompts to the most cost-effective capable model."""

    # Keywords signaling high analytical complexity
    COMPLEXITY_TRIGGERS = [
        r"\bproof\b", r"\bderive\b", r"\bmathematical\b", r"\balgorithm\b",
        r"\bcritical\b", r"\bsecurity audit\b", r"\bdiscrepancy\b",
        r"\bsynthesis\b", r"\bstep-by-step reasoning\b", r"\boptimize\b"
    ]

    def __init__(self, catalog: Optional[Dict[str, ModelProfile]] = None):
        self.catalog = catalog or DEFAULT_MODELS

    def estimate_tokens(self, prompt: str) -> int:
        """Heuristic character-to-token ratio estimation (approx 4 chars per token)."""
        return max(1, len(prompt) // 4)

    def calculate_complexity(self, prompt: str, require_structured_output: bool = False) -> float:
        """Derive normalized complexity score [0.0 - 1.0]."""
        score = 0.15  # baseline score

        # Token length contribution
        token_count = self.estimate_tokens(prompt)
        if token_count > 4000:
            score += 0.35
        elif token_count > 1500:
            score += 0.20
        elif token_count > 500:
            score += 0.10

        # Pattern analysis
        prompt_lower = prompt.lower()
        matched_triggers = sum(
            1 for pattern in self.COMPLEXITY_TRIGGERS
            if re.search(pattern, prompt_lower)
        )
        score += min(0.40, matched_triggers * 0.12)

        # Output constraints
        if require_structured_output:
            score += 0.15

        return min(1.0, round(score, 3))

    def route(self, prompt: str, require_structured_output: bool = False, max_budget_usd: Optional[float] = None) -> RoutingDecision:
        complexity = self.calculate_complexity(prompt, require_structured_output)
        input_tokens = self.estimate_tokens(prompt)
        output_tokens_est = min(2000, input_tokens // 2 + 150)

        # Baseline frontier comparison cost
        frontier_model = self.catalog["reasoning-tier"]
        baseline_cost = (
            (input_tokens / 1000.0) * frontier_model.cost_per_1k_input_tokens +
            (output_tokens_est / 1000.0) * frontier_model.cost_per_1k_output_tokens
        )

        if complexity >= 0.70:
            chosen = self.catalog["reasoning-tier"]
            reason = f"High task complexity score ({complexity}) requires multi-step reasoning tier."
        elif complexity >= 0.40:
            chosen = self.catalog["balanced-tier"]
            reason = f"Moderate complexity score ({complexity}) suitable for balanced tier."
        else:
            chosen = self.catalog["flash-tier"]
            reason = f"Low complexity score ({complexity}); optimized for low latency and lowest cost."

        # Budget override check
        est_cost = (
            (input_tokens / 1000.0) * chosen.cost_per_1k_input_tokens +
            (output_tokens_est / 1000.0) * chosen.cost_per_1k_output_tokens
        )

        if max_budget_usd is not None and est_cost > max_budget_usd:
            # Downgrade to flash tier to respect hard financial budget
            chosen = self.catalog["flash-tier"]
            est_cost = (
                (input_tokens / 1000.0) * chosen.cost_per_1k_input_tokens +
                (output_tokens_est / 1000.0) * chosen.cost_per_1k_output_tokens
            )
            reason += " [Budget constrained: downgraded to fast tier]."

        savings_pct = (
            round(((baseline_cost - est_cost) / baseline_cost) * 100, 2)
            if baseline_cost > 0 else 0.0
        )

        return RoutingDecision(
            selected_model=chosen.name,
            tier=chosen.tier,
            complexity_score=complexity,
            estimated_input_tokens=input_tokens,
            estimated_cost_usd=round(est_cost, 6),
            baseline_frontier_cost_usd=round(baseline_cost, 6),
            projected_savings_pct=savings_pct,
            reason=reason,
        )
