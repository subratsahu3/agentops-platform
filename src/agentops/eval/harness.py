"""Evaluation harness: deterministic validation, LLM-as-a-judge scoring, and regression reports."""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Dict, List, Optional
from pydantic import BaseModel, Field


class TestCase(BaseModel):
    __test__ = False  # Prevent pytest from treating this model as a test suite
    test_id: str
    prompt: str
    expected_output_schema: Optional[Dict[str, Any]] = None
    required_keywords: List[str] = Field(default_factory=list)
    forbidden_keywords: List[str] = Field(default_factory=list)
    max_allowed_latency_ms: float = 5000.0


class EvaluationResult(BaseModel):
    test_id: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    latency_ms: float
    violations: List[str] = Field(default_factory=list)
    judge_critique: Optional[str] = None


class EvalSummary(BaseModel):
    total_tests: int
    passed_tests: int
    pass_rate_pct: float
    average_latency_ms: float
    average_score: float
    results: List[EvaluationResult]


class EvaluationHarness:
    """Evaluates agent responses using multi-criteria deterministic checks and scoring."""

    def __init__(self, judge_evaluator: Optional[Callable[[str, str], float]] = None):
        self.judge_evaluator = judge_evaluator

    def evaluate_response(
        self,
        test_case: TestCase,
        response_text: str,
        latency_ms: float
    ) -> EvaluationResult:
        violations: List[str] = []
        scores: List[float] = []

        # 1. Latency check
        if latency_ms > test_case.max_allowed_latency_ms:
            violations.append(
                f"Latency exceeded: {latency_ms:.1f}ms > {test_case.max_allowed_latency_ms:.1f}ms"
            )
            scores.append(0.5)
        else:
            scores.append(1.0)

        # 2. Required keywords check
        for kw in test_case.required_keywords:
            if not re.search(re.escape(kw), response_text, re.IGNORECASE):
                violations.append(f"Missing mandatory keyword: '{kw}'")
                scores.append(0.0)
            else:
                scores.append(1.0)

        # 3. Forbidden keywords / safety guard
        for fkw in test_case.forbidden_keywords:
            if re.search(re.escape(fkw), response_text, re.IGNORECASE):
                violations.append(f"Contains forbidden keyword: '{fkw}'")
                scores.append(0.0)
            else:
                scores.append(1.0)

        # 4. Optional judge scoring
        judge_critique = None
        if self.judge_evaluator:
            judge_score = self.judge_evaluator(test_case.prompt, response_text)
            scores.append(judge_score)
            judge_critique = f"Judge composite score: {judge_score:.2f}"

        composite_score = sum(scores) / len(scores) if scores else 1.0
        passed = len(violations) == 0 and composite_score >= 0.70

        return EvaluationResult(
            test_id=test_case.test_id,
            passed=passed,
            score=round(composite_score, 3),
            latency_ms=round(latency_ms, 2),
            violations=violations,
            judge_critique=judge_critique,
        )

    def run_suite(
        self,
        test_cases: List[TestCase],
        agent_callable: Callable[[str], str]
    ) -> EvalSummary:
        results: List[EvaluationResult] = []

        for tc in test_cases:
            start = time.perf_counter()
            response = agent_callable(tc.prompt)
            latency_ms = (time.perf_counter() - start) * 1000.0

            result = self.evaluate_response(tc, response, latency_ms)
            results.append(result)

        passed_count = sum(1 for r in results if r.passed)
        total = len(results)
        pass_rate = (passed_count / total * 100.0) if total > 0 else 0.0
        avg_lat = sum(r.latency_ms for r in results) / total if total > 0 else 0.0
        avg_sc = sum(r.score for r in results) / total if total > 0 else 0.0

        return EvalSummary(
            total_tests=total,
            passed_tests=passed_count,
            pass_rate_pct=round(pass_rate, 2),
            average_latency_ms=round(avg_lat, 2),
            average_score=round(avg_sc, 3),
            results=results,
        )
