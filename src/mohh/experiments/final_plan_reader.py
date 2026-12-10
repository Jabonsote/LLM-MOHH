"""Reconstruct and verify a persisted strict final-evaluation plan."""

import json
from pathlib import Path
from typing import Any

from mohh.evaluation.final_plan import (
    FinalEvaluationCell,
    FinalEvaluationPlan,
    PlannedEvaluator,
)


def read_final_evaluation_plan(source: str | Path | bytes) -> FinalEvaluationPlan:
    """Load a plan artifact and verify settings hashes and its canonical ID."""
    content = source if isinstance(source, bytes) else Path(source).read_bytes()
    try:
        payload = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid final evaluation plan JSON: {error}") from error
    return final_evaluation_plan_from_payload(payload)


def final_evaluation_plan_from_payload(payload: Any) -> FinalEvaluationPlan:
    if (
        not isinstance(payload, dict)
        or payload.get("schema") != "final-evaluation-plan-1"
    ):
        raise ValueError("unsupported final evaluation plan artifact")
    try:
        evaluators = tuple(
            PlannedEvaluator(item["evaluator_moea_id"], item["resolved_settings"])
            for item in payload["evaluators"]
        )
        for declared, actual in zip(payload["evaluators"], evaluators, strict=True):
            if (
                declared["evaluation_configuration_id"]
                != actual.evaluation_configuration_id
            ):
                raise ValueError(
                    "resolved settings do not match evaluator configuration ID"
                )
        plan = FinalEvaluationPlan(
            expected_cells=tuple(
                FinalEvaluationCell(**cell) for cell in payload["expected_cells"]
            ),
            evaluators=evaluators,
            dataset_split=payload["dataset_split"],
            instance_sha256=payload["instance_sha256"],
        )
    except (KeyError, TypeError) as error:
        raise ValueError(f"malformed final evaluation plan: {error}") from error
    if payload.get("plan_id") != plan.plan_id:
        raise ValueError("final evaluation plan identity does not match its content")
    return plan


__all__ = ["final_evaluation_plan_from_payload", "read_final_evaluation_plan"]
