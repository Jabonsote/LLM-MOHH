"""Stable JSON payloads for final-evaluation scientific artifacts."""

import json
from dataclasses import asdict
from typing import Any

from mohh.evaluation.final_plan import FinalEvaluationPlan
from mohh.experiments._final_frame_payloads import final_frame_payload
from mohh.experiments._final_observation_payloads import raw_observations_payload

__all__ = [
    "raw_observations_payload",
    "final_frame_payload",
    "final_plan_payload",
    "json_bytes",
]


def final_plan_payload(plan: FinalEvaluationPlan) -> dict[str, Any]:
    """Serialize the declared strict matrix and resolved evaluator settings."""
    return {
        "schema": "final-evaluation-plan-1",
        "plan_id": plan.plan_id,
        "dataset_split": plan.dataset_split,
        "instance_sha256": dict(plan.instance_sha256),
        "expected_cells": sorted(
            (asdict(cell) for cell in plan.expected_cells), key=json.dumps
        ),
        "evaluators": [
            {
                "evaluator_moea_id": evaluator.evaluator_moea_id,
                "evaluation_configuration_id": evaluator.evaluation_configuration_id,
                "resolved_settings": evaluator.resolved_settings,
            }
            for evaluator in sorted(
                plan.evaluators,
                key=lambda item: (
                    item.evaluator_moea_id,
                    item.evaluation_configuration_id,
                ),
            )
        ],
    }


def json_bytes(value: dict[str, Any]) -> bytes:
    """Encode deterministic JSON with non-finite numbers rejected."""
    encoded = json.dumps(value, sort_keys=True, indent=2, allow_nan=False)
    return (encoded + "\n").encode()
