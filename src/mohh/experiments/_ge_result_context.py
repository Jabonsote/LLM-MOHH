"""Evaluation context resolution for GE result verification."""

from typing import Any

from mohh.core.identity import config_id
from mohh.evaluation import EvaluationContext


def evaluation_context(config: dict[str, Any]) -> EvaluationContext:
    """Build the evaluation context embedded in a GE checkpoint."""
    moea = config["moea"]
    instances = tuple(item["instance_id"] for item in config["instances"])
    budget_id = config_id({"moea": moea["name"], "parameters": moea["parameters"]})
    return EvaluationContext(
        config["evaluation"]["context_id"],
        instances,
        moea["name"],
        config["seed"],
        budget_id,
    )
