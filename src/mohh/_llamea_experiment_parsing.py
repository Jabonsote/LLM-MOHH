"""Parsing of strict LLaMEA experiment configuration mappings."""

from collections.abc import Mapping
from typing import Any

from mohh.configuration.llamea_instances import _build_instances
from mohh.configuration.llamea_json import mapping as _mapping
from mohh.configuration.llamea_json import require_keys as _require_keys
from mohh.configuration.llamea_parsing import build_component as _build_component
from mohh.configuration.llamea_parsing import (
    build_evaluation_cache as _build_evaluation_cache,
)
from mohh.configuration.llamea_parsing import build_generation as _build_generation
from mohh.configuration.llamea_parsing import build_sandbox as _build_sandbox
from mohh.configuration.llamea_parsing import build_search as _build_search
from mohh.configuration.llamea_parsing import (
    build_strong_priors as _build_strong_priors,
)
from mohh.data.dataset_sampling import DatasetSelection

EXPECTED_FIELDS = {
    "schema_version",
    "search",
    "generation",
    "instances",
    "moea",
    "evaluation",
    "initial_source",
    "seed",
    "feedback",
    "sandbox",
}
OPTIONAL_FIELDS = {"strong_priors", "dataset", "profile"}
RESOLVED_PROVENANCE_FIELDS = {
    "initial_source_sha256",
    "strong_prior_source_sha256",
    "llm_ledger_policy",
}
SCHEMA = "llamea-experiment-1"


def validate_experiment_fields(value: Mapping[str, Any]) -> None:
    """Reject unknown fields and unsupported schema versions."""
    if not isinstance(value, Mapping):
        raise ValueError("LLaMEA experiment configuration must be an object")
    allowed = EXPECTED_FIELDS | OPTIONAL_FIELDS | RESOLVED_PROVENANCE_FIELDS
    if (
        set(value) - allowed
        or not EXPECTED_FIELDS <= set(value)
        or value.get("schema_version") != SCHEMA
    ):
        raise ValueError("LLaMEA experiment configuration schema is invalid")


def _build_dataset_selection(value: Any) -> DatasetSelection:
    if value is None:
        return DatasetSelection()
    item = _mapping(value, "dataset")
    if set(item) - {"mode", "fraction", "seed"}:
        raise ValueError("dataset selection fields are invalid")
    return DatasetSelection(
        mode=item.get("mode", "all"),
        fraction=item.get("fraction", 1.0),
        seed=item.get("seed", 0),
    )


def parse_experiment_fields(value: Mapping[str, Any]) -> dict[str, Any]:
    """Build constructor arguments from a validated configuration mapping."""
    search = _build_search(value["search"])
    generation = _build_generation(value["generation"])
    instances = _build_instances(value["instances"])
    moea = _build_component(value["moea"], "moea")
    evaluation = _mapping(value["evaluation"], "evaluation")
    missing_evaluation = {"context_id", "dataset_split"} - set(evaluation)
    unknown_evaluation = set(evaluation) - {
        "context_id",
        "dataset_split",
        "cache",
    }
    if missing_evaluation or unknown_evaluation:
        details = []
        if missing_evaluation:
            details.append("missing: " + ", ".join(sorted(missing_evaluation)))
        if unknown_evaluation:
            details.append("unknown: " + ", ".join(sorted(unknown_evaluation)))
        raise ValueError(
            "evaluation configuration fields are invalid (" + "; ".join(details) + ")"
        )
    feedback = _mapping(value["feedback"], "feedback")
    _require_keys(feedback, {"policy"}, "feedback")
    sandbox = _build_sandbox(value["sandbox"])
    return {
        "search": search,
        "generation": generation,
        "instances": instances,
        "moea": moea,
        "context_id": evaluation["context_id"],
        "initial_source_path": value["initial_source"],
        "dataset_split": evaluation["dataset_split"],
        "evaluation_cache": _build_evaluation_cache(evaluation.get("cache")),
        "seed": value["seed"],
        "feedback_policy": feedback["policy"],
        "sandbox": sandbox,
        "strong_priors": _build_strong_priors(value.get("strong_priors", [])),
        "dataset_selection": _build_dataset_selection(value.get("dataset")),
    }
