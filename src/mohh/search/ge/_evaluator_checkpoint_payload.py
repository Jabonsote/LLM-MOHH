"""Payload reading and schema validation for GE evaluator checkpoints."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

from mohh.evaluation import EvaluationContext
from mohh.search.ge._evaluator_checkpoint_restore import _matches_context

SCHEMA = "ge-historical-evaluator-with-ranking-indicator-v1"
_PREVIOUS_SCHEMAS = {"ge-historical-evaluator-7", "ge-historical-evaluator-8"}
_LEGACY_VERIFICATION_SCHEMA = "ge-historical-evaluator-5"
_LEGACY_COMPACT_SCHEMA = "ge-historical-evaluator-6"


@dataclass(frozen=True)
class EvaluatorPayload:
    archives: Mapping[object, object]
    genomes: Mapping[object, object]
    evaluations: Mapping[object, object]
    evaluation_count: int
    active_cohort: list[object] | tuple[object, ...]
    instance_results: Mapping[object, object]
    initial_populations: Mapping[object, object]
    legacy_verification: bool
    legacy_compact: bool
    ranking_indicator: str


def read_payload(
    state: Mapping[str, object],
    context: EvaluationContext,
    allow_legacy_verification: bool,
) -> EvaluatorPayload:
    """Validate schema and context, then return the raw checkpoint fields."""
    schema = state.get("schema")
    legacy_verification = (
        allow_legacy_verification and schema == _LEGACY_VERIFICATION_SCHEMA
    )
    legacy_compact = allow_legacy_verification and schema == _LEGACY_COMPACT_SCHEMA
    if (
        schema != SCHEMA
        and schema not in _PREVIOUS_SCHEMAS
        and not legacy_verification
        and not legacy_compact
    ):
        raise ValueError("unsupported historical evaluator state")
    if schema == SCHEMA:
        validate_plan_identity(state.get("population_plan_id"))
    if not _matches_context(state.get("context"), context):
        raise ValueError("historical evaluator context does not match")
    raw = _raw_fields(state)
    count = raw["evaluation_count"]
    if type(count) is not int:
        raise ValueError("historical evaluator evaluation count is invalid")
    if count < 0:
        raise ValueError("historical evaluator evaluation count is invalid")
    return EvaluatorPayload(
        cast(Mapping[object, object], raw["archives"]),
        cast(Mapping[object, object], raw["genomes"]),
        cast(Mapping[object, object], raw["evaluations_by_candidate"]),
        count,
        cast(list[object] | tuple[object, ...], raw["active_cohort"]),
        cast(Mapping[object, object], raw["candidate_instance_results"]),
        cast(Mapping[object, object], raw["initial_populations"]),
        legacy_verification,
        legacy_compact,
        _ranking_indicator(state.get("ranking_indicator"), schema == SCHEMA),
    )


def _ranking_indicator(value: object, required: bool) -> str:
    if value is None and not required:
        return "hypervolume"
    if value not in {"hypervolume", "riesz"}:
        raise ValueError("historical evaluator ranking indicator is invalid")
    return str(value)


def validate_plan_identity(plan_id: object) -> None:
    """Accept only a nonblank population plan identifier."""
    if plan_id is not None and (not isinstance(plan_id, str) or not plan_id.strip()):
        raise ValueError("historical evaluator population plan identity is invalid")


def _raw_fields(state: Mapping[str, object]) -> dict[str, object]:
    raw = {
        "archives": state.get("archives"),
        "genomes": state.get("genomes"),
        "evaluations_by_candidate": state.get("evaluations_by_candidate"),
        "evaluation_count": state.get("evaluation_count"),
        "active_cohort": state.get("active_cohort"),
        "candidate_instance_results": state.get("candidate_instance_results", {}),
        "initial_populations": state.get("initial_populations", {}),
        "ranking_indicator": state.get("ranking_indicator"),
    }
    if (
        not isinstance(raw["archives"], Mapping)
        or not isinstance(raw["genomes"], Mapping)
        or not isinstance(raw["evaluations_by_candidate"], Mapping)
        or not isinstance(raw["candidate_instance_results"], Mapping)
        or not isinstance(raw["initial_populations"], Mapping)
        or not isinstance(raw["active_cohort"], (list, tuple))
    ):
        raise ValueError("historical evaluator state is incomplete")
    return raw
