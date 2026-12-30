"""Parsing and validation for candidate and evaluator dimensions."""

from __future__ import annotations

from typing import Any

from mohh.core.identity import config_id
from mohh.experiments.final_run_config_fields import (
    object_list,
    optional_string,
    optional_string_list,
    probability,
    require_exact_keys,
    require_unique,
    required_string,
)
from mohh.experiments.final_run_config_json import freeze_object, thaw_json
from mohh.experiments.final_run_contracts import FinalRunCandidate, FinalRunEvaluator

_METHODS = {"ge", "llamea", "cx", "pmx", "ox", "pbx", "uobx"}
_CLASSICAL_METHODS = {"cx", "pmx", "ox", "pbx", "uobx"}
_MUTATIONS = {"none", "swap"}
_CANDIDATE_REQUIRED = {
    "candidate_id",
    "method",
    "operator_id",
    "operator_artifact_id",
}
_CANDIDATE_OPTIONAL = {"generator_moea_id", "generator_model_id", "representative"}
_EVALUATOR_KEYS = {
    "evaluator_moea_id",
    "parameters",
    "mutation_id",
    "mutation_probability",
    "crossover_probability",
}
_EVALUATOR_OPTIONAL = {"exclude_instance_ids"}


def parse_candidates(value: Any) -> tuple[FinalRunCandidate, ...]:
    entries = object_list(value, "candidates")
    result = []
    for index, entry in enumerate(entries):
        label = f"candidates[{index}]"
        require_exact_keys(entry, _CANDIDATE_REQUIRED, _CANDIDATE_OPTIONAL, label)
        method = required_string(entry, "method", label)
        if method not in _METHODS:
            raise ValueError(f"{label}.method must be one of {sorted(_METHODS)}")
        generator_moea = optional_string(entry, "generator_moea_id", label)
        generator_model = optional_string(entry, "generator_model_id", label)
        representative = optional_string(entry, "representative", label)
        operator_id = required_string(entry, "operator_id", label)
        _validate_generator_identity(
            method, operator_id, generator_moea, generator_model, representative, label
        )
        result.append(
            FinalRunCandidate(
                required_string(entry, "candidate_id", label),
                method,
                operator_id,
                required_string(entry, "operator_artifact_id", label),
                generator_moea,
                generator_model,
                representative,
            )
        )
    require_unique(
        tuple(item.candidate_id for item in result), "candidate candidate_ids"
    )
    return tuple(result)


def _validate_generator_identity(
    method: str,
    operator_id: str,
    generator_moea: str | None,
    generator_model: str | None,
    representative: str | None,
    label: str,
) -> None:
    if method == "ge" and (generator_moea is None or representative is None):
        raise ValueError(
            f"{label} requires generator_moea_id and representative for GE"
        )
    if method == "llamea" and generator_model is None:
        raise ValueError(f"{label} requires generator_model_id for LLaMEA")
    if method in _CLASSICAL_METHODS and any(
        item is not None for item in (generator_moea, generator_model, representative)
    ):
        raise ValueError(f"{label} classical candidates cannot declare a generator")
    if method in _CLASSICAL_METHODS and operator_id != method:
        raise ValueError(f"{label}.operator_id must match classical method {method!r}")
    if representative is not None and representative != "Best":
        raise ValueError(f"{label}.representative must be Best")


def parse_evaluators(value: Any) -> tuple[FinalRunEvaluator, ...]:
    entries = object_list(value, "evaluators")
    result = []
    seen = set()
    for index, entry in enumerate(entries):
        label = f"evaluators[{index}]"
        require_exact_keys(entry, _EVALUATOR_KEYS, _EVALUATOR_OPTIONAL, label)
        identifier = required_string(entry, "evaluator_moea_id", label)
        parameters = freeze_object(entry["parameters"], f"{label}.parameters")
        mutation = required_string(entry, "mutation_id", label)
        if mutation not in _MUTATIONS:
            raise ValueError(f"{label}.mutation_id must be 'none' or 'swap'")
        mutation_probability = probability(entry, "mutation_probability", label)
        if mutation == "none" and mutation_probability != 0:
            raise ValueError(f"{label}.mutation_probability must be 0 for no mutation")
        crossover_probability = probability(entry, "crossover_probability", label)
        excluded = optional_string_list(
            entry.get("exclude_instance_ids"), f"{label}.exclude_instance_ids"
        )
        if identifier == "moead" and crossover_probability != 1.0:
            raise ValueError(f"{label}.crossover_probability must be 1.0 for MOEA/D")
        combination = (
            identifier,
            config_id({"parameters": thaw_json(parameters)}),
            mutation,
            mutation_probability,
            crossover_probability,
        )
        if combination in seen:
            raise ValueError("evaluators contain a duplicate configuration combination")
        seen.add(combination)
        result.append(
            FinalRunEvaluator(
                identifier,
                parameters,
                mutation,
                mutation_probability,
                crossover_probability,
                excluded,
            )
        )
    return tuple(result)
