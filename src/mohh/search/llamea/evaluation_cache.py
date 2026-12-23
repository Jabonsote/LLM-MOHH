"""Persistent, content-addressed cache for deterministic LLaMEA evaluations."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from mohh.core.arrays import array_from_mapping, array_to_mapping
from mohh.core.identity import config_id, is_sha256
from mohh.core.storage import json_bytes, replace_bytes
from mohh.evaluation import (
    CandidateInstanceResult,
    EvaluationContext,
    EvaluationResult,
    InitialPopulationSnapshot,
)

CACHE_SCHEMA = "llamea-evaluation-cache-1"


@dataclass(frozen=True)
class EvaluationCacheConfig:
    """User-facing persistent-cache settings.

    The cache is enabled by default.  Its key includes the candidate content,
    evaluation context, MOEA budget, and instance identities, never the
    transient candidate id or the current ranking.
    """

    enabled: bool = True
    directory: str = ".cache/llamea/evaluations"

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError("evaluation cache enabled must be a boolean")
        if not isinstance(self.directory, str) or not self.directory.strip():
            raise ValueError("evaluation cache directory is required")


class PersistentEvaluationCache:
    """Read and atomically write complete evaluation results.

    Ranking data is deliberately absent from this format.  Cached results are
    always republished into the current historical ledger before ranking.
    """

    def __init__(
        self,
        config: EvaluationCacheConfig,
        context: EvaluationContext,
        instances: Mapping[str, object],
        runner: object,
    ) -> None:
        # Ad-hoc test/custom runners do not expose a stable MOEA identity.  Do
        # not let them share a persistent result accidentally.
        self.enabled = (
            config.enabled
            and hasattr(runner, "_config")
            and all(
                _is_sha256(getattr(problem, "content_sha256", None))
                for problem in instances.values()
            )
        )
        self.directory = Path(config.directory)
        self._context = context
        self._identity = _evaluation_identity(context, instances, runner)
        self._memory: dict[str, EvaluationResult] = {}
        self.hits = 0
        self.misses = 0

    def get(
        self, candidate_fingerprint: str, candidate_id: str
    ) -> EvaluationResult | None:
        if not self.enabled:
            return None
        cached = self._memory.get(candidate_fingerprint)
        if cached is not None:
            self.hits += 1
            return (
                cached
                if cached.candidate_id == candidate_id
                else replace(cached, candidate_id=candidate_id)
            )
        path = self._path(candidate_fingerprint)
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
            if document.get("schema") != CACHE_SCHEMA:
                raise ValueError("unsupported cache schema")
            if document.get("key") != path.stem:
                raise ValueError("cache key mismatch")
            if document.get("candidate_fingerprint") != candidate_fingerprint:
                raise ValueError("candidate fingerprint mismatch")
            result = _result_from_mapping(document["result"], candidate_id)
        except (
            FileNotFoundError,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            json.JSONDecodeError,
        ):
            self.misses += 1
            return None
        self.hits += 1
        self._memory[candidate_fingerprint] = result
        return result

    def put(self, candidate_fingerprint: str, result: EvaluationResult) -> None:
        if not self.enabled:
            return
        self._memory[candidate_fingerprint] = result
        self.directory.mkdir(parents=True, exist_ok=True)
        key = self._key(candidate_fingerprint)
        document = {
            "schema": CACHE_SCHEMA,
            "key": key,
            "candidate_fingerprint": candidate_fingerprint,
            "identity": self._identity,
            "result": _result_to_mapping(result),
        }
        payload = json_bytes(document)
        destination = self.directory / f"{key}.json"
        if destination.exists():
            try:
                if destination.read_bytes() == payload:
                    return
            except OSError:
                pass
        replace_bytes(destination, payload)

    def _key(self, candidate_fingerprint: str) -> str:
        return config_id(
            {**self._identity, "candidate_fingerprint": candidate_fingerprint}
        )

    def _path(self, candidate_fingerprint: str) -> Path:
        return self.directory / f"{self._key(candidate_fingerprint)}.json"


def _evaluation_identity(
    context: EvaluationContext, instances: Mapping[str, object], runner: object
) -> dict[str, Any]:
    config = getattr(runner, "_config", None)
    return {
        "context": {
            "context_id": context.context_id,
            "instance_ids": list(context.instance_ids),
            "moea_id": context.moea_id,
            "seed": context.seed,
            "budget_id": context.budget_id,
        },
        "instances": {
            instance_id: {
                "type": f"{type(problem).__module__}.{type(problem).__qualname__}",
                "content_sha256": getattr(problem, "content_sha256", None),
                "n_var": getattr(problem, "n_var", None),
                "n_obj": getattr(problem, "n_obj", None),
            }
            for instance_id, problem in sorted(instances.items())
        },
        "runner": {
            "name": getattr(config, "name", context.moea_id),
            "parameters": _json_value(getattr(config, "parameters", {})),
            "population_plan_id": getattr(runner, "population_plan_id", None),
        },
    }


_is_sha256 = is_sha256


def _json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _array_to_mapping(array: NDArray[Any]) -> dict[str, Any]:
    return array_to_mapping(array)


def _array_from_mapping(value: dict[str, Any]) -> NDArray[np.float64]:
    return array_from_mapping(value)


def _result_to_mapping(result: EvaluationResult) -> dict[str, Any]:
    return {
        "context": {
            "context_id": result.context.context_id,
            "instance_ids": list(result.context.instance_ids),
            "moea_id": result.context.moea_id,
            "seed": result.context.seed,
            "budget_id": result.context.budget_id,
        },
        "evaluations": result.evaluations,
        "status": result.status,
        "fronts": {
            key: _array_to_mapping(value) for key, value in result.fronts.items()
        },
        "instance_results": None
        if result.instance_results is None
        else {
            key: {
                "solutions": _array_to_mapping(value.solutions),
                "weak_non_dominated": value.weak_non_dominated,
                "unique_solutions": value.unique_solutions,
                "strong_non_dominated": value.strong_non_dominated,
            }
            for key, value in result.instance_results.items()
        },
        "initial_populations": None
        if result.initial_populations is None
        else {
            key: {
                "population": _array_to_mapping(value.population),
                "objectives": _array_to_mapping(value.objectives),
                "content_sha256": value.content_sha256,
            }
            for key, value in result.initial_populations.items()
        },
    }


def _result_from_mapping(value: dict[str, Any], candidate_id: str) -> EvaluationResult:
    context = value["context"]
    evaluation_context = EvaluationContext(
        context["context_id"],
        tuple(context["instance_ids"]),
        context["moea_id"],
        context["seed"],
        context["budget_id"],
    )
    instance_results = value.get("instance_results")
    if instance_results is not None:
        instance_results = {
            key: CandidateInstanceResult(
                _array_from_mapping(item["solutions"]),
                item["weak_non_dominated"],
                item["unique_solutions"],
                item["strong_non_dominated"],
            )
            for key, item in instance_results.items()
        }
    initial = value.get("initial_populations")
    if initial is not None:
        initial = {
            key: InitialPopulationSnapshot(
                _array_from_mapping(item["population"]),
                _array_from_mapping(item["objectives"]),
                item.get("content_sha256", ""),
            )
            for key, item in initial.items()
        }
    return EvaluationResult(
        candidate_id,
        evaluation_context,
        {key: _array_from_mapping(item) for key, item in value["fronts"].items()},
        value["evaluations"],
        value.get("status", "completed"),
        instance_results=instance_results,
        initial_populations=initial,
    )
