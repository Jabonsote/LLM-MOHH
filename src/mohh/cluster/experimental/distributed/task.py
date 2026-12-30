"""Task and result records exchanged through a distributed queue.

Result-preserving contract: a task carries exactly what the local process
path uses -- phenotype, instance, the seed from ``seed_for_instance`` and the
MOEA name and parameters -- so a worker rebuilds the same operator, problem
and MOEA, and the coordinator reassembles results in the original task
order: distributing the work never changes the science.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from mohh.evaluation.contracts import (
    CandidateInstanceResult,
    EvaluationContext,
    EvaluationResult,
    InitialPopulationSnapshot,
)
from mohh.moea.contracts import MoeaResult
from mohh.problems import default_problem_registry
from mohh.problems.contracts import Problem

SCHEMA = "mohh-distributed-task-1"
IDENTITY = ("task_id", "candidate_id", "instance_id")
UNTRANSPORTED = frozenset({"adapter_setup_ns", "pymoo_run_ns", "checkpoints"})
FIELDS = tuple(n for n in MoeaResult.__dataclass_fields__ if n not in UNTRANSPORTED)


@dataclass(frozen=True)
class MoeaTask:
    """One immutable (candidate, instance) MOEA run."""

    task_id: str
    candidate_id: str
    instance_id: str
    phenotype: tuple[str, ...]
    seed: int
    moea_name: str
    moea_parameters: Mapping[str, object]
    runner_kind: str = "standard"
    runner_parameters: Mapping[str, object] | None = None

    def payload(self) -> dict[str, Any]:
        """JSON-safe document every worker reads."""
        moea = {"name": self.moea_name, "parameters": dict(self.moea_parameters)}
        identity = {name: getattr(self, name) for name in IDENTITY}
        return {
            "schema": SCHEMA,
            **identity,
            "phenotype": list(self.phenotype),
            "seed": self.seed,
            "moea": moea,
            "runner": {
                "kind": self.runner_kind,
                "parameters": dict(self.runner_parameters or {}),
            },
        }

    def result_payload(self, result: MoeaResult) -> dict[str, Any]:
        """Serialize one outcome with the identities the coordinator verifies."""
        if result.seed != self.seed:
            raise ValueError("MOEA result seed does not match the task seed")
        identity = {name: getattr(self, name) for name in IDENTITY}
        fields = {name: _encode(getattr(result, name)) for name in FIELDS}
        return {"schema": SCHEMA, **identity, "result": fields}


def task_identity(index: int, candidate_id: str, instance_id: str) -> str:
    """Identity whose zero-padded index keeps lexicographic order = task order."""
    digest = hashlib.sha256(f"{index}\0{candidate_id}\0{instance_id}".encode())
    return f"{index:06d}-{digest.hexdigest()[:16]}"


def task_from_payload(payload: Mapping[str, Any]) -> MoeaTask:
    """Rebuild one task document after checking its schema."""
    if payload.get("schema") != SCHEMA:
        raise ValueError("unsupported distributed task schema")
    moea = payload["moea"]
    runner = payload.get("runner", {})
    if not isinstance(runner, Mapping):
        raise ValueError("distributed task runner must be an object")
    return MoeaTask(
        **{name: payload[name] for name in IDENTITY},
        phenotype=tuple(payload["phenotype"]),
        seed=payload["seed"],
        moea_name=moea["name"],
        moea_parameters=dict(moea["parameters"]),
        runner_kind=str(runner.get("kind", "standard")),
        runner_parameters=dict(runner.get("parameters", {})),
    )


def result_from_payload(task: MoeaTask, payload: Mapping[str, Any]) -> MoeaResult:
    """Verify the published identities before rebuilding the typed result."""
    identity = {name: getattr(task, name) for name in IDENTITY}
    if payload.get("schema") != SCHEMA or any(
        payload.get(name) != value for name, value in identity.items()
    ):
        raise ValueError("result identity does not match the claimed task")
    raw = payload["result"]
    result = MoeaResult(**{name: _decode(raw[name]) for name in FIELDS})
    if result.seed != task.seed:
        raise ValueError("result seed does not match the claimed task")
    return result


def assemble_result(
    candidate_id: str, parts: list[tuple[str, MoeaResult]], context: EvaluationContext
) -> EvaluationResult:
    """Rebuild one candidate result from its per-instance MOEA outcomes."""
    ordered = dict(parts)
    fronts: dict[str, Any] = {}
    details: dict[str, CandidateInstanceResult] = {}
    initial: dict[str, InitialPopulationSnapshot] = {}
    evaluations = 0
    for instance in context.instance_ids:
        result = ordered[instance]
        if result.status != "completed":
            raise RuntimeError(
                f"MOEA run for {instance!r} has invalid status {result.status!r}"
            )
        if result.seed != context.seed_for_instance(instance):
            raise ValueError("MOEA result seed does not match the requested seed")
        fronts[instance] = result.front
        details[instance] = CandidateInstanceResult(
            result.solutions,
            len(result.solutions),
            len(np.unique(result.solutions, axis=0)),
            len(np.unique(result.front, axis=0)),
        )
        population, objectives = result.initial_population, result.initial_objectives
        if population is not None and objectives is not None:
            initial[instance] = InitialPopulationSnapshot(population, objectives)
        evaluations += result.evaluations
    return EvaluationResult(
        candidate_id,
        context,
        fronts,
        evaluations,
        instance_results=details,
        initial_populations=initial,
    )


def describe_instance(problem: Problem) -> dict[str, Any]:
    """Constructor arguments a worker needs to rebuild one instance."""
    distance = getattr(problem, "distance", None)
    flows = getattr(problem, "flows", None)
    if distance is None or flows is None:
        raise ValueError("distributed workers cannot rebuild this problem type")
    parameters = {"distance": distance.tolist(), "flows": flows.tolist()}
    return {"name": "mqap", "parameters": parameters}


def instances_from_payload(payload: Mapping[str, Any]) -> dict[str, Problem]:
    """Rebuild the shared instance mapping through the trusted registry."""
    registry = default_problem_registry()
    return {
        key: registry.build(value["name"], **value["parameters"])
        for key, value in payload.items()
    }


def _encode(value: Any) -> Any:
    if not isinstance(value, np.ndarray):
        return value
    layout = {"dtype": value.dtype.str, "shape": list(value.shape)}
    return {**layout, "values": value.tolist()}


def _decode(value: Any) -> Any:
    if not isinstance(value, Mapping):
        return value
    array = np.asarray(value["values"], dtype=np.dtype(value["dtype"]))
    return array.reshape(value["shape"])
