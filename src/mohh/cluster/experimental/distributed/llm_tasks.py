"""One-instance LLaMEA evaluation payloads for the SLURM worker layer."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from mohh.cluster.experimental.distributed.task import describe_instance
from mohh.infrastructure.sandbox_backends import sandbox_from_environment
from mohh.infrastructure.sandboxed_permutation import sandboxed_permutation_crossover
from mohh.problems.contracts import Problem


def evaluate_task(task: Mapping[str, Any]) -> tuple[str, str, object]:
    from mohh.configuration.models import ComponentConfig
    from mohh.experiments.moea_execution import execute_moea
    from mohh.infrastructure.permutation_source_artifact import (
        PermutationSourceArtifact,
    )
    from mohh.problems import default_problem_registry

    artifact = PermutationSourceArtifact.from_payload(task["artifact"])
    instance = default_problem_registry().build(
        task["problem"]["name"], **task["problem"]["parameters"]
    )
    sandbox = sandbox_from_environment()
    operator = sandboxed_permutation_crossover(
        artifact.source,
        sandbox,
        task["sandbox_policy"],
        function_name=artifact.function_name,
    )
    progress_path = task.get("progress_path")
    import time

    from mohh.search.llamea.evaluation_progress import record_progress_event

    started = time.perf_counter()
    record_progress_event(
        progress_path,
        candidate_id=task["candidate_id"],
        instance_id=task["instance_id"],
        status="started",
    )
    try:
        result = execute_moea(
            ComponentConfig(task["moea_name"], task["moea_parameters"]),
            task["moea_registry"],
            None,
            operator,
            instance,
            task["seed"],
        )
    except Exception as error:
        record_progress_event(
            progress_path,
            candidate_id=task["candidate_id"],
            instance_id=task["instance_id"],
            status="failed",
            elapsed_seconds=time.perf_counter() - started,
            error=type(error).__name__,
        )
        raise
    else:
        record_progress_event(
            progress_path,
            candidate_id=task["candidate_id"],
            instance_id=task["instance_id"],
            status="completed",
            objective_evaluations=result.evaluations,
            elapsed_seconds=time.perf_counter() - started,
        )
    finally:
        close = getattr(operator, "close", None)
        if callable(close):
            close()
    return task["candidate_id"], task["instance_id"], result


def problem_payload(problem: Problem) -> dict[str, Any]:
    return describe_instance(problem)
