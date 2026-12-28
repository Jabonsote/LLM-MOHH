"""One-instance LLaMEA evaluation payloads for the SLURM worker layer."""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

from mohh.infrastructure.sandbox_backends import sandbox_from_environment
from mohh.infrastructure.sandboxed_permutation import sandboxed_permutation_crossover
from mohh.problems.contracts import Problem
from mohh.problems.mqap import MQAP


def evaluate_task(task: Mapping[str, Any]) -> tuple[str, str, object]:
    from mohh.configuration.models import ComponentConfig
    from mohh.experiments.moea_execution import execute_moea
    from mohh.infrastructure.permutation_source_artifact import (
        PermutationSourceArtifact,
    )
    from mohh.problems import default_problem_registry

    cell_started = time.perf_counter()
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

    from mohh.search.llamea.evaluation_progress import record_progress_event

    started = time.perf_counter()
    record_progress_event(
        progress_path,
        candidate_id=task["candidate_id"],
        instance_id=task["instance_id"],
        status="started",
        evaluator_id=task["moea_name"],
        seed=task["seed"],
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
            evaluator_id=task["moea_name"],
            seed=task["seed"],
        )
        raise
    else:
        record_progress_event(
            progress_path,
            candidate_id=task["candidate_id"],
            instance_id=task["instance_id"],
            status="completed",
            objective_evaluations=result.evaluations,
            total_cell_seconds=time.perf_counter() - cell_started,
            adapter_setup_seconds=(
                None
                if result.adapter_setup_ns is None
                else result.adapter_setup_ns / 1e9
            ),
            solve_seconds=(
                None if result.pymoo_run_ns is None else result.pymoo_run_ns / 1e9
            ),
            evaluator_id=task["moea_name"],
            seed=task["seed"],
            elapsed_seconds=time.perf_counter() - started,
        )
    finally:
        close = getattr(operator, "close", None)
        if callable(close):
            close()
    return task["candidate_id"], task["instance_id"], result


def problem_payload(problem: Problem) -> dict[str, Any]:
    # The LLaMEA queue uses pickle, so matrices need no Python list conversion.
    if not isinstance(problem, MQAP):
        raise ValueError("distributed LLaMEA requires MQAP")
    return {
        "name": "mqap",
        "parameters": {"distance": problem.distance, "flows": problem.flows},
    }
