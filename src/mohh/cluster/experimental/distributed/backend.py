"""Distributed multi-node GE evaluation over a shared file queue.

The coordinator (rank 0) materializes one immutable task per
(candidate, instance) pair, waits for the workers and reassembles results in
the original task order, so the outcome is identical to the local sequential
path: same seeds from ``EvaluationContext.seed_for_instance``, same MOEA
parameters, same operator interpretation. Workers rebuild everything from
the task document plus the project modules; they never receive the parent's
Python objects.

SLURM integration: the script starts N python processes (one per task) and
each opens the same queue directory. ``SLURM_PROCID``/``SLURM_NTASKS`` only
label a process; the queue hands out the work, so rank 0 can be a worker too.
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

from pymoo.operators.sampling.rnd import PermutationRandomSampling  # type: ignore[import-untyped]

from mohh.cluster.experimental.distributed.file_queue import QueueDir
from mohh.cluster.experimental.distributed.task import (
    MoeaTask,
    assemble_result,
    describe_instance,
    instances_from_payload,
    result_from_payload,
    task_identity,
)
from mohh.configuration.models import ComponentConfig
from mohh.configuration.moea_strategy import MoeaStrategyConfig
from mohh.evaluation.contracts import EvaluationContext, EvaluationResult
from mohh.experiments.moea_execution import execute_moea
from mohh.grammar import interpret_permutation
from mohh.moea.composition import default_moea_registry
from mohh.moea.contracts import MoeaResult
from mohh.problems.contracts import Problem
from mohh.search.ge.core import Individual

DEFAULT_STALE_AFTER = 1800.0
DEFAULT_TIMEOUT = 86400.0


def slurm_value(name: str, default: int = 0) -> int:
    """Integer SLURM variable (``PROCID``, ``NTASKS``, ``LOCALID``, ...)."""
    value = os.environ.get(name, "").strip()
    return int(value) if value.isdigit() else default


def build_tasks(
    population: Sequence[Individual],
    instances: Mapping[str, Problem],
    context: EvaluationContext,
    moea: ComponentConfig,
    runner: object | None = None,
) -> tuple[MoeaTask, ...]:
    """One task per (candidate, instance) with the local path's exact inputs."""
    tasks: list[MoeaTask] = []
    runner_kind = "standard"
    runner_parameters: dict[str, object] = {}
    if runner is not None and runner.__class__.__name__ == "RandomBlockMoeaRunner":
        strategy = getattr(runner, "_strategy", None)
        if not isinstance(strategy, MoeaStrategyConfig):
            raise ValueError("random MOEA runner has no valid strategy")
        if getattr(runner, "_population_plan", None) is not None:
            raise ValueError(
                "distributed random MOEA blocks do not support a population plan"
            )
        runner_kind = "random_moea_blocks"
        runner_parameters = {
            "strategy": strategy.to_mapping(),
            "experiment_seed": getattr(runner, "_experiment_seed", None),
        }
    for item in population:
        phenotype = item.mapping.phenotype
        if phenotype is None:
            raise ValueError("GE candidate has no phenotype to evaluate")
        for instance_id in context.instance_ids:
            if instance_id not in instances:
                raise ValueError(f"missing problem for instance {instance_id!r}")
            tasks.append(
                MoeaTask(
                    task_identity(len(tasks), item.candidate_id, instance_id),
                    item.candidate_id,
                    instance_id,
                    phenotype,
                    context.seed_for_instance(instance_id),
                    moea.name,
                    dict(moea.parameters or {}),
                    runner_kind,
                    runner_parameters,
                )
            )
    return tuple(tasks)


def run_coordinator(
    queue_dir: str | Path,
    expected: int,
    *,
    poll_interval: float = 0.2,
    timeout: float = DEFAULT_TIMEOUT,
) -> None:
    """Block until ``expected`` results exist, failing fast on worker errors."""
    queue = QueueDir(queue_dir)
    deadline = time.monotonic() + timeout
    while len(queue.done_ids()) < expected:
        failure = queue.failure()
        if failure is not None:
            raise RuntimeError(f"distributed worker failed: {failure['error']}")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"distributed run timed out: {queue.done_ids()}")
        time.sleep(poll_interval)


def execute_task(task: MoeaTask, instances: Mapping[str, Problem]) -> MoeaResult:
    """Rebuild operator, problem and MOEA inside a worker process."""
    if task.runner_kind == "random_moea_blocks":
        from mohh.search.ge.random_block_runner import RandomBlockMoeaRunner

        parameters = dict(task.runner_parameters or {})
        strategy = MoeaStrategyConfig.from_mapping(parameters["strategy"])
        runner = RandomBlockMoeaRunner(
            strategy,
            registry=default_moea_registry(),
            experiment_seed=parameters.get("experiment_seed"),
        )
        return runner.run_candidate(
            interpret_permutation(task.phenotype).implementation,
            instances[task.instance_id],
            task.seed,
            task.candidate_id,
            task.instance_id,
        )
    if task.runner_kind != "standard":
        raise ValueError(f"unsupported distributed runner: {task.runner_kind!r}")
    return execute_moea(
        ComponentConfig(task.moea_name, task.moea_parameters),
        default_moea_registry(),
        PermutationRandomSampling(),
        interpret_permutation(task.phenotype).implementation,
        instances[task.instance_id],
        task.seed,
    )


def run_worker(
    queue_dir: str | Path,
    *,
    runner: object | None = None,
    stale_after: float = DEFAULT_STALE_AFTER,
    timeout: float = DEFAULT_TIMEOUT,
) -> int:
    """Claim and execute tasks until drained; return how many ran.

    Every SLURM process runs this loop (rank 0 included when it has cores to
    spare): the queue, not a master process, hands out the work.
    """
    queue = QueueDir(queue_dir)
    try:
        instances = instances_from_payload(queue.wait_ready(timeout)["instances"])
    except Exception as error:
        # Publish the infrastructure failure so the coordinator and users do
        # not see a queue that merely appears to hang forever.
        for task_id in queue.pending_ids():
            queue.fail(task_id, f"worker initialization failed: {error}")
        raise
    deadline = time.monotonic() + timeout
    execute = lambda task: execute_task(task, instances)  # noqa: E731
    return queue.consume(execute, stale_after, deadline)


def collect_results(
    queue_dir: str | Path,
    population: Sequence[Individual],
    context: EvaluationContext,
) -> list[EvaluationResult]:
    """Reassemble results in the original task order (determinism)."""
    queue = QueueDir(queue_dir)
    grouped: dict[str, list[tuple[str, MoeaResult]]] = {
        item.candidate_id: [] for item in population
    }
    for task_id in queue.pending_ids():
        task = queue.read_task(task_id)
        result = result_from_payload(task, queue.read_done(task_id))
        grouped[task.candidate_id].append((task.instance_id, result))
    return [
        assemble_result(item.candidate_id, grouped[item.candidate_id], context)
        for item in population
    ]


def evaluate_population_distributed(
    population: Sequence[Individual],
    instances: Mapping[str, Problem],
    context: EvaluationContext,
    moea: ComponentConfig,
    queue_dir: str | Path,
    *,
    runner: object | None = None,
    expected: int | None = None,
    poll_interval: float = 0.2,
    timeout: float = DEFAULT_TIMEOUT,
) -> list[EvaluationResult]:
    """Materialize, wait for and reassemble one distributed generation."""
    tasks = build_tasks(population, instances, context, moea, runner)
    QueueDir(queue_dir).create(_meta(context, population, instances, moea), tasks)
    # Direct callers (local tests and local diagnostics) do not have SLURM
    # workers. In the cluster path MOHH_SLURM_QUEUE_ROOT is set and external
    # worker jobs consume the same queue, so this branch never steals work
    # from them.
    if not os.environ.get("MOHH_SLURM_QUEUE_ROOT"):
        run_worker(queue_dir)
    count = len(tasks) if expected is None else expected
    run_coordinator(queue_dir, count, poll_interval=poll_interval, timeout=timeout)
    return collect_results(queue_dir, population, context)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: ``python -m mohh.search.distributed.backend <queue_dir> <role>``.

    Role is ``worker`` (default) or ``coordinator``. A SLURM script launches
    one process per task; every process runs the worker loop and the rank-0
    process can additionally wait for the generation with the coordinator.
    """
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments:
        raise SystemExit("usage: backend <queue_dir> [worker|coordinator]")
    queue_dir, role = arguments[0], (arguments[1:2] or ["worker"])[0]
    if role == "coordinator":
        run_coordinator(queue_dir, slurm_value("SLURM_NTASKS", 1))
    elif role == "worker":
        run_worker(queue_dir)
    else:
        raise SystemExit(f"unknown distributed role: {role!r}")
    return 0


def _meta(
    context: EvaluationContext,
    population: Sequence[Individual],
    instances: Mapping[str, Problem],
    moea: ComponentConfig,
) -> dict[str, object]:
    return {
        "schema": "mohh-distributed-run-1",
        "context": {
            "context_id": context.context_id,
            "instance_ids": list(context.instance_ids),
            "moea_id": context.moea_id,
            "seed": context.seed,
            "budget_id": context.budget_id,
        },
        "candidates": [item.candidate_id for item in population],
        "instances": {
            key: describe_instance(value) for key, value in instances.items()
        },
        "moea": {"name": moea.name, "parameters": dict(moea.parameters or {})},
    }
