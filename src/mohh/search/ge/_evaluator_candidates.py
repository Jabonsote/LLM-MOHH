"""Candidate validation and pending evaluation for the GE historical evaluator."""

import os
import uuid
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from mohh.core.parallel import parallel_map, resolve_workers
from mohh.evaluation import EvaluationContext
from mohh.evaluation.contracts import (
    CandidateInstanceResult,
    EvaluationResult,
    InitialPopulationSnapshot,
)
from mohh.evaluation.permutation import MoeaRunner
from mohh.grammar import interpret_permutation
from mohh.moea.contracts import MoeaResult
from mohh.operators.primitives import PrimitiveRegistry
from mohh.problems.contracts import Problem
from mohh.search.ge.core import Individual

PendingResults = tuple[list[EvaluationResult], dict[str, tuple[int, ...]]]


def validate_population(population: tuple[Individual, ...]) -> None:
    """Reject empty cohorts, duplicate identities and invalid mappings."""
    if not population:
        raise ValueError("GE population must not be empty")
    identities = tuple(item.candidate_id for item in population)
    if len(set(identities)) != len(identities):
        raise ValueError("candidate identities must be unique in a cohort")
    invalid = sorted(
        {
            item.mapping.failure_reason or "UNKNOWN"
            for item in population
            if item.mapping.invalid
        }
    )
    if invalid:
        raise ValueError(f"GE cohort contains invalid mappings: {', '.join(invalid)}")


def pending_results(
    population: tuple[Individual, ...],
    genomes: Mapping[str, tuple[int, ...]],
    instances: Mapping[str, Problem],
    context: EvaluationContext,
    run_moea: MoeaRunner,
    registry: PrimitiveRegistry | None,
    workers: int = 0,
    progress_path: str | None = None,
) -> PendingResults:
    """Evaluate only candidates whose genome is not already cached.

    One independent task per (candidate, instance) -- the cluster pattern of
    the original project -- so a 32-core node really uses 32 workers and a
    generation of 50 x 100 pairs gives 5 000 tasks. Results are reassembled
    in declared order, so parallelism never changes the science.
    """
    pending = _pending_items(population, genomes)
    identities = {item.candidate_id: item.genome for item, _ in pending}
    if not pending:
        return [], identities
    from mohh.search.llamea.evaluation_progress import record_progress_event

    for item, _ in pending:
        for instance_id in context.instance_ids:
            record_progress_event(
                progress_path,
                candidate_id=item.candidate_id,
                instance_id=instance_id,
                status="started",
            )
    resolved = resolve_workers(workers)
    spec = _runner_spec(run_moea)
    queue_root = os.environ.get("MOHH_SLURM_QUEUE_ROOT")
    if queue_root and spec is not None:
        from mohh.cluster.experimental.distributed.backend import (
            evaluate_population_distributed,
        )
        from mohh.configuration.models import ComponentConfig

        # One queue per evaluation batch.  The GE process remains the only
        # owner of the evolutionary state; SLURM workers execute only the
        # candidate/instance MOEA calls and results are reassembled here.
        generation_queue = Path(queue_root) / f"batch-{uuid.uuid4().hex}"
        try:
            results = evaluate_population_distributed(
                tuple(item for item, _ in pending),
                instances,
                context,
                ComponentConfig(spec[0], spec[1]),
                generation_queue,
            )
        except Exception as error:
            for item, _ in pending:
                for instance_id in context.instance_ids:
                    record_progress_event(
                        progress_path,
                        candidate_id=item.candidate_id,
                        instance_id=instance_id,
                        status="failed",
                        error=type(error).__name__,
                    )
            raise
        for result in results:
            for instance_id in result.fronts:
                record_progress_event(
                    progress_path,
                    candidate_id=result.candidate_id,
                    instance_id=instance_id,
                    status="completed",
                    objective_evaluations=None,
                )
        return results, identities
    if resolved > 1 and spec is not None:
        moea_name, moea_parameters = spec
        tasks = tuple(
            (
                item.candidate_id,
                item.mapping.phenotype,
                instance_id,
                instances[instance_id],
                context.seed_for_instance(instance_id),
                moea_name,
                moea_parameters,
            )
            for item, _ in pending
            for instance_id in context.instance_ids
        )
        try:
            outcomes = parallel_map(_evaluate_task, tasks, workers=resolved)
        except Exception as error:
            for item, _ in pending:
                for instance_id in context.instance_ids:
                    record_progress_event(
                        progress_path,
                        candidate_id=item.candidate_id,
                        instance_id=instance_id,
                        status="failed",
                        error=type(error).__name__,
                    )
            raise
        grouped: dict[str, list[tuple[str, MoeaResult]]] = {
            item.candidate_id: [] for item, _ in pending
        }
        for outcome in outcomes:
            grouped[outcome[0]].append(outcome[1:])
        results = [
            _assemble(item.candidate_id, grouped[item.candidate_id], context)
            for item, _ in pending
        ]
        for result in results:
            for instance_id in result.fronts:
                record_progress_event(
                    progress_path,
                    candidate_id=result.candidate_id,
                    instance_id=instance_id,
                    status="completed",
                )
        return results, identities
    # Sequential / single-process fallback (1 worker, tiny cohorts, or a
    # non-reconstructible custom runner): same results, threads only.
    from mohh.evaluation.permutation import evaluate_permutation_operator

    try:
        results = parallel_map(
            lambda task: evaluate_permutation_operator(*task),
            tuple(
                (
                    item.candidate_id,
                    interpret_permutation(item.mapping.phenotype, registry).implementation,
                    instances,
                    context,
                    run_moea,
                    progress_path,
                )
                for item, _ in pending
            ),
            workers=resolved,
            threads=True,
        )
    except Exception as error:
        for item, _ in pending:
            for instance_id in context.instance_ids:
                record_progress_event(
                    progress_path,
                    candidate_id=item.candidate_id,
                    instance_id=instance_id,
                    status="failed",
                    error=type(error).__name__,
                )
        raise
    for result in results:
        for instance_id in result.fronts:
            record_progress_event(
                progress_path,
                candidate_id=result.candidate_id,
                instance_id=instance_id,
                status="completed",
            )
    return list(results), identities


def _runner_spec(run_moea: MoeaRunner) -> tuple[str, dict[str, object]] | None:
    """Return the picklable (name, parameters) needed to rebuild the runner.

    ``None`` when the runner is not the standard configured one (custom
    callable, bound population plan, ...): callers then use the thread path.
    """
    config = getattr(run_moea, "_config", None)
    if config is None or getattr(run_moea, "_population_plan", None) is not None:
        return None
    return config.name, dict(config.parameters or {})


def _evaluate_task(
    task: tuple[
        str,
        tuple[str, ...] | None,
        str,
        Problem,
        int,
        str,
        dict[str, object],
    ],
) -> tuple[str, str, MoeaResult]:
    """Run one (candidate, instance) MOEA inside a worker process."""
    candidate_id, phenotype, instance_id, problem, seed, name, parameters = task
    operator = interpret_permutation(phenotype).implementation
    # Rebuild the default permutation sampler inside the worker: the MOEA
    # adapters require a sampling strategy, and a fresh equivalent instance
    # is picklable-safe and seed-deterministic (sampling draws come from the
    # per-instance seed passed to the algorithm run).
    from pymoo.operators.sampling.rnd import PermutationRandomSampling

    from mohh.configuration.models import ComponentConfig
    from mohh.experiments.moea_execution import execute_moea
    from mohh.moea.composition import default_moea_registry

    config = ComponentConfig(name, parameters)
    result = execute_moea(
        config,
        default_moea_registry(),
        PermutationRandomSampling(),
        operator,
        problem,
        seed,
    )
    return candidate_id, instance_id, result


def _assemble(
    candidate_id: str,
    parts: list[tuple[str, MoeaResult]],
    context: EvaluationContext,
) -> EvaluationResult:
    """Rebuild one candidate result from its per-instance MOEA outcomes."""
    ordered = dict(parts)
    fronts: dict[str, object] = {}
    instance_results: dict[str, CandidateInstanceResult] = {}
    initial_populations: dict[str, InitialPopulationSnapshot] = {}
    evaluations = 0
    for instance_id in context.instance_ids:
        result = ordered[instance_id]
        if result.status != "completed":
            raise RuntimeError(
                f"MOEA evaluation for instance {instance_id!r} "
                f"ended with status {result.status!r}"
            )
        expected_seed = context.seed_for_instance(instance_id)
        if result.seed != expected_seed:
            raise ValueError("MOEA result seed does not match the requested seed")
        fronts[instance_id] = result.front
        instance_results[instance_id] = CandidateInstanceResult(
            solutions=result.solutions,
            weak_non_dominated=len(result.solutions),
            unique_solutions=len(np.unique(result.solutions, axis=0)),
            strong_non_dominated=len(np.unique(result.front, axis=0)),
        )
        if (
            result.initial_population is not None
            and result.initial_objectives is not None
        ):
            initial_populations[instance_id] = InitialPopulationSnapshot(
                result.initial_population, result.initial_objectives
            )
        evaluations += result.evaluations
    return EvaluationResult(
        candidate_id,
        context,
        fronts,  # type: ignore[arg-type]
        evaluations,
        instance_results=instance_results,
        initial_populations=initial_populations,
    )


def _pending_items(
    population: tuple[Individual, ...],
    genomes: Mapping[str, tuple[int, ...]],
) -> list[tuple[Individual, None]]:
    """Pending individuals (operator built per execution path, not here)."""
    pending: list[tuple[Individual, None]] = []
    for item in population:
        candidate_id = item.candidate_id
        cached = genomes.get(candidate_id)
        if cached is not None:
            if cached != item.genome:
                raise ValueError("candidate identity was reused for another genome")
            continue
        pending.append((item, None))
    return pending
