"""Candidate validation and pending evaluation for the GE historical evaluator."""

from collections.abc import Iterator, Mapping

from mohh.core.parallel import parallel_map
from mohh.evaluation import EvaluationContext
from mohh.evaluation.contracts import EvaluationResult
from mohh.evaluation.permutation import MoeaRunner, evaluate_permutation_operator
from mohh.grammar import interpret_permutation
from mohh.operators.permutation import PairOperator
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
) -> PendingResults:
    """Evaluate only candidates whose genome is not already cached."""
    pending = [
        (item, operator)
        for item, operator in _pending_operators(population, genomes, registry)
    ]
    identities = {item.candidate_id: item.genome for item, _ in pending}
    results = parallel_map(
        _evaluate_pending,
        tuple(
            (item.candidate_id, operator, instances, context, run_moea)
            for item, operator in pending
        ),
        workers=workers,
        threads=True,
    )
    return list(results), identities


def _evaluate_pending(
    task: tuple[
        str,
        PairOperator,
        Mapping[str, Problem],
        EvaluationContext,
        MoeaRunner,
    ],
) -> EvaluationResult:
    candidate_id, operator, instances, context, run_moea = task
    return evaluate_permutation_operator(
        candidate_id, operator, instances, context, run_moea
    )


def _pending_operators(
    population: tuple[Individual, ...],
    genomes: Mapping[str, tuple[int, ...]],
    registry: PrimitiveRegistry | None,
) -> Iterator[tuple[Individual, PairOperator]]:
    for item in population:
        candidate_id = item.candidate_id
        cached = genomes.get(candidate_id)
        if cached is not None:
            if cached != item.genome:
                raise ValueError("candidate identity was reused for another genome")
            continue
        yield (
            item,
            interpret_permutation(item.mapping.phenotype, registry).implementation,
        )
