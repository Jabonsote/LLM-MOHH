"""Execute the declared candidate/evaluator matrix and record raw evidence."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter_ns

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.evaluation.final import FinalObservation
from mohh.experiments.final_checkpoints import (
    FinalCheckpointStatus,
    checkpoint_batch_from_results,
)
from mohh.experiments.final_run_config import (
    FinalRunCandidate,
    FinalRunConfig,
    FinalRunRepetition,
)
from mohh.experiments.final_run_execution_persistence import record_moea_execution
from mohh.experiments.final_run_observation import observation_template
from mohh.experiments.final_run_sampling import (
    InitialPopulationCache,
    fixed_population_sampling,
    initial_population,
    make_mutation,
)
from mohh.experiments.final_run_setup import (
    ResolvedFinalDesign,
    ResolvedFinalEvaluator,
)
from mohh.experiments.store import ExperimentRun
from mohh.moea.registry import MoeaRegistry
from mohh.operators.permutation import PairOperator


@dataclass(frozen=True)
class FinalCellBatch:
    """Available observations and explicit missing-budget evidence."""

    observations: tuple[FinalObservation, ...]
    missing_checkpoints: tuple[dict[str, object], ...]


def evaluate_final_cells(
    config: FinalRunConfig,
    design: ResolvedFinalDesign,
    candidates: tuple[tuple[FinalRunCandidate, PairOperator], ...],
    registry: MoeaRegistry,
    run: ExperimentRun,
) -> FinalCellBatch:
    """Execute each cell once and preserve every requested checkpoint status."""
    cache: InitialPopulationCache = {}
    observations: list[FinalObservation] = []
    missing_checkpoints: list[dict[str, object]] = []
    budget_ids = {item.evaluations: item.budget_id for item in config.budgets}
    for candidate, operator in candidates:
        for evaluator in design.evaluators:
            for instance_id, (problem, digest) in design.instances.items():
                for repetition in config.repetitions:
                    sample, group_id, sampling_seed = initial_population(
                        config,
                        cache,
                        evaluator.definition,
                        evaluator.algorithm,
                        evaluator.configuration_id,
                        instance_id,
                        problem,
                        repetition.repetition,
                        repetition.seed,
                    )
                    adapter = registry.build(
                        evaluator.definition.evaluator_moea_id,
                        evaluator.algorithm,
                        PermutationCrossover(
                            operator,
                            prob=evaluator.definition.crossover_probability,
                        ),
                        make_mutation(evaluator.definition),
                        fixed_population_sampling(sample),
                    )
                    started = perf_counter_ns()
                    result = adapter.run(problem, repetition.seed)
                    elapsed = perf_counter_ns() - started
                    template = observation_template(
                        candidate,
                        evaluator,
                        instance_id,
                        digest,
                        config,
                        repetition,
                        result,
                        elapsed,
                        group_id,
                        sampling_seed,
                    )
                    record_moea_execution(run, template, elapsed, result.checkpoints)
                    batch = checkpoint_batch_from_results(
                        template, budget_ids, result.checkpoints
                    )
                    observations.extend(batch.observations)
                    missing_checkpoints.extend(
                        _missing_checkpoint_record(
                            candidate,
                            evaluator,
                            instance_id,
                            repetition,
                            item.budget_id,
                            item.requested_evaluations,
                        )
                        for item in batch.missing
                    )
    return FinalCellBatch(tuple(observations), tuple(missing_checkpoints))


def _missing_checkpoint_record(
    candidate: FinalRunCandidate,
    evaluator: ResolvedFinalEvaluator,
    instance_id: str,
    repetition: FinalRunRepetition,
    budget_id: str,
    requested_evaluations: int,
) -> dict[str, object]:
    return {
        "candidate_id": candidate.candidate_id,
        "operator_artifact_id": candidate.operator_artifact_id,
        "evaluator_moea_id": evaluator.definition.evaluator_moea_id,
        "evaluation_configuration_id": evaluator.configuration_id,
        "instance_id": instance_id,
        "repetition": repetition.repetition,
        "seed": repetition.seed,
        "budget_id": budget_id,
        "requested_evaluations": requested_evaluations,
        "status": FinalCheckpointStatus.NOT_CAPTURED.value,
    }
