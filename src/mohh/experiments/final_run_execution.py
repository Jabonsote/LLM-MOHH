"""Execute the declared candidate/evaluator matrix and record raw evidence."""

from __future__ import annotations

from time import perf_counter_ns

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.evaluation.final import FinalObservation
from mohh.experiments.final_checkpoints import observations_from_checkpoints
from mohh.experiments.final_run_config import (
    FinalRunCandidate,
    FinalRunConfig,
    FinalRunRepetition,
)
from mohh.experiments.final_run_execution_persistence import record_moea_execution
from mohh.experiments.final_run_sampling import (
    InitialPopulationCache,
    fixed_population_sampling,
    initial_population,
    make_mutation,
)
from mohh.experiments.final_run_setup import (
    ResolvedFinalDesign,
    ResolvedFinalEvaluator,
    execution_id,
)
from mohh.experiments.store import ExperimentRun
from mohh.moea.contracts import MoeaResult
from mohh.moea.registry import MoeaRegistry
from mohh.operators.permutation import PairOperator


def evaluate_final_cells(
    config: FinalRunConfig,
    design: ResolvedFinalDesign,
    candidates: tuple[tuple[FinalRunCandidate, PairOperator], ...],
    registry: MoeaRegistry,
    run: ExperimentRun,
) -> tuple[FinalObservation, ...]:
    """Execute each candidate/evaluator/instance/repetition cell once."""
    cache: InitialPopulationCache = {}
    observations: list[FinalObservation] = []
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
                    template = _observation_template(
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
                    observations.extend(
                        observations_from_checkpoints(
                            template, budget_ids, result.checkpoints
                        )
                    )
    return tuple(observations)


def _observation_template(
    candidate: FinalRunCandidate,
    evaluator: ResolvedFinalEvaluator,
    instance_id: str,
    digest: str,
    config: FinalRunConfig,
    repetition: FinalRunRepetition,
    result: MoeaResult,
    elapsed: int,
    group_id: str,
    sampling_seed: int,
) -> FinalObservation:
    return FinalObservation(
        candidate_id=candidate.candidate_id,
        method=candidate.method,
        instance_id=instance_id,
        instance_sha256=digest,
        dataset_split=config.dataset_split,
        repetition=repetition.repetition,
        run_id=execution_id(
            candidate.candidate_id,
            evaluator.configuration_id,
            instance_id,
            repetition.repetition,
            repetition.seed,
        ),
        seed=repetition.seed,
        evaluator_moea_id=evaluator.definition.evaluator_moea_id,
        budget_id=config.budgets[0].budget_id,
        requested_generations=result.requested_generations,
        objective_evaluations=result.evaluations,
        completed_generations=result.completed_generations,
        population_size=result.population_size,
        front=result.front,
        initial_population=result.initial_population,
        initial_objectives=result.initial_objectives,
        moea_elapsed_ns=elapsed,
        adapter_setup_ns=result.adapter_setup_ns,
        pymoo_run_ns=result.pymoo_run_ns,
        evaluation_configuration_id=evaluator.configuration_id,
        initial_population_group_id=group_id,
        sampling_configuration_id=config.sampling_configuration_id,
        sampling_seed=sampling_seed,
        paired_initial_population=config.paired_initial_population,
        generator_moea_id=candidate.generator_moea_id,
        generator_model_id=candidate.generator_model_id,
        operator_artifact_id=candidate.operator_artifact_id,
        representative=candidate.representative,
        mutation_id=evaluator.definition.mutation_id,
        crossover_probability=evaluator.definition.crossover_probability,
        mutation_probability=evaluator.definition.mutation_probability,
    )
