"""Build the shared identity attached to checkpoints of one solver run."""

from mohh.evaluation.final import FinalObservation
from mohh.experiments.final_run_config import FinalRunCandidate, FinalRunRepetition
from mohh.experiments.final_run_setup import (
    ResolvedFinalEvaluator,
    execution_id,
)
from mohh.moea.contracts import MoeaResult


def observation_template(
    candidate: FinalRunCandidate,
    evaluator: ResolvedFinalEvaluator,
    instance_id: str,
    digest: str,
    dataset_split: str,
    budget_id: str,
    sampling_configuration_id: str,
    paired_initial_population: bool,
    repetition: FinalRunRepetition,
    result: MoeaResult,
    elapsed: int,
    group_id: str,
    sampling_seed: int,
) -> FinalObservation:
    """Bind raw run results to all generator and evaluator dimensions."""
    return FinalObservation(
        candidate_id=candidate.candidate_id,
        method=candidate.method,
        instance_id=instance_id,
        instance_sha256=digest,
        dataset_split=dataset_split,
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
        budget_id=budget_id,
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
        sampling_configuration_id=sampling_configuration_id,
        sampling_seed=sampling_seed,
        paired_initial_population=paired_initial_population,
        generator_moea_id=candidate.generator_moea_id,
        generator_model_id=candidate.generator_model_id,
        operator_artifact_id=candidate.operator_artifact_id,
        representative=candidate.representative,
        mutation_id=evaluator.definition.mutation_id,
        crossover_probability=evaluator.definition.crossover_probability,
        mutation_probability=evaluator.definition.mutation_probability,
    )
