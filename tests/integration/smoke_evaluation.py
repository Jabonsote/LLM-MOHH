"""Run paired low-budget MOEAs over a small set of real KC test instances."""

import hashlib
from time import perf_counter_ns

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.adapters.pymoo_problem import PymooProblem
from mohh.evaluation.final import FinalObservation
from mohh.experiments.final_checkpoints import observations_from_checkpoints
from mohh.experiments.ge import moea_budget_id
from mohh.moea.moead import MoeadAdapter
from mohh.moea.mutation import NoMutation
from mohh.moea.nsga2 import nsga2_adapter
from mohh.operators.permutation import cycle_pair, pmx_pair
from tests.integration.smoke_sampling import paired_permutation_sampling
from tests.integration.smoke_searches import (
    FINAL_MOEA,
    FINAL_MOEA_COMPONENT,
    FINAL_NSGA2,
    FINAL_NSGA2_COMPONENT,
)


def evaluate_real_instances(files, instances, ge_operator, llm_operator, model_id):
    operators = {
        "ge": ge_operator,
        "llamea": llm_operator,
        "cx": cycle_pair,
        "pmx": pmx_pair,
    }
    instance_hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files
    }
    observations = []
    for candidate_id, operator in operators.items():
        observations.extend(
            _candidate_observations(
                candidate_id, operator, files, instances, instance_hashes, model_id
            )
        )
    return tuple(observations)


def evaluate_ge_vs_classics_instances(files, instances, ge_operator):
    """Score GE and the trusted classical operators offline, without an LLM."""
    operators = {
        "ge": ge_operator,
        "cx": cycle_pair,
        "pmx": pmx_pair,
    }
    instance_hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in files
    }
    observations = []
    for candidate_id, operator in operators.items():
        observations.extend(
            _candidate_observations(
                candidate_id, operator, files, instances, instance_hashes, "none"
            )
        )
    return tuple(observations)


def _candidate_observations(
    candidate_id, operator, files, instances, instance_hashes, model_id
):
    results = []
    for index, path in enumerate(files):
        instance_hash = instance_hashes[path.name]
        for repetition in range(2):
            seed = 42 + index + repetition * 100
            budget_ids = {
                value: f"nominal-evaluations-{value}"
                for value in FINAL_MOEA_COMPONENT.parameters["evaluation_budgets"]
            }
            evaluator_configs = {
                "moead": FINAL_MOEA_COMPONENT,
                "nsga2": FINAL_NSGA2_COMPONENT,
            }
            initial_population = paired_permutation_sampling(
                instances[path.name], seed, FINAL_NSGA2.population_size
            )
            for evaluator_id, evaluator_config in evaluator_configs.items():
                started_ns = perf_counter_ns()
                result = _run_evaluator(
                    evaluator_id,
                    operator,
                    instances[path.name],
                    seed,
                    initial_population,
                )
                elapsed_ns = perf_counter_ns() - started_ns
                template = FinalObservation(
                    candidate_id,
                    candidate_id,
                    path.name,
                    instance_hash,
                    "test",
                    repetition,
                    _run_id(candidate_id, path.name, repetition, seed, evaluator_id),
                    seed,
                    evaluator_id,
                    next(iter(budget_ids.values())),
                    result.requested_generations,
                    result.evaluations,
                    result.completed_generations,
                    result.population_size,
                    result.front,
                    result.initial_population,
                    result.initial_objectives,
                    elapsed_ns,
                    result.adapter_setup_ns,
                    result.pymoo_run_ns,
                    evaluation_configuration_id=(
                        f"{moea_budget_id(evaluator_config)}-cross-prob-1-null-mutation"
                    ),
                    initial_population_group_id=(
                        f"{path.name}-repetition-{repetition}"
                    ),
                    sampling_configuration_id="PermutationRandomSampling",
                    sampling_seed=seed,
                    generator_moea_id=(
                        "moead" if candidate_id in {"ge", "llamea"} else None
                    ),
                    generator_model_id=(model_id if candidate_id == "llamea" else None),
                    operator_artifact_id=(
                        f"{candidate_id}:{operator.__module__}.{operator.__qualname__}"
                    ),
                    representative="Best" if candidate_id == "ge" else None,
                    mutation_id="none",
                    crossover_probability=1.0,
                    mutation_probability=0.0,
                )
                results.extend(
                    observations_from_checkpoints(
                        template, budget_ids, result.checkpoints
                    )
                )
    return results


def _run_evaluator(evaluator_id, operator, problem, seed, sampling):
    if evaluator_id == "moead":
        return MoeadAdapter(PermutationCrossover(operator), NoMutation(), sampling).run(
            PymooProblem(problem), FINAL_MOEA, seed
        )
    if evaluator_id == "nsga2":
        adapter = nsga2_adapter(
            FINAL_NSGA2,
            PermutationCrossover(operator),
            NoMutation(),
            sampling,
        )
        return adapter.run(problem, seed)
    raise ValueError(f"unsupported smoke evaluator: {evaluator_id}")


def _run_id(candidate_id, instance_id, repetition, seed, evaluator_id):
    value = f"{candidate_id}\0{instance_id}\0{repetition}\0{seed}\0{evaluator_id}"
    return hashlib.sha256(value.encode()).hexdigest()
