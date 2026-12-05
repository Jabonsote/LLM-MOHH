"""Run paired low-budget MOEAs over a small set of real KC test instances."""

import hashlib
from time import perf_counter_ns

from mohh.evaluation.final import FinalObservation
from mohh.experiments.ge import moea_budget_id
from mohh.operators.permutation import cycle_pair, pmx_pair
from tests.integration.smoke_searches import MOEA_COMPONENT, run_moea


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


def _candidate_observations(
    candidate_id, operator, files, instances, instance_hashes, model_id
):
    results = []
    for index, path in enumerate(files):
        instance_hash = instance_hashes[path.name]
        for repetition in range(2):
            seed = 42 + index + repetition * 100
            started_ns = perf_counter_ns()
            result = run_moea(operator, instances[path.name], seed)
            elapsed_ns = perf_counter_ns() - started_ns
            results.append(
                FinalObservation(
                    candidate_id,
                    candidate_id,
                    path.name,
                    instance_hash,
                    "test",
                    repetition,
                    _run_id(candidate_id, path.name, seed),
                    seed,
                    "moead",
                    moea_budget_id(MOEA_COMPONENT),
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
                        f"{moea_budget_id(MOEA_COMPONENT)}-cx-prob-1-null-mutation"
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
                    representative="Best" if candidate_id == "ge" else None,
                    mutation_id="none",
                    crossover_probability=1.0,
                    mutation_probability=0.0,
                )
            )
    return results


def _run_id(candidate_id, instance_id, seed):
    value = f"{candidate_id}\0{instance_id}\0{seed}"
    return hashlib.sha256(value.encode()).hexdigest()
