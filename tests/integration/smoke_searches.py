"""Low-budget GE and local LLaMEA candidate generation for smoke tests."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from mohh.configuration.models import ComponentConfig
from mohh.evaluation import EvaluationContext
from mohh.experiments.ge import moea_budget_id, run_configured_ge
from mohh.grammar import interpret_permutation, parse_bnf
from mohh.grammar.validation import validate_grammar
from mohh.infrastructure.llm import OllamaProvider
from mohh.moea.moead import MoeadAdapter, MoeadConfig
from mohh.moea.mutation import NoMutation
from mohh.moea.pymoo_adapter import PymooRunConfig
from mohh.operators.permutation import cycle_pair, pmx_pair
from mohh.operators.primitives import default_primitive_registry
from mohh.problems.mqap import MQAP
from mohh.search.ge import GESearchConfig
from mohh.search.llamea import (
    LLaMEAConfig,
    LlmGenerationConfig,
    build_proposal_generator,
    permutation_cohort_evaluator,
    run_llamea,
)

MOEA = MoeadConfig(partitions=7, neighbors=2, generations=3)
MOEA_COMPONENT = ComponentConfig("moead", asdict(MOEA))
FINAL_MOEA = MoeadConfig(
    partitions=7,
    neighbors=2,
    generations=3,
    evaluation_budgets=(8, 16, 24),
)
FINAL_MOEA_COMPONENT = ComponentConfig("moead", asdict(FINAL_MOEA))
FINAL_NSGA2 = PymooRunConfig(
    population_size=8,
    generations=3,
    evaluation_budgets=(8, 16, 24),
)
FINAL_NSGA2_COMPONENT = ComponentConfig("nsga2", asdict(FINAL_NSGA2))
TRAIN_INSTANCE = "train-synthetic"
TRAIN_CONTEXT_SEED = 42
TRUSTED_OPERATORS = {"cx": cycle_pair, "pmx": pmx_pair}


def generate_ge_candidate(grammar_source: str) -> tuple[object, dict[str, object]]:
    grammar = parse_bnf(grammar_source)
    validate_grammar(grammar)
    problem = synthetic_training_problem()
    context = _training_context("ge")
    search_config = GESearchConfig(
        population_size=4,
        genome_length=8,
        generations=1,
        offspring_size=2,
        reject_duplicate_phenotypes=False,
    )
    experiment = run_configured_ge(
        grammar,
        search_config,
        {TRAIN_INSTANCE: problem},
        context,
        MOEA_COMPONENT,
        seed=TRAIN_CONTEXT_SEED,
        primitives=default_primitive_registry(),
    )
    best = experiment.search.best
    primitive = interpret_permutation(
        best.mapping.phenotype, default_primitive_registry()
    )
    details = {
        "candidate_id": best.candidate_id,
        "genome": best.genome,
        "phenotype": best.mapping.phenotype,
        "fitness_on_synthetic_train": best.fitness,
        "seed": TRAIN_CONTEXT_SEED,
        "generations": experiment.search.generations,
    }
    return primitive.implementation, details


def generate_llamea_candidate(
    provider: OllamaProvider, model: str, config_path: Path
) -> tuple[object, dict[str, object]]:
    problem = synthetic_training_problem()
    scorer = permutation_cohort_evaluator(
        lambda candidate: candidate,
        {TRAIN_INSTANCE: problem},
        _training_context("llamea"),
        run_moea,
    )
    config = LlmGenerationConfig.from_mapping(
        json.loads(config_path.read_text(encoding="utf-8"))
    )
    config = LlmGenerationConfig(
        config.provider, model, config.parameters, config.max_requests, config.endpoint
    )
    generator = build_proposal_generator(
        config,
        {"ollama": lambda _settings: provider},
        lambda incumbent: (
            f"Choose one crossover. Current: {incumbent.__name__}. "
            "Reply exactly cx or pmx."
        ),
        _parse_trusted_operator,
    )
    result = run_llamea(
        cycle_pair,
        LLaMEAConfig(iterations=1),
        generate=generator,
        evaluate_cohort=scorer,
        candidate_fingerprint=lambda operator: operator.__name__,
    )
    details = {
        "incumbent_id": result.incumbent_id,
        "incumbent_name": result.incumbent.__name__,
        "incumbent_is_initial": result.incumbent_id == "llamea:initial",
        "proposal_name": result.proposals[0].__name__,
        "accepted": result.accepted[0],
        "scores": result.scores,
    }
    return result.incumbent, details


def run_moea(operator, problem, seed, config=MOEA):
    from mohh.adapters.pymoo_crossover import PermutationCrossover
    from mohh.adapters.pymoo_problem import PymooProblem

    return MoeadAdapter(PermutationCrossover(operator), NoMutation()).run(
        PymooProblem(problem), config, seed
    )


def synthetic_training_problem() -> MQAP:
    distance = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]])
    flows = np.array(
        [
            [[0, 1, 0], [1, 0, 1], [0, 1, 0]],
            [[0, 2, 1], [2, 0, 1], [1, 1, 0]],
        ]
    )
    return MQAP(distance, flows)


def _training_context(label: str) -> EvaluationContext:
    return EvaluationContext(
        f"final-smoke-{label}-train",
        (TRAIN_INSTANCE,),
        "moead",
        TRAIN_CONTEXT_SEED,
        moea_budget_id(MOEA_COMPONENT),
    )


def _parse_trusted_operator(text: str):
    choice = text.strip().lower()
    if choice not in TRUSTED_OPERATORS:
        raise ValueError("local model selected an unregistered crossover")
    return TRUSTED_OPERATORS[choice]
