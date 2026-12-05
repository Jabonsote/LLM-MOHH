"""Opt-in live LLaMEA smoke using only a local Ollama model and safe operators."""

import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.adapters.pymoo_problem import PymooProblem
from mohh.evaluation import EvaluationContext
from mohh.infrastructure.llm import OllamaProvider
from mohh.moea.moead import MoeadAdapter, MoeadConfig
from mohh.moea.mutation import NoMutation
from mohh.operators.permutation import cycle_pair, ordered_pair, pmx_pair
from mohh.problems.mqap import MQAP
from mohh.search.llamea import (
    LLaMEAConfig,
    LlmGenerationConfig,
    build_proposal_generator,
    permutation_cohort_evaluator,
    run_llamea,
)


@pytest.mark.skipif(not os.getenv("MOHH_OLLAMA_MODEL"), reason="local model opt-in")
def test_local_model_runs_one_llamea_iteration_through_shared_moea():
    model = os.environ["MOHH_OLLAMA_MODEL"]
    config_path = Path(
        os.getenv("MOHH_LLM_CONFIG", "configs/validation/llamea-local-smoke.json")
    )
    generation_config = LlmGenerationConfig.from_mapping(
        json.loads(config_path.read_text(encoding="utf-8"))
    )
    generation_config = replace(generation_config, model=model)
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    config = MoeadConfig(partitions=1, neighbors=2, generations=1)
    operators = {"cx": cycle_pair, "pmx": pmx_pair, "ox": ordered_pair}

    def run(operator, selected_problem, seed):
        return MoeadAdapter(PermutationCrossover(operator), NoMutation()).run(
            PymooProblem(selected_problem), config, seed
        )

    context = EvaluationContext("ollama-smoke", ("synthetic",), "moead", 42, "g1")
    evaluator = permutation_cohort_evaluator(
        lambda operator: operator, {"synthetic": problem}, context, run
    )
    generator = build_proposal_generator(
        generation_config,
        {
            "ollama": lambda settings: OllamaProvider(
                settings.model, settings.endpoint or "http://127.0.0.1:11434"
            )
        },
        lambda incumbent: (
            f"Choose one permutation crossover for an experiment. Current operator: "
            f"{incumbent.__name__}. Reply with exactly cx, pmx, or ox."
        ),
        lambda text: _allowed_operator(text, operators),
    )
    result = run_llamea(
        cycle_pair,
        LLaMEAConfig(iterations=1),
        generate=generator,
        evaluate_cohort=evaluator,
        candidate_fingerprint=lambda operator: operator.__name__,
    )

    assert result.iterations == 1
    assert result.proposals[0] in operators.values()
    assert generator.requests_used == 1
    assert evaluator.ranking_snapshot is not None
    assert evaluator.ranking_snapshot.candidate_ids == (
        "llamea:initial",
        "llamea:proposal:1",
    )


def _allowed_operator(text, operators):
    choice = text.strip().lower()
    if choice not in operators:
        raise ValueError("local model response is outside the trusted operator set")
    return operators[choice]
