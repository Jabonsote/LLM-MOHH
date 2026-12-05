"""Opt-in live LLaMEA smoke using only a local Ollama model and safe operators."""

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mohh.adapters.pymoo_crossover import PermutationCrossover
from mohh.adapters.pymoo_problem import PymooProblem
from mohh.evaluation import EvaluationContext
from mohh.infrastructure import (
    BubblewrapSandbox,
    SandboxPolicy,
    sandboxed_permutation_crossover,
)
from mohh.infrastructure.llm import OllamaProvider
from mohh.infrastructure.llm_ledger import JsonlLlmLedger
from mohh.moea.moead import MoeadAdapter, MoeadConfig
from mohh.moea.mutation import NoMutation
from mohh.operators.permutation import cycle_pair
from mohh.problems.mqap import MQAP
from mohh.search.llamea import (
    LLaMEAConfig,
    LlmGenerationConfig,
    build_proposal_generator,
    permutation_cohort_evaluator,
    run_llamea,
)


@pytest.mark.skipif(not os.getenv("MOHH_OLLAMA_MODEL"), reason="local model opt-in")
def test_local_model_runs_one_llamea_iteration_through_shared_moea(tmp_path):
    model = os.environ["MOHH_OLLAMA_MODEL"]
    config_path = Path(
        os.getenv("MOHH_LLM_CONFIG", "configs/validation/llamea-local-smoke.json")
    )
    generation_config = LlmGenerationConfig.from_mapping(
        json.loads(config_path.read_text(encoding="utf-8"))
    )
    generation_config = replace(
        generation_config,
        model=model,
        max_requests=3,
        ledger_path=str(tmp_path / "llm-events.jsonl"),
    )
    problem = MQAP(
        np.array([[0, 1], [1, 0]]),
        np.array([[[0, 1], [1, 0]], [[0, 2], [2, 0]]]),
    )
    config = MoeadConfig(partitions=1, neighbors=2, generations=1)

    def run(operator, selected_problem, seed):
        return MoeadAdapter(PermutationCrossover(operator), NoMutation()).run(
            PymooProblem(selected_problem), config, seed
        )

    context = EvaluationContext("ollama-smoke", ("synthetic",), "moead", 42, "g1")
    evaluator = permutation_cohort_evaluator(
        lambda operator: operator, {"synthetic": problem}, context, run
    )
    sandbox = BubblewrapSandbox()
    policy = SandboxPolicy(max_seconds=2.0, max_output_bytes=16_384)

    def render(incumbent):
        current = getattr(incumbent, "source", "the trusted initial cycle crossover")
        return (
            "Write one deterministic Python permutation crossover, without "
            "imports, prose, randomness, or I/O. "
            "Define exactly crossover(parent_a, parent_b, random_seed). "
            "Each parent is a list permutation of 0..n-1. Return exactly a tuple "
            "of two valid child lists. Ignore random_seed. Use only Python "
            "built-in list, range, len, set, and sorted operations. Return only "
            "the function, with no example invocation. Required form:\n"
            "def crossover(parent_a, parent_b, random_seed):\n"
            "    return parent_a[:], parent_b[:]\n\n"
            f"Current candidate: {current}"
        )

    def parse(source):
        return sandboxed_permutation_crossover(
            source, sandbox, policy, function_name="crossover"
        )

    generator = build_proposal_generator(
        generation_config,
        {
            "ollama": lambda settings: OllamaProvider(
                settings.model, settings.endpoint or "http://127.0.0.1:11434"
            )
        },
        render,
        parse,
    )
    result = run_llamea(
        cycle_pair,
        LLaMEAConfig(iterations=1, generation_retries=2),
        generate=generator,
        evaluate_cohort=evaluator,
        candidate_fingerprint=lambda operator: hashlib.sha256(
            getattr(operator, "source", "trusted:cycle_pair").encode("utf-8")
        ).hexdigest(),
    )

    assert result.iterations == 1
    assert getattr(result.proposals[0], "source", "").startswith("def crossover(")
    assert 1 <= generator.requests_used <= 3
    assert evaluator.ranking_snapshot is not None
    assert evaluator.ranking_snapshot.candidate_ids == (
        "llamea:initial",
        "llamea:proposal:1",
    )
    event_types = tuple(
        event["event_type"]
        for event in JsonlLlmLedger(generation_config.ledger_path).read_events()
    )
    assert event_types == tuple(
        event_type
        for _ in range(generator.requests_used)
        for event_type in ("llm.request", "llm.attempt", "llm.response")
    )
