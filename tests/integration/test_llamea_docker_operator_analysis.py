"""Opt-in correctness analysis of LLM-authored operators in Docker isolation.

Runs several local-model proposals and classifies each one: accepted proposals
must produce valid permutation children and replay deterministically; rejected
proposals must fail validation or execution without corrupting the cohort.
"""

import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from mohh.infrastructure import (
    DockerSandbox,
    PermutationSourceArtifact,
    SandboxPolicy,
    SandboxUnavailable,
    sandboxed_permutation_crossover,
)
from mohh.infrastructure.llm import OllamaProvider
from mohh.search.llamea import LlmGenerationConfig, build_proposal_generator
from tests.integration.test_llamea_local_model import _INITIAL_CX_SOURCE

PROMPT = (
    "Write one deterministic Python permutation crossover, without imports, "
    "prose, randomness, or I/O. Define exactly "
    "crossover(parent_a, parent_b, random_seed). Each parent is a list "
    "permutation of 0..n-1. Return exactly a tuple of two valid child lists. "
    "Ignore random_seed. Use only Python built-in list, range, len, set, and "
    "sorted operations. Return only the function, with no example invocation."
)


def _docker_ready() -> bool:
    try:
        return (
            subprocess.run(
                ["docker", "info"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=10,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


@pytest.mark.skipif(
    not os.getenv("MOHH_OLLAMA_MODEL") or not _docker_ready(),
    reason="local model and docker daemon opt-in",
)
def test_llm_proposals_are_valid_or_safely_rejected_under_docker(tmp_path):
    config = replace(
        LlmGenerationConfig.from_mapping(
            json.loads(
                Path("configs/validation/llamea-local-smoke.json").read_text(
                    encoding="utf-8"
                )
            )
        ),
        model=os.environ["MOHH_OLLAMA_MODEL"],
        max_requests=3,
        ledger_path=str(tmp_path / "analysis-events.jsonl"),
    )

    def render(incumbent):
        current = getattr(incumbent, "source", _INITIAL_CX_SOURCE)
        return f"{PROMPT}\nCurrent candidate: {current}"

    def parse(source):
        return PermutationSourceArtifact.create(source)

    generator = build_proposal_generator(
        config,
        {
            "ollama": lambda settings: OllamaProvider(
                settings.model, settings.endpoint or "http://127.0.0.1:11434"
            )
        },
        render,
        parse,
    )
    initial = PermutationSourceArtifact.create(_INITIAL_CX_SOURCE)
    sandbox = DockerSandbox()
    policy = SandboxPolicy(max_seconds=2.0, max_output_bytes=16_384)

    rng = np.random.default_rng(11)
    size = 8
    parent_pairs = tuple(
        (
            rng.permutation(size).astype(np.int64),
            rng.permutation(size).astype(np.int64),
        )
        for _ in range(8)
    )

    accepted = 0
    rejected = 0
    for iteration in range(3):
        try:
            proposal = generator(initial, iteration)
        except ValueError:
            rejected += 1
            continue
        crossover = sandboxed_permutation_crossover(
            proposal.source,
            sandbox,
            policy,
            function_name=proposal.function_name,
        )
        try:
            children = crossover.cross_batch(parent_pairs, rng)
        except (ValueError, SandboxUnavailable, RuntimeError):
            rejected += 1
            continue
        assert len(children) == len(parent_pairs)
        assert all(
            sorted(child.tolist()) == list(range(size))
            for pair in children
            for child in pair
        )
        replay = crossover.cross_batch(parent_pairs, np.random.default_rng(11))
        assert all(
            np.array_equal(child, original)
            for pair, replayed in zip(children, replay, strict=True)
            for child, original in zip(pair, replayed, strict=True)
        )
        accepted += 1

    assert accepted + rejected == 3
    assert accepted >= 1, "the pipeline must accept at least one valid operator"
