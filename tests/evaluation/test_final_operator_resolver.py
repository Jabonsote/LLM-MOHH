"""Candidate-aware resolution for final-evaluation operator artifacts."""

import json

import numpy as np
import pytest

from mohh.experiments.final_operator_resolver import build_final_operator_resolver
from mohh.experiments.final_run_config import FinalRunCandidate
from mohh.grammar import interpret_permutation
from mohh.infrastructure.ge_permutation_artifact import GEPermutationArtifact
from mohh.infrastructure.permutation_source_artifact import (
    PermutationSourceArtifact,
)
from mohh.infrastructure.sandbox import SandboxPolicy
from mohh.infrastructure.sandboxed_permutation import SandboxedPermutationCrossover


class UnusedSandbox:
    def execute(self, _source, _policy):
        raise AssertionError("operator source must remain unexecuted during resolution")


def test_final_resolver_interprets_ge_artifacts_with_trusted_primitives(tmp_path):
    artifact = GEPermutationArtifact.create(("cx", "pmx"))
    _write_artifact(tmp_path, artifact)
    candidate = _candidate("candidate-ge", "ge", "ge-name", artifact.artifact_sha256)

    resolve = build_final_operator_resolver((candidate,), artifact_roots=(tmp_path,))
    actual = resolve(candidate)
    first = np.array([0, 1, 2, 3])
    second = np.array([3, 2, 1, 0])
    expected = interpret_permutation(("cx", "pmx")).implementation(
        first, second, np.random.default_rng(4)
    )

    result = actual(first, second, np.random.default_rng(4))

    assert np.array_equal(result[0], expected[0])
    assert np.array_equal(result[1], expected[1])


def test_final_resolver_keeps_llamea_source_behind_the_sandbox(tmp_path):
    artifact = PermutationSourceArtifact.create(
        "def crossover(parent_a, parent_b, random_seed):\n"
        "    return parent_a, parent_b\n"
    )
    _write_artifact(tmp_path, artifact)
    candidate = _candidate(
        "candidate-llamea", "llamea", "proposal-name", artifact.artifact_sha256
    )
    sandbox = UnusedSandbox()

    resolve = build_final_operator_resolver(
        (candidate,),
        artifact_roots=(tmp_path,),
        sandbox=sandbox,
        sandbox_policy=SandboxPolicy(),
    )

    operator = resolve(candidate)
    assert isinstance(operator, SandboxedPermutationCrossover)
    assert operator.source == artifact.source


def test_final_resolver_rejects_artifact_schema_mismatched_to_method(tmp_path):
    artifact = GEPermutationArtifact.create(("cx",))
    _write_artifact(tmp_path, artifact)
    candidate = _candidate(
        "candidate-llamea", "llamea", "source-name", artifact.artifact_sha256
    )

    with pytest.raises(ValueError, match="LLaMEA candidate requires"):
        build_final_operator_resolver(
            (candidate,),
            artifact_roots=(tmp_path,),
            sandbox=UnusedSandbox(),
        )


def _candidate(
    candidate_id: str, method: str, operator_id: str, artifact_id: str
) -> FinalRunCandidate:
    return FinalRunCandidate(
        candidate_id=candidate_id,
        method=method,
        operator_id=operator_id,
        operator_artifact_id=artifact_id,
    )


def _write_artifact(tmp_path, artifact):
    operators = tmp_path / "operators"
    operators.mkdir(exist_ok=True)
    (operators / f"{artifact.artifact_sha256}.json").write_text(
        json.dumps(artifact.to_payload()), encoding="utf-8"
    )
