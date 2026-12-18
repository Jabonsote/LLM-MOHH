"""Resolve final-evaluation candidates to trusted or isolated operators."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

from mohh.experiments.final_run_config import FinalRunCandidate
from mohh.grammar import interpret_permutation
from mohh.infrastructure.ge_permutation_artifact import GEPermutationArtifact
from mohh.infrastructure.operator_artifact_store import OperatorArtifactStore
from mohh.infrastructure.permutation_source_artifact import (
    PermutationSourceArtifact,
)
from mohh.infrastructure.sandbox import SandboxExecutor, SandboxPolicy
from mohh.infrastructure.sandboxed_permutation import (
    sandboxed_permutation_crossover,
)
from mohh.operators.permutation import PairOperator
from mohh.operators.registry import permutation_pair


def build_final_operator_resolver(
    candidates: tuple[FinalRunCandidate, ...],
    *,
    artifact_roots: Sequence[Path] = (),
    sandbox: SandboxExecutor | None = None,
    sandbox_policy: SandboxPolicy | None = None,
) -> Callable[[FinalRunCandidate], PairOperator]:
    """Resolve each candidate once and bind generated code to its artifact ID."""
    store = OperatorArtifactStore(artifact_roots) if artifact_roots else None
    operators: dict[str, PairOperator] = {}
    for candidate in candidates:
        operators[candidate.candidate_id] = _resolve_candidate(
            candidate, store, sandbox, sandbox_policy
        )

    def resolve(candidate: FinalRunCandidate) -> PairOperator:
        try:
            return operators[candidate.candidate_id]
        except KeyError as error:
            raise ValueError(
                f"candidate {candidate.candidate_id!r} was not resolved"
            ) from error

    return resolve


def _resolve_candidate(
    candidate: FinalRunCandidate,
    store: OperatorArtifactStore | None,
    sandbox: SandboxExecutor | None,
    sandbox_policy: SandboxPolicy | None,
) -> PairOperator:
    if candidate.method in {"cx", "pmx", "ox", "pbx", "uobx"}:
        if candidate.operator_id != candidate.method:
            raise ValueError("classical operator ID must match its method")
        return permutation_pair(candidate.operator_id)
    if candidate.method not in {"ge", "llamea"}:
        raise ValueError(f"unsupported final candidate method {candidate.method!r}")
    if store is None:
        raise ValueError(
            f"candidate {candidate.candidate_id!r} requires an operator "
            "artifact directory"
        )
    artifact = store.load(candidate.operator_artifact_id)
    if candidate.method == "ge":
        if not isinstance(artifact, GEPermutationArtifact):
            raise ValueError("GE candidate requires a GE composition artifact")
        return interpret_permutation(artifact.phenotype).implementation
    if not isinstance(artifact, PermutationSourceArtifact):
        raise ValueError("LLaMEA candidate requires a source artifact")
    if sandbox is None:
        raise ValueError("LLaMEA source requires a configured sandbox")
    return sandboxed_permutation_crossover(
        artifact.source,
        sandbox,
        sandbox_policy or SandboxPolicy(),
        function_name=artifact.function_name,
    )
