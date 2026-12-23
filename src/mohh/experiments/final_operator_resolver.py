"""Resolve final-evaluation candidates to trusted or isolated operators."""

from __future__ import annotations

import atexit
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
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


@dataclass(frozen=True, slots=True)
class FinalOperatorSpec:
    """Pickle-safe description used to rebuild an operator in a worker."""

    method: str
    operator_id: str
    phenotype: tuple[str, ...] = ()
    source: str = ""
    function_name: str = "crossover"
    sandbox_backend: str = "bubblewrap"
    sandbox_policy: SandboxPolicy | None = None


class FinalOperatorResolver:
    """Resolve operators in the parent and expose inert worker specifications."""

    def __init__(
        self,
        candidates: tuple[FinalRunCandidate, ...],
        *,
        artifact_roots: Sequence[Path] = (),
        sandbox: SandboxExecutor | None = None,
        sandbox_policy: SandboxPolicy | None = None,
    ) -> None:
        store = OperatorArtifactStore(artifact_roots) if artifact_roots else None
        self._operators: dict[str, PairOperator] = {}
        self._specs: dict[str, FinalOperatorSpec] = {}
        for candidate in candidates:
            operator, spec = _resolve_candidate(
                candidate, store, sandbox, sandbox_policy
            )
            self._operators[candidate.candidate_id] = operator
            self._specs[candidate.candidate_id] = spec

    def __call__(self, candidate: FinalRunCandidate) -> PairOperator:
        try:
            return self._operators[candidate.candidate_id]
        except KeyError as error:
            raise ValueError(
                f"candidate {candidate.candidate_id!r} was not resolved"
            ) from error

    def spec(self, candidate: FinalRunCandidate) -> FinalOperatorSpec:
        try:
            return self._specs[candidate.candidate_id]
        except KeyError as error:
            raise ValueError(
                f"candidate {candidate.candidate_id!r} was not resolved"
            ) from error


def build_final_operator_resolver(
    candidates: tuple[FinalRunCandidate, ...],
    *,
    artifact_roots: Sequence[Path] = (),
    sandbox: SandboxExecutor | None = None,
    sandbox_policy: SandboxPolicy | None = None,
) -> FinalOperatorResolver:
    """Resolve each candidate once and bind generated code to its artifact ID."""
    return FinalOperatorResolver(
        candidates,
        artifact_roots=artifact_roots,
        sandbox=sandbox,
        sandbox_policy=sandbox_policy,
    )


def _resolve_candidate(
    candidate: FinalRunCandidate,
    store: OperatorArtifactStore | None,
    sandbox: SandboxExecutor | None,
    sandbox_policy: SandboxPolicy | None,
) -> tuple[PairOperator, FinalOperatorSpec]:
    if candidate.method in {"cx", "pmx", "ox", "pbx", "uobx"}:
        if candidate.operator_id != candidate.method:
            raise ValueError("classical operator ID must match its method")
        return (
            permutation_pair(candidate.operator_id),
            FinalOperatorSpec(candidate.method, candidate.operator_id),
        )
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
        return (
            interpret_permutation(artifact.phenotype).implementation,
            FinalOperatorSpec(
                candidate.method,
                candidate.operator_id,
                phenotype=artifact.phenotype,
            ),
        )
    if not isinstance(artifact, PermutationSourceArtifact):
        raise ValueError("LLaMEA candidate requires a source artifact")
    if sandbox is None:
        raise ValueError("LLaMEA source requires a configured sandbox")
    policy = sandbox_policy or SandboxPolicy()
    backend = "docker" if type(sandbox).__name__ == "DockerSandbox" else "bubblewrap"
    return (
        sandboxed_permutation_crossover(
            artifact.source, sandbox, policy, function_name=artifact.function_name
        ),
        FinalOperatorSpec(
            candidate.method,
            candidate.operator_id,
            source=artifact.source,
            function_name=artifact.function_name,
            sandbox_backend=backend,
            sandbox_policy=policy,
        ),
    )


@lru_cache(maxsize=None)
def resolve_final_operator_spec(spec: FinalOperatorSpec) -> PairOperator:
    """Build one operator per process and reuse it for all its cells."""
    if spec.method in {"cx", "pmx", "ox", "pbx", "uobx"}:
        return permutation_pair(spec.operator_id)
    if spec.method == "ge":
        return interpret_permutation(spec.phenotype).implementation
    if spec.method == "llamea":
        if spec.sandbox_policy is None:
            raise ValueError("LLaMEA worker specification lacks sandbox policy")
        from mohh.infrastructure.sandbox_backends import sandbox_from_environment

        sandbox = sandbox_from_environment(spec.sandbox_backend)
        operator = sandboxed_permutation_crossover(
            spec.source, sandbox, spec.sandbox_policy, spec.function_name
        )
        atexit.register(operator.close)
        return operator
    raise ValueError(f"unsupported final candidate method {spec.method!r}")
